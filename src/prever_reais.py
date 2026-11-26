# -*- coding: utf-8 -*-
"""prever_reais.py — Previsões finais nas SEVs reais de campo (A4 + A6 + N4 + N8 + C2).

Usa:
  - Features exactas via src/features.construir_features_reais() (sem contexto geográfico).
  - Modelos finais treinados em v2 + calibrado (modelos/v2cal/), sem verdade de campo.
  - Intervalos quantílicos proporcionais CV truncados em 0 para profundidades T3a–e (N4/C2).
  - Pipeline híbrido AHP multicritério (PROVISORIO) + intervalo de transmissividade T = K*b (N8).
  - Grava resultados/previsoes_sev_reais.csv e resultados/previsoes_camadas_reais.csv.
  - Nunca calcula exactidão sobre SEVs reais.
"""
import logging
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import construir_features_reais, get_feature_lists
from src.potencial_ahp import pipeline_hibrido_ahp

logger = logging.getLogger(__name__)


def calcular_intervalo_profundidade(pred_m: float, row_iv: pd.Series | dict) -> tuple[float, float]:
    """Calcula intervalo 80% de CV truncado em 0 e proporcional quando profundidade é pequena (N4/C2)."""
    if not np.isfinite(pred_m):
        return np.nan, np.nan
    pred_m = max(0.0, float(pred_m))
    q10 = float(row_iv.get("q10_m", -5.0))
    q90 = float(row_iv.get("q90_m", 5.0))
    r10 = float(row_iv.get("r10_prop", 0.70))
    r90 = float(row_iv.get("r90_prop", 1.30))

    # Se profundidade pequena (< 2 * largura ou < 15 m), escalar proporcionalmente
    d_trans = max(2.0 * max(abs(q10), abs(q90)), 15.0)
    if pred_m < d_trans:
        lo_prop = pred_m * r10
        hi_prop = pred_m * r90
        w = pred_m / d_trans
        lo = w * (pred_m + q10) + (1.0 - w) * lo_prop
        hi = w * (pred_m + q90) + (1.0 - w) * hi_prop
    else:
        lo = pred_m + q10
        hi = pred_m + q90

    lo = max(0.0, round(float(lo), 1))
    hi = max(lo, round(float(hi), 1))
    return lo, hi


def _carregar_modelo_preferido(*caminhos: Path):
    """Carrega o primeiro ficheiro .joblib existente da lista."""
    for p in caminhos:
        if p.exists():
            return joblib.load(p), p.name
    return None, None


def _preparar_features_reais():
    """Prepara features de SEVs reais usando exactamente src/features.py (A4)."""
    inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM)
    curvas = pd.read_csv(C.REAIS_CURVAS) if C.REAIS_CURVAS.exists() else None
    _, df_sev = construir_features_reais(inv5, curvas, excluir_parciais=True)
    return df_sev


def prever_reais(dominio_df=None):
    """Aplica modelos finais (v2+calibrado, sem contexto) às SEVs reais.

    Retorna DataFrame e grava em resultados/previsoes_sev_reais.csv.
    """
    fl = get_feature_lists()
    feats_sev = fl["sev_base"]
    feats_cam = fl["camadas_base"]

    inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM)
    curvas = pd.read_csv(C.REAIS_CURVAS) if C.REAIS_CURVAS.exists() else None
    df_cam_feat, df_feat = construir_features_reais(inv5, curvas, excluir_parciais=True)

    if len(df_feat) == 0:
        logger.warning("Sem SEVs reais para prever")
        return pd.DataFrame()

    missing = [f for f in feats_sev if f not in df_feat.columns]
    if missing:
        logger.error("Features em falta para previsão: %s", missing)
        return pd.DataFrame()

    X = df_feat[feats_sev].values
    v2c_dir = C.DIR_MODELOS / "v2cal"

    df_res = pd.DataFrame({
        "SEV_ID": df_feat["SEV_ID"].values,
        "Origem": "real_campo",
        "Nota": C.ETIQUETA_REAL,
    })

    le_path = C.DIR_MODELOS / "label_encoders.joblib"
    les = joblib.load(le_path) if le_path.exists() else {}

    # ── T1 (para perfil e híbrido AHP) ──
    m_t1, m_t1_nome = _carregar_modelo_preferido(
        v2c_dir / "T1_camada_v2cal_cal.joblib",
        v2c_dir / "T1_camada_v2cal.joblib",
        C.DIR_MODELOS / "T1_rf_ctx0_cal.joblib",
        C.DIR_MODELOS / "T1_rf_ctx0.joblib",
    )

    # ── T2: Potencial (v2+calibrado prioritário) ──
    m_t2, m_t2_nome = _carregar_modelo_preferido(
        v2c_dir / "T2_potencial_v2cal_cal.joblib",
        v2c_dir / "T2_potencial_v2cal.joblib",
        C.DIR_MODELOS / "T2_rf_ctx0_cal.joblib",
        C.DIR_MODELOS / "T2_rf_ctx0.joblib",
    )
    le_pot = les.get("potencial")
    if m_t2 and le_pot:
        pred = m_t2.predict(X)
        pred_names = le_pot.inverse_transform(pred)
        try:
            conf = np.max(m_t2.predict_proba(X), axis=1)
        except Exception:
            conf = np.full(len(pred), np.nan)
        df_res["pred_potencial"] = pred_names
        df_res["confianca_potencial"] = np.round(conf, 3)
        df_res["incerto_potencial"] = conf < C.LIMIAR_CONFIANCA
        df_res["modelo_T2"] = m_t2_nome

    # ── T5: Tipo de aquífero ──
    m_t5, m_t5_nome = _carregar_modelo_preferido(
        v2c_dir / "T5_tipo_aquifero_v2cal.joblib",
        C.DIR_MODELOS / "T5_xgb.joblib",
        C.DIR_MODELOS / "T5_rf.joblib",
    )
    le_tipo = les.get("tipo_aquifero")
    if m_t5:
        pred = m_t5.predict(X)
        try:
            conf = np.max(m_t5.predict_proba(X), axis=1)
        except Exception:
            conf = np.full(len(pred), np.nan)
        df_res["pred_tipo_aquifero"] = le_tipo.inverse_transform(pred) if le_tipo else pred
        df_res["confianca_tipo"] = np.round(conf, 3)
        df_res["modelo_T5"] = m_t5_nome

    # ── T3a–e: Profundidades (ctx0 v2+calibrado + intervalos quantílicos CV) ──
    iv_path = C.DIR_RESULTADOS / "intervalos_profundidade_cv.csv"
    iv_map = {}
    if iv_path.exists():
        df_iv = pd.read_csv(iv_path)
        iv_map = {r["tarefa"]: r for _, r in df_iv.iterrows()}

    for task_key, task_info in C.TAREFAS_PROFUNDIDADE.items():
        m_t3, _ = _carregar_modelo_preferido(
            v2c_dir / f"{task_key}_v2cal.joblib",
            C.DIR_MODELOS / f"{task_key}_xgb_ctx0.joblib",
            C.DIR_MODELOS / f"{task_key}_xgb.joblib",
            C.DIR_MODELOS / f"{task_key}_rf.joblib",
        )
        col_out = f"pred_{task_info['alvo']}"
        if m_t3 is not None:
            preds = np.clip(m_t3.predict(X), 0.0, None)
            df_res[col_out] = np.round(preds, 1)
            if task_key in iv_map:
                los, his = [], []
                for pv in preds:
                    lo, hi = calcular_intervalo_profundidade(pv, iv_map[task_key])
                    los.append(lo)
                    his.append(hi)
                df_res[f"{col_out}_ic_min"] = los
                df_res[f"{col_out}_ic_max"] = his

    # Base prevista e profundidade de furo sugerida (só se potencial médio/alto — N4)
    if "pred_y_Depth_To_Aquifer_Top_m" in df_res.columns and "pred__espessura_aquifero" in df_res.columns:
        base_calc = np.round(df_res["pred_y_Depth_To_Aquifer_Top_m"] + df_res["pred__espessura_aquifero"], 1)
        df_res["pred_base_aquifero_m"] = base_calc
        mask_sug = df_res["pred_potencial"].astype(str).str.lower().isin(["medio", "alto"])
        df_res["profundidade_furo_sugerida_m"] = np.where(mask_sug, base_calc, np.nan)

    # ── T4: Qualidade da água (modelo ML real em camadas, indicativo — A4 + N8.7) ──
    m_t4, m_t4_nome = _carregar_modelo_preferido(
        v2c_dir / "T4_v2cal.joblib",
        C.DIR_MODELOS / "T4_rf_ctx0.joblib",
        C.DIR_MODELOS / "T4_xgb_ctx0.joblib",
    )

    def _sdt_to_cls(sdt):
        if sdt < C.LIMIAR_SDT_DOCE:
            return "doce"
        if sdt < C.LIMIAR_SDT_SALOBRA:
            return "salobra"
        return "salgada"

    # Identificar melhor camada candidata sem contexto para obter T4 da camada produtiva
    m_cand, _ = _carregar_modelo_preferido(
        v2c_dir / "T3_clf_candidata_v2cal.joblib",
        C.DIR_MODELOS / "T3_clf_candidata_ctx0.joblib",
    )

    if m_t4 is not None and len(df_cam_feat) > 0:
        df_cam_feat = df_cam_feat.copy()
        sdt_preds = np.clip(m_t4.predict(df_cam_feat[feats_cam].values), 1.0, None)
        df_cam_feat["pred_SDT_T4"] = sdt_preds
        if m_cand is not None:
            df_cam_feat["p_cand"] = m_cand.predict_proba(df_cam_feat[feats_cam].values)[:, 1]
        else:
            df_cam_feat["p_cand"] = np.where(df_cam_feat["Is_Substrate"] == 1, 0.0, 1.0)

        qual_map, sdt_map = {}, {}
        for sid, grp in df_cam_feat.groupby("SEV_ID", sort=False):
            non_sub = grp[grp["Is_Substrate"] != 1]
            pool = non_sub if len(non_sub) > 0 else grp
            best_row = pool.loc[pool["p_cand"].idxmax()]
            sdt_val = float(best_row["pred_SDT_T4"])
            qual_map[sid] = _sdt_to_cls(sdt_val)
            sdt_map[sid] = round(sdt_val, 1)

        df_res["pred_SDT_mg_L_indicativo"] = df_res["SEV_ID"].map(sdt_map)
        df_res["pred_qualidade_agua"] = df_res["SEV_ID"].map(qual_map)
        df_res["nota_qualidade_agua"] = "Indicativo (T4 ML); qualidade real requer análise físico-química"

    # ── N8.5 + N8.6: Pipeline Híbrido AHP (PROVISORIO) + Transmissividade [min, max] ──
    if m_t1 is not None and m_t4 is not None and "camada" in les:
        nf_map = dict(zip(df_res["SEV_ID"], df_res.get("pred_y_Depth_Water_Table_m", pd.Series(np.nan, index=df_res.index))))
        cam_hib, sev_hib = pipeline_hibrido_ahp(
            df_camadas=df_cam_feat,
            modelo_t1=m_t1,
            le_t1=les["camada"],
            modelo_t4=m_t4,
            pred_t3b_map=nf_map,
            feats_t1=feats_cam,
            feats_t4=feats_cam,
        )
        cam_hib["Origem"] = "real_campo"
        cam_hib["Nota"] = C.ETIQUETA_REAL
        C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
        cam_hib.drop(columns=["_ord"], errors="ignore").to_csv(
            C.DIR_RESULTADOS / "previsoes_camadas_reais.csv", index=False
        )
        df_res = df_res.merge(sev_hib, on="SEV_ID", how="left")

    # ── Domínio (A5) ──
    if dominio_df is not None and len(dominio_df) > 0:
        cols_dom = [c for c in ["SEV_ID", "distancia", "limiar", "Dentro_do_dominio", "vizinhos_30_cenarios", "distancia_v2", "limiar_v2"] if c in dominio_df.columns]
        df_res = df_res.merge(dominio_df[cols_dom], on="SEV_ID", how="left")
    else:
        df_res["Dentro_do_dominio"] = None

    # Gravar
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(C.PREVISOES_REAIS, index=False)
    logger.info("Previsões reais gravadas: %s (%d SEVs)", C.PREVISOES_REAIS, len(df_res))
    return df_res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from src.dominio import verificar_dominio_real
    dom = verificar_dominio_real()
    df = prever_reais(dominio_df=dom)
    print(df.to_string(index=False))
