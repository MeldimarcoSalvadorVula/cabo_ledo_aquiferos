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


def aplicar_modelos_v2cal(
    df_cam_feat: pd.DataFrame,
    df_feat: pd.DataFrame,
    dominio_df=None,
    origem: str = "real_campo",
    nota: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica os modelos finais (v2+calibrado, ctx0) a um conjunto arbitrário de SEVs e camadas."""
    fl = get_feature_lists()
    feats_sev = fl["sev_base"]
    feats_cam = fl["camadas_base"]

    X = df_feat[feats_sev].values
    v2c_dir = C.DIR_MODELOS / "v2cal"

    df_res = pd.DataFrame({
        "SEV_ID": df_feat["SEV_ID"].values,
        "Origem": origem,
        "Nota": nota,
    })

    le_path = C.DIR_MODELOS / "label_encoders.joblib"
    les = joblib.load(le_path) if le_path.exists() else {}

    # ── T1 (para perfil e híbrido AHP) ──
    m_t1, _ = _carregar_modelo_preferido(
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
            probas_t2 = m_t2.predict_proba(X)
            conf = np.max(probas_t2, axis=1)
        except Exception:
            probas_t2 = None
            conf = np.full(len(pred), np.nan)
        df_res["pred_potencial"] = pred_names
        df_res["confianca_potencial"] = np.round(conf, 3)
        df_res["incerto_potencial"] = conf < C.LIMIAR_CONFIANCA
        df_res["modelo_T2"] = m_t2_nome
        if probas_t2 is not None:
            cls_list = list(le_pot.classes_)
            for cls_name in ("baixo", "medio", "alto"):
                if cls_name in cls_list:
                    df_res[f"prob_{cls_name}"] = np.round(probas_t2[:, cls_list.index(cls_name)], 3)

        # Estabilidade N9: consenso entre RF, XGBoost e SVM base + limiar de confiança
        votos = []
        for kind in ("rf", "xgb", "svm"):
            m_k = _carregar_modelo_preferido(C.DIR_MODELOS / f"T2_{kind}_ctx0.joblib")[0]
            if m_k is not None:
                votos.append(le_pot.inverse_transform(m_k.predict(X)))
        if votos:
            cons_txt, max_votos = [], []
            n_mod = len(votos)
            for idx_row in range(len(X)):
                vs = [str(v[idx_row]) for v in votos]
                top_n = max(vs.count(x) for x in set(vs))
                max_votos.append(top_n)
                cons_txt.append(f"{top_n}/{n_mod}")
            df_res["N9_consenso_T2"] = cons_txt
        else:
            max_votos = [1] * len(X)
            df_res["N9_consenso_T2"] = "—"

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

    # ── T4: Qualidade da água (modelo ML em camadas, indicativo — A4 + N8.7) ──
    m_t4, _ = _carregar_modelo_preferido(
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
        df_res["nota_qualidade_agua"] = "Indicativo (T4 ML)"

    # ── N8.5 + N8.6: Pipeline Híbrido AHP (PROVISORIO) + Transmissividade [min, max] ──
    cam_hib = pd.DataFrame()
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
        cam_hib["Origem"] = origem
        cam_hib["Nota"] = nota
        df_res = df_res.merge(sev_hib, on="SEV_ID", how="left")

    # ── Domínio (A5) ──
    if dominio_df is not None and len(dominio_df) > 0:
        cols_dom = [c for c in ["SEV_ID", "distancia", "limiar", "Dentro_do_dominio", "vizinhos_30_cenarios", "distancia_v2", "limiar_v2"] if c in dominio_df.columns]
        df_res = df_res.merge(dominio_df[cols_dom], on="SEV_ID", how="left")
    else:
        df_res["Dentro_do_dominio"] = 1

    # Classificação final de estabilidade N9
    if "N9_consenso_T2" in df_res.columns:
        stab = []
        for idx_r, rr in df_res.iterrows():
            c_v = rr.get("confianca_potencial", 0.0)
            dom_v = rr.get("Dentro_do_dominio", 1)
            cons_raw = str(rr.get("N9_consenso_T2", "1/3"))
            mv = int(cons_raw.split("/")[0]) if "/" in cons_raw else 1
            if pd.notna(dom_v) and int(dom_v) == 0:
                stab.append("Baixa (fora domínio)")
            elif mv == 3 and pd.notna(c_v) and float(c_v) >= C.LIMIAR_CONFIANCA:
                stab.append("Alta")
            elif mv >= 2 and pd.notna(c_v) and float(c_v) >= C.LIMIAR_CONFIANCA:
                stab.append("Moderada")
            else:
                stab.append("Baixa (incerta)")
        df_res["N9_estabilidade"] = stab

    return df_res, cam_hib


def prever_reais(dominio_df=None):
    """Aplica modelos finais (v2+calibrado, sem contexto) às SEVs reais.

    Retorna DataFrame e grava em resultados/previsoes_sev_reais.csv.
    """
    fl = get_feature_lists()
    feats_sev = fl["sev_base"]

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

    df_res, cam_hib = aplicar_modelos_v2cal(
        df_cam_feat, df_feat, dominio_df=dominio_df, origem="real_campo", nota=C.ETIQUETA_REAL
    )

    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    if not cam_hib.empty:
        cam_hib.drop(columns=["_ord"], errors="ignore").to_csv(
            C.DIR_RESULTADOS / "previsoes_camadas_reais.csv", index=False
        )
    df_res.to_csv(C.PREVISOES_REAIS, index=False)
    logger.info("Previsões reais gravadas: %s (%d SEVs)", C.PREVISOES_REAIS, len(df_res))
    return df_res


def gerar_sevs_demo() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Gera o conjunto de demonstração fora do treino (300 v2 + 120 calibradas = 420 SEVs).

    Nunca lê data/real/. Grava:
      - resultados/sevs_demo.csv (SEV_ID, Fonte_Simulacao)
      - resultados/previsoes_sev_demo.csv (previsões v2cal + valores conhecidos do simulador)
      - resultados/previsoes_camadas_demo.csv (2 100 camadas: previsão T1/AHP + classe observada)
    """
    from src.features import carregar_dados_por_fonte
    from src.dominio import verificar_dominio_curvas

    ds = carregar_dados_por_fonte()
    S_demo = pd.concat([ds["S_v2_te"], ds["S_cal_te"]], ignore_index=True)
    C_demo = pd.concat([ds["C_v2_te"], ds["C_cal_te"]], ignore_index=True)
    C_demo = C_demo.sort_values(["SEV_ID", "Layer_Index"]).reset_index(drop=True)

    if "True_Resistivity_Ohm_m" not in C_demo.columns:
        C_demo["True_Resistivity_Ohm_m"] = np.round(10.0 ** C_demo["log10_Resistivity"].astype(float), 2)
    if "Layer_Bottom_Depth_m" not in C_demo.columns:
        C_demo["Layer_Bottom_Depth_m"] = np.where(
            C_demo["Is_Substrate"] == 1,
            np.nan,
            np.round(C_demo["Layer_Top_Depth_m"].astype(float) + C_demo["Layer_Thickness_m"].astype(float), 2),
        )

    demo_ids = set(S_demo["SEV_ID"].tolist())
    df_demo_lista = S_demo[["SEV_ID", "Fonte_Simulacao"]].copy()

    # Curvas simuladas apenas das 420 SEVs de teste para domínio
    cur_parts = []
    p_v2 = C.DATA_FONTE / "sev_curvas.csv"
    if p_v2.exists():
        c1 = pd.read_csv(p_v2)
        cur_parts.append(c1[c1["SEV_ID"].isin(demo_ids)])
    if C.CALIBRADO_CURVAS.exists():
        c2 = pd.read_csv(C.CALIBRADO_CURVAS)
        cur_parts.append(c2[c2["SEV_ID"].isin(demo_ids)])
    cur_demo = pd.concat(cur_parts, ignore_index=True) if cur_parts else pd.DataFrame()

    ids_treino = set(ds["tr_ids_v2"]) | set(ds["tr_ids_cal"])
    dom_demo = verificar_dominio_curvas(cur_demo, ids_treino=ids_treino) if not cur_demo.empty else None

    df_res, cam_hib = aplicar_modelos_v2cal(
        C_demo, S_demo, dominio_df=dom_demo,
        origem="simulado",
        nota="Conjunto de teste sintético (semente 42)",
    )

    # Anexar metadados + valores conhecidos do simulador (NUNCA entrar em X)
    obs_cols = S_demo[[
        "SEV_ID", "Fonte_Simulacao", "Zona", "AB2_max_m", "Fit_RMS_Percent",
        "y_Potencial", "y_Has_Aquifer", "y_Best_Layer_Index", "y_Aquifer_Type",
        "y_Water_Quality_Best", "y_Depth_To_Aquifer_Top_m", "y_Depth_Water_Table_m",
        "_espessura_aquifero", "y_Depth_Aquifer_Base_m", "y_Depth_Clay_Top_m",
        "y_Depth_Substrate_Top_m",
    ]].rename(columns={
        "y_Potencial": "obs_potencial",
        "y_Has_Aquifer": "obs_Has_Aquifer",
        "y_Best_Layer_Index": "obs_Best_Layer_Index",
        "y_Aquifer_Type": "obs_tipo_aquifero",
        "y_Water_Quality_Best": "obs_qualidade_agua",
        "y_Depth_To_Aquifer_Top_m": "obs_Topo_Aquifero_m",
        "y_Depth_Water_Table_m": "obs_Nivel_Freatico_m",
        "_espessura_aquifero": "obs_Espessura_Aquifero_m",
        "y_Depth_Aquifer_Base_m": "obs_Base_Aquifero_m",
        "y_Depth_Clay_Top_m": "obs_Topo_Argila_m",
        "y_Depth_Substrate_Top_m": "obs_Topo_Substrato_m",
    })
    df_res = df_res.merge(obs_cols, on="SEV_ID", how="left")
    if "pred_potencial" in df_res.columns:
        df_res["Acerto_Potencial"] = (df_res["pred_potencial"].astype(str) == df_res["obs_potencial"].astype(str))
    if "pred_tipo_aquifero" in df_res.columns:
        df_res["Acerto_Tipo_Aquifero"] = (df_res["pred_tipo_aquifero"].astype(str) == df_res["obs_tipo_aquifero"].astype(str))

    if not cam_hib.empty:
        cam_hib = cam_hib.drop(columns=["_ord"], errors="ignore").merge(
            C_demo[[
                "SEV_ID", "Layer_Index", "Fonte_Simulacao",
                "True_Resistivity_Ohm_m", "Layer_Top_Depth_m",
                "Layer_Bottom_Depth_m", "Layer_Thickness_m",
                "y_Layer_Class", "y_Water_Class", "y_SDT_mg_L",
                "y_Is_Candidate", "y_Potencial_Camada",
            ]],
            on=["SEV_ID", "Layer_Index"],
            how="left",
        )
        cam_hib["Acerto_Camada"] = (cam_hib["pred_T1_Layer_Class"].astype(str) == cam_hib["y_Layer_Class"].astype(str))

    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df_demo_lista.to_csv(C.SEVS_DEMO, index=False)
    df_res.to_csv(C.PREVISOES_DEMO, index=False)
    if not cam_hib.empty:
        cam_hib.to_csv(C.PREVISOES_CAMADAS_DEMO, index=False)

    logger.info("SEVs demo (teste fora da amostra) gravadas: %d SEVs (%s)", len(df_demo_lista), C.SEVS_DEMO)
    return df_demo_lista, df_res, cam_hib


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if C.FONTE_DADOS == "sintetico":
        gerar_sevs_demo()
    else:
        from src.dominio import verificar_dominio_real
        dom = verificar_dominio_real()
        df = prever_reais(dominio_df=dom)
        print(df.to_string(index=False))
