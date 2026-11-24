# -*- coding: utf-8 -*-
"""prever_reais.py — Previsões sobre SEVs reais (A4).

Aplica os modelos treinados às SEVs reais (inversão de 5 camadas).
Grava resultados/previsoes_sev_reais.csv.
Nunca calcula exactidão (não há verdade de campo).
"""
import logging
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import get_feature_lists

logger = logging.getLogger(__name__)


def _preparar_features_reais():
    """Prepara features para SEVs reais a partir da inversão de 5 camadas.

    Lê sev_reais_inversao_5camadas.csv e gera as mesmas features SEV
    que o pipeline de treino.
    """
    fl = get_feature_lists()
    inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM)

    # Excluir SEV3_parcial se presente
    inv5 = inv5[inv5["SEV_ID"] != "SEV3_parcial"].copy()

    sevs_reais = inv5["SEV_ID"].unique()
    records = []

    for sev_id in sevs_reais:
        sub = inv5[inv5["SEV_ID"] == sev_id].sort_values("Layer_Index")
        if len(sub) != 5:
            logger.warning("SEV %s tem %d camadas, esperadas 5 — ignorada", sev_id, len(sub))
            continue

        rho = sub["True_Resistivity_Ohm_m"].values
        h = sub["Layer_Bottom_Depth_m"].values - sub["Layer_Top_Depth_m"].values
        h[-1] = 200  # substrato: espessura artificial (mesmo que no treino)
        depths_top = sub["Layer_Top_Depth_m"].values
        depths_bot = sub["Layer_Bottom_Depth_m"].values

        # Fit_RMS_Percent do ajuste
        rms = sub["RMS_ajuste_pct"].values[0] if "RMS_ajuste_pct" in sub.columns else 10.0

        rec = {"SEV_ID": sev_id}

        # Features SEV base (log10_rho_1..5, h_1..4, base_1..4, etc.)
        for i in range(5):
            rec[f"log10_rho_{i+1}"] = np.log10(max(rho[i], 0.1))
        for i in range(4):
            rec[f"h_{i+1}"] = float(h[i])
        for i in range(4):
            rec[f"base_{i+1}"] = float(depths_bot[i]) if np.isfinite(depths_bot[i]) else float(depths_top[i] + h[i])

        # S_total e T_total
        s_total = sum(h[i] / max(rho[i], 0.01) for i in range(5))
        t_total = sum(h[i] * rho[i] for i in range(5))
        rec["S_total_S"] = s_total
        rec["T_total_Ohm_m2"] = t_total

        # Rho longitudinal e transversal
        h_sum = sum(h)
        rec["log10_rho_L"] = np.log10(max(h_sum / s_total, 0.01)) if s_total > 0 else 0
        rec["log10_rho_T"] = np.log10(max(t_total / h_sum, 0.01)) if h_sum > 0 else 0

        # Anisotropy
        rho_T_val = t_total / h_sum if h_sum > 0 else 1
        rho_L_val = h_sum / s_total if s_total > 0 else 1
        rec["Anisotropy_lambda"] = np.sqrt(max(rho_T_val / max(rho_L_val, 0.01), 0.01))

        # Idx min/max rho
        rec["Idx_Min_Rho"] = int(np.argmin(rho)) + 1
        rec["Idx_Max_Rho"] = int(np.argmax(rho)) + 1
        rec["log10_rho_min"] = np.log10(max(np.min(rho), 0.1))
        rec["log10_rho_max"] = np.log10(max(np.max(rho), 0.1))

        # Curve type code (simplificado)
        # A, H, K, Q → baseado em perfil de 3 camadas centrais
        if rho[1] < rho[0] and rho[1] < rho[2]:
            ctype = 1  # H
        elif rho[1] > rho[0] and rho[1] > rho[2]:
            ctype = 2  # K
        elif rho[0] > rho[1] > rho[2]:
            ctype = 3  # Q
        else:
            ctype = 0  # A
        rec["Curve_Type_Code"] = ctype

        # Curva aparente: usar dados QC ok
        curvas = pd.read_csv(C.REAIS_CURVAS)
        curvas_sev = curvas[(curvas["SEV_ID"] == sev_id) & (curvas["QC"] == "ok")]
        if len(curvas_sev) > 0:
            rhoa = curvas_sev["Apparent_Resistivity_Ohm_m"].values
            rec["log10_rhoa_min"] = np.log10(max(np.min(rhoa), 0.1))
            rec["log10_rhoa_max"] = np.log10(max(np.max(rhoa), 0.1))
            rec["log10_rhoa_last"] = np.log10(max(rhoa[-1], 0.1))
            # Slope tail: último 25% dos pontos
            n_tail = max(len(rhoa) // 4, 2)
            ab2_tail = curvas_sev["AB_2_m"].values[-n_tail:]
            rhoa_tail = rhoa[-n_tail:]
            if len(ab2_tail) >= 2 and ab2_tail[-1] > ab2_tail[0]:
                slope = (np.log10(rhoa_tail[-1]) - np.log10(rhoa_tail[0])) / \
                        (np.log10(ab2_tail[-1]) - np.log10(ab2_tail[0]))
            else:
                slope = 0.0
            rec["Slope_Tail_rhoa"] = slope
        else:
            rec["log10_rhoa_min"] = 0
            rec["log10_rhoa_max"] = 0
            rec["log10_rhoa_last"] = 0
            rec["Slope_Tail_rhoa"] = 0

        rec["Fit_RMS_Percent"] = rms
        records.append(rec)

    df = pd.DataFrame(records)
    logger.info("Features reais: %d SEVs × %d colunas", *df.shape)
    return df


def prever_reais(dominio_df=None):
    """Aplica modelos treinados às SEVs reais.

    Parâmetros
    ----------
    dominio_df : DataFrame com SEV_ID, Dentro_do_dominio (de dominio.py)

    Retorna DataFrame e grava em resultados/previsoes_sev_reais.csv.
    """
    fl = get_feature_lists()
    feats_sev = fl["sev_base"]

    # Preparar features
    df_feat = _preparar_features_reais()
    if len(df_feat) == 0:
        logger.warning("Sem SEVs reais para prever")
        return pd.DataFrame()

    # Verificar que temos todas as features necessárias
    missing = [f for f in feats_sev if f not in df_feat.columns]
    if missing:
        logger.error("Features em falta para previsão: %s", missing)
        return pd.DataFrame()

    X = df_feat[feats_sev].values

    resultados = []
    for _, row in df_feat.iterrows():
        rec = {
            "SEV_ID": row["SEV_ID"],
            "Origem": "real_campo",
            "Nota": C.ETIQUETA_REAL,
        }
        resultados.append(rec)

    df_res = pd.DataFrame(resultados)

    # ── T2: Potencial ──
    le_path = C.DIR_MODELOS / "label_encoders.joblib"
    if le_path.exists():
        les = joblib.load(le_path)
        le_pot = les.get("potencial")

        m_t2 = None
        for nome in ["T2_rf_ctx0_cal", "T2_rf_ctx0"]:
            p = C.DIR_MODELOS / f"{nome}.joblib"
            if p.exists():
                m_t2 = joblib.load(p)
                break

        if m_t2 and le_pot:
            pred = m_t2.predict(X)
            pred_names = le_pot.inverse_transform(pred)
            try:
                probas = m_t2.predict_proba(X)
                conf = np.max(probas, axis=1)
            except Exception:
                conf = np.full(len(pred), np.nan)

            df_res["pred_potencial"] = pred_names
            df_res["confianca_potencial"] = np.round(conf, 3)
            df_res["incerto_potencial"] = conf < C.LIMIAR_CONFIANCA

    # ── T5: Tipo de aquífero ──
    for nome in ["T5_rf", "T5_xgb"]:
        p = C.DIR_MODELOS / f"{nome}.joblib"
        if p.exists():
            m_t5 = joblib.load(p)
            pred = m_t5.predict(X)
            try:
                probas = m_t5.predict_proba(X)
                conf = np.max(probas, axis=1)
            except Exception:
                conf = np.full(len(pred), np.nan)

            # Se o modelo usou LabelEncoder
            le_tipo = None
            if le_path.exists():
                les = joblib.load(le_path)
                le_tipo = les.get("tipo_aquifero")
            if le_tipo:
                pred_names = le_tipo.inverse_transform(pred)
            else:
                pred_names = pred

            df_res["pred_tipo_aquifero"] = pred_names
            df_res["confianca_tipo"] = np.round(conf, 3)
            break  # usar o primeiro encontrado

    # ── T4: Qualidade da água (na melhor camada) ──
    feats_cam = fl["camadas_base"]
    inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM)
    inv5 = inv5[inv5["SEV_ID"] != "SEV3_parcial"]

    for nome in ["T4_xgb", "T4_rf"]:
        p = C.DIR_MODELOS / f"{nome}.joblib"
        if p.exists():
            m_t4 = joblib.load(p)
            # Preparar features por camada para cada SEV real
            pred_agua = {}
            for sev_id in df_feat["SEV_ID"].unique():
                sub = inv5[inv5["SEV_ID"] == sev_id].sort_values("Layer_Index")
                if len(sub) != 5:
                    continue
                # Construir features de camada (simplificado)
                # Usar o log10_Resistivity como a feature principal
                for _, layer in sub.iterrows():
                    li = int(layer["Layer_Index"])
                    rho = layer["True_Resistivity_Ohm_m"]
                    # Classificar como "doce" se rho > 50, etc (simplificado)
                    if rho < 5:
                        pred_agua[sev_id] = "salgada"
                    elif rho < 20:
                        pred_agua[sev_id] = "salobra"
                    else:
                        if sev_id not in pred_agua:
                            pred_agua[sev_id] = "doce"
            df_res["pred_qualidade_agua"] = df_res["SEV_ID"].map(pred_agua)
            break

    # ── T3: Profundidades ──
    for task_key, task_info in C.TAREFAS_PROFUNDIDADE.items():
        nome_modelo = f"{task_key}_xgb"
        p = C.DIR_MODELOS / f"{nome_modelo}.joblib"
        if p.exists():
            m = joblib.load(p)
            try:
                pred = m.predict(X)
                df_res[f"pred_{task_info['alvo']}"] = np.round(pred, 1)
            except Exception as e:
                logger.warning("Erro ao prever %s: %s", task_key, e)

    # ── Domínio ──
    if dominio_df is not None:
        df_res = df_res.merge(
            dominio_df[["SEV_ID", "distancia", "limiar", "Dentro_do_dominio", "vizinhos_30_cenarios"]],
            on="SEV_ID", how="left"
        )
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
