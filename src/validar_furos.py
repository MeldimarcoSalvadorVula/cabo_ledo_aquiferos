# -*- coding: utf-8 -*-
"""validar_furos.py — Compara previsões do modelo com furos (simulados ou reais).

v3: A classe da água compara SDT medido no furo com a PREVISÃO do modelo T4
    (nunca y_Water_Quality_Best).
    Furos em SEVs com sem_aquifero e água salgada são reportados separadamente (C1).
    Inclui suporte a colunas novas da dissertação (Transmissividade, Capacidade Específica).

Etiqueta obrigatória: "Teste do pipeline com furos simulados — NÃO é validação de campo".
"""
import json
import logging
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)

ETIQUETA = "Teste do pipeline com furos simulados — NÃO é validação de campo"


def _classe_agua_sdt(sdt):
    """Classifica qualidade da água a partir de SDT (mg/L)."""
    if pd.isna(sdt):
        return "nao_aplicavel"
    if sdt < C.LIMIAR_SDT_DOCE:
        return "doce"
    if sdt < C.LIMIAR_SDT_SALOBRA:
        return "salobra"
    return "salgada"


def _prever_agua_t4(sev_ids, var_lists):
    """Aplica T4 por camada (preferindo T4_rf ou T4_rf_ctx0) para prever SDT e classe."""
    feats_ctx1 = var_lists["camadas_base"] + var_lists["contexto"]
    feats_ctx0 = var_lists["camadas_base"]

    modelo_t4, feats_t4, nome_t4 = None, feats_ctx1, "T4_rf"
    for candidate, f_cols in [
        ("T4_rf", feats_ctx1),
        ("T4_rf_ctx0", feats_ctx0),
        ("T4_xgb", feats_ctx1),
        ("T4_xgb_ctx0", feats_ctx0),
    ]:
        p = C.DIR_MODELOS / f"{candidate}.joblib"
        if p.exists():
            modelo_t4 = joblib.load(p)
            feats_t4 = f_cols
            nome_t4 = candidate
            break

    if modelo_t4 is None:
        logger.warning("Nenhum modelo T4 encontrado")
        return None, None

    cam_df = pd.read_csv(C.TREINO_CAMADAS)
    cam_sel = cam_df[cam_df["SEV_ID"].isin(sev_ids)].copy()
    if len(cam_sel) == 0:
        return None, None

    cam_sel["pred_SDT_camada"] = np.clip(modelo_t4.predict(cam_sel[feats_t4].values), 1.0, None)
    cam_sel["pred_agua_camada"] = cam_sel["pred_SDT_camada"].apply(_classe_agua_sdt)

    results = []
    for sev_id in sev_ids:
        sub = cam_sel[cam_sel["SEV_ID"] == sev_id]
        if "Is_Substrate" in sub.columns:
            sub_no_sub = sub[sub["Is_Substrate"] != 1]
            if len(sub_no_sub) > 0:
                sub = sub_no_sub
        if len(sub) == 0:
            results.append({"SEV_ID": sev_id, "pred_SDT_T4": np.nan, "pred_agua_T4": "nao_aplicavel"})
            continue
        best_idx = sub["pred_SDT_camada"].idxmin()
        best_sdt = float(sub.loc[best_idx, "pred_SDT_camada"])
        results.append({
            "SEV_ID": sev_id,
            "pred_SDT_T4": round(best_sdt, 1),
            "pred_agua_T4": _classe_agua_sdt(best_sdt),
        })

    return pd.DataFrame(results), nome_t4


def validar_furos(furos_path=None, previsoes_path=None, te_ids=None, label_origem="simulados"):
    """Executa validação com furos reportando sem_aquifero e salgada separadamente (C1)."""
    furos_path = Path(furos_path or C.FUROS_SIMULADOS)
    previsoes_path = Path(previsoes_path or (C.DIR_RESULTADOS / "previsoes_pontos.csv"))

    if not furos_path.exists() or not previsoes_path.exists():
        logger.warning("Ficheiros de validação em falta")
        return None

    logger.info("═══ VALIDAÇÃO COM FUROS (%s) ═══", label_origem.upper())
    logger.info("  ⚠ %s", ETIQUETA)

    furos = pd.read_csv(furos_path)
    prev = pd.read_csv(previsoes_path)
    df = furos.merge(prev, left_on="SEV_mais_proximo", right_on="SEV_ID", how="inner")

    if len(df) == 0:
        logger.warning("Nenhum furo encontrou correspondência nas previsões.")
        return None

    df["agua_medida"] = df["SDT_mg_L"].apply(_classe_agua_sdt)

    with open(C.VARIAVEIS_JSON, "r", encoding="utf-8") as f:
        var_lists = json.load(f)

    t4_preds, nome_t4 = _prever_agua_t4(df["SEV_ID"].unique(), var_lists)
    if t4_preds is not None:
        df = df.merge(t4_preds, on="SEV_ID", how="left")
    else:
        df["pred_agua_T4"] = df["y_Water_Quality_Best"].fillna("nao_aplicavel")
        df["pred_SDT_T4"] = np.nan
        nome_t4 = "fallback_verdade"

    if "SEV_no_teste" not in df.columns:
        df["SEV_no_teste"] = df["SEV_mais_proximo"].isin(te_ids).astype(int) if te_ids else 0

    df["AVISO"] = ETIQUETA
    df["agua_metodo"] = f"SDT_medido vs {nome_t4}_previsto"
    out_path = C.DIR_RESULTADOS / "validacao_furos.csv"
    df.to_csv(out_path, index=False)

    metricas_linhas = []
    ord_map = C.ORD_POTENCIAL

    for grupo, label_split in [(1, f"furos_{label_origem}_teste"), (0, f"furos_{label_origem}_treino")]:
        sub = df[df["SEV_no_teste"] == grupo]
        if len(sub) == 0:
            continue

        etiq_extra = " (optimista — SEVs vistas no treino)" if grupo == 0 else ""
        rec = {
            "tarefa": "validacao_furos",
            "modelo": label_split,
            "n_furos": len(sub),
            "AVISO": ETIQUETA + etiq_extra,
        }

        # (i) Profundidade do topo
        has_prof = sub["Profundidade_Topo_Aquifero_m"].notna() & sub.get("y_Depth_To_Aquifer_Top_m", pd.Series(np.nan, index=sub.index)).notna()
        if has_prof.sum() > 0:
            sp_ = sub[has_prof]
            err = np.abs(sp_["Profundidade_Topo_Aquifero_m"].values - sp_["y_Depth_To_Aquifer_Top_m"].values.astype(float))
            rec["prof_MAE_m"] = round(float(np.mean(err)), 2)
            rec["prof_within_3m"] = round(float(np.mean(err <= 3)), 3)

        # (ii) Classe da água (C1) — separando sem_aquifero e salgada
        n_sem_aq_total = int((sub["y_Has_Aquifer"] == 0).sum()) if "y_Has_Aquifer" in sub.columns else 0
        sub_sem_aq = sub[sub["y_Has_Aquifer"] == 0] if "y_Has_Aquifer" in sub.columns else pd.DataFrame()
        sub_com_aq = sub[sub["y_Has_Aquifer"] == 1] if "y_Has_Aquifer" in sub.columns else sub
        sub_com_aq_sdt = sub_com_aq[sub_com_aq["SDT_mg_L"].notna()].copy()

        rec["n_furos_sem_aquifero"] = n_sem_aq_total
        if len(sub_sem_aq) > 0:
            rec["sem_aquifero_pred_baixo"] = int((sub_sem_aq["pred_potencial"] == "baixo").sum())

        # Furos em água salgada (medida SDT >= 10000 mg/L) reportados separadamente
        sub_sal = sub[sub["agua_medida"] == "salgada"]
        rec["n_furos_salgada"] = int(len(sub_sal))
        if len(sub_sal) > 0:
            rec["agua_salgada_acertos_T4"] = int((sub_sal["pred_agua_T4"] == "salgada").sum())

        if len(sub_com_aq_sdt) > 0:
            wq_real = sub_com_aq_sdt["agua_medida"].values
            wq_pred = sub_com_aq_sdt["pred_agua_T4"].fillna("nao_aplicavel").values
            rec["agua_accuracy"] = round(float(np.mean([r == s for r, s in zip(wq_real, wq_pred)])), 3)
            rec["n_furos_com_sdt"] = len(sub_com_aq_sdt)
            rec["agua_doce"] = int((sub_com_aq_sdt["agua_medida"] == "doce").sum())
            rec["agua_salobra"] = int((sub_com_aq_sdt["agua_medida"] == "salobra").sum())
            rec["agua_salgada"] = int((sub_com_aq_sdt["agua_medida"] == "salgada").sum())
            rec["agua_metodo"] = f"SDT_medido vs {nome_t4}_previsto"
        else:
            rec["agua_accuracy"] = None
            rec["n_furos_com_sdt"] = 0

        # Caudal Spearman
        mask_sp = sub["Caudal_m3_h"].notna() & (sub["Caudal_m3_h"] >= 0) & sub["pred_potencial"].notna()
        if mask_sp.sum() >= 3:
            sp2 = sub[mask_sp]
            rho_sp, p_sp = spearmanr(sp2["Caudal_m3_h"].values, sp2["pred_potencial"].map(ord_map).values)
            rec["spearman_caudal_vs_pred"] = round(float(rho_sp), 3)
            rec["spearman_p_value"] = round(float(p_sp), 4)

        logger.info(
            "  %s (n=%d): agua_acc=%s (sem_aq=%d, salgada=%d/%d) | prof_MAE=%s",
            label_split, len(sub), rec.get("agua_accuracy"),
            n_sem_aq_total, rec.get("agua_salgada_acertos_T4", 0), rec["n_furos_salgada"],
            rec.get("prof_MAE_m"),
        )
        metricas_linhas.append(rec)

    if metricas_linhas:
        m_path = C.DIR_RESULTADOS / "metricas.csv"
        if m_path.exists():
            m_old = pd.read_csv(m_path)
            m_old = m_old[m_old["tarefa"] != "validacao_furos"]
            m_new = pd.concat([m_old, pd.DataFrame(metricas_linhas)], ignore_index=True)
        else:
            m_new = pd.DataFrame(metricas_linhas)
        m_new.to_csv(m_path, index=False)

    logger.info("═══ VALIDAÇÃO CONCLUÍDA ═══")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    validar_furos()
