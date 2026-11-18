# -*- coding: utf-8 -*-
"""validar_furos.py — Compara previsões do modelo com furos (simulados ou reais).

v2.3: O potencial verdadeiro vem de y_Potencial da SEV (não do caudal).
O caudal é reportado como indicador (correlação de Spearman), não como verdade.

Etiqueta obrigatória: "Teste do pipeline com furos simulados — não é validação de campo".
"""
import logging
import sys
from pathlib import Path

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


def validar_furos(furos_path=None, previsoes_path=None, te_ids=None,
                  label_origem="simulados"):
    """Executa validação com furos.

    v2.3: Usa y_Potencial da SEV como verdade (não o caudal).
    Critérios: (i) MAE do topo, (ii) classe da água SDT vs prevista.
    Caudal: indicador via correlação de Spearman.
    """
    if furos_path is None:
        furos_path = C.FUROS_SIMULADOS
    if previsoes_path is None:
        previsoes_path = C.DIR_RESULTADOS / "previsoes_pontos.csv"

    furos_path = Path(furos_path)
    previsoes_path = Path(previsoes_path)

    if not furos_path.exists():
        logger.warning("Ficheiro de furos não encontrado: %s", furos_path)
        return None
    if not previsoes_path.exists():
        logger.warning("Ficheiro de previsões não encontrado: %s", previsoes_path)
        return None

    logger.info("═══ VALIDAÇÃO COM FUROS (%s) ═══", label_origem.upper())
    logger.info("  ⚠ %s", ETIQUETA)

    furos = pd.read_csv(furos_path)
    prev = pd.read_csv(previsoes_path)

    # Junção — agora prev tem 1500 SEVs
    df = furos.merge(prev, left_on="SEV_mais_proximo", right_on="SEV_ID", how="inner")
    logger.info("  Furos com previsão: %d / %d", len(df), len(furos))

    if len(df) == 0:
        logger.warning("Nenhum furo encontrou correspondência nas previsões.")
        return None

    # Classificações medidas
    df["agua_medida"] = df["SDT_mg_L"].apply(_classe_agua_sdt)

    # Potencial verdadeiro da SEV (de y_Potencial, não do caudal)
    # real_potencial já vem do merge com previsoes_pontos.csv

    # SEV no teste? — usar a coluna do previsoes se existir
    if "SEV_no_teste" in df.columns:
        pass  # já vem do merge
    elif te_ids is not None:
        df["SEV_no_teste"] = df["SEV_mais_proximo"].isin(te_ids).astype(int)
    else:
        df["SEV_no_teste"] = 0

    # Etiqueta
    df["AVISO"] = ETIQUETA

    # Gravar validação por furo
    out_path = C.DIR_RESULTADOS / "validacao_furos.csv"
    df.to_csv(out_path, index=False)
    logger.info("  Validação gravada em: %s", out_path)

    # Métricas por grupo (treino/teste)
    metricas_linhas = []
    ord_map = C.ORD_POTENCIAL

    for grupo, label_split in [(1, f"furos_{label_origem}_teste"),
                                (0, f"furos_{label_origem}_treino")]:
        sub = df[df["SEV_no_teste"] == grupo]
        if len(sub) == 0:
            logger.info("  Grupo %s: sem furos", label_split)
            continue

        etiq_extra = " (optimista — SEVs vistas no treino)" if grupo == 0 else ""
        logger.info("  ── Grupo: %s (n=%d)%s ──", label_split, len(sub), etiq_extra)

        rec = {
            "tarefa": "validacao_furos",
            "modelo": label_split,
            "n_furos": len(sub),
            "AVISO": ETIQUETA + (etiq_extra if grupo == 0 else ""),
        }

        # (i) Profundidade do topo — MAE e % a ±3 m
        has_prof = sub["Profundidade_Topo_Aquifero_m"].notna()
        if has_prof.sum() > 0 and "y_Depth_To_Aquifer_Top_m" in sub.columns:
            sub_prof = sub[has_prof]
            y_real = sub_prof["Profundidade_Topo_Aquifero_m"].values
            y_pred = sub_prof["y_Depth_To_Aquifer_Top_m"].values.astype(float)
            mask_valid = ~np.isnan(y_real) & ~np.isnan(y_pred)
            if mask_valid.sum() > 0:
                err = np.abs(y_real[mask_valid] - y_pred[mask_valid])
                rec["prof_MAE_m"] = round(float(np.mean(err)), 2)
                rec["prof_within_3m"] = round(float(np.mean(err <= 3)), 3)
                logger.info("    Profundidade: MAE=%.2f m, within±3m=%.1f%%",
                            rec["prof_MAE_m"], rec["prof_within_3m"] * 100)

        # (ii) Classe da água — SDT medido vs y_Water_Quality_Best da SEV
        # Exclui furos sem aquífero (y_Has_Aquifer=0): a classe da SEV é
        # "sem_aquifero", que não é comparável com a água do furo.
        has_sdt = sub["SDT_mg_L"].notna()
        has_wq = "y_Water_Quality_Best" in sub.columns
        if has_sdt.sum() > 0 and has_wq:
            sub_agua = sub[has_sdt].copy()
            # Excluir SEVs sem aquífero da comparação de classe de água
            if "y_Has_Aquifer" in sub_agua.columns:
                n_sem_aq = int((sub_agua["y_Has_Aquifer"] == 0).sum())
                sub_agua = sub_agua[sub_agua["y_Has_Aquifer"] == 1]
                if n_sem_aq > 0:
                    logger.info("    Água: %d furos excluídos (SEV sem aquífero)", n_sem_aq)
            else:
                n_sem_aq = 0
            rec["n_furos_sem_aquifero"] = n_sem_aq
            if len(sub_agua) > 0:
                wq_real = sub_agua["agua_medida"].values
                wq_sev = sub_agua["y_Water_Quality_Best"].values
                wq_sev_clean = ["nao_aplicavel" if pd.isna(w) else w for w in wq_sev]
                match_agua = [r == s for r, s in zip(wq_real, wq_sev_clean)]
                rec["agua_accuracy"] = round(float(np.mean(match_agua)), 3)
                rec["n_furos_com_sdt"] = len(sub_agua)
                rec["agua_doce"] = int((sub_agua["agua_medida"] == "doce").sum())
                rec["agua_salobra"] = int((sub_agua["agua_medida"] == "salobra").sum())
                rec["agua_salgada"] = int((sub_agua["agua_medida"] == "salgada").sum())
                logger.info("    Água (SDT, com aquífero): accuracy=%.3f (n=%d)",
                            rec["agua_accuracy"], rec["n_furos_com_sdt"])
            else:
                rec["agua_accuracy"] = None
                rec["n_furos_com_sdt"] = 0
                logger.info("    Água: sem furos com aquífero para comparação")

        # Caudal como indicador (Spearman com potencial previsto ordinal)
        has_caudal = sub["Caudal_m3_h"].notna() & (sub["Caudal_m3_h"] >= 0)
        has_pred = sub["pred_potencial"].notna()
        mask_sp = has_caudal & has_pred
        if mask_sp.sum() >= 3:
            sub_sp = sub[mask_sp]
            pred_ord = sub_sp["pred_potencial"].map(ord_map).values
            caudal = sub_sp["Caudal_m3_h"].values
            rho_sp, p_sp = spearmanr(caudal, pred_ord)
            rec["spearman_caudal_vs_pred"] = round(float(rho_sp), 3)
            rec["spearman_p_value"] = round(float(p_sp), 4)
            logger.info("    Caudal vs potencial previsto: Spearman=%.3f (p=%.4f)",
                        rho_sp, p_sp)

        metricas_linhas.append(rec)

    # Adicionar ao metricas.csv existente
    if metricas_linhas:
        m_path = C.DIR_RESULTADOS / "metricas.csv"
        if m_path.exists():
            m_old = pd.read_csv(m_path)
            m_old = m_old[m_old["tarefa"] != "validacao_furos"]
            m_new = pd.concat([m_old, pd.DataFrame(metricas_linhas)],
                              ignore_index=True)
        else:
            m_new = pd.DataFrame(metricas_linhas)
        m_new.to_csv(m_path, index=False)
        logger.info("  Métricas de furos adicionadas a metricas.csv")

    logger.info("═══ VALIDAÇÃO CONCLUÍDA ═══")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    validar_furos()
