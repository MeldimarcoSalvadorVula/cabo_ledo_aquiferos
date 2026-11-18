# -*- coding: utf-8 -*-
"""validar_furos.py — Compara previsões do modelo com furos (simulados ou reais).

Etiqueta obrigatória: "Teste do pipeline com furos simulados — não é validação de campo".

Entradas:
  - data/_fonte_simulacao/furos_simulados.csv (ou data/real/furos_reais.csv quando confirmados)
  - resultados/previsoes_pontos.csv (junção por SEV_mais_proximo = SEV_ID)

Saídas:
  - resultados/validacao_furos.csv (uma linha por furo)
  - linhas-resumo em resultados/metricas.csv (split = furos_*_teste / furos_*_treino)
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)

ETIQUETA = "Teste do pipeline com furos simulados — NÃO é validação de campo"


def _classe_agua_sdt(sdt):
    """Classifica qualidade da água a partir de SDT (mg/L)."""
    if pd.isna(sdt):
        return "nao_aplicavel"
    if sdt < 1000:
        return "doce"
    if sdt < 10000:
        return "salobra"
    return "salgada"


def _potencial_caudal(caudal):
    """Classifica potencial a partir do caudal (m³/h)."""
    if pd.isna(caudal) or caudal <= 0:
        return "baixo"
    if caudal >= C.LIMIAR_CAUDAL_ALTO:
        return "alto"
    if caudal >= C.LIMIAR_CAUDAL_MEDIO:
        return "medio"
    return "baixo"


def validar_furos(furos_path=None, previsoes_path=None, te_ids=None,
                  label_origem="simulados"):
    """Executa validação com furos.

    Args:
        furos_path: caminho do CSV de furos
        previsoes_path: caminho do CSV de previsões
        te_ids: conjunto de SEV_IDs do teste (para separar treino/teste)
        label_origem: "simulados" ou "reais" (para nomes das métricas)

    Returns:
        DataFrame com validação por furo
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

    # Junção
    df = furos.merge(prev, left_on="SEV_mais_proximo", right_on="SEV_ID", how="inner")
    logger.info("  Furos com previsão: %d / %d", len(df), len(furos))

    if len(df) == 0:
        logger.warning("Nenhum furo encontrou correspondência nas previsões.")
        return None

    # Classificações medidas
    df["agua_medida"] = df["SDT_mg_L"].apply(_classe_agua_sdt)
    df["potencial_medido"] = df["Caudal_m3_h"].apply(_potencial_caudal)

    # SEV no teste?
    if te_ids is not None:
        df["SEV_no_teste"] = df["SEV_mais_proximo"].isin(te_ids).astype(int)
    else:
        df["SEV_no_teste"] = 0  # sem info → assume treino

    # Etiqueta
    df["AVISO"] = ETIQUETA

    # Gravar validação por furo
    out_path = C.DIR_RESULTADOS / "validacao_furos.csv"
    df.to_csv(out_path, index=False)
    logger.info("  Validação gravada em: %s", out_path)

    # Métricas por grupo (treino/teste)
    metricas_linhas = []
    for grupo, label_split in [(1, f"furos_{label_origem}_teste"),
                                (0, f"furos_{label_origem}_treino")]:
        sub = df[df["SEV_no_teste"] == grupo]
        if len(sub) == 0:
            logger.info("  Grupo %s: sem furos", label_split)
            continue

        logger.info("  ── Grupo: %s (n=%d) ──", label_split, len(sub))

        rec = {
            "tarefa": "validacao_furos",
            "modelo": label_split,
            "n_furos": len(sub),
            "AVISO": ETIQUETA,
        }

        # Profundidade (só furos com aquífero e com previsão de profundidade)
        has_prof = sub["Profundidade_Topo_Aquifero_m"].notna()
        if has_prof.sum() > 0:
            sub_prof = sub[has_prof]
            # Precisamos da previsão de profundidade — usar y_Depth_To_Aquifer_Top_m
            if "y_Depth_To_Aquifer_Top_m" in sub_prof.columns:
                y_real = sub_prof["Profundidade_Topo_Aquifero_m"].values
                y_pred = sub_prof["y_Depth_To_Aquifer_Top_m"].values
                mask_valid = ~np.isnan(y_real) & ~np.isnan(y_pred)
                if mask_valid.sum() > 0:
                    err = np.abs(y_real[mask_valid] - y_pred[mask_valid])
                    rec["prof_MAE_m"] = round(float(np.mean(err)), 2)
                    rec["prof_within_3m"] = round(float(np.mean(err <= 3)), 3)
                    logger.info("    Profundidade: MAE=%.2f m, within±3m=%.1f%%",
                                rec["prof_MAE_m"], rec["prof_within_3m"] * 100)

        # Potencial (caudal → classe)
        has_caudal = sub["Caudal_m3_h"].notna() & (sub["Caudal_m3_h"] >= 0)
        has_pred_pot = sub["pred_potencial"].notna()
        mask_pot = has_caudal & has_pred_pot
        if mask_pot.sum() > 0:
            sub_pot = sub[mask_pot]
            y_real = sub_pot["potencial_medido"].values
            y_pred = sub_pot["pred_potencial"].values
            ord_map = C.ORD_POTENCIAL
            acc = accuracy_score(y_real, y_pred)
            # Kappa ponderado
            try:
                kappa = cohen_kappa_score(y_real, y_pred, weights="linear")
            except Exception:
                kappa = float("nan")
            # Erro grave
            dist_ord = np.abs(
                np.array([ord_map.get(r, 1) for r in y_real]) -
                np.array([ord_map.get(p, 1) for p in y_pred])
            )
            erro_grave = float(np.mean(dist_ord == 2))
            rec["pot_accuracy"] = round(acc, 3)
            rec["pot_kappa_linear"] = round(float(kappa), 3)
            rec["pot_erro_grave"] = round(erro_grave, 3)
            logger.info("    Potencial: acc=%.3f kappa=%.3f erro_grave=%.3f",
                        acc, kappa, erro_grave)

        # Qualidade água
        has_sdt = sub["SDT_mg_L"].notna()
        has_qual = sub["pred_potencial"].notna()  # usamos o que temos
        if has_sdt.sum() > 0:
            sub_agua = sub[has_sdt]
            rec["n_furos_com_sdt"] = int(has_sdt.sum())
            # Sem previsão explícita da qualidade da água por enquanto
            # mas reportamos a distribuição medida
            rec["agua_doce"] = int((sub_agua["agua_medida"] == "doce").sum())
            rec["agua_salobra"] = int((sub_agua["agua_medida"] == "salobra").sum())
            rec["agua_salgada"] = int((sub_agua["agua_medida"] == "salgada").sum())

        metricas_linhas.append(rec)

    # Adicionar ao metricas.csv existente
    if metricas_linhas:
        m_path = C.DIR_RESULTADOS / "metricas.csv"
        if m_path.exists():
            m_old = pd.read_csv(m_path)
            # Remover linhas anteriores de validação de furos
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
