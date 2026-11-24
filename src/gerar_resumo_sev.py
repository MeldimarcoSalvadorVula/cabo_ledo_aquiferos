# -*- coding: utf-8 -*-
"""gerar_resumo_sev.py — Gera resumo_sev.csv (N5): 1 linha por SEV (simulada + real).

Saída: resultados/resumo_sev.csv
Colunas: SEV_ID, Origem, Latitude, Longitude, AB2_max_m, N_pontos,
         Fit_RMS_Percent, Potencial, Tipo_Aquifero, Qualidade_Agua,
         Topo_Aquifero_m, Nivel_Freatico_m, Espessura_Aquifero_m,
         Topo_Argila_m, Topo_Substrato_m, Dentro_do_dominio.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)


def gerar_resumo_sev():
    """Gera o ficheiro resumo_sev.csv com 1500 simuladas + N reais."""
    logger.info("═══ GERAR RESUMO SEV (N5) ═══")

    sev = pd.read_csv(C.TREINO_SEV)

    # GPS fictício
    gps_path = C.GPS_FICTICIO
    gps = pd.read_csv(gps_path) if gps_path.exists() else pd.DataFrame()

    # Previsões simuladas
    prev_path = C.DIR_RESULTADOS / "previsoes_pontos.csv"
    prev = pd.read_csv(prev_path) if prev_path.exists() else pd.DataFrame()

    # Construir bloco simulado
    rows = []
    for _, s in sev.iterrows():
        sid = s["SEV_ID"]
        row = {
            "SEV_ID": sid,
            "Origem": "simulada",
            "Latitude": np.nan,
            "Longitude": np.nan,
            "AB2_max_m": s.get("AB2_max_m", np.nan),
            "Fit_RMS_Percent": s.get("Fit_RMS_Percent", np.nan),
            "Potencial": s.get("y_Potencial", ""),
            "Tipo_Aquifero": s.get("y_Aquifer_Type", ""),
            "Qualidade_Agua": s.get("y_Water_Quality_Best", ""),
            "Topo_Aquifero_m": s.get("y_Depth_To_Aquifer_Top_m", np.nan),
            "Nivel_Freatico_m": s.get("y_Depth_Water_Table_m", np.nan),
            "Espessura_Aquifero_m": np.nan,
            "Topo_Argila_m": s.get("y_Depth_Clay_Top_m", np.nan),
            "Topo_Substrato_m": s.get("y_Depth_Substrate_Top_m", np.nan),
            "Dentro_do_dominio": 1,
        }
        # Espessura = base - topo
        base = s.get("y_Depth_Aquifer_Base_m", np.nan)
        topo = s.get("y_Depth_To_Aquifer_Top_m", np.nan)
        if pd.notna(base) and pd.notna(topo):
            row["Espessura_Aquifero_m"] = base - topo

        # GPS fictício
        if len(gps) > 0:
            g = gps[gps["SEV_ID"] == sid]
            if len(g) > 0:
                row["Latitude"] = g.iloc[0].get("Latitude", np.nan)
                row["Longitude"] = g.iloc[0].get("Longitude", np.nan)

        rows.append(row)

    df_sim = pd.DataFrame(rows)
    logger.info("  Simuladas: %d SEVs", len(df_sim))

    # Bloco real (previsoes_sev_reais.csv)
    df_real = pd.DataFrame()
    pr_path = C.PREVISOES_REAIS
    if pr_path.exists():
        pr = pd.read_csv(pr_path)
        rows_r = []
        for _, r in pr.iterrows():
            row = {
                "SEV_ID": r["SEV_ID"],
                "Origem": r.get("Origem", "real_campo"),
                "Latitude": np.nan,
                "Longitude": np.nan,
                "AB2_max_m": np.nan,
                "Fit_RMS_Percent": np.nan,
                "Potencial": r.get("pred_potencial", ""),
                "Tipo_Aquifero": r.get("pred_tipo_aquifero", ""),
                "Qualidade_Agua": r.get("pred_qualidade_agua", ""),
                "Topo_Aquifero_m": np.nan,
                "Nivel_Freatico_m": r.get("pred_y_Depth_Water_Table_m", np.nan),
                "Espessura_Aquifero_m": r.get("pred__espessura_aquifero", np.nan),
                "Topo_Argila_m": r.get("pred_y_Depth_Clay_Top_m", np.nan),
                "Topo_Substrato_m": r.get("pred_y_Depth_Substrate_Top_m", np.nan),
                "Dentro_do_dominio": r.get("Dentro_do_dominio", np.nan),
            }
            rows_r.append(row)
        df_real = pd.DataFrame(rows_r)
        logger.info("  Reais: %d SEVs", len(df_real))

    # Juntar
    df_all = pd.concat([df_sim, df_real], ignore_index=True)

    # Gravar
    out_path = C.RESUMO_SEV
    df_all.to_csv(out_path, index=False)
    logger.info("  Gravado: %s (%d linhas)", out_path, len(df_all))
    logger.info("═══ RESUMO SEV CONCLUÍDO ═══")
    return df_all


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    gerar_resumo_sev()
