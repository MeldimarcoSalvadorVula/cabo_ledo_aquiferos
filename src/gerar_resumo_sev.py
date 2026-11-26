# -*- coding: utf-8 -*-
"""gerar_resumo_sev.py — Gera resumo_sev.csv (N5): 1 linha por SEV (1500 simuladas + N reais).

Inclui todas as colunas especificadas em N5:
  SEV_ID, Origem, Latitude, Longitude, Origem_GPS, AB2_max_m, N_pontos,
  Fit_RMS_Percent, N_camadas, rho_1..rho_5, topo_1..topo_5,
  Potencial, Confianca, AHP_Potencial_Ponto, AHP_Modo,
  Transmissividade_min_m2_dia, Transmissividade_max_m2_dia,
  Tipo_Aquifero, Confianca_Tipo, Qualidade_Agua, Pred_SDT_mg_L_indicativo,
  Topo_Aquifero_m, Nivel_Freatico_m, Espessura_Aquifero_m, Base_Aquifero_m,
  Topo_Argila_m, Topo_Substrato_m, Dentro_do_dominio, Nota.
"""
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.geoespacial import carregar_area_estudo, ponto_na_area

logger = logging.getLogger(__name__)


def gerar_resumo_sev():
    """Gera o ficheiro resultados/resumo_sev.csv com 1500 simuladas + N reais."""
    logger.info("═══ GERAR RESUMO SEV (N5) ═══")
    area_info = carregar_area_estudo()

    sev = pd.read_csv(C.TREINO_SEV)
    cam_sim = pd.read_csv(C.TREINO_CAMADAS)
    cur_sim = pd.read_csv(C.DATA_FONTE / "sev_curvas.csv") if (C.DATA_FONTE / "sev_curvas.csv").exists() else pd.DataFrame()
    sev_cam_src = pd.read_csv(C.DATA_FONTE / "sev_camadas.csv") if (C.DATA_FONTE / "sev_camadas.csv").exists() else pd.DataFrame()

    # Contagem de pontos por SEV simulada
    npts_sim = cur_sim.groupby("SEV_ID").size().to_dict() if len(cur_sim) > 0 else {}

    # Topos e resistividades por camada (simuladas)
    topo_sim_map = {}
    rho_sim_map = {}
    if len(sev_cam_src) > 0:
        for (sid, li), grp in sev_cam_src.groupby(["SEV_ID", "Layer_Index"], sort=False):
            r0 = grp.iloc[0]
            topo_sim_map[(sid, int(li))] = round(float(r0["Layer_Top_Depth_m"]), 2)
            rho_sim_map[(sid, int(li))] = round(float(r0["True_Resistivity_Ohm_m"]), 2)

    gps = pd.read_csv(C.GPS_FICTICIO) if C.GPS_FICTICIO.exists() else pd.DataFrame()
    gps_sim_map = {r["SEV_ID"]: r for _, r in gps.iterrows()} if len(gps) > 0 else {}

    prev_path = C.DIR_RESULTADOS / "previsoes_pontos.csv"
    prev = pd.read_csv(prev_path) if prev_path.exists() else pd.DataFrame()
    prev_map = {r["SEV_ID"]: r for _, r in prev.iterrows()} if len(prev) > 0 else {}

    rows = []
    for _, s in sev.iterrows():
        sid = s["SEV_ID"]
        g_row = gps_sim_map.get(sid, {})
        p_row = prev_map.get(sid, {})
        base = s.get("y_Depth_Aquifer_Base_m", np.nan)
        topo = s.get("y_Depth_To_Aquifer_Top_m", np.nan)
        esp = (base - topo) if (pd.notna(base) and pd.notna(topo)) else np.nan

        row = {
            "SEV_ID": sid,
            "Origem": "simulada",
            "Latitude": g_row.get("Latitude", np.nan),
            "Longitude": g_row.get("Longitude", np.nan),
            "Cota_m": np.nan,
            "Azimute_graus": np.nan,
            "Sistema_Referencia": "WGS84",
            "Origem_GPS": g_row.get("Origem_GPS", "ficticio"),
            "Ponto_do_relatorio": "",
            "Linha_AB2_max_m": np.nan,
            "Dentro_da_Area_Estudo": ponto_na_area(g_row.get("Latitude", np.nan), g_row.get("Longitude", np.nan), area_info),
            "AB2_max_m": s.get("AB2_max_m", np.nan),
            "N_pontos": int(npts_sim.get(sid, 0)),
            "Fit_RMS_Percent": round(float(s["Fit_RMS_Percent"]), 2) if pd.notna(s.get("Fit_RMS_Percent")) else np.nan,
            "N_camadas": 5,
        }
        for k in range(1, 6):
            row[f"rho_{k}"] = rho_sim_map.get((sid, k), round(10.0 ** float(s[f"log10_rho_{k}"]), 2))
            if (sid, k) in topo_sim_map:
                row[f"topo_{k}"] = topo_sim_map[(sid, k)]
            elif k == 1:
                row["topo_1"] = 0.0
            else:
                row[f"topo_{k}"] = round(float(s.get(f"base_{k-1}", np.nan)), 2)

        row.update({
            "Potencial": s.get("y_Potencial", ""),
            "Confianca": p_row.get("confianca_potencial", np.nan),
            "AHP_Potencial_Ponto": "",
            "AHP_Modo": "",
            "Transmissividade_min_m2_dia": np.nan,
            "Transmissividade_max_m2_dia": np.nan,
            "Tipo_Aquifero": s.get("y_Aquifer_Type", ""),
            "Confianca_Tipo": np.nan,
            "Qualidade_Agua": s.get("y_Water_Quality_Best", ""),
            "Pred_SDT_mg_L_indicativo": np.nan,
            "Topo_Aquifero_m": round(float(topo), 1) if pd.notna(topo) else np.nan,
            "Nivel_Freatico_m": round(float(s["y_Depth_Water_Table_m"]), 1) if pd.notna(s.get("y_Depth_Water_Table_m")) else np.nan,
            "Espessura_Aquifero_m": round(float(esp), 1) if pd.notna(esp) else np.nan,
            "Base_Aquifero_m": round(float(base), 1) if pd.notna(base) else np.nan,
            "Topo_Argila_m": round(float(s["y_Depth_Clay_Top_m"]), 1) if pd.notna(s.get("y_Depth_Clay_Top_m")) else np.nan,
            "Topo_Substrato_m": round(float(s["y_Depth_Substrate_Top_m"]), 1) if pd.notna(s.get("y_Depth_Substrate_Top_m")) else np.nan,
            "Dentro_do_dominio": 1,
            "Nota": "Simulada (semente 42 — coordenadas fictícias)",
        })
        rows.append(row)

    df_sim = pd.DataFrame(rows)
    logger.info("  Simuladas: %d SEVs", len(df_sim))

    # Bloco real
    df_real = pd.DataFrame()
    if C.PREVISOES_REAIS.exists():
        pr = pd.read_csv(C.PREVISOES_REAIS)
        cur_r = pd.read_csv(C.REAIS_CURVAS) if C.REAIS_CURVAS.exists() else pd.DataFrame()
        inv_p = pd.read_csv(C.REAIS_INVERSAO_PRELIM) if C.REAIS_INVERSAO_PRELIM.exists() else pd.DataFrame()
        inv_5 = pd.read_csv(C.REAIS_INVERSAO_5CAM) if C.REAIS_INVERSAO_5CAM.exists() else pd.DataFrame()

        # GPS real: prioridade data/real/sev_reais_gps.csv -> Template
        gps_real_path = C.REAIS_GPS
        if gps_real_path.exists():
            gps_r = pd.read_csv(gps_real_path)
        elif C.REAIS_GPS_TEMPLATE.exists():
            gps_r = pd.read_csv(C.REAIS_GPS_TEMPLATE)
        else:
            gps_r = pd.DataFrame()
        gps_r_map = {str(r["SEV_ID"]): r for _, r in gps_r.iterrows()} if len(gps_r) > 0 else {}

        rows_r = []
        for _, r in pr.iterrows():
            sid = str(r["SEV_ID"])
            g_r = gps_r_map.get(sid, {})
            orig_gps = str(g_r.get("Origem_GPS", "pendente")) if len(g_r) > 0 else "pendente"
            lat_v = g_r.get("Latitude", np.nan) if orig_gps.lower() != "pendente" else np.nan
            lon_v = g_r.get("Longitude", np.nan) if orig_gps.lower() != "pendente" else np.nan
            dentro_area = ponto_na_area(lat_v, lon_v, area_info) if orig_gps.lower() != "pendente" else 0

            # Curvas reais QC ok
            ab2_max, n_pts = np.nan, 0
            if len(cur_r) > 0:
                c_sub = cur_r[(cur_r["SEV_ID"] == sid) & (cur_r["QC"] == "ok")]
                n_pts = int(len(c_sub))
                if n_pts > 0:
                    ab2_max = float(c_sub["AB_2_m"].max())

            # N_camadas BIC prelim & rho_1..5 / topo_1..5 de 5 camadas
            n_cam_bic = int(len(inv_p[inv_p["SEV_ID"] == sid])) if len(inv_p) > 0 and sid in inv_p["SEV_ID"].values else 5
            i5_sub = inv_5[inv_5["SEV_ID"] == sid].sort_values("Layer_Index") if len(inv_5) > 0 else pd.DataFrame()
            rms_v = float(i5_sub["RMS_ajuste_pct"].iloc[0]) if len(i5_sub) > 0 and "RMS_ajuste_pct" in i5_sub.columns else np.nan

            row = {
                "SEV_ID": sid,
                "Origem": r.get("Origem", "real_campo"),
                "Latitude": lat_v,
                "Longitude": lon_v,
                "Cota_m": g_r.get("Cota_m", np.nan) if len(g_r) > 0 else np.nan,
                "Azimute_graus": g_r.get("Azimute_graus", np.nan) if len(g_r) > 0 else np.nan,
                "Sistema_Referencia": g_r.get("Sistema_Referencia", "WGS84") if len(g_r) > 0 else "WGS84",
                "Origem_GPS": orig_gps,
                "Ponto_do_relatorio": g_r.get("Ponto_do_relatorio", "") if len(g_r) > 0 else "",
                "Linha_AB2_max_m": g_r.get("Linha_AB2_max_m", ab2_max) if len(g_r) > 0 else ab2_max,
                "Dentro_da_Area_Estudo": dentro_area,
                "AB2_max_m": ab2_max,
                "N_pontos": n_pts,
                "Fit_RMS_Percent": rms_v,
                "N_camadas": n_cam_bic,
            }
            for k in range(1, 6):
                lk = i5_sub[i5_sub["Layer_Index"] == k] if len(i5_sub) > 0 else pd.DataFrame()
                row[f"rho_{k}"] = float(lk["True_Resistivity_Ohm_m"].iloc[0]) if len(lk) > 0 else np.nan
                row[f"topo_{k}"] = float(lk["Layer_Top_Depth_m"].iloc[0]) if len(lk) > 0 else np.nan

            row.update({
                "Potencial": r.get("pred_potencial", ""),
                "Confianca": r.get("confianca_potencial", np.nan),
                "AHP_Potencial_Ponto": r.get("AHP_Potencial_Ponto", ""),
                "AHP_Modo": r.get("AHP_Modo", "PROVISORIO"),
                "Transmissividade_min_m2_dia": r.get("Transmissividade_min_m2_dia", np.nan),
                "Transmissividade_max_m2_dia": r.get("Transmissividade_max_m2_dia", np.nan),
                "Tipo_Aquifero": r.get("pred_tipo_aquifero", ""),
                "Confianca_Tipo": r.get("confianca_tipo", np.nan),
                "Qualidade_Agua": r.get("pred_qualidade_agua", ""),
                "Pred_SDT_mg_L_indicativo": r.get("pred_SDT_mg_L_indicativo", np.nan),
                "Topo_Aquifero_m": r.get("pred_y_Depth_To_Aquifer_Top_m", np.nan),
                "Nivel_Freatico_m": r.get("pred_y_Depth_Water_Table_m", np.nan),
                "Espessura_Aquifero_m": r.get("pred__espessura_aquifero", np.nan),
                "Base_Aquifero_m": r.get("pred_base_aquifero_m", np.nan),
                "Topo_Argila_m": r.get("pred_y_Depth_Clay_Top_m", np.nan),
                "Topo_Substrato_m": r.get("pred_y_Depth_Substrate_Top_m", np.nan),
                "Dentro_do_dominio": r.get("Dentro_do_dominio", np.nan),
                "Nota": r.get("Nota", C.ETIQUETA_REAL),
            })
            rows_r.append(row)
        df_real = pd.DataFrame(rows_r)
        logger.info("  Reais: %d SEVs", len(df_real))

    df_all = pd.concat([df_sim, df_real], ignore_index=True)
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(C.RESUMO_SEV, index=False)
    logger.info("  Gravado: %s (%d linhas × %d cols)", C.RESUMO_SEV, *df_all.shape)
    logger.info("═══ RESUMO SEV CONCLUÍDO ═══")
    return df_all


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    gerar_resumo_sev()
