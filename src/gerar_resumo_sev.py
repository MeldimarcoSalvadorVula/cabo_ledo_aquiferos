# -*- coding: utf-8 -*-
"""gerar_resumo_sev.py — Gera resultados/resumo_sev.csv (N5) respeitando config.FONTE_DADOS.

Comportamento por FONTE_DADOS:
  - "sintetico" (por defeito v3.4): gera resumo exclusivamente com as 420 SEVs de teste
    (300 v2 + 120 calibradas de resultados/sevs_demo.csv), incluindo previsões e valores
    conhecidos do simulador. NUNCA lê os ficheiros reais de data/real/.
  - "real": comporta-se como v3.3/v3.6 (lê SEVs reais de data/real/ + 1 500 simuladas).
  - "ambos": 420 SEVs sintéticas de teste + SEVs reais de data/real/.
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


def _montar_resumo_demo(area_info: dict) -> pd.DataFrame:
    """Constrói o resumo para as 420 SEVs sintéticas de teste (nunca lê SEVs reais)."""
    from src.features import carregar_dados_por_fonte
    from src.prever_reais import gerar_sevs_demo

    if not C.PREVISOES_DEMO.exists() or not C.SEVS_DEMO.exists():
        gerar_sevs_demo()

    prev_demo = pd.read_csv(C.PREVISOES_DEMO)
    ds = carregar_dados_por_fonte()
    S_demo = pd.concat([ds["S_v2_te"], ds["S_cal_te"]], ignore_index=True)
    C_demo = pd.concat([ds["C_v2_te"], ds["C_cal_te"]], ignore_index=True)

    # Contagem de pontos de curva por SEV simulada
    npts_map = {}
    if (C.DATA_FONTE / "sev_curvas.csv").exists():
        c_v2 = pd.read_csv(C.DATA_FONTE / "sev_curvas.csv", usecols=["SEV_ID"])
        npts_map.update(c_v2.groupby("SEV_ID").size().to_dict())
    if C.CALIBRADO_CURVAS.exists():
        c_cal = pd.read_csv(C.CALIBRADO_CURVAS, usecols=["SEV_ID", "QC"])
        c_cal = c_cal[c_cal["QC"] == "ok"]
        npts_map.update(c_cal.groupby("SEV_ID").size().to_dict())

    # Topos e resistividades invertidas por camada
    topo_map, rho_map = {}, {}
    for _, lc in C_demo.iterrows():
        sid = lc["SEV_ID"]
        li = int(lc["Layer_Index"])
        topo_map[(sid, li)] = round(float(lc["Layer_Top_Depth_m"]), 2)
        rho_map[(sid, li)] = round(float(10.0 ** float(lc["log10_Resistivity"])), 2)

    gps = pd.read_csv(C.GPS_FICTICIO) if C.GPS_FICTICIO.exists() else pd.DataFrame()
    gps_map = {r["SEV_ID"]: r for _, r in gps.iterrows()} if not gps.empty else {}
    prev_map = {r["SEV_ID"]: r for _, r in prev_demo.iterrows()}

    rows = []
    for _, s in S_demo.iterrows():
        sid = s["SEV_ID"]
        g_row = gps_map.get(sid, {})
        p_row = prev_map.get(sid, {})
        lat_v = g_row.get("Latitude", np.nan)
        lon_v = g_row.get("Longitude", np.nan)
        dentro_area = ponto_na_area(lat_v, lon_v, area_info)

        base_obs = s.get("y_Depth_Aquifer_Base_m", np.nan)
        topo_obs = s.get("y_Depth_To_Aquifer_Top_m", np.nan)
        esp_obs = (base_obs - topo_obs) if (pd.notna(base_obs) and pd.notna(topo_obs)) else np.nan

        row = {
            "SEV_ID": sid,
            "Origem": "simulado",
            "Fonte_Simulacao": s.get("Fonte_Simulacao", "v2_guiada"),
            "Latitude": lat_v,
            "Longitude": lon_v,
            "Cota_m": np.nan,
            "Azimute_graus": np.nan,
            "Sistema_Referencia": "WGS84",
            "Origem_GPS": g_row.get("Origem_GPS", "ficticio_aleatorio"),
            "Ponto_do_relatorio": "",
            "Linha_AB2_max_m": s.get("AB2_max_m", np.nan),
            "Dentro_da_Area_Estudo": dentro_area,
            "AB2_max_m": s.get("AB2_max_m", np.nan),
            "N_pontos": int(npts_map.get(sid, 0)),
            "Fit_RMS_Percent": round(float(s["Fit_RMS_Percent"]), 2) if pd.notna(s.get("Fit_RMS_Percent")) else np.nan,
            "N_camadas": 5,
        }
        for k in range(1, 6):
            row[f"rho_{k}"] = rho_map.get((sid, k), round(10.0 ** float(s[f"log10_rho_{k}"]), 2))
            if (sid, k) in topo_map:
                row[f"topo_{k}"] = topo_map[(sid, k)]
            elif k == 1:
                row["topo_1"] = 0.0
            else:
                row[f"topo_{k}"] = round(float(s.get(f"base_{k-1}", np.nan)), 2)

        row.update({
            # Previsões dos modelos v2cal
            "Potencial": p_row.get("pred_potencial", ""),
            "Confianca": p_row.get("confianca_potencial", np.nan),
            "prob_baixo": p_row.get("prob_baixo", np.nan),
            "prob_medio": p_row.get("prob_medio", np.nan),
            "prob_alto": p_row.get("prob_alto", np.nan),
            "AHP_Potencial_Ponto": p_row.get("AHP_Potencial_Ponto", ""),
            "AHP_Modo": p_row.get("AHP_Modo", "PROVISORIO"),
            "Transmissividade_min_m2_dia": p_row.get("Transmissividade_min_m2_dia", np.nan),
            "Transmissividade_max_m2_dia": p_row.get("Transmissividade_max_m2_dia", np.nan),
            "Tipo_Aquifero": p_row.get("pred_tipo_aquifero", ""),
            "Confianca_Tipo": p_row.get("confianca_tipo", np.nan),
            "Qualidade_Agua": p_row.get("pred_qualidade_agua", ""),
            "Pred_SDT_mg_L_indicativo": p_row.get("pred_SDT_mg_L_indicativo", np.nan),
            "Topo_Aquifero_m": p_row.get("pred_y_Depth_To_Aquifer_Top_m", np.nan),
            "Nivel_Freatico_m": p_row.get("pred_y_Depth_Water_Table_m", np.nan),
            "Espessura_Aquifero_m": p_row.get("pred__espessura_aquifero", np.nan),
            "Base_Aquifero_m": p_row.get("pred_base_aquifero_m", np.nan),
            "Topo_Argila_m": p_row.get("pred_y_Depth_Clay_Top_m", np.nan),
            "Topo_Substrato_m": p_row.get("pred_y_Depth_Substrate_Top_m", np.nan),
            "Dentro_do_dominio": p_row.get("Dentro_do_dominio", 1),
            "N9_estabilidade": p_row.get("N9_estabilidade", ""),
            "N9_consenso_T2": p_row.get("N9_consenso_T2", ""),
            # Valores conhecidos do simulador ("Classe observada")
            "Potencial_Observado": s.get("y_Potencial", ""),
            "Tipo_Aquifero_Observado": s.get("y_Aquifer_Type", ""),
            "Qualidade_Agua_Observada": s.get("y_Water_Quality_Best", ""),
            "Topo_Aquifero_Obs_m": round(float(topo_obs), 1) if pd.notna(topo_obs) else np.nan,
            "Nivel_Freatico_Obs_m": round(float(s["y_Depth_Water_Table_m"]), 1) if pd.notna(s.get("y_Depth_Water_Table_m")) else np.nan,
            "Espessura_Aquifero_Obs_m": round(float(esp_obs), 1) if pd.notna(esp_obs) else np.nan,
            "Base_Aquifero_Obs_m": round(float(base_obs), 1) if pd.notna(base_obs) else np.nan,
            "Topo_Argila_Obs_m": round(float(s["y_Depth_Clay_Top_m"]), 1) if pd.notna(s.get("y_Depth_Clay_Top_m")) else np.nan,
            "Topo_Substrato_Obs_m": round(float(s["y_Depth_Substrate_Top_m"]), 1) if pd.notna(s.get("y_Depth_Substrate_Top_m")) else np.nan,
            "Acerto_Potencial": p_row.get("Acerto_Potencial", np.nan),
            "Nota": p_row.get("Nota", "Conjunto de teste sintético (semente 42)"),
        })
        rows.append(row)

    return pd.DataFrame(rows)


def _montar_resumo_reais(area_info: dict) -> pd.DataFrame:
    """Carrega SEVs reais de data/real/ quando FONTE_DADOS in ('real', 'ambos')."""
    if not C.PREVISOES_REAIS.exists():
        return pd.DataFrame()

    pr = pd.read_csv(C.PREVISOES_REAIS)
    cur_r = pd.read_csv(C.REAIS_CURVAS) if C.REAIS_CURVAS.exists() else pd.DataFrame()
    inv_p = pd.read_csv(C.REAIS_INVERSAO_PRELIM) if C.REAIS_INVERSAO_PRELIM.exists() else pd.DataFrame()
    inv_5 = pd.read_csv(C.REAIS_INVERSAO_5CAM) if C.REAIS_INVERSAO_5CAM.exists() else pd.DataFrame()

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

        ab2_max, n_pts = np.nan, 0
        if len(cur_r) > 0:
            c_sub = cur_r[(cur_r["SEV_ID"] == sid) & (cur_r["QC"] == "ok")]
            n_pts = int(len(c_sub))
            if n_pts > 0:
                ab2_max = float(c_sub["AB_2_m"].max())

        n_cam_bic = int(len(inv_p[inv_p["SEV_ID"] == sid])) if len(inv_p) > 0 and sid in inv_p["SEV_ID"].values else 5
        i5_sub = inv_5[inv_5["SEV_ID"] == sid].sort_values("Layer_Index") if len(inv_5) > 0 else pd.DataFrame()
        rms_v = float(i5_sub["RMS_ajuste_pct"].iloc[0]) if len(i5_sub) > 0 and "RMS_ajuste_pct" in i5_sub.columns else np.nan

        row = {
            "SEV_ID": sid,
            "Origem": r.get("Origem", "real_campo"),
            "Fonte_Simulacao": "real_campo",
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
            "N9_estabilidade": r.get("N9_estabilidade", ""),
            "N9_consenso_T2": r.get("N9_consenso_T2", ""),
            "Nota": r.get("Nota", C.ETIQUETA_REAL),
        })
        rows_r.append(row)
    return pd.DataFrame(rows_r)


def gerar_resumo_sev(fonte_dados: str | None = None):
    """Gera o ficheiro resultados/resumo_sev.csv conforme FONTE_DADOS."""
    logger.info("═══ GERAR RESUMO SEV (N5) ═══")
    fonte = (fonte_dados or getattr(C, "FONTE_DADOS", "sintetico")).strip().lower()
    area_info = carregar_area_estudo()

    partes = []
    if fonte in ("sintetico", "ambos"):
        df_demo = _montar_resumo_demo(area_info)
        logger.info("  Sintéticas (teste fora do treino): %d SEVs", len(df_demo))
        partes.append(df_demo)

    if fonte in ("real", "ambos"):
        if fonte == "real":
            # Modo legado real-only mantem compatibilidade se activado em config.py
            df_demo_legacy = _montar_resumo_demo(area_info)
            partes.append(df_demo_legacy)
        df_real = _montar_resumo_reais(area_info)
        logger.info("  Reais (data/real/): %d SEVs", len(df_real))
        if not df_real.empty:
            partes.append(df_real)

    df_all = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(C.RESUMO_SEV, index=False)
    logger.info("  Gravado: %s (%d linhas × %d cols | fonte=%s)", C.RESUMO_SEV, *df_all.shape, fonte)
    logger.info("═══ RESUMO SEV CONCLUÍDO ═══")
    return df_all


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    gerar_resumo_sev()
