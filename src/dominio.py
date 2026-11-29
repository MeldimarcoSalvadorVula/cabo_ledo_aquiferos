# -*- coding: utf-8 -*-
"""dominio.py — Verificação de domínio para SEVs reais (A5 + A6).

Compara curvas de SEVs reais com os espaços de treino simulados:
  - v2 (data/_fonte_simulacao/sev_curvas.csv)
  - calibrado (data/_fonte_simulacao/calibrado_curvas.csv, QC == 'ok')
  - v2 + calibrado combinados

Métrica: distância euclidiana em log10(ρa) interpolada em AB/2 = [5, 20, 100, 300] m
sobre medianas por AB/2 (evita ambiguidade em sobreposições de MN/2).
Limiar: percentil 95 da distância LOO entre simuladas.
Reporta distância, limiar, Dentro_do_dominio, nº vizinhos a < 0.25 e cenários dos 30 vizinhos mais próximos.
"""
from collections import Counter
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)


def _interpolar_curva(ab2, rhoa, ab2_ref):
    """Interpola log10(ρa) nos AB/2 de referência a partir das medianas por AB/2."""
    df_tmp = pd.DataFrame({"AB2": ab2, "rhoa": rhoa})
    df_tmp = df_tmp[(df_tmp["rhoa"] > 0) & (df_tmp["AB2"] > 0)].dropna()
    if len(df_tmp) < 2:
        return np.full(len(ab2_ref), np.nan)

    med = df_tmp.groupby("AB2")["rhoa"].median().reset_index().sort_values("AB2")
    ab2_u = med["AB2"].values
    rhoa_u = med["rhoa"].values
    if len(ab2_u) < 2 or ab2_u.max() < max(ab2_ref):
        return np.full(len(ab2_ref), np.nan)

    return np.interp(np.log(ab2_ref), np.log(ab2_u), np.log10(rhoa_u))


def _preparar_matriz_simuladas(curvas_df: pd.DataFrame, audit_path: Path | None = None):
    """Extrai matriz de vectores log10(ρa) para SEVs simuladas com AB/2 máx ≥ 300 m."""
    ab2_ref = np.array(C.DOMINIO_AB2_INTERP, dtype=float)
    df = curvas_df.copy()
    if "QC" in df.columns:
        df = df[df["QC"] == "ok"]

    max_ab2 = df.groupby("SEV_ID")["AB_2_m"].max()
    sevs_ok = max_ab2[max_ab2 >= max(ab2_ref)].index

    vetores = {}
    for sev_id, sub in df[df["SEV_ID"].isin(sevs_ok)].groupby("SEV_ID", sort=False):
        v = _interpolar_curva(sub["AB_2_m"].values, sub["Apparent_Resistivity_Ohm_m"].values, ab2_ref)
        if not np.any(np.isnan(v)):
            vetores[sev_id] = v

    sev_ids = list(vetores.keys())
    mat = np.array([vetores[s] for s in sev_ids]) if sev_ids else np.empty((0, len(ab2_ref)))

    # LOO distance
    n = len(mat)
    dist_loo = np.zeros(n)
    if n > 1:
        # Cálculo vectorizado em blocos para rapidez
        for i in range(n):
            d = np.sqrt(np.sum((mat - mat[i]) ** 2, axis=1))
            d[i] = np.inf
            dist_loo[i] = np.min(d)

    limiar = float(np.percentile(dist_loo, C.DOMINIO_PERCENTIL_LIMIAR)) if n > 0 else np.nan

    cenarios = {}
    if audit_path is not None and audit_path.exists():
        aud = pd.read_csv(audit_path)[["SEV_ID", "Scenario"]]
        cenarios = dict(zip(aud["SEV_ID"], aud["Scenario"]))

    return sev_ids, mat, dist_loo, limiar, cenarios


def calcular_distancias_simuladas(curvas_sim_path=None):
    """Calcula distâncias LOO entre SEVs simuladas e retorna (sev_ids, mat, dist_loo, limiar)."""
    if curvas_sim_path is None:
        curvas_sim_path = C.DATA_FONTE / "sev_curvas.csv"
    curvas = pd.read_csv(curvas_sim_path)
    sev_ids, mat, dist_loo, limiar, _ = _preparar_matriz_simuladas(curvas)
    logger.info("Domínio LOO: n=%d SEVs, limiar P%d=%.4f", len(mat), C.DOMINIO_PERCENTIL_LIMIAR, limiar)
    return sev_ids, mat, dist_loo, limiar


def verificar_dominio_real(
    sev_reais_curvas_path=None,
    curvas_sim_path=None,
    incluir_calibrado=True,
):
    """Verifica se cada SEV real está dentro do domínio v2, calibrado e v2+calibrado.

    Grava resultados/dominio_calibrado.csv quando incluir_calibrado=True.
    Retorna DataFrame compatível com previsoes_sev_reais.py (baseado no domínio final
    v2+calibrado se disponível, ou v2 caso contrário).
    """
    if sev_reais_curvas_path is None:
        sev_reais_curvas_path = C.REAIS_CURVAS
    if curvas_sim_path is None:
        curvas_sim_path = C.DATA_FONTE / "sev_curvas.csv"

    ab2_ref = np.array(C.DOMINIO_AB2_INTERP, dtype=float)

    # Conjunto v2
    cv_v2 = pd.read_csv(curvas_sim_path)
    ids_v2, mat_v2, _, lim_v2, cen_v2 = _preparar_matriz_simuladas(cv_v2, C.AUDITORIA)

    # Conjunto calibrado (se existir)
    tem_cal = incluir_calibrado and C.CALIBRADO_CURVAS.exists()
    if tem_cal:
        cv_cal = pd.read_csv(C.CALIBRADO_CURVAS)
        ids_cal, mat_cal, _, lim_cal, cen_cal = _preparar_matriz_simuladas(cv_cal, C.CALIBRADO_AUDITORIA)

        # Conjunto combinado v2 + calibrado
        ids_comb = ids_v2 + ids_cal
        mat_comb = np.vstack([mat_v2, mat_cal]) if len(mat_cal) > 0 else mat_v2
        n_comb = len(mat_comb)
        dist_loo_comb = np.zeros(n_comb)
        for i in range(n_comb):
            d = np.sqrt(np.sum((mat_comb - mat_comb[i]) ** 2, axis=1))
            d[i] = np.inf
            dist_loo_comb[i] = np.min(d)
        lim_comb = float(np.percentile(dist_loo_comb, C.DOMINIO_PERCENTIL_LIMIAR))
        cen_comb = {**cen_v2, **cen_cal}
    else:
        ids_cal, mat_cal, lim_cal, cen_cal = [], np.empty((0, len(ab2_ref))), np.nan, {}
        ids_comb, mat_comb, lim_comb, cen_comb = ids_v2, mat_v2, lim_v2, cen_v2

    # Ler curvas reais (só QC=ok, excluir SEV3_parcial)
    reais = pd.read_csv(sev_reais_curvas_path)
    reais_ok = reais[(reais["QC"] == "ok") & (~reais["SEV_ID"].astype(str).str.contains("parcial", case=False, na=False))]

    resultados = []
    comp_cal_rows = []

    for sev_id in sorted(reais_ok["SEV_ID"].unique()):
        sub = reais_ok[reais_ok["SEV_ID"] == sev_id]
        v = _interpolar_curva(sub["AB_2_m"].values, sub["Apparent_Resistivity_Ohm_m"].values, ab2_ref)

        if np.any(np.isnan(v)):
            logger.warning("SEV real %s: interpolação incompleta (AB/2 insuficiente)", sev_id)
            resultados.append({
                "SEV_ID": sev_id,
                "distancia": np.nan,
                "limiar": round(lim_comb, 4) if np.isfinite(lim_comb) else np.nan,
                "Dentro_do_dominio": 0,
                "vizinhos_30_cenarios": "interpolação incompleta",
                "distancia_v2": np.nan,
                "limiar_v2": round(lim_v2, 4) if np.isfinite(lim_v2) else np.nan,
                "Dentro_do_dominio_v2": 0,
            })
            continue

        # 1. Distâncias vs v2
        d_v2 = np.sqrt(np.sum((mat_v2 - v) ** 2, axis=1))
        min_v2 = float(np.min(d_v2))
        n_025_v2 = int(np.sum(d_v2 < 0.25))
        dentro_v2 = int(min_v2 <= lim_v2)

        # 2. Distâncias vs calibrado
        if tem_cal and len(mat_cal) > 0:
            d_cal = np.sqrt(np.sum((mat_cal - v) ** 2, axis=1))
            min_cal = float(np.min(d_cal))
            n_025_cal = int(np.sum(d_cal < 0.25))
            dentro_cal = int(min_cal <= lim_cal)
        else:
            min_cal, n_025_cal, dentro_cal = np.nan, 0, 0

        # 3. Distâncias vs v2+calibrado (usado no modelo final A4/A6)
        d_comb = np.sqrt(np.sum((mat_comb - v) ** 2, axis=1))
        min_comb = float(np.min(d_comb))
        dentro_comb = int(min_comb <= lim_comb)

        idx_top30 = np.argsort(d_comb)[:30]
        top30_ids = [ids_comb[i] for i in idx_top30]
        top30_cens = [cen_comb.get(sid, "?") for sid in top30_ids]
        cnt_comb = Counter(top30_cens)
        cenarios_str = "; ".join(f"{c}:{n}" for c, n in cnt_comb.most_common())

        idx_top30_v2 = np.argsort(d_v2)[:30]
        cnt_v2 = Counter([cen_v2.get(ids_v2[i], "?") for i in idx_top30_v2])
        cenarios_v2_str = "; ".join(f"{c}:{n}" for c, n in cnt_v2.most_common())

        resultados.append({
            "SEV_ID": sev_id,
            "distancia": round(min_comb, 4),
            "limiar": round(lim_comb, 4),
            "Dentro_do_dominio": dentro_comb,
            "vizinhos_30_cenarios": cenarios_str,
            "distancia_v2": round(min_v2, 4),
            "limiar_v2": round(lim_v2, 4),
            "Dentro_do_dominio_v2": dentro_v2,
            "vizinhos_30_v2": cenarios_v2_str,
        })

        comp_cal_rows.append({
            "SEV_ID": sev_id,
            "dominio_v2_min_dist": round(min_v2, 4),
            "dominio_v2_limiar_p95": round(lim_v2, 4),
            "dominio_v2_dentro": dentro_v2,
            "dominio_v2_n_vizinhos_025": n_025_v2,
            "dominio_v2_n_total": len(mat_v2),
            "dominio_cal_min_dist": round(min_cal, 4) if np.isfinite(min_cal) else np.nan,
            "dominio_cal_limiar_p95": round(lim_cal, 4) if np.isfinite(lim_cal) else np.nan,
            "dominio_cal_dentro": dentro_cal if tem_cal else np.nan,
            "dominio_cal_n_vizinhos_025": n_025_cal,
            "dominio_cal_n_total": len(mat_cal),
            "dominio_comb_min_dist": round(min_comb, 4),
            "dominio_comb_limiar_p95": round(lim_comb, 4),
            "dominio_comb_dentro": dentro_comb,
        })

        logger.info(
            "  %s: v2=%.4f (P95=%.4f, <0.25: %d/%d) | cal=%.4f (<0.25: %d/%d) | comb=%.4f (P95=%.4f, dentro=%d)",
            sev_id, min_v2, lim_v2, n_025_v2, len(mat_v2),
            min_cal if np.isfinite(min_cal) else -1, n_025_cal, len(mat_cal),
            min_comb, lim_comb, dentro_comb,
        )

    if comp_cal_rows and incluir_calibrado:
        C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(comp_cal_rows).to_csv(C.DIR_RESULTADOS / "dominio_calibrado.csv", index=False)

    return pd.DataFrame(resultados)


def verificar_dominio_curvas(
    curvas_alvo_df: pd.DataFrame,
    ids_treino: set | None = None,
) -> pd.DataFrame:
    """Verifica distância de domínio no espaço log10(ρa) frente às curvas simuladas de treino."""
    ab2_ref = np.array(C.DOMINIO_AB2_INTERP, dtype=float)

    cv_v2 = pd.read_csv(C.DATA_FONTE / "sev_curvas.csv")
    if ids_treino is not None:
        cv_v2 = cv_v2[cv_v2["SEV_ID"].isin(ids_treino)]
    ids_v2, mat_v2, _, _, cen_v2 = _preparar_matriz_simuladas(cv_v2, C.AUDITORIA)

    mats = [mat_v2] if len(mat_v2) > 0 else []
    ids_comb = list(ids_v2)
    cen_comb = dict(cen_v2)
    if C.CALIBRADO_CURVAS.exists():
        cv_cal = pd.read_csv(C.CALIBRADO_CURVAS)
        if ids_treino is not None:
            cv_cal = cv_cal[cv_cal["SEV_ID"].isin(ids_treino)]
        ids_cal, mat_cal, _, _, cen_cal = _preparar_matriz_simuladas(cv_cal, C.CALIBRADO_AUDITORIA)
        if len(mat_cal) > 0:
            mats.append(mat_cal)
            ids_comb.extend(ids_cal)
            cen_comb.update(cen_cal)

    mat_comb = np.vstack(mats) if mats else np.empty((0, len(ab2_ref)))
    n_comb = len(mat_comb)
    if n_comb > 1:
        sq = np.sum(mat_comb ** 2, axis=1, keepdims=True)
        dist_mat = np.sqrt(np.maximum(sq + sq.T - 2.0 * (mat_comb @ mat_comb.T), 0.0))
        np.fill_diagonal(dist_mat, np.inf)
        lim_comb = float(np.percentile(np.min(dist_mat, axis=1), C.DOMINIO_PERCENTIL_LIMIAR))
    else:
        lim_comb = 0.2178

    alvo = curvas_alvo_df.copy()
    if "QC" in alvo.columns:
        alvo = alvo[alvo["QC"] == "ok"]

    rows = []
    for sev_id, sub in alvo.groupby("SEV_ID", sort=False):
        v = _interpolar_curva(sub["AB_2_m"].values, sub["Apparent_Resistivity_Ohm_m"].values, ab2_ref)
        if np.any(np.isnan(v)) or len(mat_comb) == 0:
            rows.append({
                "SEV_ID": sev_id, "distancia": np.nan,
                "limiar": round(lim_comb, 4), "Dentro_do_dominio": 0,
                "vizinhos_30_cenarios": "interpolação incompleta",
            })
            continue
        d_comb = np.sqrt(np.sum((mat_comb - v) ** 2, axis=1))
        min_d = float(np.min(d_comb))
        idx_top = np.argsort(d_comb)[:30]
        cnt = Counter([cen_comb.get(ids_comb[i], "?") for i in idx_top])
        rows.append({
            "SEV_ID": sev_id,
            "distancia": round(min_d, 4),
            "limiar": round(lim_comb, 4),
            "Dentro_do_dominio": int(min_d <= lim_comb),
            "vizinhos_30_cenarios": "; ".join(f"{c}:{n}" for c, n in cnt.most_common()),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df = verificar_dominio_real()
    print(df.to_string(index=False))
