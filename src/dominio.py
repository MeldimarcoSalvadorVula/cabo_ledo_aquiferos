# -*- coding: utf-8 -*-
"""dominio.py — Verificação de domínio para SEVs reais (A5).

Compara curvas de SEVs reais com o espaço de treino simulado.
Usa distância euclidiana em log10(ρa) interpolada em AB/2 fixos.
"""
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)


def _interpolar_curva(ab2, rhoa, ab2_ref):
    """Interpola log10(ρa) nos AB/2 de referência.

    Retorna array com log10(ρa) interpolado. Pontos fora do alcance
    da curva recebem NaN.
    """
    mask = (rhoa > 0) & np.isfinite(rhoa) & (ab2 > 0)
    ab2_ok = ab2[mask]
    rhoa_ok = rhoa[mask]
    if len(ab2_ok) < 2:
        return np.full(len(ab2_ref), np.nan)

    log_ab2 = np.log10(ab2_ok)
    log_rhoa = np.log10(rhoa_ok)

    # Interpolação linear em log-log
    f = interp1d(log_ab2, log_rhoa, kind="linear", bounds_error=False, fill_value=np.nan)
    return f(np.log10(ab2_ref))


def calcular_distancias_simuladas(curvas_sim_path=None):
    """Calcula a distância LOO entre cada SEV simulada e a mais próxima.

    Retorna: array de distâncias (1 por SEV), limiar (percentil 95).
    """
    if curvas_sim_path is None:
        curvas_sim_path = C.DATA_FONTE / "sev_curvas.csv"

    curvas = pd.read_csv(curvas_sim_path)
    ab2_ref = np.array(C.DOMINIO_AB2_INTERP, dtype=float)

    # Só simuladas com AB/2 máx >= 300
    max_ab2 = curvas.groupby("SEV_ID")["AB_2_m"].max()
    sevs_ok = max_ab2[max_ab2 >= max(ab2_ref)].index

    # Interpolar cada SEV
    vetores = {}
    for sev_id in sevs_ok:
        sub = curvas[curvas["SEV_ID"] == sev_id]
        ab2 = sub["AB_2_m"].values
        rhoa = sub["Apparent_Resistivity_Ohm_m"].values
        v = _interpolar_curva(ab2, rhoa, ab2_ref)
        if not np.any(np.isnan(v)):
            vetores[sev_id] = v

    sev_ids = list(vetores.keys())
    mat = np.array([vetores[s] for s in sev_ids])  # (N, 4)

    # Distância LOO: para cada SEV, distância ao vizinho simulado mais próximo
    n = len(mat)
    dist_loo = np.zeros(n)
    for i in range(n):
        d = np.sqrt(np.sum((mat - mat[i]) ** 2, axis=1))
        d[i] = np.inf  # excluir auto-distância
        dist_loo[i] = np.min(d)

    limiar = np.percentile(dist_loo, C.DOMINIO_PERCENTIL_LIMIAR)
    logger.info("Domínio LOO: n=%d SEVs, limiar P%d=%.4f",
                n, C.DOMINIO_PERCENTIL_LIMIAR, limiar)

    return sev_ids, mat, dist_loo, limiar


def verificar_dominio_real(sev_reais_curvas_path=None, curvas_sim_path=None):
    """Verifica se cada SEV real está dentro do domínio de treino.

    Retorna DataFrame com: SEV_ID, distancia, limiar, Dentro_do_dominio,
    vizinhos_cenarios (top 30).
    """
    if sev_reais_curvas_path is None:
        sev_reais_curvas_path = C.REAIS_CURVAS
    if curvas_sim_path is None:
        curvas_sim_path = C.DATA_FONTE / "sev_curvas.csv"

    ab2_ref = np.array(C.DOMINIO_AB2_INTERP, dtype=float)

    # Calcular vectores e limiar simulados
    sev_ids_sim, mat_sim, _, limiar = calcular_distancias_simuladas(curvas_sim_path)

    # Ler curvas reais (só QC=ok)
    reais = pd.read_csv(sev_reais_curvas_path)
    reais_ok = reais[reais["QC"] == "ok"]

    # Excluir SEV3_parcial
    reais_ok = reais_ok[reais_ok["SEV_ID"] != "SEV3_parcial"]

    # Ler auditoria para cenários
    audit_path = C.AUDITORIA
    cenarios = {}
    if audit_path.exists():
        aud = pd.read_csv(audit_path)[["SEV_ID", "Scenario"]]
        cenarios = dict(zip(aud["SEV_ID"], aud["Scenario"]))

    resultados = []
    for sev_id in reais_ok["SEV_ID"].unique():
        sub = reais_ok[reais_ok["SEV_ID"] == sev_id]
        ab2 = sub["AB_2_m"].values
        rhoa = sub["Apparent_Resistivity_Ohm_m"].values
        v = _interpolar_curva(ab2, rhoa, ab2_ref)

        if np.any(np.isnan(v)):
            logger.warning("SEV real %s: interpolação incompleta (AB/2 insuficiente)", sev_id)
            resultados.append({
                "SEV_ID": sev_id,
                "distancia": np.nan,
                "limiar": limiar,
                "Dentro_do_dominio": 0,
                "vizinhos_30_cenarios": "interpolação incompleta",
            })
            continue

        # Distância a todos os simulados
        dists = np.sqrt(np.sum((mat_sim - v) ** 2, axis=1))
        dist_min = np.min(dists)
        dentro = int(dist_min <= limiar)

        # Top 30 vizinhos mais próximos e seus cenários
        idx_top30 = np.argsort(dists)[:30]
        top30_ids = [sev_ids_sim[i] for i in idx_top30]
        top30_cenarios = [cenarios.get(sid, "?") for sid in top30_ids]

        # Contagem de cenários dos vizinhos
        from collections import Counter
        cnt = Counter(top30_cenarios)
        cenarios_str = "; ".join(f"{c}:{n}" for c, n in cnt.most_common())

        resultados.append({
            "SEV_ID": sev_id,
            "distancia": round(float(dist_min), 4),
            "limiar": round(float(limiar), 4),
            "Dentro_do_dominio": dentro,
            "vizinhos_30_cenarios": cenarios_str,
        })
        logger.info("  %s: dist=%.4f limiar=%.4f dentro=%d → %s",
                     sev_id, dist_min, limiar, dentro, cenarios_str)

    return pd.DataFrame(resultados)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df = verificar_dominio_real()
    print(df.to_string(index=False))
