# -*- coding: utf-8 -*-
"""potencial_ahp.py — Potencial por camada usando AHP multicritério (N8).

Modo PROVISÓRIO: pesos iguais (sem matriz do autor).
Todo output é rotulado como provisório.

Critérios (7):
  1. K — condutividade hidráulica (prior por litologia)
  2. ne — porosidade efectiva (prior por litologia)
  3. Espessura saturada (b)
  4. Saturação (binário)
  5. Qualidade da água (via SDT)
  6. Litologia (areia > calcário > argila > folhelho)
  7. Fracturação (só calcário e folhelho; nos outros renormaliza-se)

Limiares de classe: baixo [0, 0.4), médio [0.4, 0.65), alto [0.65, 1.0]
"""
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)


def _ler_pesos_ahp(ahp_path=None):
    """Lê pesos AHP da matriz do autor ou usa pesos iguais.

    Retorna: dict com pesos normalizados e flag modo_provisorio.
    """
    criterios = ["K", "ne", "espessura_saturada", "saturacao", "qualidade", "litologia", "fracturacao"]

    if ahp_path and Path(ahp_path).exists():
        try:
            mat = pd.read_csv(ahp_path, index_col=0)
            # Verificar consistência (CR ≤ 0.10)
            n = len(mat)
            vals = mat.values
            col_sums = vals.sum(axis=0)
            norm = vals / col_sums
            pesos = norm.mean(axis=1)
            # Consistency ratio
            weighted = vals @ pesos
            lam = np.mean(weighted / pesos)
            ci = (lam - n) / (n - 1)
            ri_table = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
            ri = ri_table.get(n, 1.49)
            cr = ci / ri if ri > 0 else 0

            if cr <= 0.10:
                return {c: float(pesos[i]) for i, c in enumerate(criterios[:n])}, False, cr
            else:
                logger.warning("CR=%.4f > 0.10 — matriz inconsistente, usando pesos iguais", cr)
        except Exception as e:
            logger.warning("Erro ao ler matriz AHP: %s — usando pesos iguais", e)

    # Modo provisório: pesos iguais
    n = len(criterios)
    pesos = {c: 1.0 / n for c in criterios}
    return pesos, True, 0.0


def pontuar_camada(row, pesos, params):
    """Calcula pontuação de potencial para uma camada.

    Parâmetros
    ----------
    row : dict-like com log10_Resistivity, Layer_Thickness_m, Is_Substrate,
          y_Layer_Class, y_SDT_mg_L, etc.
    pesos : dict de critério→peso
    params : dict com priors hidráulicos

    Retorna float entre 0 e 1.
    """
    K_range = params.get("K_m_s", {})
    ne_range = params.get("porosidade_efectiva", {})
    pontua = params.get("pontuacao", {})

    classe = row.get("y_Layer_Class", "")

    # Mapear classe para litologia genérica
    if "areia" in classe:
        lito = "areia"
    elif "calcario" in classe:
        lito = "calcario"
    elif "argila" in classe:
        lito = "argila"
    else:
        lito = "folhelho"

    # 1. K — log10(K) normalizado
    k_range = K_range.get(lito, [1e-10, 1e-4])
    k_log = np.log10(np.sqrt(k_range[0] * k_range[1]))  # média geométrica
    score_k = np.clip((k_log + 9) / 6, 0, 1)

    # 2. ne
    ne_r = ne_range.get(lito, [0.01, 0.05])
    ne_val = np.mean(ne_r)
    score_ne = np.clip(ne_val / 0.25, 0, 1)

    # 3. Espessura saturada
    b = row.get("Layer_Thickness_m", 0)
    if "seca" in classe or row.get("Is_Substrate", 0) == 1:
        b = 0
    score_b = np.clip(b / 30, 0, 1)

    # 4. Saturação
    if "seca" in classe or row.get("Is_Substrate", 0) == 1:
        score_sat = 0
    else:
        score_sat = 1

    # 5. Qualidade (via SDT)
    sdt = row.get("y_SDT_mg_L", None)
    if sdt is None or pd.isna(sdt):
        score_qual = 0
    elif sdt < 1000:
        score_qual = 1.0
    elif sdt < 3000:
        score_qual = 0.6
    elif sdt < 10000:
        score_qual = 0.25
    else:
        score_qual = 0

    # 6. Litologia
    lito_scores = {"areia": 1.0, "calcario": 0.6, "argila": 0.05, "folhelho": 0.1}
    score_lito = lito_scores.get(lito, 0.1)

    # 7. Fracturação (só calcário e folhelho; nos outros renormaliza-se)
    if lito in ("calcario", "folhelho"):
        score_frac = 0.5  # valor médio (sem dados de fracturação)
    else:
        score_frac = None  # renormalizar

    # Combinar
    scores = {
        "K": score_k, "ne": score_ne, "espessura_saturada": score_b,
        "saturacao": score_sat, "qualidade": score_qual,
        "litologia": score_lito, "fracturacao": score_frac
    }

    # Renormalizar pesos se fracturação não aplicável
    pesos_eff = dict(pesos)
    if score_frac is None:
        del pesos_eff["fracturacao"]
        total = sum(pesos_eff.values())
        pesos_eff = {k: v / total for k, v in pesos_eff.items()}
        scores["fracturacao"] = 0  # não contribui

    total_score = sum(pesos_eff.get(c, 0) * scores[c] for c in pesos_eff)
    return total_score


def classificar_potencial_camada(score):
    """Classifica potencial a partir da pontuação [0, 1]."""
    if score >= 0.65:
        return "alto"
    elif score >= 0.4:
        return "medio"
    else:
        return "baixo"


def gerar_potencial_camadas(df_camadas, ahp_path=None, params_path=None):
    """Gera coluna y_Potencial_Camada usando AHP multicritério.

    Retorna DataFrame com colunas adicionais:
      AHP_Score, y_Potencial_Camada, AHP_Modo
    """
    # Ler parâmetros
    if params_path is None:
        params_path = C.PARAMETROS_SIMULACAO
    with open(params_path, "r", encoding="utf-8") as f:
        params_full = json.load(f)
    params = params_full.get("potencial_camada", {})

    # Pesos
    pesos, provisorio, cr = _ler_pesos_ahp(ahp_path)
    modo = "PROVISÓRIO (pesos iguais)" if provisorio else f"AHP (CR={cr:.4f})"
    logger.info("AHP modo: %s", modo)

    # Pontuar cada camada
    scores = []
    for _, row in df_camadas.iterrows():
        s = pontuar_camada(row, pesos, params)
        scores.append(s)

    df = df_camadas.copy()
    df["AHP_Score"] = scores
    df["y_Potencial_Camada"] = [classificar_potencial_camada(s) for s in scores]
    df["AHP_Modo"] = modo

    logger.info("Potencial camada: %s", df["y_Potencial_Camada"].value_counts().to_dict())
    return df


def analise_sensibilidade(df_camadas, n_amostras=1000, params_path=None):
    """Análise de sensibilidade: 1000 amostras Dirichlet dos pesos.

    Retorna: % de classificações que mudam vs. pesos iguais.
    """
    if params_path is None:
        params_path = C.PARAMETROS_SIMULACAO
    with open(params_path, "r", encoding="utf-8") as f:
        params_full = json.load(f)
    params = params_full.get("potencial_camada", {})

    criterios = ["K", "ne", "espessura_saturada", "saturacao", "qualidade", "litologia", "fracturacao"]

    # Classificação com pesos iguais
    pesos_iguais = {c: 1.0/7 for c in criterios}
    base_classes = []
    for _, row in df_camadas.iterrows():
        s = pontuar_camada(row, pesos_iguais, params)
        base_classes.append(classificar_potencial_camada(s))
    base_classes = np.array(base_classes)

    # Amostras Dirichlet
    rng = np.random.default_rng(C.SEED_AHP)
    n_mudancas = np.zeros(n_amostras)

    for k in range(n_amostras):
        alpha = np.ones(7)
        w = rng.dirichlet(alpha)
        pesos_k = {c: float(w[i]) for i, c in enumerate(criterios)}
        classes_k = []
        for _, row in df_camadas.iterrows():
            s = pontuar_camada(row, pesos_k, params)
            classes_k.append(classificar_potencial_camada(s))
        classes_k = np.array(classes_k)
        n_mudancas[k] = float(np.mean(classes_k != base_classes)) * 100

    logger.info("Sensibilidade: média %.1f%% mudanças (min %.1f%%, max %.1f%%)",
                np.mean(n_mudancas), np.min(n_mudancas), np.max(n_mudancas))

    return {
        "pct_mudanca_media": round(float(np.mean(n_mudancas)), 1),
        "pct_mudanca_min": round(float(np.min(n_mudancas)), 1),
        "pct_mudanca_max": round(float(np.max(n_mudancas)), 1),
        "pct_mudanca_p5": round(float(np.percentile(n_mudancas, 5)), 1),
        "pct_mudanca_p95": round(float(np.percentile(n_mudancas, 95)), 1),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df_cam = pd.read_csv(C.TREINO_CAMADAS)
    df = gerar_potencial_camadas(df_cam)
    print(df[["SEV_ID", "Layer_Index", "AHP_Score", "y_Potencial_Camada"]].head(20))
    sens = analise_sensibilidade(df_cam.head(500))  # subconjunto para rapidez
    print("\nSensibilidade:", sens)
