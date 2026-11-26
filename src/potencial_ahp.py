# -*- coding: utf-8 -*-
"""potencial_ahp.py — Potencial por camada usando AHP multicritério (N8).

Implementa a metodologia da secção 3 da dissertação:
  1. Geração do alvo por camada `y_Potencial_Camada` (semente própria SEED+2 = 44),
     combinando atributos da simulação (litologia, saturação, espessura, SDT) com
     prioris hidráulicos por litologia (K, porosidade efectiva, fracturação).
  2. Leitura da matriz AHP do autor (`data/real/ahp_matriz.csv` ou template) por
     vector próprio principal e verificação de consistência (CR <= 0.10).
     Sem matriz preenchida, corre em modo PROVISORIO (pesos iguais = 1/7).
  3. Análise de sensibilidade vectorizada (1 000 amostras Dirichlet).
  4. Pipeline híbrido (T1 -> litologia, T4 -> SDT, T3b -> saturação -> índice AHP
     + intervalo de transmissividade T = K * b), sem usar atributos verdadeiros.
"""
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

logger = logging.getLogger(__name__)

CRITERIOS = [
    "K", "ne", "espessura_saturada", "saturacao",
    "qualidade", "litologia", "fracturacao",
]
SAT_CLASSES = {
    "areia_agua_doce", "areia_agua_salobra",
    "areia_agua_salgada", "calcario_saturado",
}
ORD_POT = {"baixo": 0, "medio": 1, "alto": 2}
INV_ORD_POT = {0: "baixo", 1: "medio", 2: "alto"}
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def _carregar_params_ahp(params_path=None) -> dict:
    p = Path(params_path) if params_path else C.PARAMETROS_SIMULACAO
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f).get("potencial_camada", {})


def _classe_para_litologia(classe: str) -> str:
    s = str(classe).lower()
    if "areia" in s:
        return "areia"
    if "calcario" in s:
        return "calcario"
    if "argila" in s:
        return "argila"
    return "folhelho"


def _ler_pesos_ahp(ahp_path=None):
    """Lê matriz AHP do autor e calcula pesos via vector próprio principal (Saaty, 1980).

    Verifica data/real/ahp_matriz.csv antes do template vazio.
    Sem matriz válida e completa (com CR <= 0.10), devolve modo PROVISORIO.
    Retorna: (pesos_dict, modo_provisorio_bool, cr_float, etiqueta_modo_str).
    """
    candidatos = []
    if ahp_path is not None:
        candidatos.append(Path(ahp_path))
    else:
        candidatos.append(C.DATA_REAL / "ahp_matriz.csv")
        candidatos.append(C.AHP_MATRIZ_TEMPLATE)

    for cand in candidatos:
        if not cand.exists():
            continue
        try:
            mat = pd.read_csv(cand, index_col=0)
            # Reordenar conforme CRITERIOS se possível
            if set(CRITERIOS).issubset(set(mat.index)) and set(CRITERIOS).issubset(set(mat.columns)):
                mat = mat.loc[CRITERIOS, CRITERIOS]
            vals = mat.values.astype(float)
            if vals.shape != (len(CRITERIOS), len(CRITERIOS)):
                continue
            if np.isnan(vals).any() or np.any(vals <= 0):
                continue

            # Autovalor e autovector principal (Saaty 1980)
            n = vals.shape[0]
            eigvals, eigvecs = np.linalg.eig(vals)
            idx_max = int(np.argmax(np.real(eigvals)))
            lambda_max = float(np.real(eigvals[idx_max]))
            vec = np.abs(np.real(eigvecs[:, idx_max]))
            pesos = vec / vec.sum()

            ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
            ri = RI_TABLE.get(n, 1.32)
            cr = float(ci / ri) if ri > 0 else 0.0

            if cr <= 0.10:
                pesos_dict = {c: float(pesos[i]) for i, c in enumerate(CRITERIOS)}
                return pesos_dict, False, cr, f"AHP_AUTOR (CR={cr:.4f})"
            logger.warning("Matriz %s inconsistente (CR=%.4f > 0.10) — usando modo PROVISORIO", cand.name, cr)
        except Exception as exc:
            logger.debug("Matriz AHP %s não utilizável (%s) — tentando fallback", cand.name, exc)

    n = len(CRITERIOS)
    pesos = {c: 1.0 / n for c in CRITERIOS}
    return pesos, True, 0.0, "PROVISORIO (pesos iguais — sem matriz do autor)"


def _calcular_matriz_criterios_det(
    classes, sdt_vals, espessura_vals, sat_vals, params: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula matriz N×7 de pontuações determinísticas + máscara fracturação + intervalos T.

    Retorna:
      scores_mat : (N, 7) float64
      tem_frac   : (N,) bool (True só em calcario / folhelho)
      T_min_dia  : (N,) float64 (m²/dia)
      T_max_dia  : (N,) float64 (m²/dia)
    """
    n = len(classes)
    K_range = params.get("K_m_s", {})
    ne_range = params.get("porosidade_efectiva", {})
    lito_scores_map = {"areia": 1.0, "calcario": 0.6, "argila": 0.05, "folhelho": 0.1}

    scores = np.zeros((n, 7), dtype=float)
    tem_frac = np.zeros(n, dtype=bool)
    T_min_dia = np.zeros(n, dtype=float)
    T_max_dia = np.zeros(n, dtype=float)

    for i in range(n):
        lito = _classe_para_litologia(classes[i])
        kr = K_range.get(lito, [1e-10, 1e-4])
        kr_frac = K_range.get("calcario_fracturado", kr) if lito == "calcario" else kr
        ner = ne_range.get(lito, [0.01, 0.05])

        k_geom = np.sqrt(float(kr[0]) * float(kr[1]))
        score_k = float(np.clip((np.log10(k_geom) + 9.0) / 6.0, 0.0, 1.0))
        score_ne = float(np.clip(np.mean(ner) / 0.25, 0.0, 1.0))

        sat = 1.0 if int(sat_vals[i]) == 1 else 0.0
        b_raw = float(espessura_vals[i]) if np.isfinite(espessura_vals[i]) else 0.0
        b = max(0.0, b_raw) if sat > 0 else 0.0
        score_b = float(np.clip(b / 30.0, 0.0, 1.0))

        sdt = float(sdt_vals[i]) if (sdt_vals[i] is not None and np.isfinite(sdt_vals[i])) else np.nan
        if sat == 0 or not np.isfinite(sdt):
            score_q = 0.0
        elif sdt < 1000.0:
            score_q = 1.0
        elif sdt < 3000.0:
            score_q = 0.6
        elif sdt < 10000.0:
            score_q = 0.25
        else:
            score_q = 0.0

        score_l = lito_scores_map.get(lito, 0.1)
        if lito in ("calcario", "folhelho"):
            tem_frac[i] = True
            score_f = 0.5
        else:
            tem_frac[i] = False
            score_f = 0.0

        scores[i] = [score_k, score_ne, score_b, sat, score_q, score_l, score_f]

        # Intervalo de transmissividade T = K * b (só onde há espessura produtiva/saturada)
        k_lo = float(kr[0])
        k_hi = float(kr_frac[1]) if lito == "calcario" else float(kr[1])
        if sat > 0 and b > 0:
            T_min_dia[i] = round(k_lo * b * 86400.0, 4)
            T_max_dia[i] = round(k_hi * b * 86400.0, 4)

    return scores, tem_frac, T_min_dia, T_max_dia


def _combinar_pesos_scores(scores_mat: np.ndarray, tem_frac: np.ndarray, weights_vec: np.ndarray) -> np.ndarray:
    """Combina N×7 pontuações com vector de 7 pesos, renormalizando onde não há fracturação."""
    w = np.asarray(weights_vec, dtype=float)
    total = np.zeros(len(scores_mat), dtype=float)

    if tem_frac.any():
        w_full = w / w.sum()
        total[tem_frac] = scores_mat[tem_frac] @ w_full

    no_frac = ~tem_frac
    if no_frac.any():
        w_nf = w[:6] / w[:6].sum()
        total[no_frac] = scores_mat[no_frac, :6] @ w_nf

    return total


def classificar_potencial_camada(score: float, params: dict | None = None) -> str:
    """Classifica potencial a partir da pontuação [0, 1]."""
    if not np.isfinite(score):
        return "baixo"
    lim = (params or {}).get("limiares_classe", {})
    thr_m = float(lim.get("medio", [0.40, 0.65])[0])
    thr_a = float(lim.get("alto", [0.65, 1.0])[0])
    if score >= thr_a:
        return "alto"
    if score >= thr_m:
        return "medio"
    return "baixo"


def pontuar_camada(row, pesos, params):
    """Compatibilidade unitária para pontuar uma única camada."""
    classe = row.get("y_Layer_Class", "")
    sdt = row.get("y_SDT_mg_L", np.nan)
    b = row.get("Layer_Thickness_m", 0.0)
    sat = 1 if (classe in SAT_CLASSES and row.get("Is_Substrate", 0) != 1 and row.get("y_Water_Class", "") != "nao_aplicavel") else (
        1 if (classe in SAT_CLASSES and row.get("y_Water_Class", "") != "nao_aplicavel") else 0
    )
    scores, tem_frac, _, _ = _calcular_matriz_criterios_det([classe], [sdt], [b], [sat], params)
    w_vec = np.array([pesos.get(c, 1.0 / 7.0) for c in CRITERIOS])
    return float(_combinar_pesos_scores(scores, tem_frac, w_vec)[0])


def gerar_potencial_camadas_verdade(
    df_camadas: pd.DataFrame,
    audit_df: pd.DataFrame | None = None,
    ahp_path=None,
    params_path=None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Gera `y_Potencial_Camada` com semente própria (SEED+2) usando prioris sorteados.

    Usa atributos da verdade da simulação (litologia, SDT, saturação e espessura real
    de auditoria quando disponível) e sorteia K, ne e fracturação com rng(SEED+2),
    sem tocar nas colunas de entrada ou alvos existentes.
    """
    params = _carregar_params_ahp(params_path)
    pesos, _, _, modo = _ler_pesos_ahp(ahp_path)
    w_vec = np.array([pesos[c] for c in CRITERIOS], dtype=float)

    rng = np.random.default_rng(C.SEED_AHP if seed is None else seed)
    K_range = params.get("K_m_s", {})
    ne_range = params.get("porosidade_efectiva", {})
    lito_scores_map = {"areia": 1.0, "calcario": 0.6, "argila": 0.05, "folhelho": 0.1}

    # Espessura verdadeira por auditoria (se fornecida e compatível)
    truth_h_map = {}
    if audit_df is not None and len(audit_df) > 0 and "truth_h_1" in audit_df.columns:
        for _, ar in audit_df.iterrows():
            sid = ar["SEV_ID"]
            for li in range(1, 5):
                truth_h_map[(sid, li)] = float(ar[f"truth_h_{li}"])

    n = len(df_camadas)
    scores = np.zeros((n, 7), dtype=float)
    tem_frac = np.zeros(n, dtype=bool)

    classes = df_camadas["y_Layer_Class"].astype(str).values
    sdts = pd.to_numeric(df_camadas["y_SDT_mg_L"], errors="coerce").values
    sids = df_camadas["SEV_ID"].astype(str).values
    lidxs = df_camadas["Layer_Index"].astype(int).values
    thicks = pd.to_numeric(df_camadas["Layer_Thickness_m"], errors="coerce").values
    water_cls = df_camadas["y_Water_Class"].astype(str).values if "y_Water_Class" in df_camadas.columns else np.full(n, "")

    for i in range(n):
        cls = classes[i]
        lito = _classe_para_litologia(cls)

        # Fracturação apenas em calcário e folhelho (sorteio próprio SEED+2)
        if lito in ("calcario", "folhelho"):
            tem_frac[i] = True
            score_f = float(rng.uniform(0.0, 1.0))
        else:
            tem_frac[i] = False
            score_f = 0.0

        # Prioris hidráulicos log-uniforme (K) e uniforme (ne)
        if lito == "calcario" and tem_frac[i] and score_f > 0.5:
            kr = K_range.get("calcario_fracturado", K_range.get("calcario", [1e-8, 1e-4]))
        else:
            kr = K_range.get(lito, [1e-10, 1e-4])
        k_val = 10.0 ** float(rng.uniform(np.log10(kr[0]), np.log10(kr[1])))
        score_k = float(np.clip((np.log10(k_val) + 9.0) / 6.0, 0.0, 1.0))

        ner = ne_range.get(lito, [0.01, 0.05])
        ne_val = float(rng.uniform(ner[0], ner[1]))
        score_ne = float(np.clip(ne_val / 0.25, 0.0, 1.0))

        sat = 1.0 if (cls in SAT_CLASSES and water_cls[i] != "nao_aplicavel") else 0.0

        h_true = truth_h_map.get((sids[i], int(lidxs[i])), np.nan)
        if not np.isfinite(h_true):
            h_true = float(thicks[i]) if np.isfinite(thicks[i]) else (30.0 if (sat > 0 and lidxs[i] == 5) else 0.0)
        b = max(0.0, h_true) if sat > 0 else 0.0
        score_b = float(np.clip(b / 30.0, 0.0, 1.0))

        sdt = float(sdts[i]) if np.isfinite(sdts[i]) else np.nan
        if sat == 0 or not np.isfinite(sdt):
            score_q = 0.0
        elif sdt < 1000.0:
            score_q = 1.0
        elif sdt < 3000.0:
            score_q = 0.6
        elif sdt < 10000.0:
            score_q = 0.25
        else:
            score_q = 0.0

        score_l = lito_scores_map.get(lito, 0.1)
        scores[i] = [score_k, score_ne, score_b, sat, score_q, score_l, score_f]

    total = _combinar_pesos_scores(scores, tem_frac, w_vec)
    pot_cls = [classificar_potencial_camada(float(s), params) for s in total]

    df = df_camadas.copy()
    df["AHP_Score"] = np.round(total, 4)
    df["y_Potencial_Camada"] = pot_cls
    df["AHP_Modo"] = modo
    return df


def gerar_potencial_camadas(df_camadas, ahp_path=None, params_path=None):
    """Interface compatível que devolve AHP_Score, y_Potencial_Camada e AHP_Modo."""
    audit_df = pd.read_csv(C.AUDITORIA) if C.AUDITORIA.exists() else None
    return gerar_potencial_camadas_verdade(df_camadas, audit_df=audit_df, ahp_path=ahp_path, params_path=params_path)


def comparar_potencial_ponto_vs_t2(df_cam_pot: pd.DataFrame, df_sev: pd.DataFrame) -> dict:
    """Compara o potencial do ponto definido pela melhor camada AHP vs `y_Potencial` actual."""
    tmp = df_cam_pot[["SEV_ID", "y_Potencial_Camada"]].copy()
    tmp["_ord"] = tmp["y_Potencial_Camada"].map(ORD_POT).fillna(0).astype(int)
    best_per_sev = tmp.groupby("SEV_ID")["_ord"].max().map(INV_ORD_POT).rename("AHP_Melhor_Camada_Ponto")
    comp = df_sev[["SEV_ID", "y_Potencial"]].merge(best_per_sev, on="SEV_ID", how="inner")
    concordancia = float((comp["y_Potencial"] == comp["AHP_Melhor_Camada_Ponto"]).mean())
    cross = pd.crosstab(comp["y_Potencial"], comp["AHP_Melhor_Camada_Ponto"])
    return {
        "n_sevs": len(comp),
        "concordancia": round(concordancia, 4),
        "crosstab": cross.to_dict(),
        "dist_ahp_ponto": comp["AHP_Melhor_Camada_Ponto"].value_counts().to_dict(),
        "dist_y_potencial": comp["y_Potencial"].value_counts().to_dict(),
    }


def analise_sensibilidade(df_camadas: pd.DataFrame, n_amostras: int = 1000, ahp_path=None, params_path=None) -> dict:
    """Análise de sensibilidade vectorizada: 1 000 amostras Dirichlet dos pesos (N8.4).

    Retorna estatísticas da % de camadas cuja classe (baixo/medio/alto) muda vs pesos base.
    """
    params = _carregar_params_ahp(params_path)
    pesos, prov, _, modo = _ler_pesos_ahp(ahp_path)
    w_base = np.array([pesos[c] for c in CRITERIOS], dtype=float)

    classes = df_camadas["y_Layer_Class"].astype(str).values
    sdts = pd.to_numeric(df_camadas["y_SDT_mg_L"], errors="coerce").values
    thicks = pd.to_numeric(df_camadas["Layer_Thickness_m"], errors="coerce").fillna(0.0).values
    water_cls = df_camadas["y_Water_Class"].astype(str).values if "y_Water_Class" in df_camadas.columns else np.full(len(df_camadas), "")
    sats = np.array([1 if (c in SAT_CLASSES and w != "nao_aplicavel") else 0 for c, w in zip(classes, water_cls)])

    scores, tem_frac, _, _ = _calcular_matriz_criterios_det(classes, sdts, thicks, sats, params)
    base_scores = _combinar_pesos_scores(scores, tem_frac, w_base)
    lim = params.get("limiares_classe", {})
    thr_m = float(lim.get("medio", [0.40, 0.65])[0])
    thr_a = float(lim.get("alto", [0.65, 1.0])[0])
    base_cls = np.where(base_scores >= thr_a, 2, np.where(base_scores >= thr_m, 1, 0))

    # Amostragem Dirichlet centrada nos pesos usados (alpha = 7 * w_base -> Dirichlet(1,...,1) no caso uniforme)
    rng = np.random.default_rng(C.SEED_AHP)
    alpha = np.clip(7.0 * w_base, 0.1, None)
    W_samples = rng.dirichlet(alpha, size=n_amostras)  # (K, 7)

    # Cálculo matricial vectorizado (N × K)
    all_tot = np.zeros((len(scores), n_amostras), dtype=float)
    if tem_frac.any():
        W_full = W_samples / W_samples.sum(axis=1, keepdims=True)
        all_tot[tem_frac] = scores[tem_frac] @ W_full.T
    no_frac = ~tem_frac
    if no_frac.any():
        W_nf = W_samples[:, :6] / W_samples[:, :6].sum(axis=1, keepdims=True)
        all_tot[no_frac] = scores[no_frac, :6] @ W_nf.T

    pred_cls = np.where(all_tot >= thr_a, 2, np.where(all_tot >= thr_m, 1, 0))
    mudancas_pct = np.mean(pred_cls != base_cls[:, None], axis=0) * 100.0

    return {
        "n_camadas": int(len(df_camadas)),
        "n_amostras": int(n_amostras),
        "AHP_Modo": modo,
        "provisorio": prov,
        "pct_mudanca_media": round(float(np.mean(mudancas_pct)), 2),
        "pct_mudanca_dp": round(float(np.std(mudancas_pct)), 2),
        "pct_mudanca_min": round(float(np.min(mudancas_pct)), 2),
        "pct_mudanca_p5": round(float(np.percentile(mudancas_pct, 5)), 2),
        "pct_mudanca_mediana": round(float(np.median(mudancas_pct)), 2),
        "pct_mudanca_p95": round(float(np.percentile(mudancas_pct, 95)), 2),
        "pct_mudanca_max": round(float(np.max(mudancas_pct)), 2),
    }


def pipeline_hibrido_ahp(
    df_camadas: pd.DataFrame,
    modelo_t1,
    le_t1,
    modelo_t4,
    pred_t3b_map: dict,
    feats_t1: list[str],
    feats_t4: list[str],
    ahp_path=None,
    params_path=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipeline híbrido da dissertação (N8.5) — SEM NENHUM ATRIBUTO VERDADEIRO (`y_*`).

    Passos:
      (i)  ML prevê por camada: litologia (T1), qualidade SDT (T4) e saturação (via T1 + T3b);
      (ii) Índice AHP multicritério usa exclusivamente essas previsões + prioris hidráulicos;
      (iii) Obtém potencial por camada, transmissividade T = K*b em intervalo, e potencial do ponto.

    Retorna: (df_camadas_hibrido, df_sevs_hibrido)
    """
    params = _carregar_params_ahp(params_path)
    pesos, prov, _, modo = _ler_pesos_ahp(ahp_path)
    w_vec = np.array([pesos[c] for c in CRITERIOS], dtype=float)

    df = df_camadas.copy().reset_index(drop=True)
    X_t1 = df[feats_t1].values
    X_t4 = df[feats_t4].values

    # Previsões puramente de ML (sem verdadeiro!)
    p_t1_raw = modelo_t1.predict(X_t1)
    pred_lito = le_t1.inverse_transform(p_t1_raw)
    try:
        conf_t1 = np.max(modelo_t1.predict_proba(X_t1), axis=1)
    except Exception:
        conf_t1 = np.full(len(df), np.nan)

    pred_sdt = np.clip(modelo_t4.predict(X_t4), 1.0, None)

    def _cls_agua(sdt):
        if sdt < C.LIMIAR_SDT_DOCE:
            return "doce"
        if sdt < C.LIMIAR_SDT_SALOBRA:
            return "salobra"
        return "salgada"

    # Saturação por camada: classe T1 saturável AND base >= nível freático T3b previsto
    tops = pd.to_numeric(df["Layer_Top_Depth_m"], errors="coerce").fillna(0.0).values
    thicks = pd.to_numeric(df["Layer_Thickness_m"], errors="coerce").fillna(0.0).values
    is_sub = pd.to_numeric(df.get("Is_Substrate", pd.Series(0, index=df.index)), errors="coerce").fillna(0).values
    bots_est = np.where(is_sub == 1, tops + 30.0, tops + thicks)
    sids = df["SEV_ID"].astype(str).values

    sat_pred = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        nf = pred_t3b_map.get(sids[i], np.nan)
        is_sat_cls = str(pred_lito[i]) in SAT_CLASSES
        if np.isfinite(nf):
            sat_pred[i] = 1 if (is_sat_cls and bots_est[i] >= nf - 1.0) else 0
        else:
            sat_pred[i] = 1 if is_sat_cls else 0

    # Para cálculo da espessura saturada efectiva do índice/T, camada 5 semi-infinita usa 0 m
    thicks_eff = np.where(is_sub == 1, 0.0, thicks)
    scores, tem_frac, T_min_dia, T_max_dia = _calcular_matriz_criterios_det(
        pred_lito, pred_sdt, thicks_eff, sat_pred, params
    )
    ahp_score = _combinar_pesos_scores(scores, tem_frac, w_vec)
    ahp_pot = [classificar_potencial_camada(float(s), params) for s in ahp_score]
    pred_agua = [_cls_agua(float(s)) if sat_pred[i] == 1 else "nao_aplicavel" for i, s in enumerate(pred_sdt)]

    df_cam_out = pd.DataFrame({
        "SEV_ID": df["SEV_ID"],
        "Layer_Index": df["Layer_Index"],
        "pred_T1_Layer_Class": pred_lito,
        "conf_T1": np.round(conf_t1, 3),
        "pred_SDT_T4_indicativo": np.round(pred_sdt, 1),
        "pred_agua_T4_indicativo": pred_agua,
        "pred_saturacao_T3b": sat_pred,
        "AHP_Score_Hibrido": np.round(ahp_score, 4),
        "AHP_Potencial_Camada": ahp_pot,
        "Transmissividade_min_m2_dia": T_min_dia,
        "Transmissividade_max_m2_dia": T_max_dia,
        "AHP_Modo": modo,
    })

    # Agregação ao nível da SEV: melhor camada da SEV
    df_cam_out["_ord"] = df_cam_out["AHP_Potencial_Camada"].map(ORD_POT).fillna(0).astype(int)
    sev_rows = []
    for sid, grp in df_cam_out.groupby("SEV_ID", sort=False):
        best_idx = grp["AHP_Score_Hibrido"].idxmax()
        best_row = grp.loc[best_idx]
        prod = grp[(grp["pred_T1_Layer_Class"].isin(["areia_agua_doce", "areia_agua_salobra", "calcario_saturado"])) & (grp["Transmissividade_max_m2_dia"] > 0)]
        t_min_s = float(prod["Transmissividade_min_m2_dia"].sum()) if len(prod) > 0 else float(best_row["Transmissividade_min_m2_dia"])
        t_max_s = float(prod["Transmissividade_max_m2_dia"].sum()) if len(prod) > 0 else float(best_row["Transmissividade_max_m2_dia"])
        sev_rows.append({
            "SEV_ID": sid,
            "AHP_Potencial_Ponto": str(best_row["AHP_Potencial_Camada"]),
            "AHP_Score_Max": float(best_row["AHP_Score_Hibrido"]),
            "AHP_Melhor_Camada": int(best_row["Layer_Index"]),
            "Transmissividade_min_m2_dia": round(t_min_s, 3),
            "Transmissividade_max_m2_dia": round(t_max_s, 3),
            "AHP_Modo": modo,
        })

    return df_cam_out, pd.DataFrame(sev_rows)


def gravar_alvos_ahp_datasets(ahp_path=None, params_path=None) -> dict:
    """Grava y_Potencial_Camada em treino_camadas.csv (e _calibrado.csv se existir) sem alterar entradas."""
    df_cam_v2 = pd.read_csv(C.TREINO_CAMADAS)
    aud_v2 = pd.read_csv(C.AUDITORIA) if C.AUDITORIA.exists() else None
    df_v2_out = gerar_potencial_camadas_verdade(df_cam_v2, audit_df=aud_v2, ahp_path=ahp_path, params_path=params_path)
    # Gravar apenas coluna y_Potencial_Camada (mantendo restantes colunas exactamente iguais)
    df_cam_v2["y_Potencial_Camada"] = df_v2_out["y_Potencial_Camada"]
    df_cam_v2.to_csv(C.TREINO_CAMADAS, index=False)

    # Atualizar variaveis.json (alvos_camada apenas, NUNCA camadas_base/contexto)
    with open(C.VARIAVEIS_JSON, "r", encoding="utf-8") as f:
        vj = json.load(f)
    if "y_Potencial_Camada" not in vj["alvos_camada"]:
        vj["alvos_camada"].append("y_Potencial_Camada")
        with open(C.VARIAVEIS_JSON, "w", encoding="utf-8") as f:
            json.dump(vj, f, ensure_ascii=False, indent=2)

    # Calibrado (com semente própria SEED+2+10 para independência, mesma lógica)
    if C.TREINO_CAMADAS_CALIBRADO.exists():
        df_cam_cal = pd.read_csv(C.TREINO_CAMADAS_CALIBRADO)
        df_cal_out = gerar_potencial_camadas_verdade(
            df_cam_cal, audit_df=None, ahp_path=ahp_path, params_path=params_path, seed=C.SEED_AHP + 10
        )
        df_cam_cal["y_Potencial_Camada"] = df_cal_out["y_Potencial_Camada"]
        df_cam_cal.to_csv(C.TREINO_CAMADAS_CALIBRADO, index=False)

    # Comparar ponto AHP vs y_Potencial + sensibilidade + gravar
    df_sev_v2 = pd.read_csv(C.TREINO_SEV)
    comp = comparar_potencial_ponto_vs_t2(df_v2_out, df_sev_v2)
    sens = analise_sensibilidade(df_cam_v2, n_amostras=1000, ahp_path=ahp_path, params_path=params_path)

    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resumo_ahp = {"comparacao_ponto_t2": comp, "sensibilidade": sens, "AHP_Modo": df_v2_out["AHP_Modo"].iloc[0]}
    with open(C.DIR_RESULTADOS / "ahp_sensibilidade.json", "w", encoding="utf-8") as f:
        json.dump(resumo_ahp, f, indent=2, ensure_ascii=False)

    logger.info("y_Potencial_Camada gravado (%s). Concordância ponto vs T2: %.1f%%. Sensibilidade média: %.2f%%",
                df_v2_out["AHP_Modo"].iloc[0], comp["concordancia"] * 100, sens["pct_mudanca_media"])
    return resumo_ahp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    res = gravar_alvos_ahp_datasets()
    print(json.dumps(res, indent=2, ensure_ascii=False))
