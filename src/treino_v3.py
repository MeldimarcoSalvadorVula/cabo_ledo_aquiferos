# -*- coding: utf-8 -*-
"""treino_v3.py — Treino completo v3 com selecção por CV, Bootstrap IC 95%,
comparação 3 vias v2 vs calibrado (A6), tarefas T1–T6 e regressões T3a–e / T4.

Regras científicas cumpridas:
  - Divisão por SEV_ID independente em cada fonte (v2: 1200/300; calibrado: 480/120).
  - Sem leakage: alvos y_* e Scenario/Fonte_Simulacao nunca entram em X.
  - Selecção do melhor modelo exclusivamente por GroupKFold CV (nunca pelo conjunto de teste).
  - Intervalos de confiança 95% por bootstrap de sondagens no teste.
  - Treina modelos ctx0 para T3a–e e T4 (aplicação sem coordenadas nas SEVs reais).
  - Compara 3 treinos (só v2, só calibrado, v2+calibrado) avaliando teste_v2 e teste_calibrado SEPARADAMENTE.
  - Grava modelos finais v2+calibrado em modelos/v2cal/ para previsão nas SEVs reais (A6/A4).
  - Compara pipeline híbrido AHP (N8.5) vs ML directo em y_Potencial_Camada vs T2.
"""
from collections import Counter
import json
import logging
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import carregar_dados_por_fonte, get_feature_lists
from src.potencial_ahp import (
    gravar_alvos_ahp_datasets,
    pipeline_hibrido_ahp,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

SEED = C.SEED


# ═══════════════════════════════════════════════════════════════
# Fábricas de modelos
# ═══════════════════════════════════════════════════════════════

def _criar_rf_clf(**kw):
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2,
        class_weight="balanced", random_state=SEED, n_jobs=-1, **kw,
    )


def _criar_xgb_clf(**kw):
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED, n_jobs=4, eval_metric="mlogloss", **kw,
    )


def _criar_svm_clf(probability=True, **kw):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=probability,
                    random_state=SEED, class_weight="balanced", **kw)),
    ])


def _criar_xgb_reg(**kw):
    return XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.9, random_state=SEED, n_jobs=4, **kw,
    )


def _criar_rf_reg(**kw):
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1, **kw,
    )


def _criar_svm_reg(**kw):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=10, gamma="scale", **kw)),
    ])


# ═══════════════════════════════════════════════════════════════
# CV + Bootstrap por sondagem (N6)
# ═══════════════════════════════════════════════════════════════

def _cv_clf(criar_fn, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """Cross-validation GroupKFold devolvendo (mean_f1_macro, std_f1_macro, mean_acc)."""
    gkf = GroupKFold(n_splits=n_splits)
    f1s, accs = [], []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        m = criar_fn()
        m.fit(X[tr_idx], y[tr_idx])
        p = m.predict(X[va_idx])
        f1s.append(f1_score(y[va_idx], p, average="macro"))
        accs.append(accuracy_score(y[va_idx], p))
    return round(float(np.mean(f1s)), 4), round(float(np.std(f1s)), 4), round(float(np.mean(accs)), 4)


def _cv_reg(criar_fn, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """Cross-validation GroupKFold devolvendo (mean_mae, std_mae, oof_preds)."""
    gkf = GroupKFold(n_splits=n_splits)
    maes = []
    oof = np.full(len(y), np.nan, dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        m = criar_fn()
        m.fit(X[tr_idx], y[tr_idx])
        p = m.predict(X[va_idx])
        oof[va_idx] = p
        maes.append(mean_absolute_error(y[va_idx], p))
    return round(float(np.mean(maes)), 3), round(float(np.std(maes)), 3), oof


def _bootstrap_metrica_por_sev(
    sevs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
    metric_fn, n_boot: int = 400, seed: int = SEED,
) -> tuple[float, float]:
    """Intervalo de confiança 95% por bootstrap ao nível da sondagem (SEV_ID)."""
    uniq_sevs = np.unique(sevs)
    if len(uniq_sevs) < 5:
        return np.nan, np.nan
    df_tmp = pd.DataFrame({"sev": sevs, "yt": y_true, "yp": y_pred})
    grp_map = {s: (g["yt"].values, g["yp"].values) for s, g in df_tmp.groupby("sev", sort=False)}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        samp = rng.choice(uniq_sevs, size=len(uniq_sevs), replace=True)
        yt_b = np.concatenate([grp_map[s][0] for s in samp])
        yp_b = np.concatenate([grp_map[s][1] for s in samp])
        try:
            v = float(metric_fn(yt_b, yp_b))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    if len(vals) < 20:
        return np.nan, np.nan
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def _fmt_ic(lo: float, hi: float, dec: int = 3) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return f"[{lo:.{dec}f}, {hi:.{dec}f}]"


def _calc_erro_grave(le_pot, y_true_enc, y_pred_enc) -> float:
    r_names = le_pot.inverse_transform(y_true_enc)
    p_names = le_pot.inverse_transform(y_pred_enc)
    dist = np.abs(
        np.array([C.ORD_POTENCIAL[r] for r in r_names])
        - np.array([C.ORD_POTENCIAL[p] for p in p_names])
    )
    return float(np.mean(dist == 2))


# ═══════════════════════════════════════════════════════════════
# Treino completo v3
# ═══════════════════════════════════════════════════════════════

def treinar_tudo():
    """Treina e compara todos os modelos (T1–T6, T3a–e), CV + bootstrap + v2 vs calibrado."""
    logger.info("═══ INÍCIO DO TREINO v3 ═══")

    # 1. Garantir y_Potencial_Camada (N8) sem alterar colunas de entrada
    df_cam_chk = pd.read_csv(C.TREINO_CAMADAS, nrows=1)
    if "y_Potencial_Camada" not in df_cam_chk.columns or (
        C.TREINO_CAMADAS_CALIBRADO.exists()
        and "y_Potencial_Camada" not in pd.read_csv(C.TREINO_CAMADAS_CALIBRADO, nrows=1).columns
    ):
        logger.info("── Gerando y_Potencial_Camada (N8, SEED+2) ──")
        gravar_alvos_ahp_datasets()

    ds = carregar_dados_por_fonte()
    fl = ds["variaveis"]
    C_all, S_all = ds["C_v2"], ds["S_v2"]
    C_tr, C_te = ds["C_v2_tr"], ds["C_v2_te"]
    S_tr, S_te = ds["S_v2_tr"], ds["S_v2_te"]
    tr_ids, te_ids = ds["tr_ids_v2"], ds["te_ids_v2"]

    logger.info("Divisão v2: treino=%d SEVs, teste=%d SEVs", len(tr_ids), len(te_ids))
    if ds["tem_calibrado"]:
        logger.info("Divisão calibrado: treino=%d SEVs, teste=%d SEVs",
                    len(ds["tr_ids_cal"]), len(ds["te_ids_cal"]))

    modelos = {}
    modelos_v2cal = {}
    label_encoders = {}
    metricas = []
    oof_intervals = []
    info_modelos = {
        "modelos": {},
        "modelos_v2cal": {},
        "vencedores_cv": {},
        "seed": SEED,
        "test_size": C.TEST_SIZE,
        "versao": "3.6",
    }

    # Registar vencedores por CV para selecção honesta (N6)
    def _marcar_vencedor_cv(tarefa: str, col_score: str, higher_is_better: bool = True, filtro_ctx0: bool = False):
        idx_rows = [i for i, r in enumerate(metricas) if r["tarefa"] == tarefa and "baseline" not in r["modelo"].lower() and "media_simples" not in r["modelo"].lower()]
        if filtro_ctx0:
            cands = [i for i in idx_rows if not metricas[i].get("contexto", False)]
            if cands:
                idx_rows = cands
        cands = [i for i in idx_rows if pd.notna(metricas[i].get(col_score))]
        if not cands:
            return None
        best_i = max(cands, key=lambda i: metricas[i][col_score]) if higher_is_better else min(cands, key=lambda i: metricas[i][col_score])
        metricas[best_i]["escolhido_cv"] = True
        info_modelos["vencedores_cv"][tarefa] = metricas[best_i]["modelo"]
        return metricas[best_i]["modelo"]

    # Helper para avaliar classificador com CV + Bootstrap
    def _treinar_clf(
        tarefa: str, nome: str, criar_fn, X_tr, y_tr, g_tr, X_te, y_te, g_te,
        n_feats: int, contexto: bool = False, le=None, save_dict=modelos,
        cv_fn=None, is_potencial: bool = False,
    ):
        logger.info("  Treino %s (%d features)", nome, n_feats)
        cv_score, cv_std, _ = _cv_clf(cv_fn or criar_fn, X_tr, y_tr, g_tr)
        m = criar_fn()
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)
        acc_lo, acc_hi = _bootstrap_metrica_por_sev(g_te, y_te, p, accuracy_score)
        f1_lo, f1_hi = _bootstrap_metrica_por_sev(g_te, y_te, p, lambda a, b: f1_score(a, b, average="macro"))
        row = {
            "tarefa": tarefa,
            "modelo": nome,
            "cv_metrica": "f1_macro",
            "cv_score": cv_score,
            "cv_std": cv_std,
            "escolhido_cv": False,
            "accuracy": round(acc, 4),
            "accuracy_ic95": _fmt_ic(acc_lo, acc_hi, 3),
            "f1_macro": round(f1m, 4),
            "f1_macro_ic95": _fmt_ic(f1_lo, f1_hi, 3),
            "kappa": round(kappa, 4),
            "features": n_feats,
            "contexto": contexto,
            "n_treino": len(X_tr),
            "n_teste": len(X_te),
        }
        if is_potencial and le is not None:
            row["erro_grave"] = round(_calc_erro_grave(le, y_te, p), 4)
        metricas.append(row)
        save_dict[nome] = m
        logger.info("    CV f1=%.4f (±%.4f) | Teste acc=%.4f %s f1=%.4f kappa=%.4f",
                    cv_score, cv_std, acc, row["accuracy_ic95"], f1m, kappa)
        return m

    def _baseline_clf(tarefa: str, nome: str, y_tr, y_te, g_te, le=None, is_potencial: bool = False):
        mc = Counter(y_tr).most_common(1)[0][0]
        p = np.full(len(y_te), mc)
        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        acc_lo, acc_hi = _bootstrap_metrica_por_sev(g_te, y_te, p, accuracy_score)
        row = {
            "tarefa": tarefa,
            "modelo": nome,
            "cv_metrica": "f1_macro",
            "cv_score": round(f1m, 4),
            "cv_std": 0.0,
            "escolhido_cv": False,
            "accuracy": round(acc, 4),
            "accuracy_ic95": _fmt_ic(acc_lo, acc_hi, 3),
            "f1_macro": round(f1m, 4),
            "kappa": 0.0,
            "n_treino": len(y_tr),
            "n_teste": len(y_te),
        }
        if is_potencial and le is not None:
            row["erro_grave"] = round(_calc_erro_grave(le, y_te, p), 4)
        metricas.append(row)

    # ────────────────────────────────────────
    # T1: Classificação de camadas (7 classes)
    # ────────────────────────────────────────
    logger.info("── T1: Classificação de camadas ──")
    le_cam = LabelEncoder().fit(C_all["y_Layer_Class"])
    label_encoders["camada"] = le_cam
    y_c_tr = le_cam.transform(C_tr["y_Layer_Class"])
    y_c_te = le_cam.transform(C_te["y_Layer_Class"])
    g_c_tr = C_tr["SEV_ID"].values
    g_c_te = C_te["SEV_ID"].values

    feats_t1 = fl["camadas_base"]
    for kind, fn, cv_fn in [
        ("rf", _criar_rf_clf, None),
        ("xgb", _criar_xgb_clf, None),
        ("svm", _criar_svm_clf, lambda: _criar_svm_clf(probability=False)),
    ]:
        _treinar_clf("T1_camada", f"T1_{kind}_ctx0", fn, C_tr[feats_t1].values, y_c_tr, g_c_tr,
                     C_te[feats_t1].values, y_c_te, g_c_te, len(feats_t1), False, cv_fn=cv_fn)

    feats_t1_ctx1 = fl["camadas_base"] + fl["contexto"]
    for kind, fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
        _treinar_clf("T1_camada", f"T1_{kind}_ctx1", fn, C_tr[feats_t1_ctx1].values, y_c_tr, g_c_tr,
                     C_te[feats_t1_ctx1].values, y_c_te, g_c_te, len(feats_t1_ctx1), True)

    _baseline_clf("T1_camada", "T1_baseline", y_c_tr, y_c_te, g_c_te)
    _marcar_vencedor_cv("T1_camada", "cv_score", True, filtro_ctx0=True)

    try:
        cal_t1 = CalibratedClassifierCV(modelos["T1_rf_ctx0"], cv=5, method="isotonic")
        cal_t1.fit(C_tr[feats_t1].values, y_c_tr)
        modelos["T1_rf_ctx0_cal"] = cal_t1
    except Exception as e:
        logger.warning("  Calibração T1 falhou: %s", e)

    # ────────────────────────────────────────
    # T2: Potencial hidrogeológico (3 classes)
    # ────────────────────────────────────────
    logger.info("── T2: Potencial hidrogeológico ──")
    le_pot = LabelEncoder().fit(C.CLASSES_POTENCIAL)
    label_encoders["potencial"] = le_pot
    y_p_tr = le_pot.transform(S_tr["y_Potencial"])
    y_p_te = le_pot.transform(S_te["y_Potencial"])
    g_s_tr = S_tr["SEV_ID"].values
    g_s_te = S_te["SEV_ID"].values

    feats_t2 = fl["sev_base"]
    for kind, fn, cv_fn in [
        ("rf", _criar_rf_clf, None),
        ("xgb", _criar_xgb_clf, None),
        ("svm", _criar_svm_clf, lambda: _criar_svm_clf(probability=False)),
    ]:
        _treinar_clf("T2_potencial", f"T2_{kind}_ctx0", fn, S_tr[feats_t2].values, y_p_tr, g_s_tr,
                     S_te[feats_t2].values, y_p_te, g_s_te, len(feats_t2), False,
                     le=le_pot, is_potencial=True, cv_fn=cv_fn)

    feats_t2_ctx1 = fl["sev_base"] + fl["contexto"]
    for kind, fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
        _treinar_clf("T2_potencial", f"T2_{kind}_ctx1", fn, S_tr[feats_t2_ctx1].values, y_p_tr, g_s_tr,
                     S_te[feats_t2_ctx1].values, y_p_te, g_s_te, len(feats_t2_ctx1), True,
                     le=le_pot, is_potencial=True)

    _baseline_clf("T2_potencial", "T2_baseline", y_p_tr, y_p_te, g_s_te, le=le_pot, is_potencial=True)
    _marcar_vencedor_cv("T2_potencial", "cv_score", True, filtro_ctx0=True)

    try:
        cal_t2 = CalibratedClassifierCV(modelos["T2_rf_ctx0"], cv=5, method="isotonic")
        cal_t2.fit(S_tr[feats_t2].values, y_p_tr)
        modelos["T2_rf_ctx0_cal"] = cal_t2
    except Exception as e:
        logger.warning("  Calibração T2 falhou: %s", e)

    # ────────────────────────────────────────
    # T5: Tipo de aquífero (6 classes, N3)
    # ────────────────────────────────────────
    logger.info("── T5: Tipo de aquífero (N3) ──")
    le_tipo = LabelEncoder().fit(C.CLASSES_TIPO_AQUIFERO)
    label_encoders["tipo_aquifero"] = le_tipo
    y_t5_tr = le_tipo.transform(S_tr["y_Aquifer_Type"])
    y_t5_te = le_tipo.transform(S_te["y_Aquifer_Type"])

    for kind, fn, cv_fn in [
        ("rf", _criar_rf_clf, None),
        ("xgb", _criar_xgb_clf, None),
        ("svm", _criar_svm_clf, lambda: _criar_svm_clf(probability=False)),
    ]:
        m_t5 = _treinar_clf("T5_tipo_aquifero", f"T5_{kind}", fn, S_tr[feats_t2].values, y_t5_tr, g_s_tr,
                            S_te[feats_t2].values, y_t5_te, g_s_te, len(feats_t2), False, cv_fn=cv_fn)
        cm = confusion_matrix(y_t5_te, m_t5.predict(S_te[feats_t2].values))
        cm_df = pd.DataFrame(cm, index=le_tipo.classes_, columns=le_tipo.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / f"cm_T5_{kind}.csv")

    _baseline_clf("T5_tipo_aquifero", "T5_baseline", y_t5_tr, y_t5_te, g_s_te)
    _marcar_vencedor_cv("T5_tipo_aquifero", "cv_score", True, filtro_ctx0=True)

    # ────────────────────────────────────────
    # T3a: Profundidade topo do aquífero (ctx1 compat + ctx0 para SEVs reais)
    # ────────────────────────────────────────
    logger.info("── T3a: Profundidade do topo do aquífero ──")
    S_aq = S_all[S_all["y_Has_Aquifer"] == 1].copy()
    S_aq_tr = S_aq[S_aq.SEV_ID.isin(tr_ids)]
    S_aq_te = S_aq[S_aq.SEV_ID.isin(te_ids)]
    feats_t3 = fl["sev_base"] + fl["contexto"]
    y_depth_tr = S_aq_tr["y_Depth_To_Aquifer_Top_m"].values
    y_depth_te = S_aq_te["y_Depth_To_Aquifer_Top_m"].values
    g_aq_tr = S_aq_tr["SEV_ID"].values
    g_aq_te = S_aq_te["SEV_ID"].values

    def _eval_reg(tarefa, nome, criar_fn, X_tr, y_tr, g_tr, X_te, y_te, g_te, n_feats, contexto, reg_key=None):
        cv_mae, cv_std, oof = _cv_reg(criar_fn, X_tr, y_tr, g_tr)
        m = criar_fn()
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        mae = mean_absolute_error(y_te, p)
        r2 = r2_score(y_te, p)
        w3 = float(np.mean(np.abs(y_te - p) <= 3))
        w20p = float(np.mean(np.where(np.abs(y_te) > 0.1, np.abs(y_te - p) / np.abs(y_te) <= 0.20, True)))
        mae_lo, mae_hi = _bootstrap_metrica_por_sev(g_te, y_te, p, mean_absolute_error)
        r2_lo, r2_hi = _bootstrap_metrica_por_sev(g_te, y_te, p, r2_score)
        metricas.append({
            "tarefa": tarefa, "modelo": nome,
            "cv_metrica": "MAE_m", "cv_score": cv_mae, "cv_std": cv_std, "escolhido_cv": False,
            "MAE_m": round(mae, 3), "MAE_ic95": _fmt_ic(mae_lo, mae_hi, 2),
            "R2": round(r2, 4), "R2_ic95": _fmt_ic(r2_lo, r2_hi, 3),
            "within_3m": round(w3, 4), "within_20pct": round(w20p, 4),
            "features": n_feats, "contexto": contexto,
            "n_treino": len(X_tr), "n_teste": len(X_te),
        })
        modelos[nome if reg_key is None else reg_key] = m
        logger.info("    %s: CV MAE=%.3f | Teste MAE=%.3f %s R²=%.4f ±3m=%.3f",
                    nome, cv_mae, mae, _fmt_ic(mae_lo, mae_hi, 2), r2, w3)
        return m, oof

    # T3a ctx1 (compatibilidade T3_xgb) + ctx0 (para SEVs reais sem GPS)
    _eval_reg("T3a_profundidade", "T3a_direto_xgb", _criar_xgb_reg, S_aq_tr[feats_t3].values, y_depth_tr, g_aq_tr,
              S_aq_te[feats_t3].values, y_depth_te, g_aq_te, len(feats_t3), True, reg_key="T3_xgb")
    _eval_reg("T3a_profundidade", "T3a_rf", _criar_rf_reg, S_aq_tr[feats_t2].values, y_depth_tr, g_aq_tr,
              S_aq_te[feats_t2].values, y_depth_te, g_aq_te, len(feats_t2), False, reg_key="T3a_rf")
    _eval_reg("T3a_profundidade", "T3a_xgb_ctx0", _criar_xgb_reg, S_aq_tr[feats_t2].values, y_depth_tr, g_aq_tr,
              S_aq_te[feats_t2].values, y_depth_te, g_aq_te, len(feats_t2), False, reg_key="T3a_xgb")
    _eval_reg("T3a_profundidade", "T3a_svm", _criar_svm_reg, S_aq_tr[feats_t3].values, y_depth_tr, g_aq_tr,
              S_aq_te[feats_t3].values, y_depth_te, g_aq_te, len(feats_t3), True, reg_key="T3a_svm")
    _eval_reg("T3a_profundidade", "T3a_svm_ctx0", _criar_svm_reg, S_aq_tr[feats_t2].values, y_depth_tr, g_aq_tr,
              S_aq_te[feats_t2].values, y_depth_te, g_aq_te, len(feats_t2), False, reg_key="T3a_svm_ctx0")

    # T3a Duas Etapas (ctx1 e ctx0)
    fc = fl["camadas_base"] + fl["contexto"]
    C_aq_te = C_te[C_te.SEV_ID.isin(S_aq_te.SEV_ID)].copy()
    clf_cand = _criar_xgb_clf()
    clf_cand.fit(C_tr[fc].values, C_tr["y_Is_Candidate"].values)
    modelos["T3_clf_candidata"] = clf_cand
    C_aq_te["p_cand"] = clf_cand.predict_proba(C_aq_te[fc].values)[:, 1]
    best_layers = C_aq_te.loc[C_aq_te.groupby("SEV_ID")["p_cand"].idxmax()]
    pred_2e = best_layers.set_index("SEV_ID")["Layer_Top_Depth_m"].reindex(S_aq_te["SEV_ID"]).values

    clf_cand_ctx0 = _criar_xgb_clf()
    clf_cand_ctx0.fit(C_tr[feats_t1].values, C_tr["y_Is_Candidate"].values)
    modelos["T3_clf_candidata_ctx0"] = clf_cand_ctx0

    # CV duas etapas
    gkf5 = GroupKFold(n_splits=5)
    maes_2e_cv = []
    oof_2e = np.full(len(S_aq_tr), np.nan)
    tr_sids_arr = S_aq_tr["SEV_ID"].values
    C_aq_tr_all = C_tr[C_tr.SEV_ID.isin(tr_sids_arr)].copy()
    for tr_i, va_i in gkf5.split(S_aq_tr[feats_t2].values, y_depth_tr, g_aq_tr):
        tr_sids_f = set(tr_sids_arr[tr_i])
        va_sids_f = set(tr_sids_arr[va_i])
        cf_tr = C_tr[C_tr.SEV_ID.isin(tr_sids_f)]
        cf_va = C_aq_tr_all[C_aq_tr_all.SEV_ID.isin(va_sids_f)].copy()
        m_c = _criar_xgb_clf().fit(cf_tr[fc].values, cf_tr["y_Is_Candidate"].values)
        cf_va["p_cand"] = m_c.predict_proba(cf_va[fc].values)[:, 1]
        bl = cf_va.loc[cf_va.groupby("SEV_ID")["p_cand"].idxmax()]
        p_va = bl.set_index("SEV_ID")["Layer_Top_Depth_m"].reindex(S_aq_tr.iloc[va_i]["SEV_ID"]).values
        oof_2e[va_i] = p_va
        maes_2e_cv.append(mean_absolute_error(y_depth_tr[va_i], p_va))

    mae_lo, mae_hi = _bootstrap_metrica_por_sev(g_aq_te, y_depth_te, pred_2e, mean_absolute_error)
    r2_lo, r2_hi = _bootstrap_metrica_por_sev(g_aq_te, y_depth_te, pred_2e, r2_score)
    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_duas_etapas",
        "cv_metrica": "MAE_m", "cv_score": round(float(np.mean(maes_2e_cv)), 3),
        "cv_std": round(float(np.std(maes_2e_cv)), 3), "escolhido_cv": False,
        "MAE_m": round(mean_absolute_error(y_depth_te, pred_2e), 3),
        "MAE_ic95": _fmt_ic(mae_lo, mae_hi, 2),
        "R2": round(r2_score(y_depth_te, pred_2e), 4),
        "R2_ic95": _fmt_ic(r2_lo, r2_hi, 3),
        "within_3m": round(float(np.mean(np.abs(y_depth_te - pred_2e) <= 3)), 4),
        "within_20pct": round(float(np.mean(np.where(y_depth_te > 0.1, np.abs(y_depth_te - pred_2e) / y_depth_te <= 0.20, True))), 4),
        "features": len(fc), "contexto": True,
        "n_treino": len(C_tr), "n_teste": len(S_aq_te),
    })

    mae_bl_t3a = mean_absolute_error(y_depth_te, np.full(len(y_depth_te), y_depth_tr.mean()))
    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_media_simples",
        "cv_metrica": "MAE_m", "cv_score": round(float(mean_absolute_error(y_depth_tr, np.full(len(y_depth_tr), y_depth_tr.mean()))), 3),
        "cv_std": 0.0, "escolhido_cv": False,
        "MAE_m": round(mae_bl_t3a, 3), "n_treino": len(S_aq_tr), "n_teste": len(S_aq_te),
    })
    _marcar_vencedor_cv("T3a_profundidade", "cv_score", False)

    # Intervalos quantílicos CV para T3a (sobre oof_2e ou melhor ctx0)
    _, _, oof_t3a_xgb = _cv_reg(_criar_xgb_reg, S_aq_tr[feats_t2].values, y_depth_tr, g_aq_tr)
    res_t3a = y_depth_tr - oof_t3a_xgb
    oof_intervals.append({
        "tarefa": "T3a", "nome": "Topo do aquífero", "modelo_base": "T3a_xgb_ctx0",
        "cv_MAE_m": round(float(np.mean(np.abs(res_t3a))), 3),
        "q10_m": round(float(np.percentile(res_t3a, 10)), 2),
        "q90_m": round(float(np.percentile(res_t3a, 90)), 2),
        "q05_m": round(float(np.percentile(res_t3a, 5)), 2),
        "q95_m": round(float(np.percentile(res_t3a, 95)), 2),
        "r10_prop": round(float(np.percentile(y_depth_tr / np.clip(oof_t3a_xgb, 1.0, None), 10)), 3),
        "r90_prop": round(float(np.percentile(y_depth_tr / np.clip(oof_t3a_xgb, 1.0, None), 90)), 3),
    })

    # ────────────────────────────────────────
    # T3b–e: Novas profundidades (N4)
    # ────────────────────────────────────────
    S_all_ext = S_all.copy()
    feats_task = fl["sev_base"]

    for task_key in ["T3b", "T3c", "T3d", "T3e"]:
        task = C.TAREFAS_PROFUNDIDADE[task_key]
        alvo = task["alvo"]
        tarefa_lbl = f"{task_key}_{task['nome']}"
        logger.info("── %s: %s ──", task_key, task["nome"])

        S_task = S_all_ext[S_all_ext["y_Has_Aquifer"] == 1].copy() if task["filtro"] == "has_aquifer" else S_all_ext.copy()
        S_task = S_task[S_task[alvo].notna()]
        S_task_tr = S_task[S_task.SEV_ID.isin(tr_ids)]
        S_task_te = S_task[S_task.SEV_ID.isin(te_ids)]
        y_t_tr = S_task_tr[alvo].values
        y_t_te = S_task_te[alvo].values
        g_t_tr = S_task_tr["SEV_ID"].values
        g_t_te = S_task_te["SEV_ID"].values

        oof_by_kind = {}
        for kind, fn in [("xgb", _criar_xgb_reg), ("rf", _criar_rf_reg), ("svm", _criar_svm_reg)]:
            _, oof_k = _eval_reg(
                tarefa_lbl, f"{task_key}_{kind}", fn,
                S_task_tr[feats_task].values, y_t_tr, g_t_tr,
                S_task_te[feats_task].values, y_t_te, g_t_te,
                len(feats_task), False,
            )
            oof_by_kind[f"{task_key}_{kind}"] = oof_k

        # Comparar duas etapas onde faz sentido (T3c: espessura candidata; T3d: topo 1.a argila T1; T3e: topo folhelho T1)
        if task_key == "T3c":
            pred_c_2e = best_layers.set_index("SEV_ID")["Layer_Thickness_m"].reindex(S_task_te["SEV_ID"]).values
            mae_2c = mean_absolute_error(y_t_te, pred_c_2e)
            r2_2c = r2_score(y_t_te, pred_c_2e)
            w3_2c = float(np.mean(np.abs(y_t_te - pred_c_2e) <= 3))
            w20_2c = float(np.mean(np.where(y_t_te > 0.1, np.abs(y_t_te - pred_c_2e) / y_t_te <= 0.20, True)))
            metricas.append({
                "tarefa": tarefa_lbl, "modelo": "T3c_duas_etapas",
                "cv_metrica": "MAE_m", "cv_score": np.nan, "cv_std": np.nan, "escolhido_cv": False,
                "MAE_m": round(mae_2c, 3), "R2": round(r2_2c, 4),
                "within_3m": round(w3_2c, 4), "within_20pct": round(w20_2c, 4),
                "features": len(fc), "contexto": True,
                "n_treino": len(C_tr), "n_teste": len(S_task_te),
            })

        mae_bl = mean_absolute_error(y_t_te, np.full(len(y_t_te), y_t_tr.mean()))
        metricas.append({
            "tarefa": tarefa_lbl, "modelo": f"{task_key}_baseline",
            "cv_metrica": "MAE_m", "cv_score": round(float(mean_absolute_error(y_t_tr, np.full(len(y_t_tr), y_t_tr.mean()))), 3),
            "cv_std": 0.0, "escolhido_cv": False,
            "MAE_m": round(mae_bl, 3), "n_treino": len(S_task_tr), "n_teste": len(S_task_te),
        })
        win_name = _marcar_vencedor_cv(tarefa_lbl, "cv_score", False, filtro_ctx0=True)
        oof_win = oof_by_kind.get(win_name, oof_by_kind[f"{task_key}_xgb"])
        res_t = y_t_tr - oof_win
        oof_intervals.append({
            "tarefa": task_key, "nome": task["nome"], "modelo_base": win_name,
            "cv_MAE_m": round(float(np.mean(np.abs(res_t))), 3),
            "q10_m": round(float(np.percentile(res_t, 10)), 2),
            "q90_m": round(float(np.percentile(res_t, 90)), 2),
            "q05_m": round(float(np.percentile(res_t, 5)), 2),
            "q95_m": round(float(np.percentile(res_t, 95)), 2),
            "r10_prop": round(float(np.percentile(y_t_tr / np.clip(oof_win, 1.0, None), 10)), 3),
            "r90_prop": round(float(np.percentile(y_t_tr / np.clip(oof_win, 1.0, None), 90)), 3),
        })

    # ────────────────────────────────────────
    # T4: Salinidade (SDT regressão) ctx1 + ctx0
    # ────────────────────────────────────────
    logger.info("── T4: Salinidade (SDT) ──")
    C_sat = C_all[C_all["y_Water_Class"] != "nao_aplicavel"].copy()
    C_sat_tr = C_sat[C_sat.SEV_ID.isin(tr_ids)]
    C_sat_te = C_sat[C_sat.SEV_ID.isin(te_ids)]
    feats_t4_ctx1 = fl["camadas_base"] + fl["contexto"]
    feats_t4_ctx0 = fl["camadas_base"]
    y_sdt_tr = C_sat_tr["y_SDT_mg_L"].values
    y_sdt_te = C_sat_te["y_SDT_mg_L"].values
    g_sat_tr = C_sat_tr["SEV_ID"].values
    g_sat_te = C_sat_te["SEV_ID"].values

    for ctx_flag, f_t4, suf in [(True, feats_t4_ctx1, ""), (False, feats_t4_ctx0, "_ctx0")]:
        for kind, fn in [("rf", _criar_rf_reg), ("xgb", _criar_xgb_reg), ("svm", _criar_svm_reg)]:
            nome = f"T4_{kind}{suf}"
            cv_mae, cv_std, _ = _cv_reg(fn, C_sat_tr[f_t4].values, y_sdt_tr, g_sat_tr)
            m = fn()
            m.fit(C_sat_tr[f_t4].values, y_sdt_tr)
            p = m.predict(C_sat_te[f_t4].values)
            mae = mean_absolute_error(y_sdt_te, p)
            r2 = r2_score(y_sdt_te, p)
            r2_lo, r2_hi = _bootstrap_metrica_por_sev(g_sat_te, y_sdt_te, p, r2_score)
            mae_lo, mae_hi = _bootstrap_metrica_por_sev(g_sat_te, y_sdt_te, p, mean_absolute_error)
            metricas.append({
                "tarefa": "T4_salinidade", "modelo": nome,
                "cv_metrica": "MAE_SDT", "cv_score": cv_mae, "cv_std": cv_std, "escolhido_cv": False,
                "MAE_SDT": round(mae, 1), "MAE_ic95": _fmt_ic(mae_lo, mae_hi, 1),
                "R2": round(r2, 4), "R2_ic95": _fmt_ic(r2_lo, r2_hi, 3),
                "features": len(f_t4), "contexto": ctx_flag,
                "n_treino": len(C_sat_tr), "n_teste": len(C_sat_te),
            })
            modelos[nome] = m
            logger.info("    %s: CV MAE=%.1f | Teste MAE=%.1f R²=%.4f", nome, cv_mae, mae, r2)

    mae_bl_sdt = mean_absolute_error(y_sdt_te, np.full(len(y_sdt_te), y_sdt_tr.mean()))
    metricas.append({
        "tarefa": "T4_salinidade", "modelo": "T4_baseline",
        "cv_metrica": "MAE_SDT", "cv_score": round(float(mean_absolute_error(y_sdt_tr, np.full(len(y_sdt_tr), y_sdt_tr.mean()))), 1),
        "cv_std": 0.0, "escolhido_cv": False,
        "MAE_SDT": round(mae_bl_sdt, 1), "R2": 0.0, "n_treino": len(C_sat_tr), "n_teste": len(C_sat_te),
    })
    _marcar_vencedor_cv("T4_salinidade", "cv_score", False, filtro_ctx0=True)

    # ────────────────────────────────────────
    # T6: Potencial por camada AHP — ML directo vs Híbrido (N8.5)
    # ────────────────────────────────────────
    logger.info("── T6: Potencial por camada (N8.5 — ML directo vs Híbrido AHP) ──")
    le_pot_cam = LabelEncoder().fit(C.CLASSES_POTENCIAL)
    label_encoders["potencial_camada"] = le_pot_cam
    y_pc_tr = le_pot_cam.transform(C_tr["y_Potencial_Camada"])
    y_pc_te = le_pot_cam.transform(C_te["y_Potencial_Camada"])

    for kind, fn, cv_fn in [
        ("rf", _criar_rf_clf, None),
        ("xgb", _criar_xgb_clf, None),
        ("svm", _criar_svm_clf, lambda: _criar_svm_clf(probability=False)),
    ]:
        _treinar_clf("T6_potencial_camada", f"T6_{kind}_directo", fn, C_tr[feats_t1].values, y_pc_tr, g_c_tr,
                     C_te[feats_t1].values, y_pc_te, g_c_te, len(feats_t1), False,
                     le=le_pot_cam, is_potencial=True, cv_fn=cv_fn)

    # Híbrido AHP (usa APENAS T1_rf_ctx0 + T4_rf_ctx0 + T3b_xgb — zero y_* em X!)
    pred_t3b_te_map = dict(zip(S_te["SEV_ID"], modelos["T3b_xgb"].predict(S_te[feats_t2].values)))
    cam_hib_te, sev_hib_te = pipeline_hibrido_ahp(
        df_camadas=C_te,
        modelo_t1=modelos["T1_rf_ctx0"],
        le_t1=le_cam,
        modelo_t4=modelos["T4_rf_ctx0"],
        pred_t3b_map=pred_t3b_te_map,
        feats_t1=feats_t1,
        feats_t4=feats_t4_ctx0,
    )
    y_hib_te = le_pot_cam.transform(cam_hib_te["AHP_Potencial_Camada"])
    acc_h = accuracy_score(y_pc_te, y_hib_te)
    f1_h = f1_score(y_pc_te, y_hib_te, average="macro")
    kap_h = cohen_kappa_score(y_pc_te, y_hib_te)
    acc_h_lo, acc_h_hi = _bootstrap_metrica_por_sev(g_c_te, y_pc_te, y_hib_te, accuracy_score)
    metricas.append({
        "tarefa": "T6_potencial_camada",
        "modelo": "T6_Hibrido_AHP (PROVISORIO)",
        "cv_metrica": "f1_macro", "cv_score": np.nan, "cv_std": np.nan, "escolhido_cv": False,
        "accuracy": round(acc_h, 4), "accuracy_ic95": _fmt_ic(acc_h_lo, acc_h_hi, 3),
        "f1_macro": round(f1_h, 4), "kappa": round(kap_h, 4),
        "erro_grave": round(_calc_erro_grave(le_pot_cam, y_pc_te, y_hib_te), 4),
        "features": len(feats_t1), "contexto": False,
        "n_treino": len(C_tr), "n_teste": len(C_te),
    })

    # Comparação ponto-a-ponto AHP Híbrido vs T2 (y_Potencial)
    sev_hib_merged = S_te[["SEV_ID", "y_Potencial"]].merge(sev_hib_te, on="SEV_ID")
    y_p_hib_pt = le_pot.transform(sev_hib_merged["AHP_Potencial_Ponto"])
    y_p_real_pt = le_pot.transform(sev_hib_merged["y_Potencial"])
    metricas.append({
        "tarefa": "T2_potencial",
        "modelo": "T2_Hibrido_AHP_Ponto (PROVISORIO)",
        "cv_metrica": "f1_macro", "cv_score": np.nan, "cv_std": np.nan, "escolhido_cv": False,
        "accuracy": round(accuracy_score(y_p_real_pt, y_p_hib_pt), 4),
        "f1_macro": round(f1_score(y_p_real_pt, y_p_hib_pt, average="macro"), 4),
        "kappa": round(cohen_kappa_score(y_p_real_pt, y_p_hib_pt), 4),
        "erro_grave": round(_calc_erro_grave(le_pot, y_p_real_pt, y_p_hib_pt), 4),
        "features": len(feats_t1), "contexto": False,
        "n_treino": len(S_tr), "n_teste": len(S_te),
    })

    _baseline_clf("T6_potencial_camada", "T6_baseline", y_pc_tr, y_pc_te, g_c_te, le=le_pot_cam, is_potencial=True)
    _marcar_vencedor_cv("T6_potencial_camada", "cv_score", True, filtro_ctx0=True)

    # ═══════════════════════════════════════════════════════════════
    # A6: Comparação 3 vias (v2 vs calibrado vs v2+calibrado) + Modelos Finais
    # ═══════════════════════════════════════════════════════════════
    comp_cal_rows = []
    if ds["tem_calibrado"]:
        logger.info("── A6: Comparação v2 vs calibrado vs v2+calibrado (todas as tarefas) ──")
        C_c_tr, C_c_te = ds["C_cal_tr"], ds["C_cal_te"]
        S_c_tr, S_c_te = ds["S_cal_tr"], ds["S_cal_te"]

        C_comb_tr = pd.concat([C_tr, C_c_tr], ignore_index=True)
        S_comb_tr = pd.concat([S_tr, S_c_tr], ignore_index=True)

        # 1) Tarefas de classificação (T1, T2, T5, T6) — avaliar vencedor CV (e RF/XGB)
        clf_specs = [
            ("T1_camada", feats_t1, "y_Layer_Class", le_cam, [
                ("RF", _criar_rf_clf), ("XGBoost", _criar_xgb_clf), ("SVM", _criar_svm_clf)
            ], "camada"),
            ("T2_potencial", feats_t2, "y_Potencial", le_pot, [
                ("RF", _criar_rf_clf), ("XGBoost", _criar_xgb_clf), ("SVM", _criar_svm_clf)
            ], "potencial"),
            ("T5_tipo_aquifero", feats_t2, "y_Aquifer_Type", le_tipo, [
                ("XGBoost", _criar_xgb_clf), ("RF", _criar_rf_clf), ("SVM", _criar_svm_clf)
            ], "tipo_aquifero"),
            ("T6_potencial_camada", feats_t1, "y_Potencial_Camada", le_pot_cam, [
                ("RF", _criar_rf_clf), ("XGBoost", _criar_xgb_clf)
            ], "potencial_camada"),
        ]

        for t_id, f_cols, target_col, le_obj, algos, level in clf_specs:
            tr_map = {
                "v2": (C_tr if "camada" in level or "potencial_camada" in level else S_tr),
                "calibrado": (C_c_tr if "camada" in level or "potencial_camada" in level else S_c_tr),
                "v2+calibrado": (C_comb_tr if "camada" in level or "potencial_camada" in level else S_comb_tr),
            }
            te_map = {
                "teste_v2": (C_te if "camada" in level or "potencial_camada" in level else S_te),
                "teste_calibrado": (C_c_te if "camada" in level or "potencial_camada" in level else S_c_te),
            }

            # Vencedor por CV escolhido nos dados v2
            vencedor_v2 = info_modelos["vencedores_cv"].get(t_id, "")
            if "xgb" in vencedor_v2:
                best_alg_name, best_alg_fn = "XGBoost", _criar_xgb_clf
            elif "svm" in vencedor_v2:
                best_alg_name, best_alg_fn = "SVM", _criar_svm_clf
            else:
                best_alg_name, best_alg_fn = "RF", _criar_rf_clf

            for m_label, m_fn in algos:
                for tr_name, df_t_tr in tr_map.items():
                    m_cal = m_fn()
                    y_tr_e = le_obj.transform(df_t_tr[target_col])
                    m_cal.fit(df_t_tr[f_cols].values, y_tr_e)

                    # Guardar modelo final v2+calibrado para o vencedor de CV
                    if tr_name == "v2+calibrado" and m_label == best_alg_name:
                        mkey = f"{t_id}_v2cal"
                        modelos_v2cal[mkey] = m_cal
                        info_modelos["modelos_v2cal"][mkey] = {"ficheiro": f"v2cal/{mkey}.joblib", "algoritmo": m_label}
                        if t_id in ("T1_camada", "T2_potencial"):
                            try:
                                cal_m = CalibratedClassifierCV(m_cal, cv=5, method="isotonic")
                                cal_m.fit(df_t_tr[f_cols].values, y_tr_e)
                                modelos_v2cal[f"{t_id}_v2cal_cal"] = cal_m
                                info_modelos["modelos_v2cal"][f"{t_id}_v2cal_cal"] = {"ficheiro": f"v2cal/{t_id}_v2cal_cal.joblib"}
                            except Exception:
                                pass

                    for te_name, df_t_te in te_map.items():
                        y_te_e = le_obj.transform(df_t_te[target_col])
                        p_e = m_cal.predict(df_t_te[f_cols].values)
                        comp_cal_rows.append({
                            "tarefa": t_id,
                            "algoritmo": m_label,
                            "treino": tr_name,
                            "teste": te_name,
                            "accuracy": round(float(accuracy_score(y_te_e, p_e)), 4),
                            "f1_macro": round(float(f1_score(y_te_e, p_e, average="macro")), 4),
                            "kappa": round(float(cohen_kappa_score(y_te_e, p_e)), 4),
                            "MAE_m": np.nan,
                            "R2": np.nan,
                            "n_teste": int(len(df_t_te)),
                        })

        # 2) Tarefas de regressão (T3a–e, T4 ctx0)
        reg_specs = [
            ("T3a_profundidade", feats_t2, "y_Depth_To_Aquifer_Top_m", "has_aquifer", "sev"),
            ("T3b_Nível freático", feats_t2, "y_Depth_Water_Table_m", "notna", "sev"),
            ("T3c_Espessura do aquífero", feats_t2, "_espessura_aquifero", "has_aquifer", "sev"),
            ("T3d_Topo da argila", feats_t2, "y_Depth_Clay_Top_m", "notna", "sev"),
            ("T3e_Topo do substrato", feats_t2, "y_Depth_Substrate_Top_m", "notna", "sev"),
            ("T4_salinidade", feats_t4_ctx0, "y_SDT_mg_L", "water_sat", "cam"),
        ]

        for t_id, f_cols, target_col, filt, level in reg_specs:
            def _filt_df(df):
                d = df.copy()
                if filt == "has_aquifer":
                    d = d[d["y_Has_Aquifer"] == 1]
                elif filt == "water_sat":
                    d = d[d["y_Water_Class"] != "nao_aplicavel"]
                return d[d[target_col].notna()].copy()

            tr_map = {
                "v2": _filt_df(C_tr if level == "cam" else S_tr),
                "calibrado": _filt_df(C_c_tr if level == "cam" else S_c_tr),
                "v2+calibrado": _filt_df(C_comb_tr if level == "cam" else S_comb_tr),
            }
            te_map = {
                "teste_v2": _filt_df(C_te if level == "cam" else S_te),
                "teste_calibrado": _filt_df(C_c_te if level == "cam" else S_c_te),
            }

            vencedor_v2 = info_modelos["vencedores_cv"].get(t_id, "")
            if "rf" in vencedor_v2:
                best_alg_name, best_alg_fn = "RF", _criar_rf_reg
            elif "svm" in vencedor_v2:
                best_alg_name, best_alg_fn = "SVM", _criar_svm_reg
            else:
                best_alg_name, best_alg_fn = "XGBoost", _criar_xgb_reg

            for tr_name, df_t_tr in tr_map.items():
                m_cal = best_alg_fn()
                m_cal.fit(df_t_tr[f_cols].values, df_t_tr[target_col].values)

                if tr_name == "v2+calibrado":
                    t_short = t_id.split("_")[0]
                    mkey = f"{t_short}_v2cal"
                    modelos_v2cal[mkey] = m_cal
                    info_modelos["modelos_v2cal"][mkey] = {"ficheiro": f"v2cal/{mkey}.joblib", "algoritmo": best_alg_name}

                for te_name, df_t_te in te_map.items():
                    yt = df_t_te[target_col].values
                    yp = m_cal.predict(df_t_te[f_cols].values)
                    comp_cal_rows.append({
                        "tarefa": t_id,
                        "algoritmo": best_alg_name,
                        "treino": tr_name,
                        "teste": te_name,
                        "accuracy": np.nan,
                        "f1_macro": np.nan,
                        "kappa": np.nan,
                        "MAE_m": round(float(mean_absolute_error(yt, yp)), 3),
                        "R2": round(float(r2_score(yt, yp)), 4),
                        "n_teste": int(len(df_t_te)),
                    })

        # Duas Etapas T3_clf_candidata em v2+calibrado para inversão 5-camadas sem contexto
        clf_cand_v2c = _criar_xgb_clf()
        clf_cand_v2c.fit(C_comb_tr[feats_t1].values, C_comb_tr["y_Is_Candidate"].values)
        modelos_v2cal["T3_clf_candidata_v2cal"] = clf_cand_v2c
        info_modelos["modelos_v2cal"]["T3_clf_candidata_v2cal"] = {"ficheiro": "v2cal/T3_clf_candidata_v2cal.joblib"}

    # ═══════════════════════════════════════════════════════════════
    # Gravar modelos e resultados
    # ═══════════════════════════════════════════════════════════════
    logger.info("── Gravando modelos ──")
    C.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    v2cal_dir = C.DIR_MODELOS / "v2cal"
    v2cal_dir.mkdir(parents=True, exist_ok=True)
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    for nome, modelo in modelos.items():
        fpath = C.DIR_MODELOS / f"{nome}.joblib"
        joblib.dump(modelo, fpath)
        info_modelos["modelos"][nome] = {"ficheiro": f"{nome}.joblib"}

    for nome, modelo in modelos_v2cal.items():
        fpath = v2cal_dir / f"{nome}.joblib"
        joblib.dump(modelo, fpath)

    joblib.dump(label_encoders, C.DIR_MODELOS / "label_encoders.joblib")

    info_modelos["features"] = {
        "T1_camadas_base": fl["camadas_base"],
        "T1_contexto": fl["contexto"],
        "T2_sev_base": fl["sev_base"],
        "classes_camada": list(le_cam.classes_),
        "classes_potencial": list(le_pot.classes_),
        "classes_tipo_aquifero": list(le_tipo.classes_),
        "classes_potencial_camada": list(le_pot_cam.classes_),
    }
    with open(C.DIR_MODELOS / "modelo_info.json", "w", encoding="utf-8") as f:
        json.dump(info_modelos, f, indent=2, ensure_ascii=False)

    df_metricas = pd.DataFrame(metricas)
    df_metricas.to_csv(C.DIR_RESULTADOS / "metricas.csv", index=False)
    df_metricas.to_csv(C.COMPARACAO_MODELOS, index=False)

    if oof_intervals:
        pd.DataFrame(oof_intervals).to_csv(
            C.DIR_RESULTADOS / "intervalos_profundidade_cv.csv", index=False
        )

    if comp_cal_rows:
        df_cc = pd.DataFrame(comp_cal_rows)
        df_cc.to_csv(C.DIR_RESULTADOS / "comparacao_calibrado.csv", index=False)
        logger.info("Comparação v2 vs calibrado gravada: %d linhas", len(df_cc))

    logger.info("═══ TREINO v3 CONCLUÍDO ═══")

    return {
        "modelos": modelos,
        "modelos_v2cal": modelos_v2cal,
        "label_encoders": label_encoders,
        "tr_ids": tr_ids,
        "te_ids": te_ids,
        "feature_lists": fl,
        "metricas": df_metricas,
        "dados": {
            "C_all": C_all, "S_all": S_all,
            "C_tr": C_tr, "C_te": C_te,
            "S_tr": S_tr, "S_te": S_te,
            "S_aq_tr": S_aq_tr, "S_aq_te": S_aq_te,
        },
        "comp_calibrado": pd.DataFrame(comp_cal_rows) if comp_cal_rows else pd.DataFrame(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    resultado = treinar_tudo()
    print("\nMétricas v2:")
    print(resultado["metricas"].to_string(index=False))
