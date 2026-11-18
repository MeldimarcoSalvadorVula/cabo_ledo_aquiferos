# -*- coding: utf-8 -*-
"""treino.py — Treino dos 4 modelos de ML (T1–T4).

T1: Classificação de camadas (7 classes)
T2: Potencial hidrogeológico (3 classes)
T3: Profundidade do topo do aquífero (regressão)
T4: Salinidade — SDT (regressão)
"""
import json
import logging
import warnings

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import construir_features, get_feature_lists, preparar_X_y

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

SEED = C.SEED


# ═══════════════════════════════════════════════════════════════
# Fábricas de modelos
# ═══════════════════════════════════════════════════════════════

def _criar_rf_clf(**kw):
    """Random Forest para classificação."""
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2,
        class_weight="balanced", random_state=SEED, n_jobs=1, **kw
    )

def _criar_xgb_clf(**kw):
    """XGBoost para classificação."""
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED, n_jobs=1, eval_metric="mlogloss", **kw
    )

def _criar_xgb_reg(**kw):
    """XGBoost para regressão."""
    return XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.9, random_state=SEED, n_jobs=1, **kw
    )

def _criar_rf_reg(**kw):
    """Random Forest para regressão."""
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2,
        random_state=SEED, n_jobs=1, **kw
    )


# ═══════════════════════════════════════════════════════════════
# Treino completo
# ═══════════════════════════════════════════════════════════════

def treinar_tudo():
    """Treina todos os modelos e grava em modelos/.

    Retorna
    -------
    dict com chaves: modelos, label_encoders, splits, feature_lists, metricas_treino
    """
    logger.info("═══ INÍCIO DO TREINO ═══")

    # Carregar dados
    C_all, S_all = construir_features()
    fl = get_feature_lists()

    # Divisão treino/teste ao nível da SEV
    ids_sev = S_all["SEV_ID"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=SEED)
    tr_i, te_i = next(gss.split(ids_sev, groups=ids_sev))
    tr_ids = set(ids_sev[tr_i])
    te_ids = set(ids_sev[te_i])

    C_tr = C_all[C_all.SEV_ID.isin(tr_ids)].copy()
    C_te = C_all[C_all.SEV_ID.isin(te_ids)].copy()
    S_tr = S_all[S_all.SEV_ID.isin(tr_ids)].copy()
    S_te = S_all[S_all.SEV_ID.isin(te_ids)].copy()

    logger.info("Divisão: treino=%d SEVs, teste=%d SEVs", len(tr_ids), len(te_ids))
    logger.info("Camadas: treino=%d, teste=%d", len(C_tr), len(C_te))
    logger.info("SEVs: treino=%d, teste=%d", len(S_tr), len(S_te))

    modelos = {}
    label_encoders = {}
    metricas = []
    info_modelos = {"modelos": {}, "seed": SEED, "test_size": C.TEST_SIZE}

    # ────────────────────────────────────────
    # T1: Classificação de camadas (7 classes)
    # ────────────────────────────────────────
    logger.info("── T1: Classificação de camadas ──")
    le_cam = LabelEncoder().fit(C_all["y_Layer_Class"])
    label_encoders["camada"] = le_cam

    for ctx in [False, True]:
        feats = fl["camadas_base"] + (fl["contexto"] if ctx else [])
        ctx_str = f"ctx{int(ctx)}"

        X_tr = C_tr[feats].values
        y_tr = le_cam.transform(C_tr["y_Layer_Class"])
        X_te = C_te[feats].values
        y_te = le_cam.transform(C_te["y_Layer_Class"])

        for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
            nome = f"T1_{kind}_{ctx_str}"
            logger.info("  Treino %s (%d features)", nome, len(feats))

            m = criar_fn()
            m.fit(X_tr, y_tr)
            p = m.predict(X_te)

            acc = accuracy_score(y_te, p)
            f1m = f1_score(y_te, p, average="macro")
            kappa = cohen_kappa_score(y_te, p)

            metricas.append({
                "tarefa": "T1_camada", "modelo": nome,
                "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
                "kappa": round(kappa, 4), "features": len(feats),
                "contexto": ctx
            })
            modelos[nome] = m
            logger.info("    acc=%.4f f1m=%.4f kappa=%.4f", acc, f1m, kappa)

    # Calibrar o melhor modelo T1 (XGB com contexto)
    best_t1_name = "T1_xgb_ctx1"
    best_t1 = modelos[best_t1_name]
    feats_t1 = fl["camadas_base"] + fl["contexto"]
    try:
        cal_t1 = CalibratedClassifierCV(best_t1, cv=5, method="isotonic")
        cal_t1.fit(C_tr[feats_t1].values, le_cam.transform(C_tr["y_Layer_Class"]))
        modelos["T1_xgb_ctx1_cal"] = cal_t1
        logger.info("  T1 calibrado com sucesso")
    except Exception as e:
        logger.warning("  Calibração T1 falhou: %s", e)

    # ────────────────────────────────────────
    # T2: Potencial hidrogeológico (3 classes)
    # ────────────────────────────────────────
    logger.info("── T2: Potencial hidrogeológico ──")
    le_pot = LabelEncoder().fit(S_all["y_Potencial"])
    label_encoders["potencial"] = le_pot

    for ctx in [False, True]:
        feats = fl["sev_base"] + (fl["contexto"] if ctx else [])
        ctx_str = f"ctx{int(ctx)}"

        X_tr = S_tr[feats].values
        y_tr = le_pot.transform(S_tr["y_Potencial"])
        X_te = S_te[feats].values
        y_te = le_pot.transform(S_te["y_Potencial"])

        for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
            nome = f"T2_{kind}_{ctx_str}"
            logger.info("  Treino %s (%d features)", nome, len(feats))

            m = criar_fn()
            m.fit(X_tr, y_tr)
            p = m.predict(X_te)

            acc = accuracy_score(y_te, p)
            f1m = f1_score(y_te, p, average="macro")
            kappa = cohen_kappa_score(y_te, p)
            # Erro grave: baixo↔alto (distância ordinal = 2)
            # LabelEncoder ordena alfabeticamente (alto=0,baixo=1,medio=2)
            # mas a ordem real é baixo=0 < medio=1 < alto=2
            real_names = le_pot.inverse_transform(y_te)
            pred_names = le_pot.inverse_transform(p)
            ord_map = C.ORD_POTENCIAL
            dist_ord = np.abs(
                np.array([ord_map[r] for r in real_names]) -
                np.array([ord_map[pp] for pp in pred_names])
            )
            erro_grave = float(np.mean(dist_ord == 2))

            metricas.append({
                "tarefa": "T2_potencial", "modelo": nome,
                "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
                "kappa": round(kappa, 4), "erro_grave": round(erro_grave, 4),
                "features": len(feats), "contexto": ctx
            })
            modelos[nome] = m
            logger.info("    acc=%.4f f1m=%.4f kappa=%.4f erro_grave=%.4f",
                        acc, f1m, kappa, erro_grave)

    # Calibrar T2
    best_t2_name = "T2_rf_ctx1"
    best_t2 = modelos[best_t2_name]
    feats_t2 = fl["sev_base"] + fl["contexto"]
    try:
        cal_t2 = CalibratedClassifierCV(best_t2, cv=5, method="isotonic")
        cal_t2.fit(S_tr[feats_t2].values, le_pot.transform(S_tr["y_Potencial"]))
        modelos["T2_rf_ctx1_cal"] = cal_t2
        logger.info("  T2 calibrado com sucesso")
    except Exception as e:
        logger.warning("  Calibração T2 falhou: %s", e)

    # ────────────────────────────────────────
    # T3: Profundidade do aquífero (regressão)
    # ────────────────────────────────────────
    logger.info("── T3: Profundidade do aquífero ──")
    S_aq = S_all[S_all["y_Has_Aquifer"] == 1].copy()
    S_aq_tr = S_aq[S_aq.SEV_ID.isin(tr_ids)]
    S_aq_te = S_aq[S_aq.SEV_ID.isin(te_ids)]

    feats_t3 = fl["sev_base"] + fl["contexto"]

    # T3a: XGBoost directo
    logger.info("  T3a: XGBoost directo")
    reg_xgb = _criar_xgb_reg()
    reg_xgb.fit(S_aq_tr[feats_t3].values, S_aq_tr["y_Depth_To_Aquifer_Top_m"])
    p_depth = reg_xgb.predict(S_aq_te[feats_t3].values)
    y_depth = S_aq_te["y_Depth_To_Aquifer_Top_m"].values

    mae_dir = mean_absolute_error(y_depth, p_depth)
    r2_dir = r2_score(y_depth, p_depth)
    w3_dir = float(np.mean(np.abs(y_depth - p_depth) <= 3))

    metricas.append({
        "tarefa": "T3_profundidade", "modelo": "T3_direto_xgb",
        "MAE_m": round(mae_dir, 3), "R2": round(r2_dir, 4),
        "within_3m": round(w3_dir, 4)
    })
    modelos["T3_xgb"] = reg_xgb
    logger.info("    MAE=%.3f R²=%.4f within3m=%.4f", mae_dir, r2_dir, w3_dir)

    # T3b: Duas Etapas
    logger.info("  T3b: Duas Etapas")
    fc = fl["camadas_base"] + fl["contexto"]
    C_aq_te = C_te[C_te.SEV_ID.isin(S_aq_te.SEV_ID)].copy()

    clf_cand = _criar_xgb_clf()
    clf_cand.fit(C_tr[fc].values, C_tr["y_Is_Candidate"].values)
    modelos["T3_clf_candidata"] = clf_cand

    C_aq_te["p_cand"] = clf_cand.predict_proba(C_aq_te[fc].values)[:, 1]
    best_idx = C_aq_te.groupby("SEV_ID")["p_cand"].idxmax()
    best_layers = C_aq_te.loc[best_idx]

    pred_2e = best_layers.set_index("SEV_ID")["Layer_Top_Depth_m"].reindex(
        S_aq_te["SEV_ID"]).values
    mae_2e = mean_absolute_error(y_depth, pred_2e)
    r2_2e = r2_score(y_depth, pred_2e)
    w3_2e = float(np.mean(np.abs(y_depth - pred_2e) <= 3))

    best_layer_pred = best_layers.set_index("SEV_ID")["Layer_Index"].reindex(
        S_aq_te["SEV_ID"]).values
    camada_certa = float(np.mean(
        best_layer_pred == S_aq_te["y_Best_Layer_Index"].values))

    metricas.append({
        "tarefa": "T3_profundidade", "modelo": "T3_duas_etapas",
        "MAE_m": round(mae_2e, 3), "R2": round(r2_2e, 4),
        "within_3m": round(w3_2e, 4), "camada_certa": round(camada_certa, 4)
    })
    logger.info("    MAE=%.3f R²=%.4f within3m=%.4f camada_certa=%.4f",
                mae_2e, r2_2e, w3_2e, camada_certa)

    # T3c: Baseline (média simples)
    media_treino = S_aq_tr["y_Depth_To_Aquifer_Top_m"].mean()
    mae_media = mean_absolute_error(y_depth, np.full(len(y_depth), media_treino))
    metricas.append({
        "tarefa": "T3_profundidade", "modelo": "T3_media_simples",
        "MAE_m": round(mae_media, 3)
    })
    logger.info("    Baseline média: MAE=%.3f", mae_media)

    # ────────────────────────────────────────
    # T4: Salinidade (SDT regressão)
    # ────────────────────────────────────────
    logger.info("── T4: Salinidade (SDT) ──")
    C_sat = C_all[C_all["y_Water_Class"] != "nao_aplicavel"].copy()
    C_sat_tr = C_sat[C_sat.SEV_ID.isin(tr_ids)]
    C_sat_te = C_sat[C_sat.SEV_ID.isin(te_ids)]

    feats_t4 = fl["camadas_base"] + fl["contexto"]

    for kind, criar_fn in [("rf", _criar_rf_reg), ("xgb", _criar_xgb_reg)]:
        nome = f"T4_{kind}"
        logger.info("  Treino %s", nome)
        m = criar_fn()
        m.fit(C_sat_tr[feats_t4].values, C_sat_tr["y_SDT_mg_L"].values)
        p = m.predict(C_sat_te[feats_t4].values)
        y_sdt = C_sat_te["y_SDT_mg_L"].values
        mae = mean_absolute_error(y_sdt, p)
        r2 = r2_score(y_sdt, p)
        metricas.append({
            "tarefa": "T4_salinidade", "modelo": nome,
            "MAE_SDT": round(mae, 1), "R2": round(r2, 4)
        })
        modelos[nome] = m
        logger.info("    MAE=%.1f mg/L R²=%.4f", mae, r2)

    # ═══════════════════════════════════════════════════════════════
    # Gravar modelos
    # ═══════════════════════════════════════════════════════════════
    logger.info("── Gravando modelos ──")
    C.DIR_MODELOS.mkdir(parents=True, exist_ok=True)

    for nome, modelo in modelos.items():
        fpath = C.DIR_MODELOS / f"{nome}.joblib"
        joblib.dump(modelo, fpath)
        info_modelos["modelos"][nome] = {"ficheiro": f"{nome}.joblib"}

    joblib.dump(label_encoders, C.DIR_MODELOS / "label_encoders.joblib")

    info_modelos["features"] = {
        "T1_camadas_base": fl["camadas_base"],
        "T1_contexto": fl["contexto"],
        "T2_sev_base": fl["sev_base"],
        "classes_camada": list(le_cam.classes_),
        "classes_potencial": list(le_pot.classes_),
    }
    with open(C.DIR_MODELOS / "modelo_info.json", "w", encoding="utf-8") as f:
        json.dump(info_modelos, f, indent=2, ensure_ascii=False)

    # Gravar métricas
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df_metricas = pd.DataFrame(metricas)
    df_metricas.to_csv(C.DIR_RESULTADOS / "metricas.csv", index=False)
    logger.info("Métricas gravadas em resultados/metricas.csv")

    logger.info("═══ TREINO CONCLUÍDO ═══")

    return {
        "modelos": modelos,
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
        }
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    resultado = treinar_tudo()
    print("\nMétricas:")
    print(resultado["metricas"].to_string(index=False))
