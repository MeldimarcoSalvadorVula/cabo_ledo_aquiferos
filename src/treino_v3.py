# -*- coding: utf-8 -*-
"""treino_v3.py — Modelos novos v3: T5 (tipo aquífero), T3b–e (profundidades), SVM.

Importa treinar_tudo() do treino.py original e estende-o com:
  - T5: Classificação de tipo de aquífero (6 classes)
  - T3b: Nível freático (y_Depth_Water_Table_m)
  - T3c: Espessura do aquífero (base - topo)
  - T3d: Topo da argila (y_Depth_Clay_Top_m)
  - T3e: Topo do substrato (y_Depth_Substrate_Top_m)
  - SVM para todas as tarefas de classificação e regressão
  - Tabela comparacao_modelos.csv
"""
import logging
import warnings

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             mean_absolute_error, r2_score, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import construir_features, get_feature_lists

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

SEED = C.SEED


# ═══════════════════════════════════════════════════════════════
# Fábricas de modelos
# ═══════════════════════════════════════════════════════════════

def _criar_rf_clf(**kw):
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2,
        class_weight="balanced", random_state=SEED, n_jobs=1, **kw)

def _criar_xgb_clf(**kw):
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED, n_jobs=1, eval_metric="mlogloss", **kw)

def _criar_svm_clf(**kw):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                     random_state=SEED, class_weight="balanced", **kw))
    ])

def _criar_xgb_reg(**kw):
    return XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.9, random_state=SEED, n_jobs=1, **kw)

def _criar_rf_reg(**kw):
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2,
        random_state=SEED, n_jobs=1, **kw)

def _criar_svm_reg(**kw):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=10, gamma="scale", **kw))
    ])


# ═══════════════════════════════════════════════════════════════
# Treino completo v3
# ═══════════════════════════════════════════════════════════════

def treinar_tudo():
    """Treina todos os modelos (T1–T5, T3a–e) e grava em modelos/.

    Retorna dict com: modelos, label_encoders, splits, feature_lists,
    metricas (DataFrame), dados.
    """
    logger.info("═══ INÍCIO DO TREINO v3 ═══")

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

    modelos = {}
    label_encoders = {}
    metricas = []
    info_modelos = {"modelos": {}, "seed": SEED, "test_size": C.TEST_SIZE, "versao": "3.0"}

    # ────────────────────────────────────────
    # T1: Classificação de camadas (7 classes)
    # ────────────────────────────────────────
    logger.info("── T1: Classificação de camadas ──")
    le_cam = LabelEncoder().fit(C_all["y_Layer_Class"])
    label_encoders["camada"] = le_cam

    feats_t1 = fl["camadas_base"]  # ctx0

    for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf), ("svm", _criar_svm_clf)]:
        nome = f"T1_{kind}_ctx0"
        logger.info("  Treino %s (%d features)", nome, len(feats_t1))
        m = criar_fn()
        m.fit(C_tr[feats_t1].values, le_cam.transform(C_tr["y_Layer_Class"]))
        p = m.predict(C_te[feats_t1].values)
        y_te = le_cam.transform(C_te["y_Layer_Class"])

        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)

        metricas.append({
            "tarefa": "T1_camada", "modelo": nome,
            "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "kappa": round(kappa, 4), "features": len(feats_t1), "contexto": False
        })
        modelos[nome] = m
        logger.info("    acc=%.4f f1m=%.4f kappa=%.4f", acc, f1m, kappa)

    # Também treinar ctx1 para RF e XGB (para comparação)
    feats_t1_ctx1 = fl["camadas_base"] + fl["contexto"]
    for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
        nome = f"T1_{kind}_ctx1"
        m = criar_fn()
        m.fit(C_tr[feats_t1_ctx1].values, le_cam.transform(C_tr["y_Layer_Class"]))
        p = m.predict(C_te[feats_t1_ctx1].values)
        y_te = le_cam.transform(C_te["y_Layer_Class"])
        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)
        metricas.append({
            "tarefa": "T1_camada", "modelo": nome,
            "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "kappa": round(kappa, 4), "features": len(feats_t1_ctx1), "contexto": True
        })
        modelos[nome] = m

    # Calibrar T1 RF ctx0
    best_t1 = modelos["T1_rf_ctx0"]
    try:
        cal_t1 = CalibratedClassifierCV(best_t1, cv=5, method="isotonic")
        cal_t1.fit(C_tr[feats_t1].values, le_cam.transform(C_tr["y_Layer_Class"]))
        modelos["T1_rf_ctx0_cal"] = cal_t1
    except Exception as e:
        logger.warning("  Calibração T1 falhou: %s", e)

    # ────────────────────────────────────────
    # T2: Potencial hidrogeológico (3 classes)
    # ────────────────────────────────────────
    logger.info("── T2: Potencial hidrogeológico ──")
    le_pot = LabelEncoder().fit(S_all["y_Potencial"])
    label_encoders["potencial"] = le_pot

    feats_t2 = fl["sev_base"]

    for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf), ("svm", _criar_svm_clf)]:
        nome = f"T2_{kind}_ctx0"
        logger.info("  Treino %s (%d features)", nome, len(feats_t2))
        m = criar_fn()
        y_tr = le_pot.transform(S_tr["y_Potencial"])
        y_te = le_pot.transform(S_te["y_Potencial"])
        m.fit(S_tr[feats_t2].values, y_tr)
        p = m.predict(S_te[feats_t2].values)

        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)
        # Erro grave
        real_names = le_pot.inverse_transform(y_te)
        pred_names = le_pot.inverse_transform(p)
        ord_map = C.ORD_POTENCIAL
        dist_ord = np.abs(
            np.array([ord_map[r] for r in real_names]) -
            np.array([ord_map[pp] for pp in pred_names]))
        erro_grave = float(np.mean(dist_ord == 2))

        metricas.append({
            "tarefa": "T2_potencial", "modelo": nome,
            "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "kappa": round(kappa, 4), "erro_grave": round(erro_grave, 4),
            "features": len(feats_t2), "contexto": False
        })
        modelos[nome] = m
        logger.info("    acc=%.4f f1m=%.4f kappa=%.4f", acc, f1m, kappa)

    # ctx1 para RF e XGB
    feats_t2_ctx1 = fl["sev_base"] + fl["contexto"]
    for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf)]:
        nome = f"T2_{kind}_ctx1"
        m = criar_fn()
        m.fit(S_tr[feats_t2_ctx1].values, le_pot.transform(S_tr["y_Potencial"]))
        p = m.predict(S_te[feats_t2_ctx1].values)
        y_te = le_pot.transform(S_te["y_Potencial"])
        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)
        metricas.append({
            "tarefa": "T2_potencial", "modelo": nome,
            "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "kappa": round(kappa, 4), "features": len(feats_t2_ctx1), "contexto": True
        })
        modelos[nome] = m

    # Calibrar T2 RF ctx0
    best_t2 = modelos["T2_rf_ctx0"]
    try:
        cal_t2 = CalibratedClassifierCV(best_t2, cv=5, method="isotonic")
        cal_t2.fit(S_tr[feats_t2].values, le_pot.transform(S_tr["y_Potencial"]))
        modelos["T2_rf_ctx0_cal"] = cal_t2
    except Exception as e:
        logger.warning("  Calibração T2 falhou: %s", e)

    # ────────────────────────────────────────
    # T5: Tipo de aquífero (6 classes, N3)
    # ────────────────────────────────────────
    logger.info("── T5: Tipo de aquífero (N3) ──")
    le_tipo = LabelEncoder().fit(C.CLASSES_TIPO_AQUIFERO)
    label_encoders["tipo_aquifero"] = le_tipo

    for kind, criar_fn in [("rf", _criar_rf_clf), ("xgb", _criar_xgb_clf), ("svm", _criar_svm_clf)]:
        nome = f"T5_{kind}"
        logger.info("  Treino %s", nome)
        m = criar_fn()
        y_tr = le_tipo.transform(S_tr["y_Aquifer_Type"])
        y_te = le_tipo.transform(S_te["y_Aquifer_Type"])
        m.fit(S_tr[feats_t2].values, y_tr)
        p = m.predict(S_te[feats_t2].values)

        acc = accuracy_score(y_te, p)
        f1m = f1_score(y_te, p, average="macro")
        kappa = cohen_kappa_score(y_te, p)

        # Confusion matrix
        cm = confusion_matrix(y_te, p)
        cm_df = pd.DataFrame(cm, index=le_tipo.classes_, columns=le_tipo.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / f"cm_T5_{kind}.csv")

        metricas.append({
            "tarefa": "T5_tipo_aquifero", "modelo": nome,
            "accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "kappa": round(kappa, 4), "features": len(feats_t2)
        })
        modelos[nome] = m
        logger.info("    acc=%.4f f1m=%.4f kappa=%.4f", acc, f1m, kappa)

    # Baseline T5 (classe mais frequente)
    from collections import Counter
    most_common = Counter(S_tr["y_Aquifer_Type"]).most_common(1)[0][0]
    y_te_t5 = le_tipo.transform(S_te["y_Aquifer_Type"])
    baseline_pred = np.full(len(y_te_t5), le_tipo.transform([most_common])[0])
    metricas.append({
        "tarefa": "T5_tipo_aquifero", "modelo": "T5_baseline",
        "accuracy": round(accuracy_score(y_te_t5, baseline_pred), 4),
        "f1_macro": round(f1_score(y_te_t5, baseline_pred, average="macro"), 4),
        "kappa": 0.0
    })

    # ────────────────────────────────────────
    # T3a: Profundidade do aquífero (original)
    # ────────────────────────────────────────
    logger.info("── T3a: Profundidade do aquífero ──")
    S_aq = S_all[S_all["y_Has_Aquifer"] == 1].copy()
    S_aq_tr = S_aq[S_aq.SEV_ID.isin(tr_ids)]
    S_aq_te = S_aq[S_aq.SEV_ID.isin(te_ids)]

    feats_t3 = fl["sev_base"] + fl["contexto"]

    # Directo XGBoost
    reg_xgb = _criar_xgb_reg()
    reg_xgb.fit(S_aq_tr[feats_t3].values, S_aq_tr["y_Depth_To_Aquifer_Top_m"])
    p_depth = reg_xgb.predict(S_aq_te[feats_t3].values)
    y_depth = S_aq_te["y_Depth_To_Aquifer_Top_m"].values

    mae_dir = mean_absolute_error(y_depth, p_depth)
    r2_dir = r2_score(y_depth, p_depth)
    w3_dir = float(np.mean(np.abs(y_depth - p_depth) <= 3))
    w20p_dir = float(np.mean(np.where(y_depth > 0,
                     np.abs(y_depth - p_depth) / y_depth <= 0.20, True)))

    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_direto_xgb",
        "MAE_m": round(mae_dir, 3), "R2": round(r2_dir, 4),
        "within_3m": round(w3_dir, 4), "within_20pct": round(w20p_dir, 4)
    })
    modelos["T3_xgb"] = reg_xgb
    logger.info("    MAE=%.3f R²=%.4f within3m=%.4f", mae_dir, r2_dir, w3_dir)

    # Duas Etapas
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

    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_duas_etapas",
        "MAE_m": round(mae_2e, 3), "R2": round(r2_2e, 4),
        "within_3m": round(w3_2e, 4)
    })
    logger.info("    2-etapas: MAE=%.3f R²=%.4f within3m=%.4f", mae_2e, r2_2e, w3_2e)

    # Baseline (média)
    media_treino = S_aq_tr["y_Depth_To_Aquifer_Top_m"].mean()
    mae_media = mean_absolute_error(y_depth, np.full(len(y_depth), media_treino))
    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_media_simples",
        "MAE_m": round(mae_media, 3)
    })

    # SVM para T3a
    svm_reg = _criar_svm_reg()
    svm_reg.fit(S_aq_tr[feats_t3].values, S_aq_tr["y_Depth_To_Aquifer_Top_m"])
    p_svm = svm_reg.predict(S_aq_te[feats_t3].values)
    mae_svm = mean_absolute_error(y_depth, p_svm)
    r2_svm = r2_score(y_depth, p_svm)
    w3_svm = float(np.mean(np.abs(y_depth - p_svm) <= 3))
    metricas.append({
        "tarefa": "T3a_profundidade", "modelo": "T3a_svm",
        "MAE_m": round(mae_svm, 3), "R2": round(r2_svm, 4),
        "within_3m": round(w3_svm, 4)
    })
    modelos["T3a_svm"] = svm_reg

    # ────────────────────────────────────────
    # T3b–e: Novas profundidades (N4)
    # ────────────────────────────────────────
    # Preparar espessura do aquífero (T3c)
    S_all_ext = S_all.copy()
    if "y_Depth_Aquifer_Base_m" in S_all.columns and "y_Depth_To_Aquifer_Top_m" in S_all.columns:
        mask_aq = S_all_ext["y_Depth_Aquifer_Base_m"].notna() & S_all_ext["y_Depth_To_Aquifer_Top_m"].notna()
        S_all_ext.loc[mask_aq, "_espessura_aquifero"] = (
            S_all_ext.loc[mask_aq, "y_Depth_Aquifer_Base_m"] -
            S_all_ext.loc[mask_aq, "y_Depth_To_Aquifer_Top_m"])

    for task_key in ["T3b", "T3c", "T3d", "T3e"]:
        task = C.TAREFAS_PROFUNDIDADE[task_key]
        alvo = task["alvo"]
        logger.info("── %s: %s ──", task_key, task["nome"])

        if alvo not in S_all_ext.columns:
            logger.warning("  Coluna %s não encontrada — ignorada", alvo)
            continue

        # Filtrar dados válidos
        if task["filtro"] == "has_aquifer":
            S_task = S_all_ext[S_all_ext["y_Has_Aquifer"] == 1].copy()
        else:  # notna
            S_task = S_all_ext.copy()
        S_task = S_task[S_task[alvo].notna()]

        S_task_tr = S_task[S_task.SEV_ID.isin(tr_ids)]
        S_task_te = S_task[S_task.SEV_ID.isin(te_ids)]

        if len(S_task_te) < 5:
            logger.warning("  %s: apenas %d amostras de teste — ignorada", task_key, len(S_task_te))
            continue

        y_true = S_task_te[alvo].values
        feats_task = fl["sev_base"]  # sem contexto para novos

        for kind, criar_fn in [("xgb", _criar_xgb_reg), ("rf", _criar_rf_reg), ("svm", _criar_svm_reg)]:
            nome = f"{task_key}_{kind}"
            logger.info("  %s (%d treino, %d teste)", nome, len(S_task_tr), len(S_task_te))
            m = criar_fn()
            m.fit(S_task_tr[feats_task].values, S_task_tr[alvo].values)
            pred = m.predict(S_task_te[feats_task].values)

            mae = mean_absolute_error(y_true, pred)
            r2 = r2_score(y_true, pred)
            w3 = float(np.mean(np.abs(y_true - pred) <= 3))
            w20p = float(np.mean(np.where(np.abs(y_true) > 0.1,
                         np.abs(y_true - pred) / np.abs(y_true) <= 0.20, True)))

            metricas.append({
                "tarefa": f"{task_key}_{task['nome']}", "modelo": nome,
                "MAE_m": round(mae, 3), "R2": round(r2, 4),
                "within_3m": round(w3, 4), "within_20pct": round(w20p, 4),
                "n_treino": len(S_task_tr), "n_teste": len(S_task_te)
            })
            modelos[nome] = m
            logger.info("    MAE=%.3f R²=%.4f within3m=%.4f", mae, r2, w3)

        # Baseline
        media = S_task_tr[alvo].mean()
        mae_bl = mean_absolute_error(y_true, np.full(len(y_true), media))
        metricas.append({
            "tarefa": f"{task_key}_{task['nome']}", "modelo": f"{task_key}_baseline",
            "MAE_m": round(mae_bl, 3)
        })

    # ────────────────────────────────────────
    # T4: Salinidade (SDT regressão)
    # ────────────────────────────────────────
    logger.info("── T4: Salinidade (SDT) ──")
    C_sat = C_all[C_all["y_Water_Class"] != "nao_aplicavel"].copy()
    C_sat_tr = C_sat[C_sat.SEV_ID.isin(tr_ids)]
    C_sat_te = C_sat[C_sat.SEV_ID.isin(te_ids)]
    feats_t4 = fl["camadas_base"] + fl["contexto"]

    for kind, criar_fn in [("rf", _criar_rf_reg), ("xgb", _criar_xgb_reg), ("svm", _criar_svm_reg)]:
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
    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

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
        "classes_tipo_aquifero": list(le_tipo.classes_),
    }
    import json
    with open(C.DIR_MODELOS / "modelo_info.json", "w", encoding="utf-8") as f:
        json.dump(info_modelos, f, indent=2, ensure_ascii=False)

    # Gravar métricas
    df_metricas = pd.DataFrame(metricas)
    df_metricas.to_csv(C.DIR_RESULTADOS / "metricas.csv", index=False)
    logger.info("Métricas gravadas: %d linhas", len(df_metricas))

    # ── Comparação de modelos (N6) ──
    logger.info("── Tabela comparacao_modelos.csv ──")
    df_metricas.to_csv(C.COMPARACAO_MODELOS, index=False)

    logger.info("═══ TREINO v3 CONCLUÍDO ═══")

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
