# -*- coding: utf-8 -*-
"""src/nova_abordagem_ml.py — Motor ML SIG 30 m para a Nova Abordagem (Modelos A, B e C).

Implementa de forma unificada e reprodutível os três modelos comparativos
definidos em Nova_Abordagem/ sobre píxeis de 30 m × 30 m (900 m² = 0,09 ha):
  - Modelo A — Estrutural: dist_falhas_30m + litologia_30m (one-hot)
  - Modelo B — Hidrogeomorfológico: elev_dem_30m, declive_30m, twi_30m, ndwi_30m
  - Modelo C — Integrado: junção das variáveis estruturais e hidrogeomorfológicas

Algoritmos por modelo:
  - Random Forest (n_estimators=200, random_state=42)
  - XGBoost (n_estimators=200, learning_rate=0.05, random_state=42)
  - Regressão Logística Multinomial (max_iter=1000, random_state=42;
    referida como 'MaxEnt' nos notebooks exploratórios)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from xgboost import XGBClassifier

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.geoespacial import carregar_area_estudo, ponto_na_area, utm_para_wgs84

DATASET_PIXEIS_PATH = ROOT / "Nova_Abordagem" / "dataset_treino_ml_30m.csv"
AUDITORIA_CACHE_PATH = ROOT / "Nova_Abordagem" / "cache_auditoria_30m.json"

RESOLUCAO_M = 30
AREA_PIXEL_M2 = float(RESOLUCAO_M * RESOLUCAO_M)  # 900 m²
AREA_PIXEL_HA = AREA_PIXEL_M2 / 10_000.0          # 0.09 ha
AREA_PIXEL_KM2 = AREA_PIXEL_M2 / 1_000_000.0      # 0.0009 km²

CLASSE_MAP = {0: "baixo", 1: "medio", 2: "alto"}
CLASSE_NOME_PT = {0: "Baixo", 1: "Médio", 2: "Alto"}
CLASSE_INV = {"baixo": 0, "medio": 1, "alto": 2}

MODELOS_INFO = {
    "integrado": {
        "codigo": "Modelo C",
        "nome": "Modelo C — Integrado",
        "nome_curto": "Integrado",
        "hipotese": "Sinergia Estrutural + Hidrogeomorfológica",
        "descricao": "Combina condicionantes estruturais/litológicas (distância a falhas e litologia) com atributos hidrogeomorfológicos (DEM, declive, TWI e NDWI).",
    },
    "hidrogeomorfologico": {
        "codigo": "Modelo B",
        "nome": "Modelo B — Hidrogeomorfológico",
        "nome_curto": "Hidrogeomorfológico",
        "hipotese": "H1: Controlo hidrogeomorfológico e de drenagem",
        "descricao": "Avalia exclusivamente o controlo topográfico e hídrico superficial: elevação (DEM), declive, índice topográfico de humidade (TWI) e índice de água (NDWI).",
    },
    "estrutural": {
        "codigo": "Modelo A",
        "nome": "Modelo A — Estrutural",
        "nome_curto": "Estrutural",
        "hipotese": "H0: Controlo estrutural e litológico",
        "descricao": "Avalia exclusivamente a influência da fracturação tectónica (distância a falhas) e das unidades litológicas (litologia_30m).",
    },
}

ALGORITMOS_INFO = {
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "logreg": "Reg. Logística (ref. MaxEnt)",
}

VARIAVEIS_SIG_META = {
    "elev_dem_30m": {
        "nome": "Altitude (DEM 30 m)",
        "unidade": "m",
        "grupo": "Hidrogeomorfológico",
        "papel": "Controla o gradiente hidráulico regional, áreas de recarga (cotas altas) vs. descarga/acumulação (cotas baixas).",
    },
    "declive_30m": {
        "nome": "Declive",
        "unidade": "°",
        "grupo": "Hidrogeomorfológico",
        "papel": "Condiciona o balanço entre escoamento superficial rápido e infiltração no solo/subsolo.",
    },
    "twi_30m": {
        "nome": "TWI (Índice Topográfico de Humidade)",
        "unidade": "adim.",
        "grupo": "Hidrogeomorfológico",
        "papel": "Quantifica a tendência de acumulação de água em função da área de contribuição e do declive local.",
    },
    "ndwi_30m": {
        "nome": "NDWI (Índice de Água por Diferença Normalizada)",
        "unidade": "[-1, +1]",
        "grupo": "Hidrogeomorfológico",
        "papel": "Detecta humidade superficial, vegetação húmida e corpos de água em imagens multiespectrais.",
    },
    "dist_falhas_30m": {
        "nome": "Distância a Falhas / Lineamentos",
        "unidade": "m",
        "grupo": "Estrutural",
        "papel": "Proxy de porosidade e permeabilidade secundária induzida por fracturação tectónica.",
    },
    "litologia_30m": {
        "nome": "Classe Litológica (30 m)",
        "unidade": "código",
        "grupo": "Estrutural",
        "papel": "Representa a capacidade intrínseca de armazenamento e transmissão das formações geológicas.",
    },
}

LITOLOGIA_LABELS = {
    0: "Lito 0 (Unidade 0)",
    1: "Lito 1 (Unidade 1)",
    2: "Lito 2 (Unidade 2)",
    3: "Lito 3 (Unidade 3)",
    4: "Lito 4 (Unidade 4)",
    5: "Lito 5 (Unidade 5)",
    6: "Lito 6 (Unidade 6)",
}

COLS_NUMERICAS_SIG = [
    "elev_dem_30m",
    "declive_30m",
    "twi_30m",
    "ndwi_30m",
    "dist_falhas_30m",
]
COLS_OBRIGATORIAS_SIG = COLS_NUMERICAS_SIG + ["litologia_30m"]


def _instanciar_estimador(algo_key: str, seed: int = 42):
    if algo_key == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=seed)
    if algo_key == "xgb":
        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=seed,
            eval_metric="mlogloss",
        )
    if algo_key == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ])
    raise ValueError(f"Algoritmo desconhecido: {algo_key}")


def _preparar_features(
    df: pd.DataFrame,
    lito_cols: list[str],
    incluir_elevacao: bool = True,
) -> dict[str, pd.DataFrame]:
    """Constrói matrizes de atributos X para os Modelos A, B e C com colunas alinhadas."""
    lito_dummies = pd.get_dummies(
        df["litologia_30m"].astype(float), prefix="lito", dtype=float
    )
    lito_dummies = lito_dummies.reindex(columns=lito_cols, fill_value=0.0)

    X_est = pd.concat([df[["dist_falhas_30m"]].astype(float), lito_dummies], axis=1)

    cols_hidro = ["elev_dem_30m", "declive_30m", "twi_30m", "ndwi_30m"]
    if not incluir_elevacao:
        cols_hidro = ["declive_30m", "twi_30m", "ndwi_30m"]
    X_hidro = df[cols_hidro].astype(float).copy()

    X_int = pd.concat([df[["dist_falhas_30m"] + cols_hidro].astype(float), lito_dummies], axis=1)
    return {
        "estrutural": X_est,
        "hidrogeomorfologico": X_hidro,
        "integrado": X_int,
    }


def carregar_dataset_pixeis(csv_path: Path | None = None) -> pd.DataFrame:
    """Lê o dataset de píxeis 30 m e enriquece com WGS84, área por píxel e polígono Cabo Ledo."""
    path = Path(csv_path) if csv_path is not None else DATASET_PIXEIS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset de píxeis não encontrado: {path}")

    df = pd.read_csv(path)
    df["Pixel_ID"] = df["id_ponto"].apply(lambda v: f"PX_{int(v):04d}")
    df["Classe"] = df["Classe"].astype(int)
    df["Classe_Real"] = df["Classe"].map(CLASSE_MAP)
    df["Classe_Real_PT"] = df["Classe"].map(CLASSE_NOME_PT)
    df["Litologia_Codigo"] = df["litologia_30m"].astype(int)
    df["Litologia_Label"] = df["Litologia_Codigo"].map(
        lambda v: LITOLOGIA_LABELS.get(v, f"Lito {v}")
    )
    df["Resolucao_m"] = RESOLUCAO_M
    df["Area_m2"] = AREA_PIXEL_M2
    df["Area_ha"] = AREA_PIXEL_HA

    lats, lons = zip(
        *[utm_para_wgs84(float(x), float(y), zona=33, hemisferio="S")
          for x, y in zip(df["x_32733"], df["y_32733"])]
    )
    df["Latitude"] = np.round(lats, 6)
    df["Longitude"] = np.round(lons, 6)

    area_info = carregar_area_estudo()
    if area_info.get("aneis_area"):
        df["Dentro_da_Area_Estudo"] = [
            int(ponto_na_area(la, lo, area_info))
            for la, lo in zip(df["Latitude"], df["Longitude"])
        ]
    else:
        df["Dentro_da_Area_Estudo"] = 1

    # Blocos espaciais em 4 quadrantes (Q1..Q4) definidos pelas medianas UTM
    xm = float(df["x_32733"].median())
    ym = float(df["y_32733"].median())
    quad_idx = (df["x_32733"] >= xm).astype(int) * 2 + (df["y_32733"] >= ym).astype(int) + 1
    df["Bloco_Espacial"] = quad_idx.map(lambda q: f"Q{int(q)}")
    return df


def _avaliar_modelo(
    modelo,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_names: list[str],
    algo_key: str,
    seed: int = 42,
) -> dict[str, Any]:
    y_pred = np.asarray(modelo.predict(X_test), dtype=int)
    y_prob = np.asarray(modelo.predict_proba(X_test), dtype=float)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), cm_sum, out=np.zeros_like(cm, dtype=float), where=cm_sum > 0) * 100.0

    # Curvas ROC OvR por classe + macro interpolado
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    roc_classes: dict[int, dict[str, Any]] = {}
    mean_fpr = np.linspace(0.0, 1.0, 101)
    tprs = []
    for c_idx in (0, 1, 2):
        fpr, tpr, _ = roc_curve(y_bin[:, c_idx], y_prob[:, c_idx])
        roc_classes[c_idx] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }
        tprs.append(np.interp(mean_fpr, fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0

    # Importância nativa
    clf_inner = modelo.named_steps["clf"] if hasattr(modelo, "named_steps") else modelo
    if hasattr(clf_inner, "feature_importances_"):
        imp_nat = np.asarray(clf_inner.feature_importances_, dtype=float)
    elif hasattr(clf_inner, "coef_"):
        raw = np.mean(np.abs(clf_inner.coef_), axis=0)
        tot = float(raw.sum())
        imp_nat = raw / tot if tot > 0 else raw
    else:
        imp_nat = np.zeros(len(feature_names), dtype=float)

    # Importância por permutação no conjunto de teste (comparável entre algoritmos)
    perm = permutation_importance(
        modelo, X_test, y_test, n_repeats=5, random_state=seed, scoring="accuracy"
    )

    df_imp = pd.DataFrame({
        "variavel": feature_names,
        "importancia_nativa": imp_nat,
        "perm_mean": perm.importances_mean,
        "perm_std": perm.importances_std,
    }).sort_values("perm_mean", ascending=False).reset_index(drop=True)

    # Métricas por classe
    prec_c = precision_score(y_test, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    rec_c = recall_score(y_test, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1_c = f1_score(y_test, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    sup_c = cm.sum(axis=1)

    por_classe = [
        {
            "classe_id": c_idx,
            "classe": CLASSE_NOME_PT[c_idx],
            "precisao": float(prec_c[c_idx]),
            "recall": float(rec_c[c_idx]),
            "f1": float(f1_c[c_idx]),
            "suporte": int(sup_c[c_idx]),
            "auc_ovr": roc_classes[c_idx]["auc"],
        }
        for c_idx in (0, 1, 2)
    ]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precisao_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_test, y_pred)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "auc_ovr_macro": float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")),
    }

    return {
        "metricas": metrics,
        "cm": cm.tolist(),
        "cm_norm": np.round(cm_norm, 2).tolist(),
        "roc_classes": roc_classes,
        "roc_macro": {"fpr": mean_fpr.tolist(), "tpr": mean_tpr.tolist(), "auc": metrics["auc_ovr_macro"]},
        "importancia": df_imp,
        "por_classe": por_classe,
        "y_pred_test": y_pred,
        "y_prob_test": y_prob,
    }


def _executar_validacao_espacial(
    df: pd.DataFrame,
    X_dict: dict[str, pd.DataFrame],
    y: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    """Executa validação cruzada por 4 blocos espaciais (quadrantes UTM Q1..Q4)."""
    blocos = df["Bloco_Espacial"].values
    rows = []
    for mod_key in ("estrutural", "hidrogeomorfologico", "integrado"):
        X = X_dict[mod_key]
        for algo_key in ("xgb", "rf", "logreg"):
            accs, f1s, aucs = [], [], []
            por_bloco = []
            for blk in sorted(df["Bloco_Espacial"].unique()):
                te_mask = blocos == blk
                tr_mask = ~te_mask
                if len(np.unique(y[te_mask])) < 3 or len(np.unique(y[tr_mask])) < 3:
                    continue
                est = _instanciar_estimador(algo_key, seed=seed)
                est.fit(X.iloc[tr_mask], y[tr_mask])
                yp = est.predict(X.iloc[te_mask])
                ypr = est.predict_proba(X.iloc[te_mask])
                acc_b = float(accuracy_score(y[te_mask], yp))
                f1_b = float(f1_score(y[te_mask], yp, average="macro", zero_division=0))
                auc_b = float(roc_auc_score(y[te_mask], ypr, multi_class="ovr", average="macro"))
                accs.append(acc_b)
                f1s.append(f1_b)
                aucs.append(auc_b)
                por_bloco.append({"bloco": blk, "n": int(te_mask.sum()), "acc": acc_b, "auc": auc_b})
            if accs:
                rows.append({
                    "modelo_chave": mod_key,
                    "modelo_nome": MODELOS_INFO[mod_key]["nome_curto"],
                    "algo_chave": algo_key,
                    "algoritmo": ALGORITMOS_INFO[algo_key],
                    "spatial_acc_mean": float(np.mean(accs)),
                    "spatial_acc_std": float(np.std(accs)),
                    "spatial_f1_mean": float(np.mean(f1s)),
                    "spatial_auc_mean": float(np.mean(aucs)),
                    "n_blocos": len(accs),
                    "detalhe_blocos": por_bloco,
                })
    return pd.DataFrame(rows)


def _executar_sensibilidade_sem_elev(
    df: pd.DataFrame,
    lito_cols: list[str],
    idx_train: np.ndarray,
    idx_test: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    """Avalia Modelos B e C sem elev_dem_30m para verificar dependência altimétrica."""
    X_no_elev = _preparar_features(df, lito_cols=lito_cols, incluir_elevacao=False)
    rows = []
    for mod_key in ("hidrogeomorfologico", "integrado"):
        X = X_no_elev[mod_key]
        for algo_key in ("xgb", "rf", "logreg"):
            est = _instanciar_estimador(algo_key, seed=seed)
            est.fit(X.iloc[idx_train], y[idx_train])
            yp = est.predict(X.iloc[idx_test])
            ypr = est.predict_proba(X.iloc[idx_test])
            rows.append({
                "modelo_chave": mod_key,
                "modelo_nome": MODELOS_INFO[mod_key]["nome_curto"],
                "algo_chave": algo_key,
                "algoritmo": ALGORITMOS_INFO[algo_key],
                "acc_sem_elev": float(accuracy_score(y[idx_test], yp)),
                "f1_sem_elev": float(f1_score(y[idx_test], yp, average="macro", zero_division=0)),
                "auc_sem_elev": float(roc_auc_score(y[idx_test], ypr, multi_class="ovr", average="macro")),
            })
    return pd.DataFrame(rows)


def treinar_e_avaliar_nova_abordagem(
    csv_path: Path | None = None,
    seed: int = 42,
    forcar_auditoria: bool = False,
) -> dict[str, Any]:
    """Treina os Modelos A, B e C (RF, XGBoost, Reg. Logística) e gera o pacote completo."""
    df = carregar_dataset_pixeis(csv_path)
    y = df["Classe"].values

    indices = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=y
    )

    split_arr = np.array(["Treino"] * len(df), dtype=object)
    split_arr[idx_test] = "Teste"
    df["Split"] = split_arr

    # Categorias litológicas presentes no treino (evita vazamento de schema)
    lito_vals_treino = sorted(df.iloc[idx_train]["litologia_30m"].astype(float).unique().tolist())
    lito_cols = [f"lito_{v}" for v in lito_vals_treino]
    X_dict = _preparar_features(df, lito_cols=lito_cols, incluir_elevacao=True)

    modelos_treinados: dict[tuple[str, str], Any] = {}
    avaliacoes: dict[tuple[str, str], dict[str, Any]] = {}
    tabela_metricas: list[dict[str, Any]] = []

    for mod_key in ("estrutural", "hidrogeomorfologico", "integrado"):
        X = X_dict[mod_key]
        X_tr, X_te = X.iloc[idx_train], X.iloc[idx_test]
        y_tr, y_te = y[idx_train], y[idx_test]
        feat_names = list(X.columns)

        for algo_key in ("xgb", "rf", "logreg"):
            est = _instanciar_estimador(algo_key, seed=seed)
            est.fit(X_tr, y_tr)
            modelos_treinados[(mod_key, algo_key)] = est

            ev = _avaliar_modelo(est, X_te, y_te, feat_names, algo_key=algo_key, seed=seed)
            avaliacoes[(mod_key, algo_key)] = ev

            m = ev["metricas"]
            tabela_metricas.append({
                "modelo_chave": mod_key,
                "modelo_codigo": MODELOS_INFO[mod_key]["codigo"],
                "modelo_nome": MODELOS_INFO[mod_key]["nome"],
                "modelo_curto": MODELOS_INFO[mod_key]["nome_curto"],
                "algo_chave": algo_key,
                "algoritmo": ALGORITMOS_INFO[algo_key],
                "n_variaveis": len(feat_names),
                "n_treino": int(len(idx_train)),
                "n_teste": int(len(idx_test)),
                **m,
            })

            # Previsões por píxel (mantendo Split explícito para rastreabilidade)
            pred_all = np.asarray(est.predict(X), dtype=int)
            prob_all = np.asarray(est.predict_proba(X), dtype=float)
            conf_all = prob_all.max(axis=1)

            col_pref = f"{mod_key}_{algo_key}"
            df[f"pred_{col_pref}"] = pred_all
            df[f"pot_{col_pref}"] = [CLASSE_MAP[int(v)] for v in pred_all]
            df[f"conf_{col_pref}"] = np.round(conf_all, 4)
            df[f"prob_baixo_{col_pref}"] = np.round(prob_all[:, 0], 4)
            df[f"prob_medio_{col_pref}"] = np.round(prob_all[:, 1], 4)
            df[f"prob_alto_{col_pref}"] = np.round(prob_all[:, 2], 4)

    df_metricas = pd.DataFrame(tabela_metricas)

    # Auditoria espacial + sensibilidade ao DEM: lê cache JSON se disponível para arranque rápido
    usa_cache = (csv_path is None) and (not forcar_auditoria) and AUDITORIA_CACHE_PATH.exists()
    df_espacial, df_sem_elev = None, None
    if usa_cache:
        try:
            payload_aud = json.loads(AUDITORIA_CACHE_PATH.read_text(encoding="utf-8"))
            df_espacial = pd.DataFrame(payload_aud["validacao_espacial"])
            df_sem_elev = pd.DataFrame(payload_aud["sensibilidade_sem_elev"])
        except Exception:
            df_espacial, df_sem_elev = None, None

    if df_espacial is None or df_sem_elev is None:
        df_espacial = _executar_validacao_espacial(df, X_dict, y, seed=seed)
        df_sem_elev = _executar_sensibilidade_sem_elev(
            df, lito_cols=lito_cols, idx_train=idx_train, idx_test=idx_test, y=y, seed=seed
        )
        if csv_path is None:
            try:
                AUDITORIA_CACHE_PATH.write_text(
                    json.dumps({
                        "validacao_espacial": df_espacial.to_dict(orient="records"),
                        "sensibilidade_sem_elev": df_sem_elev.to_dict(orient="records"),
                    }, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    # Junta validação espacial e sensibilidade sem elevação na tabela comparativa
    df_comparacao = df_metricas.merge(
        df_espacial[["modelo_chave", "algo_chave", "spatial_acc_mean", "spatial_acc_std", "spatial_f1_mean", "spatial_auc_mean"]],
        on=["modelo_chave", "algo_chave"],
        how="left",
    ).merge(
        df_sem_elev[["modelo_chave", "algo_chave", "acc_sem_elev", "f1_sem_elev", "auc_sem_elev"]],
        on=["modelo_chave", "algo_chave"],
        how="left",
    )

    return {
        "df_pixeis": df,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "lito_cols": lito_cols,
        "feature_names": {k: list(v.columns) for k, v in X_dict.items()},
        "modelos": modelos_treinados,
        "avaliacoes": avaliacoes,
        "metricas": df_comparacao,
        "validacao_espacial": df_espacial,
        "sensibilidade_sem_elev": df_sem_elev,
    }


def seleccionar_visao_modelo(
    df_pixeis: pd.DataFrame,
    mod_key: str,
    algo_key: str,
) -> pd.DataFrame:
    """Projecta nas colunas canónicas (Potencial, Confianca, Probabilidades) o modelo e algoritmo activos."""
    df = df_pixeis.copy()
    col_pref = f"{mod_key}_{algo_key}"
    df["Classe_Prevista"] = df[f"pred_{col_pref}"].astype(int)
    df["Potencial"] = df[f"pot_{col_pref}"]
    df["Potencial_PT"] = df["Classe_Prevista"].map(CLASSE_NOME_PT)
    df["Potencial_Observado"] = df["Classe_Real"]
    df["Confianca"] = df[f"conf_{col_pref}"].astype(float)
    df["Prob_Baixo"] = df[f"prob_baixo_{col_pref}"].astype(float)
    df["Prob_Medio"] = df[f"prob_medio_{col_pref}"].astype(float)
    df["Prob_Alto"] = df[f"prob_alto_{col_pref}"].astype(float)
    df["Acerto_Potencial"] = (df["Classe_Prevista"] == df["Classe"]).astype(int)
    df["Modelo_Activo"] = f"{MODELOS_INFO[mod_key]['nome_curto']} ({ALGORITMOS_INFO[algo_key]})"
    return df


def prever_lote_pixeis(
    df_in: pd.DataFrame,
    bundle: dict[str, Any],
    mod_key: str = "integrado",
    algo_key: str = "xgb",
) -> dict[str, Any]:
    """Aplica o modelo seleccionado a uma nova grelha/tabela de píxeis 30 m carregada pelo utilizador."""
    df_work = df_in.copy()
    faltam = [c for c in COLS_OBRIGATORIAS_SIG if c not in df_work.columns]
    if faltam:
        return {
            "ok": False,
            "erro": f"Colunas SIG em falta no ficheiro carregado: {', '.join(faltam)}.",
        }

    for c in COLS_OBRIGATORIAS_SIG:
        df_work[c] = pd.to_numeric(df_work[c], errors="coerce")
    n_antes = len(df_work)
    df_work = df_work.dropna(subset=COLS_OBRIGATORIAS_SIG).copy()
    if df_work.empty:
        return {"ok": False, "erro": "Nenhum registo numérico válido após limpar valores nulos."}

    if "id_ponto" not in df_work.columns:
        df_work["id_ponto"] = np.arange(1, len(df_work) + 1)
    df_work["Pixel_ID"] = df_work["id_ponto"].apply(lambda v: f"UP_{int(v):05d}" if pd.notna(v) else "UP_00000")

    if "x_32733" in df_work.columns and "y_32733" in df_work.columns:
        df_work["x_32733"] = pd.to_numeric(df_work["x_32733"], errors="coerce")
        df_work["y_32733"] = pd.to_numeric(df_work["y_32733"], errors="coerce")
        valid_xy = df_work["x_32733"].notna() & df_work["y_32733"].notna()
        if valid_xy.any() and ("Latitude" not in df_work.columns or "Longitude" not in df_work.columns):
            lats, lons = [], []
            for ok_xy, xv, yv in zip(valid_xy, df_work["x_32733"], df_work["y_32733"]):
                if ok_xy:
                    la, lo = utm_para_wgs84(float(xv), float(yv), zona=33, hemisferio="S")
                    lats.append(round(la, 6))
                    lons.append(round(lo, 6))
                else:
                    lats.append(np.nan)
                    lons.append(np.nan)
            df_work["Latitude"] = lats
            df_work["Longitude"] = lons

    X_dict = _preparar_features(df_work, lito_cols=bundle["lito_cols"], incluir_elevacao=True)
    X_pred = X_dict[mod_key]
    est = bundle["modelos"][(mod_key, algo_key)]

    pred_c = np.asarray(est.predict(X_pred), dtype=int)
    prob_c = np.asarray(est.predict_proba(X_pred), dtype=float)

    df_work["Classe_Prevista"] = pred_c
    df_work["Potencial"] = [CLASSE_MAP[int(v)] for v in pred_c]
    df_work["Potencial_PT"] = [CLASSE_NOME_PT[int(v)] for v in pred_c]
    df_work["Confianca"] = np.round(prob_c.max(axis=1), 4)
    df_work["Prob_Baixo"] = np.round(prob_c[:, 0], 4)
    df_work["Prob_Medio"] = np.round(prob_c[:, 1], 4)
    df_work["Prob_Alto"] = np.round(prob_c[:, 2], 4)
    df_work["Area_ha"] = AREA_PIXEL_HA
    df_work["Resolucao_m"] = RESOLUCAO_M
    df_work["Modelo_Aplicado"] = f"{MODELOS_INFO[mod_key]['nome_curto']} ({ALGORITMOS_INFO[algo_key]})"

    return {
        "ok": True,
        "df": df_work,
        "n_validos": len(df_work),
        "n_descartados": n_antes - len(df_work),
    }


def gerar_template_csv_pixeis() -> bytes:
    """Devolve um CSV modelo vazio com as colunas aceites para predição de píxeis 30 m."""
    cols = [
        "id_ponto",
        "x_32733",
        "y_32733",
        "elev_dem_30m",
        "declive_30m",
        "twi_30m",
        "ndwi_30m",
        "dist_falhas_30m",
        "litologia_30m",
    ]
    exemplo = pd.DataFrame(
        [[1, 317385.0, 8930745.0, 102.0, 2.5, 7.1, -0.22, 1850.0, 1]],
        columns=cols,
    )
    return exemplo.to_csv(index=False).encode("utf-8")
