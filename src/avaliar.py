# -*- coding: utf-8 -*-
"""avaliar.py — Avaliação completa dos modelos v3 (métricas, LOSO T2+T5,
importância por permutação, calibração, figuras e relatório automático v3).

Gera todos os ficheiros em resultados/:
  - cm_T1.csv, cm_T2.csv, cm_T4_*.csv, matrizes_confusao.csv
  - importancia_variaveis.csv (Gini + Permutação; Fig 5 usa Permutação — C3!)
  - previsoes_pontos.csv
  - brier_ece.csv, t4_log10_classes.csv
  - loso_resultados.csv (T2 e T5)
  - resultados/figuras/*.png (máximo 6)
  - resultados/relatorio_automatico.md (A2-A6, N3-N8, C1-C5)
"""
import json
import logging
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "figure.figsize": (8, 5)})


def _sdt_to_class(sdt: float) -> str:
    if sdt < C.LIMIAR_SDT_DOCE:
        return "doce"
    if sdt < C.LIMIAR_SDT_SALOBRA:
        return "salobra"
    return "salgada"


def avaliar_tudo(resultado_treino: dict):
    """Executa avaliação completa a partir do resultado de treino_v3.treinar_tudo()."""
    logger.info("═══ INÍCIO DA AVALIAÇÃO v3 ═══")

    modelos = resultado_treino["modelos"]
    le = resultado_treino["label_encoders"]
    fl = resultado_treino["feature_lists"]
    dados = resultado_treino["dados"]
    te_ids = resultado_treino["te_ids"]
    tr_ids = resultado_treino["tr_ids"]
    metricas_df = resultado_treino["metricas"]

    C_all, S_all = dados["C_all"], dados["S_all"]
    C_te, S_te = dados["C_te"], dados["S_te"]
    S_aq_te = dados["S_aq_te"]

    le_cam = le["camada"]
    le_pot = le["potencial"]
    le_tipo = le.get("tipo_aquifero")

    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

    # ════════════════════════════════════════
    # 1. Matrizes de Confusão
    # ════════════════════════════════════════
    logger.info("── Matrizes de confusão ──")
    all_cm = []

    feats_t1 = fl["camadas_base"]
    m_t1 = modelos.get("T1_rf_ctx0")
    if m_t1:
        y_true = le_cam.transform(C_te["y_Layer_Class"])
        y_pred = m_t1.predict(C_te[feats_t1].values)
        cm_t1 = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm_t1, index=le_cam.classes_, columns=le_cam.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / "cm_T1.csv")
        all_cm.append(("T1_rf_ctx0", cm_df))

    feats_t2 = fl["sev_base"]
    m_t2 = modelos.get("T2_rf_ctx0")
    if m_t2:
        y_true = le_pot.transform(S_te["y_Potencial"])
        y_pred = m_t2.predict(S_te[feats_t2].values)
        cm_t2 = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm_t2, index=le_pot.classes_, columns=le_pot.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / "cm_T2.csv")
        all_cm.append(("T2_rf_ctx0", cm_df))

    with open(C.DIR_RESULTADOS / "matrizes_confusao.csv", "w", encoding="utf-8") as f:
        for nome, cm_df in all_cm:
            f.write(f"# {nome}\n")
            cm_df.to_csv(f)
            f.write("\n")

    # ════════════════════════════════════════
    # 2. Importância das Variáveis (Permutação prioritária + Gini ref)
    # ════════════════════════════════════════
    logger.info("── Importância das variáveis (permutação no teste) ──")
    imp_records = []

    m_rf_t1 = modelos.get("T1_rf_ctx0")
    if m_rf_t1 and hasattr(m_rf_t1, "feature_importances_"):
        for feat, imp in zip(fl["camadas_base"], m_rf_t1.feature_importances_):
            imp_records.append({"tarefa": "T1", "modelo": "RF_gini", "variavel": feat, "importancia": round(float(imp), 4), "std": np.nan})

    m_rf_t2 = modelos.get("T2_rf_ctx0")
    if m_rf_t2 and hasattr(m_rf_t2, "feature_importances_"):
        for feat, imp in zip(fl["sev_base"], m_rf_t2.feature_importances_):
            imp_records.append({"tarefa": "T2", "modelo": "RF_gini", "variavel": feat, "importancia": round(float(imp), 4), "std": np.nan})

    if m_rf_t1:
        y_te_enc = le_cam.transform(C_te["y_Layer_Class"])
        r1 = permutation_importance(m_rf_t1, C_te[fl["camadas_base"]].values, y_te_enc,
                                    n_repeats=10, random_state=C.SEED, scoring="accuracy", n_jobs=-1)
        for feat, im, sd in zip(fl["camadas_base"], r1.importances_mean, r1.importances_std):
            imp_records.append({"tarefa": "T1", "modelo": "RF_ctx0_perm", "variavel": feat,
                                "importancia": round(float(im), 4), "std": round(float(sd), 4)})

    if m_rf_t2:
        y_te_enc = le_pot.transform(S_te["y_Potencial"])
        r2 = permutation_importance(m_rf_t2, S_te[fl["sev_base"]].values, y_te_enc,
                                    n_repeats=10, random_state=C.SEED, scoring="accuracy", n_jobs=-1)
        for feat, im, sd in zip(fl["sev_base"], r2.importances_mean, r2.importances_std):
            imp_records.append({"tarefa": "T2", "modelo": "RF_ctx0_perm", "variavel": feat,
                                "importancia": round(float(im), 4), "std": round(float(sd), 4)})

    df_imp = pd.DataFrame(imp_records)
    df_imp.to_csv(C.DIR_RESULTADOS / "importancia_variaveis.csv", index=False)

    # ════════════════════════════════════════
    # 3. Previsões por ponto (1500 simuladas)
    # ════════════════════════════════════════
    logger.info("── Previsões por ponto (1500 SEVs simuladas) ──")
    m_t2_prev = modelos.get("T2_rf_ctx0")
    prev_records = []
    if m_t2_prev:
        y_pred_all = m_t2_prev.predict(S_all[feats_t2].values)
        y_pred_names_all = le_pot.inverse_transform(y_pred_all)
        probas_all = m_t2_prev.predict_proba(S_all[feats_t2].values)
        confianca_all = np.max(probas_all, axis=1)

        for i, (_, row) in enumerate(S_all.iterrows()):
            sev_id = row["SEV_ID"]
            prev_records.append({
                "SEV_ID": sev_id,
                "real_potencial": row["y_Potencial"],
                "pred_potencial": y_pred_names_all[i],
                "confianca_potencial": round(float(confianca_all[i]), 3),
                "incerto": bool(confianca_all[i] < C.LIMIAR_CONFIANCA),
                "y_Has_Aquifer": row.get("y_Has_Aquifer", ""),
                "y_Depth_To_Aquifer_Top_m": row.get("y_Depth_To_Aquifer_Top_m", ""),
                "y_Water_Quality_Best": row.get("y_Water_Quality_Best", ""),
                "SEV_no_teste": 1 if sev_id in te_ids else 0,
            })

    df_prev = pd.DataFrame(prev_records)
    df_prev.to_csv(C.DIR_RESULTADOS / "previsoes_pontos.csv", index=False)

    # ════════════════════════════════════════
    # 4. LOSO (Leave-One-Scenario-Out) para T2 e T5 (N3!)
    # ════════════════════════════════════════
    logger.info("── LOSO (Leave-One-Scenario-Out) T2 + T5 ──")
    loso_t2, loso_t5 = {}, {}
    loso_rows = []
    if C.AUDITORIA.exists():
        A = pd.read_csv(C.AUDITORIA)[["SEV_ID", "Scenario"]]
        SA = S_all.merge(A, on="SEV_ID")
        feats_loso = fl["sev_base"] + fl["contexto"]

        for sc in sorted(SA["Scenario"].unique()):
            tr = SA[SA.Scenario != sc]
            te = SA[SA.Scenario == sc]

            m_l2 = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.06,
                subsample=0.9, colsample_bytree=0.9,
                random_state=C.SEED, n_jobs=4, eval_metric="mlogloss",
            )
            m_l2.fit(tr[feats_loso].values, le_pot.transform(tr["y_Potencial"]))
            acc2 = float(accuracy_score(le_pot.transform(te["y_Potencial"]), m_l2.predict(te[feats_loso].values)))
            loso_t2[sc] = round(acc2, 4)

            acc5 = np.nan
            if le_tipo is not None and "y_Aquifer_Type" in SA.columns:
                # Re-encode apenas classes vistas no treino (em LOSO, tipo único de cenário pode estar ausente no treino!)
                le_tr = LabelEncoder().fit(tr["y_Aquifer_Type"])
                m_l5 = XGBClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.06,
                    subsample=0.9, colsample_bytree=0.9,
                    random_state=C.SEED, n_jobs=4, eval_metric="mlogloss",
                )
                m_l5.fit(tr[feats_t2].values, le_tr.transform(tr["y_Aquifer_Type"]))
                preds_str = le_tr.inverse_transform(m_l5.predict(te[feats_t2].values))
                acc5 = round(float(accuracy_score(te["y_Aquifer_Type"].values, preds_str)), 4)
                loso_t5[sc] = acc5

            loso_rows.append({"Scenario": sc, "n_sevs": len(te), "T2_accuracy": loso_t2[sc], "T5_accuracy": acc5})
            logger.info("  LOSO %s (n=%d): T2=%.4f | T5=%.4f", sc, len(te), acc2, acc5 if np.isfinite(acc5) else 0)

        pd.DataFrame(loso_rows).to_csv(C.DIR_RESULTADOS / "loso_resultados.csv", index=False)

    # ════════════════════════════════════════
    # 5. Brier Score e ECE
    # ════════════════════════════════════════
    logger.info("── Brier Score e ECE ──")
    brier_ece_records = []

    def _compute_ece(y_onehot, probas, n_bins=10):
        confs = np.max(probas, axis=1)
        preds = np.argmax(probas, axis=1)
        accs = (preds == np.argmax(y_onehot, axis=1)).astype(float)
        edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (confs > lo) & (confs <= hi)
            if mask.sum() > 0:
                ece += mask.sum() * abs(accs[mask].mean() - confs[mask].mean())
        return ece / len(confs) if len(confs) > 0 else 0.0

    def _brier(y_onehot, probas):
        return float(np.mean(np.sum((probas - y_onehot) ** 2, axis=1)))

    for nome_m, df_eval, col_y, le_obj, f_cols, tid in [
        ("T1_rf_ctx0", C_te, "y_Layer_Class", le_cam, fl["camadas_base"], "T1"),
        ("T1_rf_ctx0_cal", C_te, "y_Layer_Class", le_cam, fl["camadas_base"], "T1"),
        ("T2_rf_ctx0", S_te, "y_Potencial", le_pot, fl["sev_base"], "T2"),
        ("T2_rf_ctx0_cal", S_te, "y_Potencial", le_pot, fl["sev_base"], "T2"),
    ]:
        m = modelos.get(nome_m)
        if m is None:
            continue
        ye = le_obj.transform(df_eval[col_y])
        yo = np.eye(len(le_obj.classes_))[ye]
        pr = m.predict_proba(df_eval[f_cols].values)
        brier_ece_records.append({
            "modelo": nome_m, "tarefa": tid,
            "brier": round(_brier(yo, pr), 4),
            "ECE": round(_compute_ece(yo, pr), 4),
        })

    if brier_ece_records:
        pd.DataFrame(brier_ece_records).to_csv(C.DIR_RESULTADOS / "brier_ece.csv", index=False)

    # ════════════════════════════════════════
    # 5c. T4 — MAE log10(SDT) e classe de água
    # ════════════════════════════════════════
    C_sat_te = C_all[(C_all["y_Water_Class"] != "nao_aplicavel") & (C_all.SEV_ID.isin(te_ids))]
    t4_records = []
    classes_agua = ["doce", "salobra", "salgada"]

    for nome_t4, f_cols in [
        ("T4_rf", fl["camadas_base"] + fl["contexto"]),
        ("T4_xgb", fl["camadas_base"] + fl["contexto"]),
        ("T4_rf_ctx0", fl["camadas_base"]),
        ("T4_xgb_ctx0", fl["camadas_base"]),
    ]:
        m_t4 = modelos.get(nome_t4)
        if m_t4 is None:
            continue
        y_sdt = C_sat_te["y_SDT_mg_L"].values
        p_sdt = np.clip(m_t4.predict(C_sat_te[f_cols].values), 1.0, None)
        mae_l10 = float(np.mean(np.abs(np.log10(np.clip(y_sdt, 1, None)) - np.log10(p_sdt))))
        y_cls = [_sdt_to_class(s) for s in y_sdt]
        p_cls = [_sdt_to_class(s) for s in p_sdt]
        acc_cls = float(np.mean([y == p for y, p in zip(y_cls, p_cls)]))

        if nome_t4 in ("T4_rf", "T4_xgb"):
            cm_ag = confusion_matrix(y_cls, p_cls, labels=classes_agua)
            cm_ag_df = pd.DataFrame(cm_ag, index=classes_agua, columns=classes_agua)
            cm_ag_df.index.name = "real"
            cm_ag_df.to_csv(C.DIR_RESULTADOS / f"cm_{nome_t4}.csv")

        t4_records.append({"modelo": nome_t4, "MAE_log10_SDT": round(mae_l10, 4), "accuracy_classe_agua": round(acc_cls, 4)})

    if t4_records:
        pd.DataFrame(t4_records).to_csv(C.DIR_RESULTADOS / "t4_log10_classes.csv", index=False)

    # ════════════════════════════════════════
    # 6. FIGURAS (máximo 6 — Fig 5 usa PERMUTAÇÃO!)
    # ════════════════════════════════════════
    logger.info("── Gerando 6 figuras canónicas ──")

    # Fig 1: Histograma resistividade
    fig, ax = plt.subplots(figsize=(10, 5))
    for classe in le_cam.classes_:
        ax.hist(C_all[C_all["y_Layer_Class"] == classe]["log10_Resistivity"], bins=40, alpha=0.5, label=classe, density=True)
    ax.set_xlabel("log₁₀(Resistividade / Ω·m)"); ax.set_ylabel("Densidade")
    ax.set_title("Distribuição de Resistividade por Classe de Camada (Simulado)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(C.DIR_FIGURAS / "01_histograma_resistividade.png"); plt.close(fig)

    # Fig 2 & 3: Matrizes de confusão
    for idx_cm, (fname, title_cm, cmap) in enumerate([
        ("02_confusao_T1.png", "Matriz de Confusão — T1 (Classe de Camada, Teste Simulado)", "Blues"),
        ("03_confusao_T2.png", "Matriz de Confusão — T2 (Potencial, Teste Simulado)", "Oranges"),
    ]):
        if idx_cm < len(all_cm):
            _, cm_df = all_cm[idx_cm]
            fig, ax = plt.subplots(figsize=(7 if idx_cm == 0 else 5, 5 if idx_cm == 0 else 4))
            im = ax.imshow(cm_df.values, cmap=cmap)
            ax.set_xticks(range(len(cm_df.columns))); ax.set_yticks(range(len(cm_df.index)))
            ax.set_xticklabels(cm_df.columns, rotation=40 if idx_cm == 0 else 0, ha="right" if idx_cm == 0 else "center", fontsize=7 if idx_cm == 0 else 9)
            ax.set_yticklabels(cm_df.index, fontsize=7 if idx_cm == 0 else 9)
            for i in range(len(cm_df)):
                for j in range(len(cm_df.columns)):
                    v = cm_df.values[i, j]
                    ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm_df.values.max() / 2 else "black", fontsize=7)
            ax.set_xlabel("Previsto"); ax.set_ylabel("Real"); ax.set_title(title_cm)
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.tight_layout(); fig.savefig(C.DIR_FIGURAS / fname); plt.close(fig)

    # Fig 4: T3a Profundidade scatter
    reg_xgb = modelos.get("T3_xgb")
    if reg_xgb is not None:
        feats_t3 = fl["sev_base"] + fl["contexto"]
        y_r = S_aq_te["y_Depth_To_Aquifer_Top_m"].values
        y_p = reg_xgb.predict(S_aq_te[feats_t3].values)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_r, y_p, alpha=0.45, s=16, color="#1a6fb4")
        lim = [min(y_r.min(), y_p.min()) - 2, max(y_r.max(), y_p.max()) + 2]
        ax.plot(lim, lim, "r--", lw=1.2, label="Ideal (y=x)")
        ax.fill_between(lim, [l - 3 for l in lim], [l + 3 for l in lim], alpha=0.12, color="green", label="±3 m")
        ax.set_xlabel("Profundidade Real (m)"); ax.set_ylabel("Profundidade Prevista (m)")
        ax.set_title("T3a — Topo do Aquífero (Teste Simulado)"); ax.legend(); ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(C.DIR_FIGURAS / "04_profundidade_scatter.png"); plt.close(fig)

    # Fig 5: Importância por PERMUTAÇÃO (C3!) com barras de erro std
    perm_t1 = df_imp[(df_imp.tarefa == "T1") & (df_imp.modelo == "RF_ctx0_perm")].nlargest(12, "importancia")
    if len(perm_t1) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(perm_t1["variavel"], perm_t1["importancia"], xerr=perm_t1["std"], color="#8B5CF6", capsize=3)
        ax.set_xlabel("Importância por Permutação (queda de exactidão no teste ± std)")
        ax.set_title("Top 12 Variáveis (Permutação) — T1 Random Forest ctx0")
        ax.invert_yaxis()
        fig.tight_layout(); fig.savefig(C.DIR_FIGURAS / "05_importancia_T1.png"); plt.close(fig)

    # Fig 6: LOSO T2 vs T5
    if loso_t2:
        fig, ax = plt.subplots(figsize=(10, 5))
        scenarios = list(loso_t2.keys())
        x = np.arange(len(scenarios))
        w = 0.38
        accs2 = [loso_t2[s] for s in scenarios]
        ax.bar(x - w / 2, accs2, width=w, label=f"T2 Potencial (média {np.mean(accs2):.3f})", color="#1a6fb4")
        if loso_t5:
            accs5 = [loso_t5.get(s, 0.0) for s in scenarios]
            ax.bar(x + w / 2, accs5, width=w, label=f"T5 Tipo Aquífero (média {np.mean(accs5):.3f})", color="#10b981")
        ax.set_xticks(x); ax.set_xticklabels(scenarios, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("Exactidão"); ax.set_title("Validação LOSO — Generalização a Cenário Geológico Retido")
        ax.set_ylim(0, 1.05); ax.legend()
        fig.tight_layout(); fig.savefig(C.DIR_FIGURAS / "06_loso_cenarios.png"); plt.close(fig)

    # ════════════════════════════════════════
    # 7. Relatório automático completo v3
    # ════════════════════════════════════════
    logger.info("── Gerando relatorio_automatico.md v3 ──")
    linhas = [
        "# Relatório Automático — Cabo Ledo v3",
        "",
        "> **Separação estrita de dados:** As métricas de modelo são avaliadas em dados **SIMULADOS**",
        "> (`v2_guiada`, semente 42, e `v3_calibrada_real`, semente 45). As medições reais SuperSting",
        "> (`SEV01`, `SEV02`, `SEV04`) possuem **inversão preliminar, sem verdade de campo — NÃO é validação**.",
        "",
        "## 1. Dados de Treino e Teste",
        f"- **Conjunto v2:** {len(tr_ids)} SEVs treino / {len(te_ids)} SEVs teste ({len(C_all)} camadas).",
        f"- **Conjunto calibrado (A6):** 480 SEVs treino / 120 SEVs teste (geometria, ruído e inversão livre das reais).",
        "",
        "## 2. Comparação de Modelos (Teste v2 — 2 painéis, N6)",
        "",
        "### Painel de Classificação",
        "",
        "| Tarefa | Modelo | CV F1 (±dp) | Escolhido CV | Accuracy (IC 95%) | F1-macro (IC 95%) | Kappa | Erro Grave |",
        "|--------|--------|-------------|:------------:|-------------------|-------------------|-------|------------|",
    ]
    cls_df = metricas_df[metricas_df.accuracy.notna()]
    for _, r in cls_df.iterrows():
        esc = "✓" if r.get("escolhido_cv") else ""
        cv_s = f"{r['cv_score']:.3f} (±{r['cv_std']:.3f})" if pd.notna(r.get("cv_score")) else "—"
        acc_s = f"{r['accuracy']:.4f} {r.get('accuracy_ic95', '')}".strip()
        f1_s = f"{r['f1_macro']:.4f} {r.get('f1_macro_ic95', '')}".strip()
        eg_s = f"{r['erro_grave']:.4f}" if pd.notna(r.get("erro_grave")) else "—"
        linhas.append(f"| {r['tarefa']} | {r['modelo']} | {cv_s} | {esc} | {acc_s} | {f1_s} | {r.get('kappa', '—')} | {eg_s} |")

    linhas.extend([
        "",
        "### Painel de Regressão",
        "",
        "| Tarefa | Modelo | CV MAE (±dp) | Escolhido CV | MAE (IC 95%) | R² (IC 95%) | ±3 m | ±20% |",
        "|--------|--------|--------------|:------------:|--------------|-------------|------|------|",
    ])
    reg_df = metricas_df[metricas_df.MAE_m.notna() | metricas_df.MAE_SDT.notna()]
    for _, r in reg_df.iterrows():
        esc = "✓" if r.get("escolhido_cv") else ""
        cv_s = f"{r['cv_score']:.3f} (±{r['cv_std']:.3f})" if pd.notna(r.get("cv_score")) else "—"
        mae_val = r["MAE_m"] if pd.notna(r.get("MAE_m")) else r.get("MAE_SDT")
        mae_s = f"{mae_val} {r.get('MAE_ic95', '')}".strip()
        r2_v = f"{r['R2']:.4f} {r.get('R2_ic95', '')}".strip() if pd.notna(r.get("R2")) else "—"
        w3_v = f"{r['within_3m']:.1%}" if pd.notna(r.get("within_3m")) else "—"
        w20_v = f"{r['within_20pct']:.1%}" if pd.notna(r.get("within_20pct")) else "—"
        linhas.append(f"| {r['tarefa']} | {r['modelo']} | {cv_s} | {esc} | {mae_s} | {r2_v} | {w3_v} | {w20_v} |")

    # Secção A6 Calibrado vs v2 (separado)
    cc_path = C.DIR_RESULTADOS / "comparacao_calibrado.csv"
    if cc_path.exists():
        cc = pd.read_csv(cc_path)
        linhas.extend([
            "",
            "## 3. Comparação Treino v2 vs Calibrado vs v2+Calibrado (A6)",
            "> **Nota:** Os resultados em `teste_v2` são **optimistas para dados reais** (mesma distribuição do treino v2).",
            "> `teste_v2` e `teste_calibrado` são sempre reportados separadamente (nunca em média conjunta).",
            "",
            "| Tarefa | Algoritmo | Treino | Teste v2 (Acc / F1 / MAE) | Teste Calibrado (Acc / F1 / MAE) |",
            "|--------|-----------|--------|---------------------------|----------------------------------|",
        ])
        for (t_id, alg, tr_name), grp in cc.groupby(["tarefa", "algoritmo", "treino"], sort=False):
            r_v2 = grp[grp.teste == "teste_v2"]
            r_cal = grp[grp.teste == "teste_calibrado"]
            def _fmt_res(rr):
                if len(rr) == 0:
                    return "—"
                q = rr.iloc[0]
                if pd.notna(q.get("accuracy")):
                    return f"Acc={q['accuracy']:.3f}, F1={q['f1_macro']:.3f}"
                return f"MAE={q['MAE_m']}, R²={q['R2']:.3f}"
            linhas.append(f"| {t_id} | {alg} | {tr_name} | {_fmt_res(r_v2)} | {_fmt_res(r_cal)} |")

    if loso_t2:
        linhas.extend([
            "",
            "## LOSO — Leave-One-Scenario-Out (T2 e T5)",
            "",
            "| Cenário | T2 Accuracy | T5 Accuracy |",
            "|---------|-------------|-------------|",
        ])
        for sc in sorted(loso_t2.keys()):
            t5_v = f"{loso_t5[sc]:.4f}" if sc in loso_t5 else "—"
            linhas.append(f"| {sc} | {loso_t2[sc]:.4f} | {t5_v} |")
        linhas.append(f"| **Média** | **{np.mean(list(loso_t2.values())):.4f}** | **{np.mean(list(loso_t5.values())):.4f}** |")

    # AHP sensibilidade (N8)
    ahp_p = C.DIR_RESULTADOS / "ahp_sensibilidade.json"
    if ahp_p.exists():
        ahp_info = json.loads(ahp_p.read_text(encoding="utf-8"))
        sens = ahp_info.get("sensibilidade", {})
        comp_ahp = ahp_info.get("comparacao_ponto_t2", {})
        linhas.extend([
            "",
            "## 4. Potencial por Camada e AHP (N8)",
            f"- **Modo activo:** `{ahp_info.get('AHP_Modo', 'PROVISORIO')}`.",
            f"- **Sensibilidade (1 000 sorteios Dirichlet):** média de **{sens.get('pct_mudanca_media', '?')}%** das camadas mudam de classe (intervalo P5–P95: {sens.get('pct_mudanca_p5', '?')}%–{sens.get('pct_mudanca_p95', '?')}%).",
            f"- **Concordância melhor camada AHP vs `y_Potencial` original:** {comp_ahp.get('concordancia', 0):.1%}.",
        ])

    # Limitações obrigatórias (C5 + N4 + A2 + A3)
    linhas.extend([
        "",
        "## 5. Limitações Conhecidas (Obrigatórias)",
        "- **Estratigrafia regular do simulador (C5):** os modelos dependem da estratigrafia regular do simulador (**aquífero na camada 3 em 73 % dos casos**), o que pode sobrevalorizar variáveis posicionais da camada 3.",
        "- **Nível freático vs. piezométrico (N4):** `y_Depth_Water_Table_m` corresponde ao topo da zona saturada. Nos dados simulados é igual ao topo do aquífero sempre que há aquífero e **não representa** o nível piezométrico em aquíferos confinados.",
        "- **Dados reais:** `SEV01`, `SEV02`, `SEV04` usam inversão 1D preliminar sem furos reais (`SEV3_parcial` incompleta, excluída).",
        "- **AHP em modo PROVISORIO:** sem matriz preenchida pelo autor, os pesos são iguais (1/7); a resistividade não mede condutividade hidráulica K nem fracturação.",
        "",
        "---",
        "*Gerado automaticamente por `src/avaliar.py` — Cabo Ledo v3.*",
    ])

    with open(C.DIR_RESULTADOS / "relatorio_automatico.md", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    logger.info("═══ AVALIAÇÃO CONCLUÍDA ═══")
    return {
        "loso": loso_t2,
        "loso_t5": loso_t5,
        "matrizes_confusao": all_cm,
        "importancia": df_imp,
        "previsoes": df_prev,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from src.treino import treinar_tudo
    res = treinar_tudo()
    avaliar_tudo(res)
