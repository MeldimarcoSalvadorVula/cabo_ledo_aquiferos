# -*- coding: utf-8 -*-
"""avaliar.py — Avaliação completa dos modelos (métricas, LOSO, ablação, figuras).

Gera todos os ficheiros em resultados/.
"""
import json
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, mean_absolute_error, r2_score)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import get_feature_lists

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Estilo de figuras acessível (amigo de daltónicos)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "figure.figsize": (8, 5)})


def avaliar_tudo(resultado_treino: dict):
    """Executa avaliação completa a partir do resultado do treino.

    Gera:
      - resultados/matrizes_confusao.csv
      - resultados/importancia_variaveis.csv
      - resultados/previsoes_pontos.csv
      - resultados/relatorio_automatico.md
      - resultados/figuras/*.png (máximo 6)
    """
    logger.info("═══ INÍCIO DA AVALIAÇÃO ═══")

    modelos = resultado_treino["modelos"]
    le = resultado_treino["label_encoders"]
    fl = resultado_treino["feature_lists"]
    dados = resultado_treino["dados"]
    tr_ids = resultado_treino["tr_ids"]
    te_ids = resultado_treino["te_ids"]

    C_all = dados["C_all"]; S_all = dados["S_all"]
    C_tr = dados["C_tr"]; C_te = dados["C_te"]
    S_tr = dados["S_tr"]; S_te = dados["S_te"]
    S_aq_tr = dados["S_aq_tr"]; S_aq_te = dados["S_aq_te"]

    le_cam = le["camada"]
    le_pot = le["potencial"]

    C.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    C.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

    # ════════════════════════════════════════
    # 1. Matrizes de Confusão
    # ════════════════════════════════════════
    logger.info("── Matrizes de confusão ──")

    all_cm = []

    # T1 — melhor modelo (XGB com contexto)
    feats_t1 = fl["camadas_base"] + fl["contexto"]
    m_t1 = modelos.get("T1_xgb_ctx1")
    if m_t1:
        y_true = le_cam.transform(C_te["y_Layer_Class"])
        y_pred = m_t1.predict(C_te[feats_t1].values)
        cm_t1 = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm_t1, index=le_cam.classes_, columns=le_cam.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / "cm_T1.csv")
        all_cm.append(("T1_xgb_ctx1", cm_df))

        # Confusão argila vs salgada
        ia = list(le_cam.classes_).index("argila")
        isl = list(le_cam.classes_).index("areia_agua_salgada")
        r_arg = cm_t1[ia].sum()
        r_sal = cm_t1[isl].sum()
        logger.info("  Argila recall: %.3f | como salgada: %.3f",
                     cm_t1[ia, ia] / r_arg, cm_t1[ia, isl] / r_arg)
        logger.info("  Salgada recall: %.3f | como argila: %.3f",
                     cm_t1[isl, isl] / r_sal, cm_t1[isl, ia] / r_sal)

    # T2 — melhor modelo (RF com contexto)
    feats_t2 = fl["sev_base"] + fl["contexto"]
    m_t2 = modelos.get("T2_rf_ctx1")
    if m_t2:
        y_true = le_pot.transform(S_te["y_Potencial"])
        y_pred = m_t2.predict(S_te[feats_t2].values)
        cm_t2 = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm_t2, index=le_pot.classes_, columns=le_pot.classes_)
        cm_df.index.name = "real"
        cm_df.to_csv(C.DIR_RESULTADOS / "cm_T2.csv")
        all_cm.append(("T2_rf_ctx1", cm_df))

    # Juntar todas as CMs num ficheiro
    with open(C.DIR_RESULTADOS / "matrizes_confusao.csv", "w", encoding="utf-8") as f:
        for nome, cm_df in all_cm:
            f.write(f"# {nome}\n")
            cm_df.to_csv(f)
            f.write("\n")

    # ════════════════════════════════════════
    # 2. Importância das Variáveis
    # ════════════════════════════════════════
    logger.info("── Importância das variáveis ──")

    imp_records = []
    # T1 RF
    m_rf_t1 = modelos.get("T1_rf_ctx1")
    if m_rf_t1 and hasattr(m_rf_t1, "feature_importances_"):
        for feat, imp in zip(feats_t1, m_rf_t1.feature_importances_):
            imp_records.append({"tarefa": "T1", "modelo": "RF", "variavel": feat, "importancia": round(imp, 4)})

    # T2 RF
    m_rf_t2 = modelos.get("T2_rf_ctx1")
    if m_rf_t2 and hasattr(m_rf_t2, "feature_importances_"):
        for feat, imp in zip(feats_t2, m_rf_t2.feature_importances_):
            imp_records.append({"tarefa": "T2", "modelo": "RF", "variavel": feat, "importancia": round(imp, 4)})

    df_imp = pd.DataFrame(imp_records)
    df_imp.to_csv(C.DIR_RESULTADOS / "importancia_variaveis.csv", index=False)

    # ════════════════════════════════════════
    # 3. Previsões por ponto (1 linha por SEV)
    # ════════════════════════════════════════
    logger.info("── Previsões por ponto ──")

    prev_records = []
    if m_t2:
        y_pred = m_t2.predict(S_te[feats_t2].values)
        y_pred_names = le_pot.inverse_transform(y_pred)
        try:
            probas = m_t2.predict_proba(S_te[feats_t2].values)
            confianca = np.max(probas, axis=1)
        except Exception:
            confianca = np.full(len(y_pred), np.nan)

        for i, (_, row) in enumerate(S_te.iterrows()):
            prev_records.append({
                "SEV_ID": row["SEV_ID"],
                "real_potencial": row["y_Potencial"],
                "pred_potencial": y_pred_names[i],
                "confianca_potencial": round(float(confianca[i]), 3),
                "incerto": confianca[i] < C.LIMIAR_CONFIANCA,
                "y_Has_Aquifer": row.get("y_Has_Aquifer", ""),
                "y_Depth_To_Aquifer_Top_m": row.get("y_Depth_To_Aquifer_Top_m", ""),
            })

    df_prev = pd.DataFrame(prev_records)
    df_prev.to_csv(C.DIR_RESULTADOS / "previsoes_pontos.csv", index=False)
    logger.info("  %d previsões gravadas", len(df_prev))

    # ════════════════════════════════════════
    # 4. LOSO (Leave-One-Scenario-Out) para T2
    # ════════════════════════════════════════
    logger.info("── LOSO (Leave-One-Scenario-Out) ──")

    audit_path = C.AUDITORIA
    loso_results = {}
    if audit_path.exists():
        A = pd.read_csv(audit_path)[["SEV_ID", "Scenario"]]
        SA = S_all.merge(A, on="SEV_ID")
        feats_loso = fl["sev_base"] + fl["contexto"]

        for sc in sorted(SA["Scenario"].unique()):
            tr = SA[SA.Scenario != sc]
            te = SA[SA.Scenario == sc]
            m = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.06,
                subsample=0.9, colsample_bytree=0.9,
                random_state=C.SEED, n_jobs=1, eval_metric="mlogloss"
            )
            m.fit(tr[feats_loso].values, le_pot.transform(tr["y_Potencial"]))
            p = m.predict(te[feats_loso].values)
            acc = accuracy_score(le_pot.transform(te["y_Potencial"]), p)
            loso_results[sc] = round(acc, 4)
            logger.info("  LOSO %s: acc=%.4f (n=%d)", sc, acc, len(te))
    else:
        logger.warning("  Ficheiro de auditoria não encontrado: %s", audit_path)

    # ════════════════════════════════════════
    # 5. Ablação (com vs sem contexto)
    # ════════════════════════════════════════
    logger.info("── Ablação (impacto do contexto) ──")
    metricas_df = resultado_treino["metricas"]
    # A comparação já está nas métricas (ctx0 vs ctx1)

    # ════════════════════════════════════════
    # 6. FIGURAS (máximo 6)
    # ════════════════════════════════════════
    logger.info("── Gerando figuras ──")

    # Fig 1: Histograma de resistividade por classe
    fig, ax = plt.subplots(figsize=(10, 5))
    for classe in le_cam.classes_:
        sub = C_all[C_all["y_Layer_Class"] == classe]["log10_Resistivity"]
        ax.hist(sub, bins=40, alpha=0.5, label=classe, density=True)
    ax.set_xlabel("log₁₀(Resistividade / Ω·m)")
    ax.set_ylabel("Densidade")
    ax.set_title("Distribuição de Resistividade por Classe de Camada")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(C.DIR_FIGURAS / "01_histograma_resistividade.png")
    plt.close(fig)
    logger.info("  Fig 1: histograma_resistividade")

    # Fig 2: Matriz de confusão T1
    if all_cm:
        _, cm_df = all_cm[0]
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm_df.values, cmap="Blues")
        ax.set_xticks(range(len(cm_df.columns)))
        ax.set_yticks(range(len(cm_df.index)))
        ax.set_xticklabels(cm_df.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(cm_df.index, fontsize=7)
        for i in range(len(cm_df)):
            for j in range(len(cm_df.columns)):
                val = cm_df.values[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > cm_df.values.max()/2 else "black", fontsize=7)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title("Matriz de Confusão — T1 (Classe de Camada)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(C.DIR_FIGURAS / "02_confusao_T1.png")
        plt.close(fig)
        logger.info("  Fig 2: confusao_T1")

    # Fig 3: Matriz de confusão T2
    if len(all_cm) > 1:
        _, cm_df = all_cm[1]
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm_df.values, cmap="Oranges")
        ax.set_xticks(range(len(cm_df.columns)))
        ax.set_yticks(range(len(cm_df.index)))
        ax.set_xticklabels(cm_df.columns, fontsize=9)
        ax.set_yticklabels(cm_df.index, fontsize=9)
        for i in range(len(cm_df)):
            for j in range(len(cm_df.columns)):
                val = cm_df.values[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > cm_df.values.max()/2 else "black")
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title("Matriz de Confusão — T2 (Potencial)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(C.DIR_FIGURAS / "03_confusao_T2.png")
        plt.close(fig)
        logger.info("  Fig 3: confusao_T2")

    # Fig 4: Profundidade real vs prevista (T3)
    reg_xgb = modelos.get("T3_xgb")
    if reg_xgb is not None:
        feats_t3 = fl["sev_base"] + fl["contexto"]
        y_real = S_aq_te["y_Depth_To_Aquifer_Top_m"].values
        y_pred = reg_xgb.predict(S_aq_te[feats_t3].values)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_real, y_pred, alpha=0.4, s=15, edgecolors="none")
        lim = [min(y_real.min(), y_pred.min()) - 2, max(y_real.max(), y_pred.max()) + 2]
        ax.plot(lim, lim, "r--", linewidth=1, label="Ideal")
        ax.fill_between(lim, [l - 3 for l in lim], [l + 3 for l in lim],
                         alpha=0.1, color="green", label="±3 m")
        ax.set_xlabel("Profundidade Real (m)")
        ax.set_ylabel("Profundidade Prevista (m)")
        ax.set_title("T3 — Profundidade do Aquífero")
        ax.legend()
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(C.DIR_FIGURAS / "04_profundidade_scatter.png")
        plt.close(fig)
        logger.info("  Fig 4: profundidade_scatter")

    # Fig 5: Importância das variáveis (T1 RF)
    if len(df_imp) > 0:
        top = df_imp[df_imp.tarefa == "T1"].nlargest(15, "importancia")
        if len(top) > 0:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(top["variavel"], top["importancia"], color="#3498db")
            ax.set_xlabel("Importância (Gini)")
            ax.set_title("Top 15 Variáveis — T1 (Random Forest)")
            ax.invert_yaxis()
            fig.tight_layout()
            fig.savefig(C.DIR_FIGURAS / "05_importancia_T1.png")
            plt.close(fig)
            logger.info("  Fig 5: importancia_T1")

    # Fig 6: Desempenho LOSO por cenário
    if loso_results:
        fig, ax = plt.subplots(figsize=(10, 5))
        scenarios = list(loso_results.keys())
        accs = [loso_results[s] for s in scenarios]
        bars = ax.bar(range(len(scenarios)), accs, color="#2ecc71", edgecolor="black")
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Accuracy")
        ax.set_title("LOSO — Desempenho por Cenário Geológico (T2)")
        ax.axhline(y=np.mean(accs), color="red", linestyle="--", label=f"Média: {np.mean(accs):.3f}")
        ax.legend()
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(C.DIR_FIGURAS / "06_loso_cenarios.png")
        plt.close(fig)
        logger.info("  Fig 6: loso_cenarios")

    # ════════════════════════════════════════
    # 7. Relatório automático
    # ════════════════════════════════════════
    logger.info("── Gerando relatório automático ──")

    # Carregar baseline de referência
    ref_path = C.DIR_DOCS / "baseline_referencia.json"
    ref = {}
    if ref_path.exists():
        with open(ref_path, "r") as f:
            ref = json.load(f)

    linhas = [
        "# Relatório Automático — Cabo Ledo v2",
        "",
        "> ⚠️ Todos os dados são **SIMULADOS**. Os resultados reflectem o desempenho",
        "> dos modelos em dados gerados computacionalmente, não em medições de campo.",
        "",
        "## Dados",
        f"- **SEVs de treino:** {len(tr_ids)}",
        f"- **SEVs de teste:** {len(te_ids)}",
        f"- **Total de camadas:** {len(C_all)} ({len(C_all)//len(S_all)} por SEV)",
        "",
        "## T1 — Classificação de Camadas (7 classes)",
        "",
        "| Modelo | Accuracy | F1-macro | Kappa |",
        "|--------|----------|----------|-------|",
    ]

    for _, row in metricas_df[metricas_df.tarefa == "T1_camada"].iterrows():
        linhas.append(
            f"| {row['modelo']} | {row.get('accuracy', '')} | "
            f"{row.get('f1_macro', '')} | {row.get('kappa', '')} |"
        )

    linhas.extend([
        "",
        "## T2 — Potencial Hidrogeológico (3 classes)",
        "",
        "| Modelo | Accuracy | F1-macro | Kappa | Erro Grave |",
        "|--------|----------|----------|-------|------------|",
    ])

    for _, row in metricas_df[metricas_df.tarefa == "T2_potencial"].iterrows():
        linhas.append(
            f"| {row['modelo']} | {row.get('accuracy', '')} | "
            f"{row.get('f1_macro', '')} | {row.get('kappa', '')} | "
            f"{row.get('erro_grave', '')} |"
        )

    linhas.extend([
        "",
        "## T3 — Profundidade do Aquífero",
        "",
        "| Modelo | MAE (m) | R² | Within ±3m | Camada Certa |",
        "|--------|---------|----|------------|--------------|",
    ])

    for _, row in metricas_df[metricas_df.tarefa == "T3_profundidade"].iterrows():
        linhas.append(
            f"| {row['modelo']} | {row.get('MAE_m', '')} | "
            f"{row.get('R2', '')} | {row.get('within_3m', '')} | "
            f"{row.get('camada_certa', '')} |"
        )

    if loso_results:
        linhas.extend([
            "",
            "## LOSO — Leave-One-Scenario-Out (T2)",
            "",
            "| Cenário | Accuracy |",
            "|---------|----------|",
        ])
        for sc, acc in sorted(loso_results.items()):
            linhas.append(f"| {sc} | {acc} |")
        linhas.append(f"| **Média** | **{np.mean(list(loso_results.values())):.4f}** |")

    linhas.extend([
        "",
        "## T4 — Salinidade (SDT)",
        "",
        "| Modelo | MAE (mg/L) | R² |",
        "|--------|------------|-----|",
    ])

    for _, row in metricas_df[metricas_df.tarefa == "T4_salinidade"].iterrows():
        linhas.append(
            f"| {row['modelo']} | {row.get('MAE_SDT', '')} | "
            f"{row.get('R2', '')} |"
        )

    # Comparação com referência
    linhas.extend([
        "",
        "## Comparação com Referência (baseline_referencia.json)",
        "",
    ])
    if ref:
        ref_t1 = ref.get("T1_rf_ctx0", {})
        ref_t2 = ref.get("T2_rf_ctx0", {})
        ref_t3d = ref.get("T3_direto_xgb", {})
        ref_t3e = ref.get("T3_duas_etapas", {})

        linhas.append("| Métrica | Referência | Obtido | Diferença |")
        linhas.append("|---------|------------|--------|-----------|")

        # T1 accuracy
        t1_ref = ref_t1.get("acc")
        t1_row = metricas_df[(metricas_df.modelo == "T1_rf_ctx0") & (metricas_df.tarefa == "T1_camada")]
        if t1_ref and len(t1_row):
            t1_obt = t1_row.iloc[0]["accuracy"]
            linhas.append(f"| T1 RF acc | {t1_ref:.4f} | {t1_obt:.4f} | {t1_obt - t1_ref:+.4f} |")

        # T2 accuracy
        t2_ref = ref_t2.get("acc")
        t2_row = metricas_df[(metricas_df.modelo == "T2_rf_ctx0") & (metricas_df.tarefa == "T2_potencial")]
        if t2_ref and len(t2_row):
            t2_obt = t2_row.iloc[0]["accuracy"]
            linhas.append(f"| T2 RF acc | {t2_ref:.4f} | {t2_obt:.4f} | {t2_obt - t2_ref:+.4f} |")

        # T3 MAE
        t3d_ref = ref_t3d.get("mae")
        t3d_row = metricas_df[metricas_df.modelo == "T3_direto_xgb"]
        if t3d_ref and len(t3d_row):
            t3d_obt = t3d_row.iloc[0]["MAE_m"]
            linhas.append(f"| T3 direto MAE | {t3d_ref:.3f} | {t3d_obt:.3f} | {t3d_obt - t3d_ref:+.3f} |")

        t3e_ref = ref_t3e.get("mae")
        t3e_row = metricas_df[metricas_df.modelo == "T3_duas_etapas"]
        if t3e_ref and len(t3e_row):
            t3e_obt = t3e_row.iloc[0]["MAE_m"]
            linhas.append(f"| T3 2-etapas MAE | {t3e_ref:.3f} | {t3e_obt:.3f} | {t3e_obt - t3e_ref:+.3f} |")

    linhas.extend([
        "",
        "---",
        "*Gerado automaticamente por `src/avaliar.py` — semente 42.*",
    ])

    with open(C.DIR_RESULTADOS / "relatorio_automatico.md", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    logger.info("═══ AVALIAÇÃO CONCLUÍDA ═══")

    return {
        "loso": loso_results,
        "matrizes_confusao": all_cm,
        "importancia": df_imp,
        "previsoes": df_prev,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # Precisa do resultado do treino
    from src.treino import treinar_tudo
    res = treinar_tudo()
    avaliar_tudo(res)
