# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard profissional do projecto Cabo Ledo v2.

Interface web com mapa interactivo, KPIs, comparação de modelos,
perfis de camadas e exportação de dados.

Executar:  streamlit run app/app_streamlit.py
"""
import io
import json
import sys
from pathlib import Path

# Garantir que a raiz do projecto está no path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config as C
from app.textos_pt import (
    CORES_CAMADA, CORES_POTENCIAL, RODAPE, BANNER_SIMULADO,
    COMO_FUNCIONA_TEXTO, NOMES_CLASSES_PT,
)

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cabo Ledo — Potencial Aquífero",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
              "<text y='.9em' font-size='90'>💧</text></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ───────────────────────────────────────────────────────────────────
COR = CORES_POTENCIAL
COR_CAMADA = CORES_CAMADA
ORD = ["baixo", "medio", "alto"]


# ── Helper: inline Material Symbol icon ─────────────────────────────────────────
def icon(name, size=20, color="#1F6FB2"):
    return (f'<span class="material-symbols-rounded" '
            f'style="font-size:{size}px;color:{color};vertical-align:middle;'
            f'margin-right:6px">{name}</span>')


def section(title, icon_name, subtitle=None):
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">'
        f'{icon(icon_name, 18, "#1a5276")}{title}{sub}</div>',
        unsafe_allow_html=True,
    )


# ── CSS + Fonts ─────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
      rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap"
      rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');
html,body,[class*="css"]{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  -webkit-font-smoothing:antialiased}
.block-container{padding-top:1.5rem;max-width:1280px}

/* ── Hero ── */
.hero{background:#0d2137;color:#f1f5f9;padding:22px 28px;border-radius:8px;
  margin-bottom:10px;display:flex;align-items:center;gap:16px;border-bottom:2px solid #1a6fb4}
.hero-icon{width:42px;height:42px;min-width:42px;background:rgba(26,111,180,0.2);
  border-radius:8px;display:flex;align-items:center;justify-content:center}
.hero-icon .material-symbols-rounded{font-size:24px;color:#5eb8ff}
.hero-text h1{color:#fff;margin:0;font-size:1.25rem;font-weight:600;letter-spacing:-0.01em;line-height:1.35}
.hero-text p{color:#94a3b8;margin:3px 0 0;font-size:0.8rem;font-weight:400;letter-spacing:0.01em}

/* ── Disclaimer ── */
.disclaimer{background:#fffbeb;border:1px solid #e5d5a0;border-radius:6px;padding:9px 14px;
  margin-bottom:12px;font-size:0.8rem;color:#78640a;display:flex;align-items:center;gap:8px;line-height:1.5}
.disclaimer .material-symbols-rounded{font-size:16px;color:#a38c14;flex-shrink:0}

/* ── KPI cards ── */
[data-testid=stMetric]{background:#fff;border-radius:6px;padding:14px 16px 12px;
  box-shadow:0 1px 2px rgba(0,0,0,0.05);border:1px solid #e2e8f0;transition:box-shadow 0.15s ease}
[data-testid=stMetric]:hover{box-shadow:0 2px 8px rgba(0,0,0,0.08)}
[data-testid=stMetricLabel]{font-size:0.68rem !important;font-weight:600;text-transform:uppercase;
  letter-spacing:0.05em;color:#64748b !important}
[data-testid=stMetricValue]{font-size:1.3rem !important;font-weight:700;color:#0f172a !important}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{gap:0;background:transparent;border-bottom:1px solid #e2e8f0;
  padding:0;margin-bottom:6px}
.stTabs [data-baseweb="tab"]{border-radius:0;padding:10px 20px;font-weight:500;font-size:0.84rem;
  color:#64748b;border-bottom:2px solid transparent;margin-bottom:-1px;
  background:transparent !important;white-space:nowrap}
.stTabs [data-baseweb="tab"]:hover{color:#475569}
.stTabs [aria-selected="true"]{color:#0d2137 !important;font-weight:600;
  border-bottom-color:#1a6fb4 !important;background:transparent !important;box-shadow:none !important}

/* ── Section headers ── */
.section-header{font-size:0.92rem;font-weight:600;color:#1e293b;padding:0 0 8px 0;
  margin:4px 0 14px 0;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;line-height:1}
.section-header .material-symbols-rounded{font-size:18px;line-height:1;vertical-align:middle}
.section-sub{font-weight:400;color:#94a3b8;font-size:0.8rem;margin-left:8px}

/* ── Sidebar ── */
[data-testid="stSidebar"]{background:#f8fafc;border-right:1px solid #e2e8f0}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div,
[data-testid="stSidebar"] label{color:#334155 !important}
.sidebar-brand{display:flex;align-items:center;gap:10px;padding:2px 0 14px;
  border-bottom:1px solid #e2e8f0;margin-bottom:16px}
.sidebar-brand-icon{width:34px;height:34px;min-width:34px;background:#1a6fb4;border-radius:7px;
  display:flex;align-items:center;justify-content:center}
.sidebar-brand-icon .material-symbols-rounded{font-size:18px;color:#fff}
.sidebar-brand-text{font-size:0.85rem;font-weight:600;color:#0f172a;line-height:1.25}
.sidebar-brand-text span{font-size:0.7rem;font-weight:400;color:#64748b;display:block;margin-top:1px}
.sidebar-section{font-size:0.65rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;
  color:#94a3b8;margin:18px 0 6px;display:flex;align-items:center;gap:5px;line-height:1}
.sidebar-section .material-symbols-rounded{font-size:13px;color:#94a3b8;line-height:1}
.sidebar-stat{background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;
  margin-top:8px;display:flex;align-items:center;justify-content:space-between}
.sidebar-stat-label{font-size:0.76rem;color:#64748b}
.sidebar-stat-value{font-size:0.88rem;font-weight:700;color:#0f172a}

/* ── Info box ── */
.info-box{background:#f0f7ff;border:1px solid #bfdbfe;border-radius:6px;padding:12px 16px;
  margin:10px 0;font-size:0.82rem;color:#1e3a5f;display:flex;align-items:flex-start;gap:8px;line-height:1.55}
.info-box .material-symbols-rounded{font-size:16px;color:#3b82f6;margin-top:2px;flex-shrink:0}

/* ── Misc ── */
[data-testid="stDataFrame"]{border-radius:6px;overflow:hidden;border:1px solid #e2e8f0}
[data-testid="stDownloadButton"] button{background:#fff !important;border:1px solid #d1d5db !important;
  color:#374151 !important;font-weight:500 !important;font-size:0.8rem !important;border-radius:6px !important}
hr{border-color:#e2e8f0 !important;margin:16px 0 !important;opacity:1 !important}
#MainMenu{visibility:hidden} footer{visibility:hidden}
[data-testid=stHeader]{background:rgba(248,250,252,0.95);backdrop-filter:blur(6px)}
</style>""", unsafe_allow_html=True)


# ── Plotly helper ───────────────────────────────────────────────────────────────
def plotly_layout(fig, height=380, **kwargs):
    """Aplica layout profissional a qualquer gráfico Plotly."""
    fig.update_layout(
        height=height,
        margin=dict(t=36, b=20, l=20, r=20),
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11, color="#475569"),
        ),
        **kwargs,
    )
    fig.update_xaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    return fig


# ── Hero ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-icon">
        <span class="material-symbols-rounded">water_drop</span>
    </div>
    <div class="hero-text">
        <h1>Modelagem Hidrogeológica de Aquíferos — Cabo Ledo, Angola</h1>
        <p>Classificação do potencial aquífero por resistividade eléctrica (SEV)
           e aprendizagem automática &middot; Random Forest &middot; XGBoost
           &middot; Duas Etapas</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="disclaimer">
    <span class="material-symbols-rounded">info</span>
    <span><strong>Dados simulados.</strong> Todos os dados de treino são gerados
    computacionalmente (1 500 SEV, 9 cenários geológicos, semente 42).
    Não são medições reais de campo. Os resultados servem para demonstrar
    e validar a metodologia.</span>
</div>
""", unsafe_allow_html=True)


# ── Load data ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def carregar_dados():
    cam = pd.read_csv(C.TREINO_CAMADAS)
    sev = pd.read_csv(C.TREINO_SEV)

    metricas = None
    m_path = C.DIR_RESULTADOS / "metricas.csv"
    if m_path.exists():
        metricas = pd.read_csv(m_path)

    previsoes = None
    p_path = C.DIR_RESULTADOS / "previsoes_pontos.csv"
    if p_path.exists():
        previsoes = pd.read_csv(p_path)

    importancias = None
    i_path = C.DIR_RESULTADOS / "importancia_variaveis.csv"
    if i_path.exists():
        importancias = pd.read_csv(i_path)

    auditoria = None
    a_path = C.AUDITORIA
    if a_path.exists():
        auditoria = pd.read_csv(a_path)

    return cam, sev, metricas, previsoes, importancias, auditoria


cam, sev, metricas, previsoes, importancias, auditoria = carregar_dados()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">
            <span class="material-symbols-rounded">water_drop</span>
        </div>
        <div class="sidebar-brand-text">
            Cabo Ledo<span>Potencial Aquífero · v2</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Filtros
    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("filter_alt", 14, "#94a3b8")}Filtros</div>',
        unsafe_allow_html=True,
    )

    # Filtro por zona
    zonas_disp = sorted(sev["Zona"].unique()) if "Zona" in sev.columns else []
    sel_zonas = st.multiselect("Zona", zonas_disp, default=zonas_disp)

    # Filtro por potencial
    sel_pot = st.multiselect("Potencial", ORD, default=ORD)

    # Modo técnico
    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("settings", 14, "#94a3b8")}Opções</div>',
        unsafe_allow_html=True,
    )
    modo_tecnico = st.toggle("🔧 Modo Técnico", value=False,
                              help="Métricas detalhadas, matrizes de confusão, importância das variáveis")

    # Filtrar dados
    mask = sev["y_Potencial"].isin(sel_pot)
    if zonas_disp:
        mask &= sev["Zona"].isin(sel_zonas)
    sev_f = sev[mask]

    # Stats
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">SEV seleccionadas</span>
        <span class="sidebar-stat-value">{len(sev_f)} / {len(sev)}</span>
    </div>
    """, unsafe_allow_html=True)

    has_aq = sev_f["y_Has_Aquifer"].sum() if "y_Has_Aquifer" in sev_f.columns else 0
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Com aquífero</span>
        <span class="sidebar-stat-value">{int(has_aq)} ({has_aq/len(sev_f)*100:.0f}%)</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption(RODAPE)


# ── Tabs ────────────────────────────────────────────────────────────────────────
tab_resumo, tab_modelos, tab_mapa, tab_perfil, tab_dados, tab_sobre = st.tabs([
    "📊 Visão Geral",
    "🏆 Modelos",
    "🗺️ Mapa",
    "🔍 Consultar SEV",
    "📋 Dados",
    "📖 Sobre",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — VISÃO GERAL
# ════════════════════════════════════════════════════════════════════════════════
with tab_resumo:
    # KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SEV analisadas", f"{len(sev):,}")
    k2.metric("Camadas", f"{len(cam):,}")
    k3.metric("Cenários geológicos", "9")

    if metricas is not None:
        t1_best = metricas[metricas.tarefa == "T1_camada"]
        if len(t1_best):
            best_acc = t1_best["accuracy"].max()
            k4.metric("T1 Accuracy (melhor)", f"{best_acc:.1%}")

        t2_best = metricas[metricas.tarefa == "T2_potencial"]
        if len(t2_best):
            best_acc = t2_best["accuracy"].max()
            k5.metric("T2 Accuracy (melhor)", f"{best_acc:.1%}")

    st.markdown("---")

    col_e, col_d = st.columns(2)

    with col_e:
        section("Distribuição das classes de camada", "bar_chart")
        dist_cam = cam["y_Layer_Class"].value_counts()
        fig = go.Figure()
        for classe in dist_cam.index:
            cor = COR_CAMADA.get(classe, "#999")
            nome = C.NOMES_CLASSES_PT.get(classe, classe)
            fig.add_trace(go.Bar(
                x=[nome], y=[dist_cam[classe]],
                name=nome, marker_color=cor,
                marker_line=dict(width=0),
                text=[dist_cam[classe]],
                textposition="outside",
                textfont=dict(size=12, color=cor),
            ))
        plotly_layout(fig, height=380, showlegend=False,
                      title=dict(text="Nº de camadas por classe", font=dict(size=13)),
                      yaxis=dict(title="Contagem"))
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        section("Distribuição do potencial", "speed")
        dist_pot = sev_f["y_Potencial"].value_counts().reindex(ORD, fill_value=0)
        fig = go.Figure()
        for classe in ORD:
            nome = C.NOMES_CLASSES_PT.get(classe, classe)
            fig.add_trace(go.Bar(
                x=[nome], y=[dist_pot.get(classe, 0)],
                name=nome, marker_color=COR[classe],
                marker_line=dict(width=0),
                text=[dist_pot.get(classe, 0)],
                textposition="outside",
                textfont=dict(size=14, color=COR[classe]),
            ))
        plotly_layout(fig, height=380, showlegend=False,
                      title=dict(text="Nº de SEV por potencial", font=dict(size=13)),
                      yaxis=dict(title="Contagem"))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Distribuição de confiança (se existirem previsões)
    if previsoes is not None and "confianca_potencial" in previsoes.columns:
        section("Distribuição de confiança do modelo", "speed")
        fig = px.histogram(
            previsoes, x="confianca_potencial",
            color="pred_potencial", nbins=25,
            color_discrete_map=COR,
            category_orders={"pred_potencial": ORD},
            barmode="overlay", opacity=0.75,
        )
        plotly_layout(fig, height=340,
                      title=dict(text="Confiança nas previsões de potencial", font=dict(size=13)),
                      xaxis=dict(title="Confiança", tickformat=".0%"),
                      yaxis=dict(title="Nº de SEV"),
                      legend_title="Classe prevista")
        st.plotly_chart(fig, use_container_width=True)

    # Histograma de resistividade
    if modo_tecnico:
        st.markdown("---")
        section("Resistividade por classe de camada", "science", "modo técnico")
        fig = go.Figure()
        for classe in C.CLASSES_CAMADA:
            sub = cam[cam["y_Layer_Class"] == classe]["log10_Resistivity"]
            if len(sub) > 0:
                nome = C.NOMES_CLASSES_PT.get(classe, classe)
                cor = COR_CAMADA.get(classe, "#999")
                fig.add_trace(go.Histogram(
                    x=sub, name=nome, opacity=0.5,
                    marker_color=cor, nbinsx=40,
                    histnorm="probability density",
                ))
        plotly_layout(fig, height=380, barmode="overlay",
                      title=dict(text="Distribuição de log₁₀(ρ) por classe", font=dict(size=13)),
                      xaxis=dict(title="log₁₀(Resistividade / Ω·m)"),
                      yaxis=dict(title="Densidade"),
                      legend=dict(font=dict(size=9)))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODELOS
# ════════════════════════════════════════════════════════════════════════════════
with tab_modelos:
    if metricas is None:
        st.info("Execute `python run_all.py` para gerar os resultados.")
    else:
        section("Comparação dos modelos", "leaderboard", "conjunto de teste (20%)")

        # T1 e T2 lado a lado
        col_t1, col_t2 = st.columns(2)

        with col_t1:
            section("T1 — Classificação de Camadas", "layers", "7 classes")
            t1 = metricas[metricas.tarefa == "T1_camada"].copy()
            if len(t1):
                fig = go.Figure()
                for metric_col, label in [("accuracy", "Accuracy"), ("f1_macro", "F1-macro"), ("kappa", "Kappa")]:
                    if metric_col in t1.columns:
                        fig.add_trace(go.Bar(
                            x=t1["modelo"], y=t1[metric_col],
                            name=label, text=t1[metric_col].round(3),
                            textposition="outside", textfont_size=10,
                        ))
                plotly_layout(fig, height=380, barmode="group",
                              yaxis=dict(range=[0, 1.12], title=None),
                              xaxis=dict(title=None),
                              legend_title="Métrica",
                              title=dict(text="T1 — Métricas por modelo", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)

        with col_t2:
            section("T2 — Potencial Hidrogeológico", "analytics", "3 classes")
            t2 = metricas[metricas.tarefa == "T2_potencial"].copy()
            if len(t2):
                fig = go.Figure()
                for metric_col, label in [("accuracy", "Accuracy"), ("f1_macro", "F1-macro"), ("kappa", "Kappa")]:
                    if metric_col in t2.columns:
                        fig.add_trace(go.Bar(
                            x=t2["modelo"], y=t2[metric_col],
                            name=label, text=t2[metric_col].round(3),
                            textposition="outside", textfont_size=10,
                        ))
                plotly_layout(fig, height=380, barmode="group",
                              yaxis=dict(range=[0, 1.12], title=None),
                              xaxis=dict(title=None),
                              legend_title="Métrica",
                              title=dict(text="T2 — Métricas por modelo", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # T3 — Profundidade
        section("T3 — Profundidade do Aquífero", "straighten", "regressão")
        t3 = metricas[metricas.tarefa == "T3_profundidade"].copy()
        if len(t3):
            k1, k2, k3 = st.columns(3)
            for i, (_, row) in enumerate(t3.iterrows()):
                col = [k1, k2, k3][i % 3]
                mae = row.get("MAE_m", "")
                label = f"{row['modelo']}"
                val = f"MAE: {mae} m" if pd.notna(mae) else "—"
                col.metric(label, val)

            # Scatter plot (se existir a figura)
            fig_path = C.DIR_FIGURAS / "04_profundidade_scatter.png"
            if fig_path.exists():
                st.image(str(fig_path), caption="Profundidade real vs prevista (T3 XGBoost directo)")

        st.markdown("---")

        # Matrizes de confusão
        if modo_tecnico:
            section("Matrizes de confusão", "grid_on", "modo técnico")
            col_cm1, col_cm2 = st.columns(2)
            with col_cm1:
                cm_path = C.DIR_RESULTADOS / "cm_T1.csv"
                if cm_path.exists():
                    cm = pd.read_csv(cm_path, index_col=0)
                    fig = px.imshow(
                        cm.values, text_auto=True,
                        x=list(cm.columns), y=list(cm.index),
                        color_continuous_scale=[[0, "#f0f4f8"], [0.5, "#6da9d6"], [1, "#0e4c7a"]],
                        labels=dict(x="Previsto", y="Real", color="Nº"),
                    )
                    plotly_layout(fig, height=420,
                                  title=dict(text="T1 — Classe de Camada", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=11, color="white"))
                    st.plotly_chart(fig, use_container_width=True)

            with col_cm2:
                cm_path = C.DIR_RESULTADOS / "cm_T2.csv"
                if cm_path.exists():
                    cm = pd.read_csv(cm_path, index_col=0)
                    fig = px.imshow(
                        cm.values, text_auto=True,
                        x=list(cm.columns), y=list(cm.index),
                        color_continuous_scale=[[0, "#fff7ed"], [0.5, "#f59e0b"], [1, "#b45309"]],
                        labels=dict(x="Previsto", y="Real", color="Nº"),
                    )
                    plotly_layout(fig, height=380,
                                  title=dict(text="T2 — Potencial", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=16, color="white"))
                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")

            # Importância das variáveis
            if importancias is not None and len(importancias):
                section("Variáveis mais importantes", "insights", "modo técnico")
                col_i1, col_i2 = st.columns(2)

                for col_dest, tarefa, titulo in [
                    (col_i1, "T1", "T1 — Classe de Camada (RF)"),
                    (col_i2, "T2", "T2 — Potencial (RF)")
                ]:
                    with col_dest:
                        im = importancias[importancias.tarefa == tarefa].nlargest(12, "importancia")
                        if len(im):
                            im = im.sort_values("importancia")
                            fig = go.Figure(go.Bar(
                                x=im["importancia"], y=im["variavel"],
                                orientation="h",
                                marker=dict(
                                    color=im["importancia"],
                                    colorscale=[[0, "#b3d4f0"], [1, "#1F6FB2"]],
                                    line=dict(width=0),
                                ),
                                text=im["importancia"].apply(lambda v: f"{v:.3f}"),
                                textposition="outside", textfont=dict(size=10),
                            ))
                            plotly_layout(fig, height=380,
                                          title=dict(text=titulo, font=dict(size=13)),
                                          yaxis=dict(title=None),
                                          xaxis=dict(title="Importância (Gini)"))
                            st.plotly_chart(fig, use_container_width=True)

            # LOSO
            fig_loso = C.DIR_FIGURAS / "06_loso_cenarios.png"
            if fig_loso.exists():
                st.markdown("---")
                section("LOSO — Leave-One-Scenario-Out", "shuffle", "modo técnico")
                st.image(str(fig_loso), caption="Accuracy por cenário geológico (T2) — treino em 8, teste no 9º")
                st.markdown(f"""
                <div class="info-box">
                    <span class="material-symbols-rounded">lightbulb</span>
                    <span>O LOSO mede se o modelo generaliza para geologia que <strong>nunca viu</strong>.
                    Cenários com accuracy alta (cunha salina, sanduíche) têm assinatura geofísica
                    distintiva; cenários com accuracy baixa (confinado profundo, lente) são ambíguos
                    pela resistividade sozinha.</span>
                </div>
                """, unsafe_allow_html=True)

        # Tabela completa
        section("Tabela completa de métricas", "table_chart")
        st.dataframe(metricas.round(4), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — MAPA
# ════════════════════════════════════════════════════════════════════════════════
with tab_mapa:
    section("Distribuição espacial das SEV", "map")

    st.markdown(f"""
    <div class="info-box">
        <span class="material-symbols-rounded">info</span>
        <span>As coordenadas são <strong>relativas</strong> (esquemáticas), não representam
        posições GPS reais. As cores indicam o potencial hidrogeológico.</span>
    </div>
    """, unsafe_allow_html=True)

    if "x_rel_m" in sev_f.columns and "y_rel_m" in sev_f.columns:
        # Usar previsões se existirem
        if previsoes is not None and "pred_potencial" in previsoes.columns:
            mapa_df = sev_f.merge(
                previsoes[["SEV_ID", "pred_potencial", "confianca_potencial"]],
                on="SEV_ID", how="left",
            )
            cor_col = "pred_potencial"
            cor_label = "Previsto"
        else:
            mapa_df = sev_f.copy()
            cor_col = "y_Potencial"
            cor_label = "Potencial"

        fig = px.scatter(
            mapa_df, x="x_rel_m", y="y_rel_m",
            color=cor_col, color_discrete_map=COR,
            hover_data=["SEV_ID", "Zona", "Dist_Costa_m", "Dist_Lagoa_m"],
            labels={"x_rel_m": "X (m)", "y_rel_m": "Y (m)", cor_col: cor_label},
            category_orders={cor_col: ORD},
        )
        fig.update_traces(marker=dict(size=7, opacity=0.75,
                                       line=dict(width=0.5, color="white")))
        plotly_layout(fig, height=600,
                      title=dict(text="Mapa das SEV por potencial", font=dict(size=13)),
                      legend_title=cor_label)
        st.plotly_chart(fig, use_container_width=True)

        # Mapa por zona
        if modo_tecnico and "Zona" in mapa_df.columns:
            fig = px.scatter(
                mapa_df, x="x_rel_m", y="y_rel_m",
                color="Zona",
                hover_data=["SEV_ID", "y_Potencial"],
                labels={"x_rel_m": "X (m)", "y_rel_m": "Y (m)"},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_traces(marker=dict(size=7, opacity=0.7))
            plotly_layout(fig, height=500,
                          title=dict(text="Distribuição por zona geográfica", font=dict(size=13)))
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Coordenadas relativas não disponíveis nos dados.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — CONSULTAR SEV
# ════════════════════════════════════════════════════════════════════════════════
with tab_perfil:
    section("Consulta individual de SEV", "search")

    sev_ids = sorted(sev_f["SEV_ID"].unique())
    sev_sel = st.selectbox("Seleccione uma SEV:", sev_ids)

    if sev_sel:
        st.markdown("---")
        cam_sel = cam[cam["SEV_ID"] == sev_sel].sort_values("Layer_Index")
        sev_info = sev[sev["SEV_ID"] == sev_sel].iloc[0]

        # KPIs da SEV
        k1, k2, k3, k4 = st.columns(4)

        potencial = sev_info.get("y_Potencial", "?")
        cor_pot = COR.get(potencial, "#999")
        nome_pot = C.NOMES_CLASSES_PT.get(potencial, potencial)
        k1.metric("Potencial", nome_pot)
        k2.metric("Zona", sev_info.get("Zona", "?"))
        k3.metric("Aquífero",
                   "✅ Sim" if sev_info.get("y_Has_Aquifer", 0) == 1 else "❌ Não")
        if sev_info.get("y_Has_Aquifer", 0) == 1:
            k4.metric("Prof. Aquífero",
                       f"{sev_info.get('y_Depth_To_Aquifer_Top_m', 0):.1f} m")
        else:
            k4.metric("Prof. Aquífero", "—")

        st.markdown("---")

        col1, col2 = st.columns([3, 2])

        with col1:
            section("Perfil geoeléctrico", "layers")

            # Gráfico de perfil (barras horizontais empilhadas por profundidade)
            fig = go.Figure()
            for _, row in cam_sel.iterrows():
                classe = row.get("y_Layer_Class", "desconhecido")
                cor = COR_CAMADA.get(classe, "#cccccc")
                nome = C.NOMES_CLASSES_PT.get(classe, classe)
                topo = row.get("Layer_Top_Depth_m", 0)
                esp = row.get("Layer_Thickness_m", 10)
                if pd.isna(esp):
                    esp = 20  # substrato
                rho = 10 ** row.get("log10_Resistivity", 1)

                fig.add_trace(go.Bar(
                    y=[esp], x=[rho], base=[topo],
                    orientation="h", marker_color=cor,
                    name=f"L{int(row['Layer_Index'])} — {nome}",
                    hovertemplate=(
                        f"<b>Camada {int(row['Layer_Index'])}</b><br>"
                        f"Classe: {nome}<br>"
                        f"ρ: {rho:.1f} Ω·m<br>"
                        f"Topo: {topo:.1f} m<br>"
                        f"Espessura: {esp:.1f} m<extra></extra>"
                    ),
                    text=[f"{rho:.0f} Ω·m"],
                    textposition="inside",
                    textfont=dict(size=10, color="white"),
                ))

            fig.update_layout(barmode="stack")
            fig.update_xaxes(type="log", title="Resistividade (Ω·m)")
            fig.update_yaxes(autorange="reversed", title="Profundidade (m)")
            plotly_layout(fig, height=420,
                          title=dict(text=f"Perfil — {sev_sel}", font=dict(size=13)),
                          showlegend=True,
                          legend=dict(font=dict(size=9), y=-0.15, orientation="h"))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            section("Classificação", "check_circle")

            # Card de potencial
            st.markdown(
                f'<div style="background:{cor_pot};padding:24px;border-radius:10px;'
                f'text-align:center;color:white;margin-bottom:16px;">'
                f'<div style="font-size:14px;opacity:0.9;margin-bottom:4px;">POTENCIAL</div>'
                f'<div style="font-size:28px;font-weight:700;">{nome_pot}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Detalhes
            st.markdown(f"**Dist. Costa:** {sev_info.get('Dist_Costa_m', '?'):.0f} m")
            st.markdown(f"**Dist. Lagoa:** {sev_info.get('Dist_Lagoa_m', '?'):.0f} m")

            if sev_info.get("y_Has_Aquifer", 0) == 1:
                st.markdown(f"**Qualidade água:** {sev_info.get('y_Water_Quality_Best', '?')}")
                st.markdown(f"**Melhor camada:** {int(sev_info.get('y_Best_Layer_Index', 0))}")

            # Previsão do modelo
            if previsoes is not None:
                prev_sel = previsoes[previsoes["SEV_ID"] == sev_sel]
                if len(prev_sel):
                    st.markdown("---")
                    r = prev_sel.iloc[0]
                    pred = r.get("pred_potencial", "?")
                    conf = r.get("confianca_potencial", 0)
                    inc = r.get("incerto", False)
                    nome_pred = C.NOMES_CLASSES_PT.get(pred, pred)

                    st.markdown(f"**Previsão do modelo:** {nome_pred}")
                    st.markdown(f"**Confiança:** {conf:.0%}")
                    if inc:
                        st.warning("⚠️ Confiança baixa — resultado incerto")

        # Tabela de camadas
        section("Tabela de camadas", "table_chart")
        cols_tab = ["Layer_Index", "log10_Resistivity", "Layer_Top_Depth_m",
                     "Layer_Thickness_m", "y_Layer_Class", "y_Water_Class", "y_SDT_mg_L"]
        cols_exist = [c for c in cols_tab if c in cam_sel.columns]
        rename = {
            "Layer_Index": "Camada", "log10_Resistivity": "log₁₀(ρ)",
            "Layer_Top_Depth_m": "Topo (m)", "Layer_Thickness_m": "Espessura (m)",
            "y_Layer_Class": "Classe", "y_Water_Class": "Água", "y_SDT_mg_L": "SDT (mg/L)",
        }
        st.dataframe(
            cam_sel[cols_exist].rename(columns=rename).round(2),
            use_container_width=True, hide_index=True,
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — DADOS
# ════════════════════════════════════════════════════════════════════════════════
with tab_dados:
    section("Exportação de dados", "database")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SEV (total)", len(sev))
    k2.metric("Camadas (total)", len(cam))
    k3.metric("Com aquífero", int(sev["y_Has_Aquifer"].sum()))
    k4.metric("Zonas", sev["Zona"].nunique() if "Zona" in sev.columns else "—")

    section("Dados por SEV", "table_chart")
    cols_sev = ["SEV_ID", "Zona", "Dist_Costa_m", "Dist_Lagoa_m",
                "y_Potencial", "y_Has_Aquifer", "y_Depth_To_Aquifer_Top_m",
                "y_Water_Quality_Best"]
    cols_sev_exist = [c for c in cols_sev if c in sev_f.columns]
    st.dataframe(sev_f[cols_sev_exist].round(1), use_container_width=True,
                  hide_index=True, height=400)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "⬇️ Descarregar SEVs (CSV)",
            sev_f[cols_sev_exist].to_csv(index=False).encode("utf-8"),
            "sevs_cabo_ledo.csv", "text/csv",
            use_container_width=True,
        )
    with col_d2:
        if previsoes is not None:
            st.download_button(
                "⬇️ Descarregar previsões (CSV)",
                previsoes.to_csv(index=False).encode("utf-8"),
                "previsoes_cabo_ledo.csv", "text/csv",
                use_container_width=True,
            )

    if modo_tecnico and metricas is not None:
        st.markdown("---")
        section("Métricas (exportar)", "analytics", "modo técnico")
        st.download_button(
            "⬇️ Descarregar métricas (CSV)",
            metricas.to_csv(index=False).encode("utf-8"),
            "metricas_cabo_ledo.csv", "text/csv",
            use_container_width=True,
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — SOBRE
# ════════════════════════════════════════════════════════════════════════════════
with tab_sobre:
    section("Sobre o projecto", "info")

    st.markdown(COMO_FUNCIONA_TEXTO)

    st.markdown("---")

    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown("""
        #### Limitações

        - **Dados simulados** — não são medições reais de campo
        - 1 500 SEV geradas por simulação (9 cenários geológicos)
        - Coordenadas relativas (sem GPS real)
        - Modelo de inversão 1D simplificado
        - Validação final requer dados de campo
        """)

    with col_l2:
        st.markdown("""
        #### Próximos passos

        1. Obter dados GPS das 4 SEV reais do relatório
        2. Obter dados de furos de prospecção para validação
        3. Recolher novas SEV com equipamento de campo
        4. Revalidar modelos com dados reais
        5. Incluir informação litológica de furos
        """)

    st.markdown("---")

    st.markdown("""
    #### Modelos utilizados

    | Tarefa | Modelo | Descrição |
    |--------|--------|-----------|
    | **T1** | RF / XGBoost | Classificação de camadas em 7 classes litológicas |
    | **T2** | RF / XGBoost | Classificação do potencial (baixo/médio/alto) |
    | **T3** | XGBoost / Duas Etapas | Regressão da profundidade do aquífero |
    | **T4** | RF / XGBoost | Regressão da salinidade (SDT mg/L) |
    """)

    if modo_tecnico:
        st.markdown("---")
        section("Referência de baseline", "science", "modo técnico")
        ref_path = C.DIR_DOCS / "baseline_referencia.json"
        if ref_path.exists():
            with open(ref_path, "r") as f:
                ref = json.load(f)
            st.json(ref)

    st.markdown("---")
    st.caption(RODAPE)
