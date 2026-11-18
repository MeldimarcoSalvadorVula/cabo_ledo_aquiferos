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
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ───────────────────────────────────────────────────────────────────
COR = CORES_POTENCIAL
COR_CAMADA = CORES_CAMADA
ORD = ["baixo", "medio", "alto"]


# ── Helper: inline Material Symbol icon ─────────────────────────────────────────
def icon(name, size=20, color=None):
    """Retorna span com ícone Material Symbols. Se color=None, usa a cor do tema."""
    c = f"color:{color};" if color else ""
    return (f'<span class="material-symbols-rounded" '
            f'style="font-size:{size}px;{c}vertical-align:middle;'
            f'margin-right:6px">{name}</span>')


def section(title, icon_name, subtitle=None):
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">'
        f'{icon(icon_name, 18)}{title}{sub}</div>',
        unsafe_allow_html=True,
    )


# ── CSS + Fonts ─────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
      rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap"
      rel="stylesheet">
""", unsafe_allow_html=True)

# Detectar se está em dark mode via Streamlit
_is_dark = False
try:
    import streamlit.components.v1 as _comp
    # Heurística: background escuro = dark mode
    _bg = st.get_option("theme.backgroundColor") or "#F2F6FB"
    # Se o primeiro byte (R) for < 0x60, é escuro
    _r = int(_bg.lstrip("#")[:2], 16) if _bg.startswith("#") else 200
    _is_dark = _r < 96
except Exception:
    pass

st.markdown("""<style>
/* ── BASE ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}
.block-container { padding-top: 1.2rem; max-width: 1320px; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d2137 0%, #163a5c 100%);
    color: #f1f5f9;
    padding: 22px 26px;
    border-radius: 10px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 16px;
    border: 1px solid rgba(31,111,178,0.3);
    box-shadow: 0 2px 12px rgba(13,33,55,0.15);
}
.hero-icon {
    width: 48px; height: 48px; min-width: 48px;
    background: rgba(31,111,178,0.2);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    border: 1px solid rgba(31,111,178,0.3);
}
.hero-icon .material-symbols-rounded { font-size: 26px; color: #5eb8ff; }
.hero-text h1 {
    color: #ffffff; margin: 0;
    font-size: 1.15rem; font-weight: 600;
    letter-spacing: -0.01em; line-height: 1.4;
}
.hero-text p {
    color: #a3bdd4; margin: 4px 0 0;
    font-size: 0.78rem; font-weight: 400;
    letter-spacing: 0.01em; line-height: 1.5;
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.3);
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 14px;
    font-size: 0.8rem;
    display: flex;
    align-items: center;
    gap: 10px;
    line-height: 1.55;
}
.disclaimer .material-symbols-rounded {
    font-size: 18px; color: #f59e0b; flex-shrink: 0;
}

/* ── KPI cards ── */
[data-testid=stMetric] {
    border-radius: 8px;
    padding: 16px 18px 14px;
    border: 1px solid rgba(31,111,178,0.15);
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
}
[data-testid=stMetric]:hover {
    border-color: rgba(31,111,178,0.35);
    box-shadow: 0 2px 8px rgba(31,111,178,0.1);
}
[data-testid=stMetricLabel] {
    font-size: 0.68rem !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.65;
}
[data-testid=stMetricValue] {
    font-size: 1.3rem !important;
    font-weight: 700;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: transparent;
    border-bottom: 1px solid rgba(128,128,128,0.2);
    padding: 0;
    margin-bottom: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0;
    padding: 10px 20px;
    font-weight: 500;
    font-size: 0.84rem;
    opacity: 0.6;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    background: transparent !important;
    white-space: nowrap;
    transition: opacity 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover { opacity: 0.85; }
.stTabs [aria-selected="true"] {
    opacity: 1 !important;
    font-weight: 600;
    border-bottom-color: #1F6FB2 !important;
    background: transparent !important;
    box-shadow: none !important;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.92rem;
    font-weight: 600;
    padding: 0 0 8px 0;
    margin: 6px 0 14px 0;
    border-bottom: 1px solid rgba(128,128,128,0.2);
    display: flex;
    align-items: center;
    line-height: 1;
}
.section-header .material-symbols-rounded {
    font-size: 18px; line-height: 1; vertical-align: middle;
    color: #1F6FB2;
}
.section-sub {
    font-weight: 400;
    opacity: 0.5;
    font-size: 0.78rem;
    margin-left: 8px;
}

/* ── Sidebar ── */
.sidebar-brand {
    display: flex; align-items: center; gap: 12px;
    padding: 4px 0 16px;
    border-bottom: 1px solid rgba(128,128,128,0.2);
    margin-bottom: 18px;
}
.sidebar-brand-icon {
    width: 38px; height: 38px; min-width: 38px;
    background: linear-gradient(135deg, #1a6fb4, #2d8fd5);
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 2px 6px rgba(26,111,180,0.25);
}
.sidebar-brand-icon .material-symbols-rounded {
    font-size: 20px; color: #fff;
}
.sidebar-brand-text {
    font-size: 0.88rem; font-weight: 600;
    line-height: 1.25;
}
.sidebar-brand-text span {
    font-size: 0.7rem; font-weight: 400;
    opacity: 0.6;
    display: block; margin-top: 2px;
}
.sidebar-section {
    font-size: 0.65rem; font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.5;
    margin: 20px 0 8px;
    display: flex; align-items: center; gap: 5px;
    line-height: 1;
}
.sidebar-section .material-symbols-rounded {
    font-size: 13px; opacity: 0.7; line-height: 1;
}
.sidebar-stat {
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 8px;
    padding: 11px 14px;
    margin-top: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.sidebar-stat-label {
    font-size: 0.76rem;
    opacity: 0.6;
}
.sidebar-stat-value {
    font-size: 0.88rem; font-weight: 700;
}
.sidebar-footer {
    padding: 12px 0 0;
    margin-top: 16px;
    border-top: 1px solid rgba(128,128,128,0.2);
    font-size: 0.72rem;
    opacity: 0.5;
    line-height: 1.5;
}

/* ── Info box ── */
.info-box {
    background: rgba(31,111,178,0.06);
    border: 1px solid rgba(31,111,178,0.2);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 10px 0;
    font-size: 0.82rem;
    display: flex;
    align-items: flex-start;
    gap: 10px;
    line-height: 1.6;
}
.info-box .material-symbols-rounded {
    font-size: 18px; color: #1F6FB2; margin-top: 1px; flex-shrink: 0;
}

/* ── Misc ── */
[data-testid="stDataFrame"] {
    border-radius: 8px; overflow: hidden;
    border: 1px solid rgba(128,128,128,0.2);
}
[data-testid="stDownloadButton"] button {
    border: 1px solid rgba(128,128,128,0.25) !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    border-radius: 8px !important;
    transition: all 0.15s ease !important;
}
[data-testid="stDownloadButton"] button:hover {
    border-color: #1F6FB2 !important;
}
hr {
    border-color: rgba(128,128,128,0.2) !important;
    margin: 18px 0 !important;
    opacity: 1 !important;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid=stHeader] {
    backdrop-filter: blur(8px);
}

/* ── Potencial card ── */
.pot-card {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    color: white;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
}
.pot-card-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.9;
    margin-bottom: 6px;
}
.pot-card-value {
    font-size: 1.6rem;
    font-weight: 700;
    line-height: 1.2;
}

/* ── Detail row ── */
.detail-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid rgba(128,128,128,0.15);
    font-size: 0.84rem;
}
.detail-label { opacity: 0.6; }
.detail-value { font-weight: 600; }

/* ── Responsive ── */
@media (max-width: 768px) {
    .hero { padding: 16px 18px; gap: 12px; }
    .hero-text h1 { font-size: 1rem; }
    .hero-icon { width: 40px; height: 40px; min-width: 40px; }
    .block-container { padding-top: 1rem; }
    [data-testid=stMetric] { padding: 12px 14px 10px; }
    [data-testid=stMetricValue] { font-size: 1.1rem !important; }
}
</style>""", unsafe_allow_html=True)


# ── Plotly helper ───────────────────────────────────────────────────────────────
# Cores adaptativas: Plotly não lê CSS vars, por isso usamos a detecção Python
_PLOT_TEXT = "#B8C5D4" if _is_dark else "#334155"
_PLOT_GRID = "rgba(255,255,255,0.08)" if _is_dark else "rgba(0,0,0,0.06)"
_PLOT_LEGEND_BG = "rgba(22,35,53,0.9)" if _is_dark else "rgba(255,255,255,0.95)"
_PLOT_LEGEND_BORDER = "#2E4460" if _is_dark else "#D6DEE8"
_PLOT_LEGEND_TEXT = "#B8C5D4" if _is_dark else "#475569"


def plotly_layout(fig, height=380, **kwargs):
    """Aplica layout profissional a qualquer gráfico Plotly."""
    legend_defaults = dict(
        bgcolor=_PLOT_LEGEND_BG,
        bordercolor=_PLOT_LEGEND_BORDER,
        borderwidth=1,
        font=dict(size=11, color=_PLOT_LEGEND_TEXT),
    )
    if "legend" in kwargs:
        legend_defaults.update(kwargs.pop("legend"))
    fig.update_layout(
        height=height,
        margin=dict(t=40, b=24, l=24, r=24),
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color=_PLOT_TEXT),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=legend_defaults,
        **kwargs,
    )
    fig.update_xaxes(gridcolor=_PLOT_GRID, zeroline=False)
    fig.update_yaxes(gridcolor=_PLOT_GRID, zeroline=False)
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
    <span class="material-symbols-rounded">warning</span>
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
            Cabo Ledo<span>Potencial Aquífero &middot; v2.0</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Filtros
    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("tune", 14)}Filtros</div>',
        unsafe_allow_html=True,
    )

    # Filtro por zona
    zonas_disp = sorted(sev["Zona"].unique()) if "Zona" in sev.columns else []
    sel_zonas = st.multiselect("Zona geográfica", zonas_disp, default=zonas_disp)

    # Filtro por potencial
    sel_pot = st.multiselect("Nível de potencial", ORD, default=ORD)

    # Opções
    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("settings", 14)}Configuração</div>',
        unsafe_allow_html=True,
    )
    modo_tecnico = st.toggle("Modo Técnico", value=False,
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
    pct_aq = has_aq / len(sev_f) * 100 if len(sev_f) > 0 else 0
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Com aquífero</span>
        <span class="sidebar-stat-value">{int(has_aq)} ({pct_aq:.0f}%)</span>
    </div>
    """, unsafe_allow_html=True)

    # Rodapé da sidebar
    st.markdown(f"""
    <div class="sidebar-footer">
        {RODAPE}
    </div>
    """, unsafe_allow_html=True)


# ── Tabs ────────────────────────────────────────────────────────────────────────
tab_resumo, tab_modelos, tab_mapa, tab_perfil, tab_dados, tab_sobre = st.tabs([
    "Visão Geral",
    "Modelos",
    "Mapa",
    "Consultar SEV",
    "Dados",
    "Sobre",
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
                      title=dict(text="N.º de camadas por classe", font=dict(size=13)),
                      yaxis=dict(title="Contagem"))
        st.plotly_chart(fig, width="stretch")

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
                      title=dict(text="N.º de SEV por potencial", font=dict(size=13)),
                      yaxis=dict(title="Contagem"))
        st.plotly_chart(fig, width="stretch")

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
                      yaxis=dict(title="N.º de SEV"),
                      legend_title="Classe prevista")
        st.plotly_chart(fig, width="stretch")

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
                      title=dict(text="Distribuição de log\u2081\u2080(\u03c1) por classe", font=dict(size=13)),
                      xaxis=dict(title="log\u2081\u2080(Resistividade / \u03a9\u00b7m)"),
                      yaxis=dict(title="Densidade"),
                      legend=dict(font=dict(size=9)))
        st.plotly_chart(fig, width="stretch")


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
                st.plotly_chart(fig, width="stretch")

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
                st.plotly_chart(fig, width="stretch")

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
                        labels=dict(x="Previsto", y="Real", color="N.º"),
                    )
                    plotly_layout(fig, height=420,
                                  title=dict(text="T1 — Classe de Camada", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=11, color="white"))
                    st.plotly_chart(fig, width="stretch")

            with col_cm2:
                cm_path = C.DIR_RESULTADOS / "cm_T2.csv"
                if cm_path.exists():
                    cm = pd.read_csv(cm_path, index_col=0)
                    fig = px.imshow(
                        cm.values, text_auto=True,
                        x=list(cm.columns), y=list(cm.index),
                        color_continuous_scale=[[0, "#fff7ed"], [0.5, "#f59e0b"], [1, "#b45309"]],
                        labels=dict(x="Previsto", y="Real", color="N.º"),
                    )
                    plotly_layout(fig, height=380,
                                  title=dict(text="T2 — Potencial", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=16, color="white"))
                    st.plotly_chart(fig, width="stretch")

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
                            st.plotly_chart(fig, width="stretch")

            # LOSO
            fig_loso = C.DIR_FIGURAS / "06_loso_cenarios.png"
            if fig_loso.exists():
                st.markdown("---")
                section("LOSO — Leave-One-Scenario-Out", "shuffle", "modo técnico")
                st.image(str(fig_loso), caption="Accuracy por cenário geológico (T2) — treino em 8, teste no 9.º")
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
        st.dataframe(metricas.round(4), width="stretch", hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — MAPA
# ════════════════════════════════════════════════════════════════════════════════
with tab_mapa:
    section("Distribuição espacial das SEV", "map")

    st.markdown(f"""
    <div class="info-box">
        <span class="material-symbols-rounded">info</span>
        <span><strong>Localização esquemática (coordenadas fictícias).</strong>
        As posições apresentadas são aproximações geradas computacionalmente,
        não representam medições GPS reais. As SEVs REAL_SEV1..4 têm posição
        a confirmar pelo orientador.</span>
    </div>
    """, unsafe_allow_html=True)

    # Carregar GPS fictício
    gps_path = C.GPS_FICTICIO
    if gps_path.exists():
        gps = pd.read_csv(gps_path)
        # Usar previsões se existirem
        if previsoes is not None and "pred_potencial" in previsoes.columns:
            mapa_df = sev_f.merge(gps[["SEV_ID", "Latitude", "Longitude"]],
                                  on="SEV_ID", how="left")
            mapa_df = mapa_df.merge(
                previsoes[["SEV_ID", "pred_potencial", "confianca_potencial"]],
                on="SEV_ID", how="left",
            )
            cor_col = "pred_potencial"
            cor_label = "Previsto"
        else:
            mapa_df = sev_f.merge(gps[["SEV_ID", "Latitude", "Longitude"]],
                                  on="SEV_ID", how="left")
            cor_col = "y_Potencial"
            cor_label = "Potencial"

        # Remover linhas sem coordenadas
        mapa_df = mapa_df.dropna(subset=["Latitude", "Longitude"])

        if len(mapa_df) > 0:
            # Marcar SEVs reais como "posição a confirmar"
            mapa_df["Nota"] = mapa_df["SEV_ID"].apply(
                lambda x: "posição a confirmar" if x.startswith("REAL_") else ""
            )

            fig = px.scatter_mapbox(
                mapa_df, lat="Latitude", lon="Longitude",
                color=cor_col, color_discrete_map=COR,
                hover_data=["SEV_ID", "Zona", "Dist_Costa_m", "Dist_Lagoa_m", "Nota"],
                labels={cor_col: cor_label},
                category_orders={cor_col: ORD},
                zoom=12, height=620,
            )
            fig.update_layout(
                mapbox_style="open-street-map",
                margin=dict(t=10, b=10, l=10, r=10),
            )
            fig.update_traces(marker=dict(size=8, opacity=0.8))
            st.plotly_chart(fig, width="stretch")

            # Mapa por zona (modo técnico)
            if modo_tecnico and "Zona" in mapa_df.columns:
                fig = px.scatter_mapbox(
                    mapa_df, lat="Latitude", lon="Longitude",
                    color="Zona",
                    hover_data=["SEV_ID", "y_Potencial"],
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    zoom=12, height=500,
                )
                fig.update_layout(
                    mapbox_style="open-street-map",
                    margin=dict(t=10, b=10, l=10, r=10),
                )
                fig.update_traces(marker=dict(size=7, opacity=0.7))
                st.plotly_chart(fig, width="stretch")
        else:
            st.warning("Nenhuma SEV com coordenadas disponíveis.")

    elif "x_rel_m" in sev_f.columns and "y_rel_m" in sev_f.columns:
        # Fallback: coordenadas relativas
        st.markdown("""
        <div class="info-box">
            <span class="material-symbols-rounded">warning</span>
            <span>GPS fictício não encontrado. A usar coordenadas relativas (m).</span>
        </div>
        """, unsafe_allow_html=True)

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
            hover_data=["SEV_ID", "Zona"],
            labels={"x_rel_m": "X (m)", "y_rel_m": "Y (m)", cor_col: cor_label},
            category_orders={cor_col: ORD},
        )
        fig.update_traces(marker=dict(size=7, opacity=0.75,
                                       line=dict(width=0.5, color="white")))
        plotly_layout(fig, height=600,
                      title=dict(text="Mapa das SEV por potencial", font=dict(size=13)),
                      legend_title=cor_label)
        st.plotly_chart(fig, width="stretch")

    else:
        st.warning("Coordenadas não disponíveis nos dados.")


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

        has_aquifer = sev_info.get("y_Has_Aquifer", 0) == 1
        k3.metric("Aquífero", "Sim" if has_aquifer else "Não")
        if has_aquifer:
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
                        f"\u03c1: {rho:.1f} \u03a9\u00b7m<br>"
                        f"Topo: {topo:.1f} m<br>"
                        f"Espessura: {esp:.1f} m<extra></extra>"
                    ),
                    text=[f"{rho:.0f} \u03a9\u00b7m"],
                    textposition="inside",
                    textfont=dict(size=10, color="white"),
                ))

            fig.update_layout(barmode="stack")
            fig.update_xaxes(type="log", title="Resistividade (\u03a9\u00b7m)")
            fig.update_yaxes(autorange="reversed", title="Profundidade (m)")
            plotly_layout(fig, height=420,
                          title=dict(text=f"Perfil — {sev_sel}", font=dict(size=13)),
                          showlegend=True,
                          legend=dict(font=dict(size=9), y=-0.15, orientation="h"))
            st.plotly_chart(fig, width="stretch")

        with col2:
            section("Classificação", "check_circle")

            # Card de potencial
            st.markdown(
                f'<div class="pot-card" style="background:{cor_pot};">'
                f'<div class="pot-card-label">Potencial Hidrogeológico</div>'
                f'<div class="pot-card-value">{nome_pot}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Detalhes
            dist_costa = sev_info.get("Dist_Costa_m", "?")
            dist_lagoa = sev_info.get("Dist_Lagoa_m", "?")
            st.markdown(f"""
            <div class="detail-row">
                <span class="detail-label">Dist. Costa</span>
                <span class="detail-value">{dist_costa:.0f} m</span>
            </div>
            <div class="detail-row">
                <span class="detail-label">Dist. Lagoa</span>
                <span class="detail-value">{dist_lagoa:.0f} m</span>
            </div>
            """, unsafe_allow_html=True)

            if has_aquifer:
                qual = sev_info.get("y_Water_Quality_Best", "?")
                best_l = int(sev_info.get("y_Best_Layer_Index", 0))
                st.markdown(f"""
                <div class="detail-row">
                    <span class="detail-label">Qualidade água</span>
                    <span class="detail-value">{qual}</span>
                </div>
                <div class="detail-row">
                    <span class="detail-label">Melhor camada</span>
                    <span class="detail-value">{best_l}</span>
                </div>
                """, unsafe_allow_html=True)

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

                    st.markdown(f"""
                    <div class="detail-row">
                        <span class="detail-label">Previsão modelo</span>
                        <span class="detail-value">{nome_pred}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">Confiança</span>
                        <span class="detail-value">{conf:.0%}</span>
                    </div>
                    """, unsafe_allow_html=True)
                    if inc:
                        st.markdown("""
                        <div class="info-box" style="border-color:#fbbf24; background:#fffbeb;">
                            <span class="material-symbols-rounded" style="color:#d97706;">warning</span>
                            <span style="color:#92400e;">Confiança baixa — resultado incerto</span>
                        </div>
                        """, unsafe_allow_html=True)

        # Tabela de camadas
        section("Tabela de camadas", "table_chart")
        cols_tab = ["Layer_Index", "log10_Resistivity", "Layer_Top_Depth_m",
                     "Layer_Thickness_m", "y_Layer_Class", "y_Water_Class", "y_SDT_mg_L"]
        cols_exist = [c for c in cols_tab if c in cam_sel.columns]
        rename = {
            "Layer_Index": "Camada", "log10_Resistivity": "log\u2081\u2080(\u03c1)",
            "Layer_Top_Depth_m": "Topo (m)", "Layer_Thickness_m": "Espessura (m)",
            "y_Layer_Class": "Classe", "y_Water_Class": "Água", "y_SDT_mg_L": "SDT (mg/L)",
        }
        st.dataframe(
            cam_sel[cols_exist].rename(columns=rename).round(2),
            width="stretch", hide_index=True,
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
    st.dataframe(sev_f[cols_sev_exist].round(1), width="stretch",
                  hide_index=True, height=400)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "Descarregar SEVs (CSV)",
            sev_f[cols_sev_exist].to_csv(index=False).encode("utf-8"),
            "sevs_cabo_ledo.csv", "text/csv",
            width="stretch",
        )
    with col_d2:
        if previsoes is not None:
            st.download_button(
                "Descarregar previsões (CSV)",
                previsoes.to_csv(index=False).encode("utf-8"),
                "previsoes_cabo_ledo.csv", "text/csv",
                width="stretch",
            )

    if modo_tecnico and metricas is not None:
        st.markdown("---")
        section("Métricas (exportar)", "analytics", "modo técnico")
        st.download_button(
            "Descarregar métricas (CSV)",
            metricas.to_csv(index=False).encode("utf-8"),
            "metricas_cabo_ledo.csv", "text/csv",
            width="stretch",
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
    st.markdown(f"""
    <div class="sidebar-footer" style="text-align:center;">
        {RODAPE}
    </div>
    """, unsafe_allow_html=True)
