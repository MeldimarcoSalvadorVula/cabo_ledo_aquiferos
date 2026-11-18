# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard profissional do projecto Cabo Ledo v2.2.

Modo público: 4 separadores (Resumo, Mapa, Consultar, Como Funciona).
Modo técnico: adiciona Modelos e Dados.

Executar:  streamlit run app/app_streamlit.py
"""
import io
import json
import sys
from pathlib import Path

# Garantir que a raiz do projecto está no path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

# Forçar importação do config.py correcto (raiz do projecto)
import importlib
import config as C
C = importlib.reload(C)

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
SEMAFORO = {"alto": "✔", "medio": "!", "baixo": "✖"}
SEMAFORO_COR = {"alto": "#16a34a", "medio": "#d97706", "baixo": "#dc2626"}
NOMES_POTENCIAL_PT = {"alto": "ALTO", "medio": "MÉDIO", "baixo": "BAIXO"}
NOMES_AGUA_PT = {"doce": "doce", "salobra": "salobra", "salgada": "salgada",
                 "sem_aquifero": "sem aquífero", "nao_aplicavel": "sem aquífero"}


# ── Helper: inline Material Symbol icon ─────────────────────────────────────────
def icon(name, size=20, color=None):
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

_is_dark = False
try:
    _bg = st.get_option("theme.backgroundColor") or "#F2F6FB"
    _r = int(_bg.lstrip("#")[:2], 16) if _bg.startswith("#") else 200
    _is_dark = _r < 96
except Exception:
    pass

st.markdown("""<style>
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
}
.block-container { padding-top: 1.2rem; max-width: 1320px; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d2137 0%, #163a5c 100%);
    color: #f1f5f9; padding: 22px 26px; border-radius: 10px;
    margin-bottom: 12px; display: flex; align-items: center; gap: 16px;
    border: 1px solid rgba(31,111,178,0.3);
    box-shadow: 0 2px 12px rgba(13,33,55,0.15);
}
.hero-icon {
    width: 48px; height: 48px; min-width: 48px;
    background: rgba(31,111,178,0.2); border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    border: 1px solid rgba(31,111,178,0.3);
}
.hero-icon .material-symbols-rounded { font-size: 26px; color: #5eb8ff; }
.hero-text h1 { color: #fff; margin: 0; font-size: 1.15rem; font-weight: 600; line-height: 1.4; }
.hero-text p { color: #a3bdd4; margin: 4px 0 0; font-size: 0.78rem; font-weight: 400; line-height: 1.5; }

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.3);
    border-radius: 8px; padding: 10px 16px; margin-bottom: 14px;
    font-size: 0.8rem; display: flex; align-items: center; gap: 10px; line-height: 1.55;
}
.disclaimer .material-symbols-rounded { font-size: 18px; color: #f59e0b; flex-shrink: 0; }

/* ── KPI cards ── */
[data-testid=stMetric] {
    border-radius: 8px; padding: 16px 18px 14px;
    border: 1px solid rgba(31,111,178,0.15);
    transition: box-shadow 0.15s ease;
}
[data-testid=stMetric]:hover { border-color: rgba(31,111,178,0.35); box-shadow: 0 2px 8px rgba(31,111,178,0.1); }
[data-testid=stMetricLabel] { font-size: 0.68rem !important; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.65; }
[data-testid=stMetricValue] { font-size: 1.3rem !important; font-weight: 700; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 0; background: transparent; border-bottom: 1px solid rgba(128,128,128,0.2); padding: 0; margin-bottom: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 0; padding: 10px 20px; font-weight: 500; font-size: 0.84rem; opacity: 0.6; border-bottom: 2px solid transparent; margin-bottom: -1px; background: transparent !important; white-space: nowrap; }
.stTabs [data-baseweb="tab"]:hover { opacity: 0.85; }
.stTabs [aria-selected="true"] { opacity: 1 !important; font-weight: 600; border-bottom-color: #1F6FB2 !important; background: transparent !important; }

/* ── Section headers ── */
.section-header { font-size: 0.92rem; font-weight: 600; padding: 0 0 8px 0; margin: 6px 0 14px 0; border-bottom: 1px solid rgba(128,128,128,0.2); display: flex; align-items: center; line-height: 1; }
.section-header .material-symbols-rounded { font-size: 18px; line-height: 1; color: #1F6FB2; }
.section-sub { font-weight: 400; opacity: 0.5; font-size: 0.78rem; margin-left: 8px; }

/* ── Sidebar ── */
.sidebar-brand { display: flex; align-items: center; gap: 12px; padding: 4px 0 16px; border-bottom: 1px solid rgba(128,128,128,0.2); margin-bottom: 18px; }
.sidebar-brand-icon { width: 38px; height: 38px; min-width: 38px; background: linear-gradient(135deg, #1a6fb4, #2d8fd5); border-radius: 9px; display: flex; align-items: center; justify-content: center; box-shadow: 0 2px 6px rgba(26,111,180,0.25); }
.sidebar-brand-icon .material-symbols-rounded { font-size: 20px; color: #fff; }
.sidebar-brand-text { font-size: 0.88rem; font-weight: 600; line-height: 1.25; }
.sidebar-brand-text span { font-size: 0.7rem; font-weight: 400; opacity: 0.6; display: block; margin-top: 2px; }
.sidebar-section { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.5; margin: 20px 0 8px; display: flex; align-items: center; gap: 5px; line-height: 1; }
.sidebar-section .material-symbols-rounded { font-size: 13px; opacity: 0.7; }
.sidebar-stat { border: 1px solid rgba(128,128,128,0.2); border-radius: 8px; padding: 11px 14px; margin-top: 8px; display: flex; align-items: center; justify-content: space-between; }
.sidebar-stat-label { font-size: 0.76rem; opacity: 0.6; }
.sidebar-stat-value { font-size: 0.88rem; font-weight: 700; }
.sidebar-footer { padding: 12px 0 0; margin-top: 16px; border-top: 1px solid rgba(128,128,128,0.2); font-size: 0.72rem; opacity: 0.5; line-height: 1.5; }

/* ── Info box ── */
.info-box { background: rgba(31,111,178,0.06); border: 1px solid rgba(31,111,178,0.2); border-radius: 8px; padding: 12px 16px; margin: 10px 0; font-size: 0.82rem; display: flex; align-items: flex-start; gap: 10px; line-height: 1.6; }
.info-box .material-symbols-rounded { font-size: 18px; color: #1F6FB2; margin-top: 1px; flex-shrink: 0; }

/* ── Potencial card ── */
.pot-card { padding: 20px; border-radius: 10px; text-align: center; color: white; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); }
.pot-card-label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.9; margin-bottom: 6px; }
.pot-card-value { font-size: 1.6rem; font-weight: 700; line-height: 1.2; }

/* ── Semaforo ── */
.semaforo { display: flex; align-items: center; gap: 12px; padding: 16px 20px; border-radius: 10px; margin: 12px 0; font-size: 1rem; font-weight: 600; color: white; }
.semaforo-icon { font-size: 2rem; }

/* ── Detail row ── */
.detail-row { display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px solid rgba(128,128,128,0.15); font-size: 0.84rem; }
.detail-label { opacity: 0.6; }
.detail-value { font-weight: 600; }

/* ── Misc ── */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; border: 1px solid rgba(128,128,128,0.2); }
hr { border-color: rgba(128,128,128,0.2) !important; margin: 18px 0 !important; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid=stHeader] { backdrop-filter: blur(8px); }

@media (max-width: 768px) {
    .hero { padding: 16px 18px; gap: 12px; }
    .hero-text h1 { font-size: 1rem; }
    .block-container { padding-top: 1rem; }
    [data-testid=stMetricValue] { font-size: 1.1rem !important; }
}
</style>""", unsafe_allow_html=True)


# ── Plotly helper ───────────────────────────────────────────────────────────────
_PLOT_TEXT = "#B8C5D4" if _is_dark else "#334155"
_PLOT_GRID = "rgba(255,255,255,0.08)" if _is_dark else "rgba(0,0,0,0.06)"
_PLOT_LEGEND_BG = "rgba(22,35,53,0.9)" if _is_dark else "rgba(255,255,255,0.95)"
_PLOT_LEGEND_BORDER = "#2E4460" if _is_dark else "#D6DEE8"
_PLOT_LEGEND_TEXT = "#B8C5D4" if _is_dark else "#475569"


def plotly_layout(fig, height=380, **kwargs):
    legend_defaults = dict(bgcolor=_PLOT_LEGEND_BG, bordercolor=_PLOT_LEGEND_BORDER,
                           borderwidth=1, font=dict(size=11, color=_PLOT_LEGEND_TEXT))
    if "legend" in kwargs:
        legend_defaults.update(kwargs.pop("legend"))
    fig.update_layout(
        height=height, margin=dict(t=40, b=24, l=24, r=24),
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color=_PLOT_TEXT),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=legend_defaults, **kwargs,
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
           e aprendizagem automática</p>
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


# ── Load models for prediction ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def carregar_modelos():
    """Carrega modelos e encoders para previsão no formulário."""
    modelos_dict = {}
    le_dict = {}
    try:
        le_path = C.DIR_MODELOS / "label_encoders.joblib"
        if le_path.exists():
            le_dict = joblib.load(le_path)
        for nome in ["T2_rf_ctx0", "T2_rf_ctx1"]:
            p = C.DIR_MODELOS / f"{nome}.joblib"
            if p.exists():
                modelos_dict[nome] = joblib.load(p)
    except Exception:
        pass
    return modelos_dict, le_dict


modelos_ml, label_encoders = carregar_modelos()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">
            <span class="material-symbols-rounded">water_drop</span>
        </div>
        <div class="sidebar-brand-text">
            Cabo Ledo<span>Potencial Aquífero &middot; v2.2</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("tune", 14)}Filtros</div>',
        unsafe_allow_html=True,
    )

    zonas_disp = sorted(sev["Zona"].unique()) if "Zona" in sev.columns else []
    sel_zonas = st.multiselect("Zona geográfica", zonas_disp, default=zonas_disp)
    sel_pot = st.multiselect("Nível de potencial", ORD, default=ORD)

    st.markdown(
        f'<div class="sidebar-section">'
        f'{icon("settings", 14)}Configuração</div>',
        unsafe_allow_html=True,
    )
    modo_tecnico = st.toggle("Modo Técnico", value=False,
                              help="Métricas detalhadas, comparação de modelos, exportação de dados")

    # Filtrar dados
    mask = sev["y_Potencial"].isin(sel_pot)
    if zonas_disp:
        mask &= sev["Zona"].isin(sel_zonas)
    sev_f = sev[mask]

    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Pontos estudados</span>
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

    st.markdown(f"""
    <div class="sidebar-footer">{RODAPE}</div>
    """, unsafe_allow_html=True)


# ── Tabs ────────────────────────────────────────────────────────────────────────
if modo_tecnico:
    tab_resumo, tab_mapa, tab_perfil, tab_sobre, tab_modelos, tab_dados = st.tabs([
        "Resumo", "Mapa", "Consultar", "Como Funciona", "Modelos", "Dados",
    ])
else:
    tab_resumo, tab_mapa, tab_perfil, tab_sobre = st.tabs([
        "Resumo", "Mapa", "Consultar", "Como Funciona",
    ])
    tab_modelos = None
    tab_dados = None


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — RESUMO (público)
# ════════════════════════════════════════════════════════════════════════════════
with tab_resumo:
    # KPIs públicos
    n_bom = sev_f["y_Potencial"].isin(["alto", "medio"]).sum() if len(sev_f) > 0 else 0
    pct_bom = n_bom / len(sev_f) * 100 if len(sev_f) > 0 else 0
    sev_aq = sev_f[sev_f["y_Has_Aquifer"] == 1] if "y_Has_Aquifer" in sev_f.columns else pd.DataFrame()
    prof_tipica = sev_aq["y_Depth_To_Aquifer_Top_m"].median() if len(sev_aq) > 0 else 0

    k1, k2, k3 = st.columns(3)
    k1.metric("Pontos estudados", f"{len(sev_f):,}")
    k2.metric("Com bom potencial", f"{pct_bom:.0f}%")
    k3.metric("Profundidade típica da água", f"{prof_tipica:.0f} m")

    st.markdown("---")

    # Gráfico único: distribuição do potencial
    section("Distribuição do potencial", "speed")
    dist_pot = sev_f["y_Potencial"].value_counts().reindex(ORD, fill_value=0)
    fig = go.Figure()
    for classe in ORD:
        nome = NOMES_CLASSES_PT.get(classe, classe)
        fig.add_trace(go.Bar(
            x=[nome], y=[dist_pot.get(classe, 0)],
            name=nome, marker_color=COR[classe],
            marker_line=dict(width=0),
            text=[dist_pot.get(classe, 0)],
            textposition="outside",
            textfont=dict(size=14, color=COR[classe]),
        ))
    plotly_layout(fig, height=380, showlegend=False,
                  title=dict(text="N.º de pontos por nível de potencial", font=dict(size=13)),
                  yaxis=dict(title="Contagem"))
    st.plotly_chart(fig, width="stretch")

    # Modo técnico: conteúdo extra no resumo
    if modo_tecnico and metricas is not None:
        st.markdown("---")

        # KPIs técnicos
        section("Desempenho dos modelos", "analytics", "modo técnico")
        tk1, tk2, tk3, tk4 = st.columns(4)
        t1_best = metricas[metricas.tarefa == "T1_camada"]
        if len(t1_best):
            tk1.metric("T1 Accuracy (melhor)", f"{t1_best['accuracy'].max():.1%}")
        t2_best = metricas[metricas.tarefa == "T2_potencial"]
        if len(t2_best):
            tk2.metric("T2 Accuracy (melhor)", f"{t2_best['accuracy'].max():.1%}")
        t3 = metricas[metricas.tarefa == "T3_profundidade"]
        if len(t3):
            best_mae = t3["MAE_m"].min()
            tk3.metric("T3 MAE (melhor)", f"{best_mae:.1f} m")
        tk4.metric("Camadas", f"{len(cam):,}")

        # Tabela completa
        section("Tabela completa de métricas", "table_chart")
        st.dataframe(metricas.round(4), width="stretch", hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — MAPA
# ════════════════════════════════════════════════════════════════════════════════
with tab_mapa:
    section("Distribuição espacial dos pontos de sondagem", "map")

    st.markdown(f"""
    <div class="info-box">
        <span class="material-symbols-rounded">info</span>
        <span><strong>Localização esquemática (coordenadas fictícias).</strong>
        As posições apresentadas são aproximações geradas computacionalmente,
        não representam medições GPS reais. As SEVs REAL_SEV1..4 têm posição
        a confirmar pelo orientador.</span>
    </div>
    """, unsafe_allow_html=True)

    gps_path = ROOT / "data" / "_fonte_simulacao" / "gps_ficticio.csv"
    if gps_path.exists():
        gps = pd.read_csv(gps_path)

        # Merge com previsões
        if previsoes is not None and "pred_potencial" in previsoes.columns:
            mapa_df = sev_f.merge(gps[["SEV_ID", "Latitude", "Longitude"]],
                                  on="SEV_ID", how="left")
            mapa_df = mapa_df.merge(
                previsoes[["SEV_ID", "pred_potencial", "confianca_potencial",
                            "y_Depth_To_Aquifer_Top_m"]].rename(
                    columns={"y_Depth_To_Aquifer_Top_m": "prof_prev"}),
                on="SEV_ID", how="left",
            )
            cor_col = "pred_potencial"
        else:
            mapa_df = sev_f.merge(gps[["SEV_ID", "Latitude", "Longitude"]],
                                  on="SEV_ID", how="left")
            cor_col = "y_Potencial"

        mapa_df = mapa_df.dropna(subset=["Latitude", "Longitude"])

        if len(mapa_df) > 0:
            # Build hover text
            def _hover(row):
                pot = row.get(cor_col, "?")
                nome_pot = NOMES_POTENCIAL_PT.get(pot, pot)
                sinal = SEMAFORO.get(pot, "?")
                parts = [f"{sinal} Potencial {nome_pot}"]
                prof = row.get("y_Depth_To_Aquifer_Top_m", np.nan)
                if pd.notna(prof) and prof > 0:
                    parts.append(f"Água a cerca de {prof:.0f} m (±8 m)")
                qual = row.get("y_Water_Quality_Best", "")
                if qual and qual not in ("", "sem_aquifero", "nao_aplicavel"):
                    parts.append(f"Qualidade provável: {NOMES_AGUA_PT.get(qual, qual)}")
                conf = row.get("confianca_potencial", np.nan)
                if pd.notna(conf):
                    parts.append(f"Confiança: {conf:.0%}")
                if str(row.get("SEV_ID", "")).startswith("REAL_"):
                    parts.append("⚠ Posição a confirmar")
                return "<br>".join(parts)

            mapa_df["hover_text"] = mapa_df.apply(_hover, axis=1)

            centro_lat = mapa_df["Latitude"].mean()
            centro_lon = mapa_df["Longitude"].mean()

            fig = px.scatter_mapbox(
                mapa_df, lat="Latitude", lon="Longitude",
                color=cor_col, color_discrete_map=COR,
                custom_data=["hover_text"],
                category_orders={cor_col: ORD},
                zoom=13, height=560,
            )
            fig.update_traces(
                marker=dict(size=7, opacity=0.75),
                hovertemplate="%{customdata[0]}<extra></extra>",
            )
            fig.update_layout(
                mapbox_style="open-street-map",
                mapbox_center=dict(lat=centro_lat, lon=centro_lon),
                margin=dict(t=0, b=0, l=0, r=0),
                legend=dict(
                    orientation="h", yanchor="top", y=1.02,
                    xanchor="center", x=0.5,
                    bgcolor="rgba(255,255,255,0.85)",
                    font=dict(size=11),
                    title=dict(text="Potencial"),
                ),
            )
            st.plotly_chart(fig, width="stretch")

            # Mapa por zona (técnico)
            if modo_tecnico and "Zona" in mapa_df.columns:
                section("Distribuição por zona", "layers", "modo técnico")
                fig = px.scatter_mapbox(
                    mapa_df, lat="Latitude", lon="Longitude", color="Zona",
                    hover_data=["SEV_ID"],
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    zoom=13, height=480,
                )
                fig.update_layout(
                    mapbox_style="open-street-map",
                    mapbox_center=dict(lat=centro_lat, lon=centro_lon),
                    margin=dict(t=0, b=0, l=0, r=0),
                    legend=dict(orientation="h", yanchor="top", y=1.02,
                                xanchor="center", x=0.5,
                                bgcolor="rgba(255,255,255,0.85)", font=dict(size=11)),
                )
                fig.update_traces(marker=dict(size=6, opacity=0.7))
                st.plotly_chart(fig, width="stretch")
        else:
            st.warning("Nenhum ponto com coordenadas disponíveis.")
    else:
        st.warning("Ficheiro de coordenadas GPS não encontrado.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — CONSULTAR UM PONTO
# ════════════════════════════════════════════════════════════════════════════════
with tab_perfil:
    section("Consulta de ponto de sondagem", "search")

    modo_consulta = st.radio(
        "Modo de consulta", ["Consultar SEV existente", "Introduzir novo perfil"],
        horizontal=True, label_visibility="collapsed",
    )

    if modo_consulta == "Consultar SEV existente":
        sev_ids = sorted(sev_f["SEV_ID"].unique())
        sev_sel = st.selectbox("Seleccione um ponto:", sev_ids)

        if sev_sel:
            st.markdown("---")
            cam_sel = cam[cam["SEV_ID"] == sev_sel].sort_values("Layer_Index")
            sev_info = sev[sev["SEV_ID"] == sev_sel].iloc[0]

            potencial = sev_info.get("y_Potencial", "?")
            cor_pot = COR.get(potencial, "#999")
            nome_pot = NOMES_POTENCIAL_PT.get(potencial, potencial)
            sinal = SEMAFORO.get(potencial, "?")
            cor_sem = SEMAFORO_COR.get(potencial, "#999")

            has_aquifer = sev_info.get("y_Has_Aquifer", 0) == 1
            prof = sev_info.get("y_Depth_To_Aquifer_Top_m", 0) if has_aquifer else None
            qual = sev_info.get("y_Water_Quality_Best", "?") if has_aquifer else "sem aquífero"

            # Semáforo
            frase_parts = [f"Potencial {nome_pot}"]
            if has_aquifer and prof:
                frase_parts.append(f"Água a cerca de {prof:.0f} m")
                frase_parts.append(f"Qualidade provável: {NOMES_AGUA_PT.get(qual, qual)}")
            else:
                frase_parts.append("Sem aquífero identificado neste ponto")

            st.markdown(
                f'<div class="semaforo" style="background:{cor_sem};">'
                f'<span class="semaforo-icon">{sinal}</span>'
                f'<span>{" · ".join(frase_parts)}</span></div>',
                unsafe_allow_html=True,
            )

            # Previsão do modelo
            if previsoes is not None:
                prev_sel = previsoes[previsoes["SEV_ID"] == sev_sel]
                if len(prev_sel):
                    r = prev_sel.iloc[0]
                    pred = r.get("pred_potencial", "?")
                    conf = r.get("confianca_potencial", 0)
                    inc = r.get("incerto", False)
                    nome_pred = NOMES_POTENCIAL_PT.get(pred, pred)

                    st.markdown(f"""
                    <div class="detail-row">
                        <span class="detail-label">Previsão do modelo</span>
                        <span class="detail-value">{nome_pred}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">Confiança</span>
                        <span class="detail-value">{conf:.0%}</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(conf)

                    if inc:
                        st.markdown("""
                        <div class="info-box" style="border-color:#fbbf24; background:rgba(251,191,36,0.08);">
                            <span class="material-symbols-rounded" style="color:#d97706;">warning</span>
                            <span>Resultado incerto — confirme com furo de pesquisa ou nova SEV.</span>
                        </div>
                        """, unsafe_allow_html=True)

            st.markdown("---")

            # Perfil de camadas
            col1, col2 = st.columns([3, 2])
            with col1:
                section("Perfil geoeléctrico", "layers")
                fig = go.Figure()
                for _, row in cam_sel.iterrows():
                    classe = row.get("y_Layer_Class", "desconhecido")
                    cor = COR_CAMADA.get(classe, "#cccccc")
                    nome = NOMES_CLASSES_PT.get(classe, classe)
                    topo = row.get("Layer_Top_Depth_m", 0)
                    esp = row.get("Layer_Thickness_m", 10)
                    if pd.isna(esp):
                        esp = 20
                    rho = 10 ** row.get("log10_Resistivity", 1)

                    fig.add_trace(go.Bar(
                        y=[esp], x=[rho], base=[topo], orientation="h",
                        marker_color=cor,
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
                section("Detalhes do ponto", "info")
                dist_costa = sev_info.get("Dist_Costa_m", "?")
                dist_lagoa = sev_info.get("Dist_Lagoa_m", "?")
                st.markdown(f"""
                <div class="detail-row"><span class="detail-label">Zona</span>
                    <span class="detail-value">{sev_info.get("Zona", "?")}</span></div>
                <div class="detail-row"><span class="detail-label">Dist. Costa</span>
                    <span class="detail-value">{dist_costa:.0f} m</span></div>
                <div class="detail-row"><span class="detail-label">Dist. Lagoa</span>
                    <span class="detail-value">{dist_lagoa:.0f} m</span></div>
                """, unsafe_allow_html=True)
                if has_aquifer:
                    best_l = int(sev_info.get("y_Best_Layer_Index", 0))
                    st.markdown(f"""
                    <div class="detail-row"><span class="detail-label">Qualidade água</span>
                        <span class="detail-value">{NOMES_AGUA_PT.get(qual, qual)}</span></div>
                    <div class="detail-row"><span class="detail-label">Profundidade</span>
                        <span class="detail-value">{prof:.1f} m</span></div>
                    <div class="detail-row"><span class="detail-label">Melhor camada</span>
                        <span class="detail-value">{best_l}</span></div>
                    """, unsafe_allow_html=True)

    else:
        # ── FORMULÁRIO DE NOVO PERFIL ──
        st.markdown("""
        <div class="info-box">
            <span class="material-symbols-rounded">edit_note</span>
            <span>Introduza os resultados da inversão 1D (5 camadas: resistividade e espessura).
            O sistema calcula automaticamente as variáveis e aplica o modelo de classificação.
            É necessário ter feito a inversão da curva SEV antes (por exemplo com IPI2Win).</span>
        </div>
        """, unsafe_allow_html=True)

        # Exemplo pré-definido
        EXEMPLO = {
            "rho": [120.0, 45.0, 8.5, 350.0, 15.0],
            "h": [3.0, 12.0, 25.0, 40.0, None],
        }

        if st.button("Preencher exemplo"):
            st.session_state["form_rho"] = EXEMPLO["rho"]
            st.session_state["form_h"] = EXEMPLO["h"]

        st.markdown("##### Perfil de 5 camadas")
        rhos = []
        hs = []
        cols = st.columns(5)
        for i in range(5):
            with cols[i]:
                st.markdown(f"**Camada {i+1}**")
                default_rho = st.session_state.get("form_rho", [100]*5)[i] if "form_rho" in st.session_state else 100.0
                default_h = st.session_state.get("form_h", [10]*5)[i] if "form_h" in st.session_state else (10.0 if i < 4 else None)
                rho_val = st.number_input(f"ρ (Ω·m)", value=default_rho, min_value=0.1, max_value=50000.0,
                                           key=f"rho_{i}", format="%.1f")
                rhos.append(rho_val)
                if i < 4:
                    h_val = st.number_input(f"Espessura (m)", value=default_h if default_h else 10.0,
                                             min_value=0.1, max_value=500.0, key=f"h_{i}", format="%.1f")
                    hs.append(h_val)

        if st.button("Classificar", type="primary"):
            # Calcular features a partir das 5 camadas
            try:
                log10_rhos = [np.log10(r) for r in rhos]
                bases = []
                b = 0
                for h_val in hs:
                    b += h_val
                    bases.append(b)

                # Parâmetros de Dar Zarrouk
                S_total = sum(h_val / r for h_val, r in zip(hs, rhos[:4]))
                T_total = sum(h_val * r for h_val, r in zip(hs, rhos[:4]))
                rho_L = sum(hs) / S_total if S_total > 0 else rhos[0]
                rho_T = T_total / sum(hs) if sum(hs) > 0 else rhos[0]
                aniso = np.sqrt(rho_T / rho_L) if rho_L > 0 else 1.0

                idx_min = int(np.argmin(rhos)) + 1
                idx_max = int(np.argmax(rhos)) + 1

                # Construir feature vector (sev_base, sem contexto)
                import json as _json
                vj_path = C.VARIAVEIS_JSON
                with open(vj_path, "r", encoding="utf-8") as f:
                    var_lists = _json.load(f)

                feature_values = {
                    "log10_rho_1": log10_rhos[0], "log10_rho_2": log10_rhos[1],
                    "log10_rho_3": log10_rhos[2], "log10_rho_4": log10_rhos[3],
                    "log10_rho_5": log10_rhos[4],
                    "h_1": hs[0], "h_2": hs[1], "h_3": hs[2], "h_4": hs[3],
                    "base_1": bases[0], "base_2": bases[1],
                    "base_3": bases[2], "base_4": bases[3],
                    "S_total_S": S_total, "T_total_Ohm_m2": T_total,
                    "log10_rho_L": np.log10(rho_L), "log10_rho_T": np.log10(rho_T),
                    "Anisotropy_lambda": aniso,
                    "Idx_Min_Rho": idx_min, "Idx_Max_Rho": idx_max,
                    "log10_rho_min": min(log10_rhos), "log10_rho_max": max(log10_rhos),
                    "Curve_Type_Code": sum(
                        (1 << (3 - i)) for i in range(4)
                        if log10_rhos[i + 1] > log10_rhos[i]
                    ),
                    "log10_rhoa_min": min(log10_rhos),
                    "log10_rhoa_max": max(log10_rhos),
                    "log10_rhoa_last": log10_rhos[4],
                    "Slope_Tail_rhoa": (log10_rhos[4] - log10_rhos[3]) / (hs[3] if hs[3] > 0 else 1),
                    "Fit_RMS_Percent": 3.0,
                }

                feats_ctx0 = var_lists["sev_base"]
                X_new = pd.DataFrame([feature_values])[feats_ctx0]

                modelo = modelos_ml.get("T2_rf_ctx0")
                le_pot = label_encoders.get("potencial")

                if modelo is None or le_pot is None:
                    st.error("Modelos não disponíveis. Execute `python run_all.py` primeiro.")
                else:
                    pred_code = modelo.predict(X_new.values)[0]
                    pred_name = le_pot.inverse_transform([pred_code])[0]
                    probas = modelo.predict_proba(X_new.values)[0]
                    conf = float(np.max(probas))

                    nome_pot = NOMES_POTENCIAL_PT.get(pred_name, pred_name)
                    sinal = SEMAFORO.get(pred_name, "?")
                    cor_sem = SEMAFORO_COR.get(pred_name, "#999")

                    st.markdown("---")

                    # Semáforo
                    st.markdown(
                        f'<div class="semaforo" style="background:{cor_sem};">'
                        f'<span class="semaforo-icon">{sinal}</span>'
                        f'<span>Potencial {nome_pot} · Confiança: {conf:.0%}</span></div>',
                        unsafe_allow_html=True,
                    )

                    st.progress(conf)

                    if conf < C.LIMIAR_CONFIANCA:
                        st.markdown("""
                        <div class="info-box" style="border-color:#fbbf24; background:rgba(251,191,36,0.08);">
                            <span class="material-symbols-rounded" style="color:#d97706;">warning</span>
                            <span><strong>Resultado incerto</strong> — confirme com furo de pesquisa ou nova SEV.</span>
                        </div>
                        """, unsafe_allow_html=True)

                    # O que fazer
                    if pred_name == "alto":
                        conselho = "Este ponto apresenta bom potencial. Recomenda-se furo exploratório para confirmar a presença de aquífero produtivo."
                    elif pred_name == "medio":
                        conselho = "Potencial intermédio. Pode haver aquífero, mas com caudal ou qualidade limitados. Considere investigação complementar."
                    else:
                        conselho = "Potencial baixo. Não é recomendado perfurar neste ponto. Considere locais alternativos."

                    st.markdown(f"""
                    <div class="info-box">
                        <span class="material-symbols-rounded">lightbulb</span>
                        <span><strong>O que fazer a seguir:</strong> {conselho}</span>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Erro no cálculo: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — COMO FUNCIONA
# ════════════════════════════════════════════════════════════════════════════════
with tab_sobre:
    section("Como funciona o sistema", "info")
    st.markdown(COMO_FUNCIONA_TEXTO)

    st.markdown("---")

    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown("""
        #### Limitações

        - **Dados simulados** — não são medições reais de campo
        - 1 500 pontos de sondagem gerados por simulação
        - Coordenadas aproximadas (sem GPS real)
        - Modelo de inversão 1D simplificado
        - Validação final requer dados de campo
        """)

    with col_l2:
        st.markdown("""
        #### Próximos passos

        1. Obter dados GPS das SEV reais
        2. Obter dados de furos de prospecção para validação
        3. Recolher novas SEV com equipamento de campo
        4. Revalidar modelos com dados reais
        5. Incluir informação litológica de furos
        """)

    st.markdown("---")
    st.markdown(f"""
    <div class="sidebar-footer" style="text-align:center;">
        {RODAPE}
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — MODELOS (modo técnico apenas)
# ════════════════════════════════════════════════════════════════════════════════
if tab_modelos is not None:
    with tab_modelos:
        if metricas is None:
            st.info("Execute `python run_all.py` para gerar os resultados.")
        else:
            section("Comparação dos modelos", "leaderboard", "conjunto de teste (20%)")

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                section("T1 — Classificação de Camadas", "layers", "7 classes")
                t1 = metricas[metricas.tarefa == "T1_camada"].copy()
                if len(t1):
                    fig = go.Figure()
                    for mc, label in [("accuracy", "Accuracy"), ("f1_macro", "F1-macro"), ("kappa", "Kappa")]:
                        if mc in t1.columns:
                            fig.add_trace(go.Bar(x=t1["modelo"], y=t1[mc], name=label,
                                                 text=t1[mc].round(3), textposition="outside", textfont_size=10))
                    plotly_layout(fig, height=380, barmode="group",
                                  yaxis=dict(range=[0, 1.12]), legend_title="Métrica",
                                  title=dict(text="T1 — Métricas por modelo", font=dict(size=13)))
                    st.plotly_chart(fig, width="stretch")

            with col_t2:
                section("T2 — Potencial Hidrogeológico", "analytics", "3 classes")
                t2 = metricas[metricas.tarefa == "T2_potencial"].copy()
                if len(t2):
                    fig = go.Figure()
                    for mc, label in [("accuracy", "Accuracy"), ("f1_macro", "F1-macro"), ("kappa", "Kappa")]:
                        if mc in t2.columns:
                            fig.add_trace(go.Bar(x=t2["modelo"], y=t2[mc], name=label,
                                                 text=t2[mc].round(3), textposition="outside", textfont_size=10))
                    plotly_layout(fig, height=380, barmode="group",
                                  yaxis=dict(range=[0, 1.12]), legend_title="Métrica",
                                  title=dict(text="T2 — Métricas por modelo", font=dict(size=13)))
                    st.plotly_chart(fig, width="stretch")

            st.markdown("---")

            # T3
            section("T3 — Profundidade do Aquífero", "straighten", "regressão")
            t3 = metricas[metricas.tarefa == "T3_profundidade"].copy()
            if len(t3):
                k1, k2, k3 = st.columns(3)
                for i, (_, row) in enumerate(t3.iterrows()):
                    col = [k1, k2, k3][i % 3]
                    mae = row.get("MAE_m", "")
                    val = f"MAE: {mae} m" if pd.notna(mae) else "—"
                    col.metric(row["modelo"], val)

                fig_path = C.DIR_FIGURAS / "04_profundidade_scatter.png"
                if fig_path.exists():
                    st.image(str(fig_path), caption="Profundidade real vs prevista (T3 XGBoost directo)")

            st.markdown("---")

            # Matrizes de confusão
            section("Matrizes de confusão", "grid_on")
            col_cm1, col_cm2 = st.columns(2)
            with col_cm1:
                cm_path = C.DIR_RESULTADOS / "cm_T1.csv"
                if cm_path.exists():
                    cm_data = pd.read_csv(cm_path, index_col=0)
                    fig = px.imshow(cm_data.values, text_auto=True,
                                    x=list(cm_data.columns), y=list(cm_data.index),
                                    color_continuous_scale=[[0, "#f0f4f8"], [0.5, "#6da9d6"], [1, "#0e4c7a"]],
                                    labels=dict(x="Previsto", y="Real", color="N.º"))
                    plotly_layout(fig, height=420, title=dict(text="T1 — Classe de Camada", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=11, color="white"))
                    st.plotly_chart(fig, width="stretch")

            with col_cm2:
                cm_path = C.DIR_RESULTADOS / "cm_T2.csv"
                if cm_path.exists():
                    cm_data = pd.read_csv(cm_path, index_col=0)
                    fig = px.imshow(cm_data.values, text_auto=True,
                                    x=list(cm_data.columns), y=list(cm_data.index),
                                    color_continuous_scale=[[0, "#fff7ed"], [0.5, "#f59e0b"], [1, "#b45309"]],
                                    labels=dict(x="Previsto", y="Real", color="N.º"))
                    plotly_layout(fig, height=380, title=dict(text="T2 — Potencial", font=dict(size=13)))
                    fig.update_traces(textfont=dict(size=16, color="white"))
                    st.plotly_chart(fig, width="stretch")

            st.markdown("---")

            # Importância
            if importancias is not None and len(importancias):
                section("Variáveis mais importantes", "insights")
                col_i1, col_i2 = st.columns(2)
                for col_dest, tarefa, titulo in [
                    (col_i1, "T1", "T1 — Classe de Camada (RF)"),
                    (col_i2, "T2", "T2 — Potencial (RF)")
                ]:
                    with col_dest:
                        im_all = importancias[importancias.tarefa == tarefa]
                        # Preferir importância por permutação, se disponível
                        im_perm = im_all[im_all.modelo.str.contains("perm", case=False, na=False)]
                        if len(im_perm) >= 5:
                            im = im_perm.nlargest(12, "importancia")
                            tipo_imp = "Permutação"
                        else:
                            im = im_all[~im_all.modelo.str.contains("perm", case=False, na=False)].nlargest(12, "importancia")
                            tipo_imp = "Gini"
                        if len(im):
                            im = im.sort_values("importancia")
                            fig = go.Figure(go.Bar(
                                x=im["importancia"], y=im["variavel"], orientation="h",
                                marker=dict(color=im["importancia"],
                                            colorscale=[[0, "#b3d4f0"], [1, "#1F6FB2"]], line=dict(width=0)),
                                text=im["importancia"].apply(lambda v: f"{v:.3f}"),
                                textposition="outside", textfont=dict(size=10),
                            ))
                            plotly_layout(fig, height=380,
                                          title=dict(text=titulo, font=dict(size=13)),
                                          xaxis=dict(title=f"Importância ({tipo_imp})"))
                            st.plotly_chart(fig, width="stretch")

            # LOSO
            fig_loso = C.DIR_FIGURAS / "06_loso_cenarios.png"
            if fig_loso.exists():
                st.markdown("---")
                section("LOSO — Leave-One-Scenario-Out", "shuffle")
                st.image(str(fig_loso),
                         caption="Accuracy por cenário geológico (T2) — treino em 8, teste no 9.º")
                st.markdown(f"""
                <div class="info-box">
                    <span class="material-symbols-rounded">lightbulb</span>
                    <span>O LOSO mede se o modelo generaliza para geologia que <strong>nunca viu</strong>.
                    Cenários com accuracy alta têm assinatura geofísica
                    distintiva; cenários com accuracy baixa são a única fonte de certos
                    padrões — sem eles no treino, o modelo não consegue reconhecê-los.</span>
                </div>
                """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — DADOS (modo técnico apenas)
# ════════════════════════════════════════════════════════════════════════════════
if tab_dados is not None:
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
                "sevs_cabo_ledo.csv", "text/csv", width="stretch",
            )
        with col_d2:
            if previsoes is not None:
                st.download_button(
                    "Descarregar previsões (CSV)",
                    previsoes.to_csv(index=False).encode("utf-8"),
                    "previsoes_cabo_ledo.csv", "text/csv", width="stretch",
                )

        if metricas is not None:
            st.markdown("---")
            section("Métricas completas", "analytics")
            st.dataframe(metricas.round(4), width="stretch", hide_index=True)
            st.download_button(
                "Descarregar métricas (CSV)",
                metricas.to_csv(index=False).encode("utf-8"),
                "metricas_cabo_ledo.csv", "text/csv", width="stretch",
            )
