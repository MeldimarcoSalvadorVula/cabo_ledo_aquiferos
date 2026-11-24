# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard v3.3 — Cabo Ledo Aquíferos.
Design copiado fidelmente do backup v1. Modo único (sem modo técnico).
7 Separadores: Visão Geral · Modelos · Análise · Perfis · Profundidade · Dados · Sobre
Barra lateral: Upload · Filtros · Exportar · Admin
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import importlib
import config as C
C = importlib.reload(C)

from src.armazenamento import obter_armazenamento, ArmazenamentoDisco
from src.exportar_powerbi import gerar_zip_pbip

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cabo Ledo — Potencial Aquífero",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>💧</text></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
COR          = {"baixo": "#c0392b", "medio": "#d4a017", "alto": "#1a8a5c"}
COR_MODELOS  = {"Random Forest": "#8B5CF6", "XGBoost": "#3B82F6", "SVM": "#14B8A6",
                "Linha de Base": "#94A3B8"}
COR_MODELO_K = {"RF": "#8B5CF6", "XGBoost": "#3B82F6", "SVM": "#14B8A6",
                "baseline": "#94A3B8"}
ORD          = ["baixo", "medio", "alto"]
SEMAFORO     = {"alto": "✔", "medio": "!", "baixo": "✖"}
SEM_PALAVRA  = {"alto": "ALTO", "medio": "MÉDIO", "baixo": "BAIXO"}
MAX_UPLOAD_MB  = 5
MAX_UPLOAD_REG = 500

# ── Admin ─────────────────────────────────────────────────────────────────────
def _verificar_admin(pw: str) -> bool:
    correct = None
    try:
        correct = st.secrets.get("ADMIN_PASSWORD")
    except Exception:
        pass
    if correct is None:
        correct = os.environ.get("ADMIN_PASSWORD")
    if not correct:
        return False
    return hashlib.sha256(pw.encode()).hexdigest() == hashlib.sha256(correct.encode()).hexdigest()

def _is_admin() -> bool:
    return st.session_state.get("admin_ok", False)

# ── Storage ───────────────────────────────────────────────────────────────────
_store = obter_armazenamento()

# ── Material Symbol helper ────────────────────────────────────────────────────
def icon(name: str, size: int = 20, color: str = "#1F6FB2") -> str:
    return (f'<span class="material-symbols-rounded" '
            f'style="font-size:{size}px;color:{color};vertical-align:middle;margin-right:6px">'
            f'{name}</span>')

def section(title: str, icon_name: str, subtitle: str | None = None) -> None:
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">{icon(icon_name, 18, "#1a5276")}{title}{sub}</div>',
        unsafe_allow_html=True,
    )

# ── CSS + Fonts (idêntico ao backup v1) ──────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');
html,body,[class*="css"]{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;-webkit-font-smoothing:antialiased}
.block-container{padding-top:1.5rem;max-width:1280px}
.hero{background:#0d2137;color:#f1f5f9;padding:22px 28px;border-radius:8px;margin-bottom:10px;display:flex;align-items:center;gap:16px;border-bottom:2px solid #1a6fb4}
.hero-icon{width:42px;height:42px;min-width:42px;background:rgba(26,111,180,0.2);border-radius:8px;display:flex;align-items:center;justify-content:center}
.hero-icon .material-symbols-rounded{font-size:24px;color:#5eb8ff}
.hero-text h1{color:#fff;margin:0;font-size:1.25rem;font-weight:600;letter-spacing:-0.01em;line-height:1.35}
.hero-text p{color:#94a3b8;margin:3px 0 0;font-size:0.8rem;font-weight:400;letter-spacing:0.01em}
.disclaimer{background:#fffbeb;border:1px solid #e5d5a0;border-radius:6px;padding:9px 14px;margin-bottom:12px;font-size:0.8rem;color:#78640a;display:flex;align-items:center;gap:8px;line-height:1.5}
.disclaimer .material-symbols-rounded{font-size:16px;color:#a38c14;flex-shrink:0}
.disclaimer-real{background:#f0fdf4;border:1px solid #86efac;border-radius:6px;padding:9px 14px;margin-bottom:12px;font-size:0.8rem;color:#166534;display:flex;align-items:center;gap:8px;line-height:1.5}
[data-testid=stMetric]{background:#fff;border-radius:6px;padding:14px 16px 12px;box-shadow:0 1px 2px rgba(0,0,0,0.05);border:1px solid #e2e8f0;transition:box-shadow 0.15s ease}
[data-testid=stMetric]:hover{box-shadow:0 2px 8px rgba(0,0,0,0.08)}
[data-testid=stMetricLabel]{font-size:0.68rem !important;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:#64748b !important}
[data-testid=stMetricValue]{font-size:1.3rem !important;font-weight:700;color:#0f172a !important}
.stTabs [data-baseweb="tab-list"]{gap:0;background:transparent;border-bottom:1px solid #e2e8f0;padding:0;margin-bottom:6px}
.stTabs [data-baseweb="tab"]{border-radius:0;padding:10px 20px;font-weight:500;font-size:0.84rem;color:#64748b;border-bottom:2px solid transparent;margin-bottom:-1px;background:transparent !important;white-space:nowrap}
.stTabs [data-baseweb="tab"]:hover{color:#475569}
.stTabs [aria-selected="true"]{color:#0d2137 !important;font-weight:600;border-bottom-color:#1a6fb4 !important;background:transparent !important;box-shadow:none !important}
.section-header{font-size:0.92rem;font-weight:600;color:#1e293b;padding:0 0 8px 0;margin:4px 0 14px 0;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;line-height:1}
.section-header .material-symbols-rounded{font-size:18px;line-height:1;vertical-align:middle}
.section-sub{font-weight:400;color:#94a3b8;font-size:0.8rem;margin-left:8px}
[data-testid="stSidebar"]{background:#f8fafc;border-right:1px solid #e2e8f0}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div,[data-testid="stSidebar"] label{color:#334155 !important}
[data-testid="stSidebar"] .stSelectbox label,[data-testid="stSidebar"] .stMultiSelect label,[data-testid="stSidebar"] .stSlider label{font-size:0.8rem !important;font-weight:500 !important;color:#475569 !important;margin-bottom:2px !important}
.sidebar-brand{display:flex;align-items:center;gap:10px;padding:2px 0 14px;border-bottom:1px solid #e2e8f0;margin-bottom:16px}
.sidebar-brand-icon{width:34px;height:34px;min-width:34px;background:#1a6fb4;border-radius:7px;display:flex;align-items:center;justify-content:center}
.sidebar-brand-icon .material-symbols-rounded{font-size:18px;color:#fff}
.sidebar-brand-text{font-size:0.85rem;font-weight:600;color:#0f172a;line-height:1.25}
.sidebar-brand-text span{font-size:0.7rem;font-weight:400;color:#64748b;display:block;margin-top:1px}
.sidebar-section{font-size:0.65rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;margin:18px 0 6px;display:flex;align-items:center;gap:5px;line-height:1}
.sidebar-section .material-symbols-rounded{font-size:13px;color:#94a3b8;line-height:1}
.sidebar-stat{background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;margin-top:8px;display:flex;align-items:center;justify-content:space-between}
.sidebar-stat-label{font-size:0.76rem;color:#64748b}
.sidebar-stat-value{font-size:0.88rem;font-weight:700;color:#0f172a}
[data-testid="stDataFrame"]{border-radius:6px;overflow:hidden;border:1px solid #e2e8f0}
.info-box{background:#f0f7ff;border:1px solid #bfdbfe;border-radius:6px;padding:12px 16px;margin:10px 0;font-size:0.82rem;color:#1e3a5f;display:flex;align-items:flex-start;gap:8px;line-height:1.55}
.info-box .material-symbols-rounded{font-size:16px;color:#3b82f6;margin-top:2px;flex-shrink:0}
.winner-card{background:#f0fdf4;border:1.5px solid #86efac;border-radius:8px;padding:14px 18px;display:flex;align-items:center;gap:12px}
.winner-card .wc-icon{font-size:24px;width:40px;height:40px;background:#dcfce7;border-radius:8px;display:flex;align-items:center;justify-content:center}
.winner-card .wc-title{font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;color:#15803d;margin-bottom:2px}
.winner-card .wc-name{font-size:1rem;font-weight:700;color:#14532d}
.winner-card .wc-metric{font-size:0.75rem;color:#166534}
.sev-ficha{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px 20px;margin-bottom:12px}
.sev-ficha-title{font-size:1rem;font-weight:700;color:#0f172a;margin-bottom:8px;display:flex;align-items:center;gap:8px}
.badge-alto{background:#dcfce7;color:#15803d;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-medio{background:#fef9c3;color:#854d0e;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-baixo{background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-real{background:#dbeafe;color:#1e40af;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
[data-testid="stDownloadButton"] button{background:#fff !important;border:1px solid #d1d5db !important;color:#374151 !important;font-weight:500 !important;font-size:0.8rem !important;border-radius:6px !important}
[data-testid="stDownloadButton"] button:hover{background:#f9fafb !important;border-color:#9ca3af !important}
hr{border-color:#e2e8f0 !important;margin:16px 0 !important;opacity:1 !important}
#MainMenu{visibility:hidden}
footer{visibility:hidden}
[data-testid=stHeader]{background:rgba(248,250,252,0.95);backdrop-filter:blur(6px)}
[data-testid="stSidebar"] button[kind="header"]{display:block !important;visibility:visible !important}
[data-testid="collapsedControl"]{display:flex !important;visibility:visible !important;position:fixed;top:8px;left:8px;z-index:999}
</style>""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-icon"><span class="material-symbols-rounded">water_drop</span></div>
    <div class="hero-text">
        <h1>Modelagem Hidrogeológica de Aquíferos &mdash; Cabo Ledo, Angola</h1>
        <p>Classificação do potencial aquífero por resistividade eléctrica (SEV) e aprendizagem automática
           &middot; Random Forest &middot; XGBoost &middot; SVM</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    <span class="material-symbols-rounded">info</span>
    <span><strong>Dados simulados e inversão preliminar.</strong> As SEVs simuladas não são medições reais de campo.
    As SEVs de campo (SEV01, SEV02, SEV04) têm inversão preliminar, sem validação por furos &mdash; resultados orientativos.</span>
</div>
""", unsafe_allow_html=True)

# ── Plotly layout helper (idêntico ao v1) ─────────────────────────────────────
def plotly_layout(fig, height=380, **kwargs):
    fig.update_layout(
        height=height,
        margin=dict(t=36, b=20, l=20, r=20),
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#e2e8f0",
                    borderwidth=1, font=dict(size=11, color="#475569")),
        **kwargs,
    )
    fig.update_xaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    return fig


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=120)
def carregar_dados():
    """Carrega todos os CSVs de resultados."""
    base = ROOT / "resultados"

    def _csv(nome, **kw):
        p = base / nome
        return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()

    resumo    = _csv("resumo_sev.csv")
    metricas  = _csv("metricas.csv")
    comp      = _csv("comparacao_modelos.csv")
    imp       = _csv("importancia_variaveis.csv")
    pontos    = _csv("previsoes_pontos.csv")
    reais_prev= _csv("previsoes_sev_reais.csv")

    # confusion matrices — primeira coluna ("real") é o índice de linhas
    cms = {}
    for tag in ("T1", "T2", "T5"):
        p = base / f"cm_{tag}.csv"
        if p.exists():
            cms[tag] = pd.read_csv(p, index_col=0)

    # Profundidades
    if not resumo.empty:
        for col in ("Topo_Aquifero_m", "Nivel_Freatico_m", "Espessura_Aquifero_m",
                    "Topo_Argila_m", "Topo_Substrato_m"):
            if col not in resumo.columns:
                resumo[col] = np.nan

    return resumo, metricas, comp, imp, pontos, reais_prev, cms


resumo, metricas, comp, imp, pontos, reais_prev, cms = carregar_dados()

# Merge real SEV predictions into resumo
if not reais_prev.empty and not resumo.empty:
    for col_map in [("pred_potencial", "Potencial"), ("confianca_potencial", "Confianca"),
                    ("pred_tipo_aquifero", "Tipo_Aquifero"), ("pred_qualidade_agua", "Qualidade_Agua")]:
        src, dst = col_map
        if src in reais_prev.columns and "SEV_ID" in reais_prev.columns:
            m = reais_prev.set_index("SEV_ID")[src]
            # Actualizar todos os SEVs reais (não apenas os que têm NaN)
            mask = resumo["SEV_ID"].isin(m.index)
            resumo.loc[mask, dst] = resumo.loc[mask, "SEV_ID"].map(m)

# Merge Confiança das SEVs simuladas a partir de previsoes_pontos.csv
if not pontos.empty and "SEV_ID" in pontos.columns and "confianca_potencial" in pontos.columns:
    if "Confianca" not in resumo.columns:
        resumo["Confianca"] = np.nan
    conf_por_sev = pontos.groupby("SEV_ID")["confianca_potencial"].mean()
    mask_sim = resumo["SEV_ID"].isin(conf_por_sev.index) & resumo["Confianca"].isna()
    resumo.loc[mask_sim, "Confianca"] = resumo.loc[mask_sim, "SEV_ID"].map(conf_por_sev)

if "Confianca" not in resumo.columns and "confianca_potencial" in resumo.columns:
    resumo["Confianca"] = resumo["confianca_potencial"]

# ── Mapa HTML — v3.4: fronteira área de estudo + filtro por classe ────────────
def _gerar_mapa_html(df: pd.DataFrame, seleccionado: str | None = None) -> str:
    """Gera o mapa Leaflet inline com fronteira da área e filtros de classe."""
    df_map = df.dropna(subset=["Latitude", "Longitude"]).copy()
    if df_map.empty:
        return "<p style='padding:20px;color:#64748b'>Sem coordenadas disponíveis para as SEVs seleccionadas.</p>"

    pot_col  = "Potencial" if "Potencial" in df_map.columns else "classe_prevista"
    conf_col = "Confianca" if "Confianca" in df_map.columns else "confianca"

    sev_list = []
    for _, r in df_map.iterrows():
        pot  = str(r.get(pot_col, "")).lower().strip() or "medio"
        conf = float(r.get(conf_col, 0.5) or 0.5)
        orig = str(r.get("Origem", "")).lower()
        is_real = "real" in orig
        sev_list.append({
            "id":    str(r["SEV_ID"]),
            "lat":   float(r["Latitude"]),
            "lon":   float(r["Longitude"]),
            "prev":  pot if pot in ("baixo", "medio", "alto") else "medio",
            "conf":  conf,
            "real":  is_real,
            "orig":  "Campo" if is_real else "Simulada",
            "aquif": str(r.get("Tipo_Aquifero", "—")),
            "agua":  str(r.get("Qualidade_Agua", "—")),
            "sel":   r["SEV_ID"] == seleccionado,
        })

    data_json = json.dumps({"sev": sev_list}, ensure_ascii=False)

    return (
        r"""<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}html,body,#map{height:100%;margin:0;padding:0}
body{font-family:'Inter',-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
#hdr{position:absolute;z-index:1000;top:0;left:0;right:0;background:rgba(13,33,55,0.92);backdrop-filter:blur(8px);
  color:#f1f5f9;padding:10px 20px;display:flex;align-items:center;justify-content:space-between;
  border-bottom:2px solid rgba(26,111,180,0.5);font-size:13px}
#hdr .title{font-weight:600;font-size:14px;letter-spacing:-0.01em}
#hdr .badge{background:rgba(245,183,61,0.15);color:#f5b73d;padding:3px 10px;border-radius:4px;
  font-size:11px;font-weight:600;letter-spacing:0.03em}
#filter-bar{position:absolute;z-index:999;top:50px;left:50%;transform:translateX(-50%);
  display:flex;gap:6px;background:rgba(13,33,55,0.88);padding:7px 14px;border-radius:6px;
  border:1px solid rgba(255,255,255,0.15);backdrop-filter:blur(6px);white-space:nowrap}
#filter-bar span{color:#94a3b8;font-size:11px;line-height:2.2;margin-right:4px;font-family:'Inter',sans-serif}
.fbtn{background:transparent;border:1.5px solid rgba(255,255,255,0.3);color:#cbd5e1;
  padding:4px 13px;border-radius:4px;font-size:11.5px;font-weight:600;cursor:pointer;
  font-family:'Inter',sans-serif;letter-spacing:0.02em;transition:all 0.15s;line-height:1.5}
.fbtn:hover{background:rgba(255,255,255,0.1)}
.fbtn.a-all{border-color:#60a5fa;color:#60a5fa;background:rgba(96,165,250,0.12)}
.fbtn.a-alto{border-color:#1a8a5c;color:#1a8a5c;background:rgba(26,138,92,0.15)}
.fbtn.a-medio{border-color:#d4a017;color:#d4a017;background:rgba(212,160,23,0.15)}
.fbtn.a-baixo{border-color:#c0392b;color:#c0392b;background:rgba(192,57,43,0.15)}
.fbtn.a-real{border-color:#818cf8;color:#818cf8;background:rgba(129,140,248,0.12)}
.loc-tag{background:rgba(13,33,55,0.9);color:#f8fafc;border:1px solid rgba(255,255,255,0.25);
  border-radius:5px;padding:3px 8px;font-size:11px;font-weight:600;
  box-shadow:0 2px 8px rgba(0,0,0,0.3);letter-spacing:0.01em}
.loc-tag::before{display:none}
.legend{background:rgba(255,255,255,0.95);backdrop-filter:blur(4px);padding:12px 14px;
  border-radius:6px;font-size:12px;line-height:1.8;box-shadow:0 1px 4px rgba(0,0,0,0.12);
  border:1px solid #e2e8f0;color:#334155}
.legend b{font-size:12.5px;color:#0f172a;display:block;margin-bottom:4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:middle}
.legend .note{font-size:10.5px;color:#94a3b8;line-height:1.4;margin-top:6px;
  border-top:1px solid #f1f5f9;padding-top:5px}
.leaflet-popup-content-wrapper{border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,0.15);font-family:'Inter',sans-serif}
.leaflet-popup-content{margin:10px 14px;font-size:12.5px;line-height:1.6;color:#1e293b}
.leaflet-popup-content .sev-id{font-weight:700;font-size:13px;color:#0d2137}
.leaflet-popup-content .sev-local{color:#64748b;font-size:11.5px;margin-bottom:4px}
.leaflet-popup-content .sev-row{display:flex;justify-content:space-between;margin:3px 0}
.leaflet-popup-content .sev-label{color:#64748b;font-size:11.5px}
.leaflet-popup-content .sev-val{font-weight:600}
.leaflet-control-layers{border-radius:6px !important;border:1px solid #e2e8f0 !important;
  box-shadow:0 1px 4px rgba(0,0,0,0.1) !important;font-family:'Inter',sans-serif !important;
  font-size:12px !important;color:#334155 !important}
.leaflet-control-zoom a{border-color:#e2e8f0 !important;color:#475569 !important;
  font-size:16px !important;width:32px !important;height:32px !important;line-height:32px !important}
.leaflet-control-zoom{border-radius:6px !important;overflow:hidden;border:1px solid #e2e8f0 !important;
  box-shadow:0 1px 3px rgba(0,0,0,0.08) !important}
.leaflet-control-scale-line{border-color:#94a3b8 !important;color:#64748b !important;
  font-size:10px !important;background:rgba(255,255,255,0.8) !important;border-radius:2px !important}
</style></head><body>
<div id="hdr">
  <span class="title">Cabo Ledo &mdash; Potencial aquifero previsto (Random Forest)</span>
  <span class="badge">DADOS SIMULADOS &middot; COORDENADAS FICTICIAS</span>
</div>
<div id="filter-bar">
  <span>Filtrar:</span>
  <button class="fbtn a-all"  id="fa" onclick="filtrar('all')">Todas</button>
  <button class="fbtn"        id="fA" onclick="filtrar('alto')">Alto</button>
  <button class="fbtn"        id="fM" onclick="filtrar('medio')">Medio</button>
  <button class="fbtn"        id="fB" onclick="filtrar('baixo')">Baixo</button>
  <button class="fbtn"        id="fR" onclick="filtrar('real')">Campo</button>
</div>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const D=__DATA__;
const COL={baixo:'#c0392b',medio:'#d4a017',alto:'#1a8a5c'};
const NM={baixo:'Baixo',medio:'Medio',alto:'Alto'};
const SAT=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Imagem (c) Esri'});
const OSM=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'(c) OpenStreetMap'});
const map=L.map('map',{layers:[SAT],zoomControl:false});
L.control.zoom({position:'topright'}).addTo(map);
// Fronteira da area de estudo — Cabo Ledo, Angola (~9.1 S 13.5 E)
const BOUND=[[[-9.070,13.465],[-9.070,13.540],[-9.095,13.555],[-9.115,13.550],
  [-9.140,13.540],[-9.155,13.520],[-9.150,13.490],[-9.130,13.465],
  [-9.105,13.455],[-9.085,13.455],[-9.070,13.465]]];
L.polygon(BOUND,{color:'#f5b73d',weight:2.5,opacity:0.9,fillColor:'rgba(245,183,61,0.06)',
  fillOpacity:1,dashArray:'6 4'}).addTo(map)
  .bindTooltip('Area de estudo — Cabo Ledo',{permanent:false,direction:'top',className:'loc-tag'});
const markers=[];
const mg=L.layerGroup().addTo(map);
const mk=s=>{
  const isR=s.real,isSel=s.sel;
  const r=isR?8:isSel?9:6,w=isR?2.5:isSel?3:1.5;
  const fc=isR?'#60a5fa':COL[s.prev]||'#64748b';
  const m=L.circleMarker([s.lat,s.lon],{radius:r,weight:w,color:'rgba(255,255,255,0.9)',
    fillColor:fc,fillOpacity:isR?1:0.88});
  const pot=NM[s.prev]||s.prev,pc=COL[s.prev]||'#64748b';
  const bg=isR?'<span style="background:#dbeafe;color:#1e40af;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">CAMPO</span>':
    '<span style="background:#f1f5f9;color:#475569;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">SIMULADA</span>';
  m.bindPopup('<div class="sev-id">'+s.id+' '+bg+'</div>'+
    '<div class="sev-local">'+s.orig+'</div>'+
    '<div style="margin-top:6px;border-top:1px solid #e2e8f0;padding-top:6px">'+
      '<div class="sev-row"><span class="sev-label">Potencial</span>'+
        '<span class="sev-val" style="color:'+pc+'">'+pot+' ('+(s.conf*100).toFixed(0)+'%)</span></div>'+
      '<div class="sev-row"><span class="sev-label">Aquifero</span><span class="sev-val">'+s.aquif+'</span></div>'+
      '<div class="sev-row"><span class="sev-label">Qualidade agua</span><span class="sev-val">'+s.agua+'</span></div>'+
    '</div>');
  m._d=s; return m;
};
D.sev.forEach(s=>{const m=mk(s);markers.push(m);mg.addLayer(m);});
const BTNS={all:'fa',alto:'fA',medio:'fM',baixo:'fB',real:'fR'};
const CLS={all:'a-all',alto:'a-alto',medio:'a-medio',baixo:'a-baixo',real:'a-real'};
function filtrar(cls){
  Object.entries(BTNS).forEach(([k,id])=>{
    const b=document.getElementById(id);
    if(b) b.className='fbtn'+(k===cls?' '+CLS[k]:'');
  });
  mg.clearLayers();
  markers.forEach(m=>{
    const s=m._d;
    if(cls==='all'||(cls==='real'&&s.real)||(s.prev===cls)) mg.addLayer(m);
  });
}
if(D.sev.length){
  const lt=D.sev.map(s=>s.lat),ln=D.sev.map(s=>s.lon);
  map.fitBounds([[Math.min(...lt)-0.05,Math.min(...ln)-0.05],[Math.max(...lt)+0.05,Math.max(...ln)+0.05]]);
}
L.control.layers({'Satelite':SAT,'Mapa de ruas':OSM},{},{collapsed:false,position:'topright'}).addTo(map);
L.control.scale({imperial:false,position:'bottomleft'}).addTo(map);
const lg=L.control({position:'bottomright'});
lg.onAdd=()=>{
  const d=L.DomUtil.create('div','legend');
  d.innerHTML='<b>Potencial aquifero</b>'+
    ['alto','medio','baixo'].map(k=>'<div><i style="background:'+COL[k]+'"></i>'+NM[k]+'</div>').join('')+
    '<div style="margin-top:5px;border-top:1px solid #e2e8f0;padding-top:4px"><i style="background:#60a5fa"></i>Campo (real)</div>'+
    '<div style="margin-top:5px;border-top:2px dashed #f5b73d;padding-top:4px;color:#78640a;font-size:10.5px">-- Area de estudo</div>'+
    '<div class="note">SEVs simuladas: coordenadas ficticias</div>';
  return d;
};
lg.addTo(map);
</script></body></html>"""
    ).replace("__DATA__", data_json)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon"><span class="material-symbols-rounded">water_drop</span></div>
        <div class="sidebar-brand-text">Cabo Ledo<span>Potencial Aquífero</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload ────────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("add_circle", 14, "#94a3b8")}Adicionar novos SEVs</div>',
                unsafe_allow_html=True)

    arq_upload = st.file_uploader(
        "Carregar ficheiro de campo",
        type=["stg", "csv", "xlsx"],
        accept_multiple_files=False,
        help="Formatos: .stg (SuperSting), .csv, .xlsx (modelo v3).\nMáx. 5 MB · 500 registos.",
        label_visibility="collapsed",
    )
    modelo_path = ROOT / "data" / "real" / "modelo_upload_sevs_v3.xlsx"
    if modelo_path.exists():
        st.download_button("Descarregar modelo Excel v3", modelo_path.read_bytes(),
                           "modelo_upload_sevs_v3.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)

    # ── Filtros ────────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("filter_list", 14, "#94a3b8")}Filtros</div>',
                unsafe_allow_html=True)

    if not resumo.empty:
        # Origem
        origens_disp = ["Todas"] + sorted(resumo["Origem"].dropna().unique().tolist())
        f_origem = st.selectbox("Origem", origens_disp, key="f_origem")

        # SEV selector (pesquisável via multiselect)
        todas_sevs = sorted(resumo["SEV_ID"].dropna().unique().tolist())
        f_sevs = st.multiselect("SEV (deixar vazio = todas)", todas_sevs,
                                default=[], key="f_sevs",
                                placeholder="Pesquisar SEV…")

        # Potencial
        pot_opts = ["Todos"] + [p.capitalize() for p in ORD]
        f_pot = st.selectbox("Potencial previsto", pot_opts, key="f_pot")

        # Confiança
        conf_min = st.slider("Confiança mínima", 0, 100, 0, 5,
                             format="%d%%", key="f_conf")
        st.button("Limpar filtros", use_container_width=True,
                  on_click=lambda: [
                      st.session_state.update({
                          "f_origem": "Todas", "f_sevs": [], "f_pot": "Todos", "f_conf": 0
                      })
                  ])
    else:
        f_origem, f_sevs, f_pot, conf_min = "Todas", [], "Todos", 0

    # ── Aplicar filtros ────────────────────────────────────────────────────────
    if not resumo.empty:
        f = resumo.copy()
        if f_origem != "Todas":
            f = f[f["Origem"] == f_origem]
        if f_sevs:
            f = f[f["SEV_ID"].isin(f_sevs)]
        if f_pot != "Todos":
            f = f[f["Potencial"].str.lower() == f_pot.lower()]
        if conf_min > 0 and "Confianca" in f.columns:
            f = f[f["Confianca"].fillna(0) >= conf_min / 100]
    else:
        f = pd.DataFrame()

    # Contador
    n_tot = len(resumo) if not resumo.empty else 0
    n_fil = len(f)
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">{icon("filter_alt", 13, "#64748b")} SEV seleccionadas</span>
        <span class="sidebar-stat-value">{n_fil} / {n_tot}</span>
    </div>""", unsafe_allow_html=True)

    # ── Exportar ───────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("download", 14, "#94a3b8")}Exportar</div>',
                unsafe_allow_html=True)

    if not f.empty:
        st.download_button(
            f"{icon('table_chart', 14, '#374151')} CSV (selecção)",
            f.to_csv(index=False).encode("utf-8"),
            "sev_seleccionadas.csv", "text/csv",
            use_container_width=True,
        )
        buf_xl = io.BytesIO()
        with pd.ExcelWriter(buf_xl, engine="openpyxl") as w:
            f.to_excel(w, sheet_name="SEV", index=False)
        st.download_button(
            f"{icon('table_rows', 14, '#374151')} Excel (selecção)",
            buf_xl.getvalue(),
            "sev_seleccionadas.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

        col_pbip, _ = st.columns([1, 1])
        with col_pbip:
            if st.button("📊 Gerar Power BI", use_container_width=True):
                with st.spinner("A gerar ficheiro…"):
                    try:
                        df_met = metricas if not metricas.empty else pd.DataFrame()
                        zip_bytes = gerar_zip_pbip(f, pd.DataFrame(), df_met, seleccao=f_sevs or None)
                        st.download_button("⬇ Descarregar .zip", zip_bytes,
                                           "cabo_ledo_powerbi.zip", "application/zip",
                                           use_container_width=True)
                    except Exception as e:
                        st.error(f"Erro ao gerar Power BI: {e}")

    # ── Admin ──────────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("lock", 14, "#94a3b8")}Administração</div>',
                unsafe_allow_html=True)
    if _is_admin():
        st.success("✓ Autenticado como administrador")
        if st.button("Terminar sessão", use_container_width=True):
            st.session_state["admin_ok"] = False
            st.rerun()
    else:
        with st.form("admin_login", clear_on_submit=True):
            pw_in = st.text_input("Senha", type="password", label_visibility="collapsed",
                                  placeholder="Senha de administrador…")
            if st.form_submit_button("Entrar", use_container_width=True):
                if _verificar_admin(pw_in):
                    st.session_state["admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Senha incorrecta.")


# ── KPIs ──────────────────────────────────────────────────────────────────────
n_sev     = len(f) if not f.empty else 0
pct_alto  = f["Potencial"].str.lower().eq("alto").mean() if not f.empty and "Potencial" in f.columns else 0
conf_med  = f["Confianca"].mean() if not f.empty and "Confianca" in f.columns else None
prof_med  = f["Nivel_Freatico_m"].mean() if not f.empty and "Nivel_Freatico_m" in f.columns else None

# melhor modelo T2
melhor_T2 = "—"
if not metricas.empty:
    _t2 = metricas[metricas["tarefa"] == "T2_potencial"].copy()
    if not _t2.empty:
        melhor_T2 = _t2.loc[_t2["f1_macro"].idxmax(), "modelo"].replace("T2_", "").replace("_ctx0", "").upper()

# ── Tabs (7) — rótulos sem emoji (profissional) ───────────────────────────────
aba1, aba2, aba3, aba4, aba5, aba6, aba7 = st.tabs([
    "Visão Geral",
    "Modelos",
    "Análise",
    "Perfis",
    "Profundidade",
    "Dados",
    "Sobre",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Visão Geral
# ═══════════════════════════════════════════════════════════════════════════════
with aba1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SEV seleccionadas", f"{n_sev:,}")
    k2.metric("Potencial alto", f"{pct_alto:.0%}")
    k3.metric("Melhor modelo (T2)", melhor_T2)
    k4.metric("Confiança média", f"{conf_med:.0%}" if conf_med is not None else "—")
    k5.metric("Profundidade típica", f"{prof_med:.0f} m" if prof_med is not None else "—")

    st.markdown("---")
    section("Mapa da zona de estudo", "map",
            "coordenadas fictícias nas SEVs simuladas · GPS pendente nas reais")

    if not f.empty:
        sel_sev = f_sevs[0] if len(f_sevs) == 1 else None
        mapa_html = _gerar_mapa_html(f, seleccionado=sel_sev)
        components.html(mapa_html, height=560, scrolling=False)
        st.caption("Precisa de internet para a imagem de satélite. "
                   "SEVs simuladas têm coordenadas fictícias dentro da área de Cabo Ledo.")
    else:
        st.info("Sem dados para mostrar no mapa. Ajuste os filtros.")

    st.markdown("---")
    col_e, col_d = st.columns(2)

    with col_e:
        section("Distribuição das previsões", "bar_chart")
        if not f.empty and "Potencial" in f.columns:
            dist = f["Potencial"].str.lower().value_counts().reindex(ORD, fill_value=0)
            fig = go.Figure()
            for cls in ORD:
                fig.add_trace(go.Bar(
                    x=[cls.capitalize()], y=[dist.get(cls, 0)],
                    name=cls.capitalize(), marker_color=COR[cls], marker_line=dict(width=0),
                    text=[dist.get(cls, 0)], textposition="outside",
                    textfont=dict(size=14, color=COR[cls]),
                ))
            plotly_layout(fig, height=360, showlegend=False,
                          title=dict(text="N.º de SEV por classe prevista", font=dict(size=13)),
                          yaxis=dict(title="N.º de SEV"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sem dados de potencial.")

    with col_d:
        section("Distribuição de confiança", "speed")
        if not f.empty and "Confianca" in f.columns:
            df_hist = f.dropna(subset=["Confianca", "Potencial"]).copy()
            df_hist["Potencial_cap"] = df_hist["Potencial"].str.capitalize()
            fig = px.histogram(
                df_hist, x="Confianca", color="Potencial_cap", nbins=25,
                color_discrete_map={k.capitalize(): v for k, v in COR.items()},
                category_orders={"Potencial_cap": [c.capitalize() for c in ORD]},
                barmode="overlay", opacity=0.75,
            )
            plotly_layout(fig, height=360,
                          title=dict(text="Confiança do modelo nas previsões", font=dict(size=13)),
                          xaxis=dict(title="Confiança", tickformat=".0%"),
                          yaxis=dict(title="N.º de SEV"),
                          legend_title="Potencial")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sem dados de confiança.")

    # Scatter posições relativas (por Latitude/Longitude se disponível)
    if not f.empty and "Latitude" in f.columns and "Longitude" in f.columns:
        f_pos = f.dropna(subset=["Latitude", "Longitude"])
        if not f_pos.empty:
            section("Distribuição espacial das SEVs (coordenadas absolutas)", "pin_drop")
            fig = px.scatter(
                f_pos, x="Longitude", y="Latitude",
                color=f_pos["Potencial"].str.capitalize() if "Potencial" in f_pos else None,
                color_discrete_map={k.capitalize(): v for k, v in COR.items()},
                hover_data=["SEV_ID", "Origem", "Tipo_Aquifero"],
                opacity=0.8,
            )
            fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
            plotly_layout(fig, height=380, legend_title="Potencial",
                          xaxis_title="Longitude", yaxis_title="Latitude")
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Modelos: Classificação + Regressão
# ═══════════════════════════════════════════════════════════════════════════════
with aba2:
    nomes_pt = {
        "accuracy": "Exactidão", "f1_macro": "F1 (macro)",
        "kappa": "Kappa de Cohen", "precisao_macro": "Precisão (macro)",
        "recall_macro": "Recall (macro)", "mcc": "MCC", "auc_ovr_macro": "AUC (macro)",
        "MAE_m": "MAE (m)", "R2": "R²", "within_3m": "±3 m (%)", "erro_grave": "Erro grave",
    }

    def _nome_modelo(m):
        return (m.replace("T2_", "").replace("T1_", "").replace("T5_", "").replace("T4_", "")
                 .replace("T3a_", "").replace("T3b_", "").replace("T3c_", "")
                 .replace("T3d_", "").replace("T3e_", "")
                 .replace("_ctx0", " (ctx0)").replace("_ctx1", " (ctx1)")
                 .replace("direto_", "Directo — ").replace("duas_etapas", "Duas Etapas")
                 .replace("media_simples", "Média Simples").replace("baseline", "Linha de Base")
                 .replace("rf", "Random Forest").replace("xgb", "XGBoost")
                 .replace("svm", "SVM").replace("svr", "SVR"))

    if metricas.empty:
        st.info("Ficheiro de métricas não encontrado. Execute `python run_all.py` primeiro.")
    else:
        st.caption("Resultados em dados **simulados** · não são exactidão de campo.")

        # ════════════════════════════════════════════════════════════════════════
        # SECÇÃO A — CLASSIFICAÇÃO
        # ════════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
             margin:12px 0 18px;display:flex;align-items:center;gap:10px">
          <span class="material-symbols-rounded" style="font-size:22px;color:#5eb8ff">model_training</span>
          <div>
            <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Análise de Classificação</div>
            <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">Tarefas T1 · T2 · T5 — conjuntos de teste (dados simulados)</div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Veredito por tarefa ───────────────────────────────────────────────
        section("Melhor modelo por tarefa de classificação", "workspace_premium",
                "baseado em F1 (macro) no conjunto de teste")

        tarefas_class = [
            ("T2_potencial",    "T2 — Potencial aquífero",   "#1a6fb4"),
            ("T1_camada",       "T1 — Tipo de camada",        "#7c3aed"),
            ("T5_tipo_aquifero","T5 — Tipo de aquífero",      "#0d7366"),
        ]
        cols_w = st.columns(3)
        for ci, (tarefa, nome_tarefa, cor) in enumerate(tarefas_class):
            df_t = metricas[metricas["tarefa"] == tarefa].dropna(subset=["f1_macro"]).copy()
            if df_t.empty:
                cols_w[ci].info(f"{nome_tarefa}: sem dados")
                continue
            df_t["nome"] = df_t["modelo"].apply(_nome_modelo)
            best = df_t.loc[df_t["f1_macro"].idxmax()]
            segundo = df_t.nlargest(2, "f1_macro").iloc[1] if len(df_t) > 1 else None
            dif_str = f"+{(best['f1_macro'] - segundo['f1_macro']):.3f} vs. 2.º" if segundo is not None else ""
            with cols_w[ci]:
                st.markdown(f"""
                <div style="border:1.5px solid {cor};border-radius:8px;padding:14px 16px;background:#fff">
                  <div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;
                       letter-spacing:0.07em;color:{cor};margin-bottom:6px">
                    {icon("workspace_premium", 14, cor)}{nome_tarefa}
                  </div>
                  <div style="font-size:1.1rem;font-weight:700;color:#0f172a">
                    {best['nome'].upper()}
                  </div>
                  <div style="font-size:0.8rem;color:#475569;margin-top:4px">
                    F1 = <strong>{best['f1_macro']:.3f}</strong>
                    &nbsp;·&nbsp; Exactidão = <strong>{best['accuracy']:.3f}</strong>
                    &nbsp;·&nbsp; Kappa = <strong>{best.get('kappa',float('nan')):.3f}</strong>
                  </div>
                  <div style="font-size:0.72rem;color:#64748b;margin-top:3px">{dif_str}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ── T2: comparação detalhada ──────────────────────────────────────────
        section("T2 — Potencial aquífero: comparação detalhada", "leaderboard",
                "Random Forest · XGBoost · SVM")

        t2 = metricas[metricas["tarefa"] == "T2_potencial"].copy()
        t2["Modelo"] = t2["modelo"].apply(_nome_modelo)
        # simplificar nomes (tirar contexto para legibilidade)
        t2["Modelo"] = t2["Modelo"].str.replace(r"\s*\(ctx\d+\)", "", regex=True)

        col_bar, col_radar = st.columns([3, 2])
        with col_bar:
            cols_b = [c for c in ["accuracy", "f1_macro", "kappa"] if c in t2.columns]
            melt = t2.melt(id_vars="Modelo", value_vars=cols_b)
            melt["Métrica"] = melt["variable"].map(nomes_pt)
            melt["Valor"]   = melt["value"].fillna(0)
            cor_map = {
                "Random Forest": COR_MODELOS["Random Forest"],
                "XGBoost":       COR_MODELOS["XGBoost"],
                "SVM":           COR_MODELOS["SVM"],
                "Linha de Base": COR_MODELOS["Linha de Base"],
            }
            fig = px.bar(melt, x="Métrica", y="Valor", color="Modelo",
                         barmode="group", text_auto=".3f",
                         color_discrete_map=cor_map)
            fig.update_traces(textposition="outside", textfont_size=11,
                              marker_line_width=0)
            plotly_layout(fig, height=400, yaxis=dict(range=[0, 1.15], title=None),
                          xaxis=dict(title=None), legend_title="Modelo",
                          title=dict(text="Métricas de classificação — T2 Potencial", font=dict(size=13)))
            st.plotly_chart(fig, use_container_width=True)

        with col_radar:
            radar_cols = [c for c in ["accuracy", "f1_macro", "kappa"] if c in t2.columns]
            fig = go.Figure()
            seen = set()
            for _, row in t2.iterrows():
                nome = row["Modelo"]
                if nome in seen:
                    continue
                seen.add(nome)
                vals = [float(row.get(c, 0) or 0) for c in radar_cols]
                vals.append(vals[0])
                cats = [nomes_pt.get(c, c) for c in radar_cols] + [nomes_pt.get(radar_cols[0], radar_cols[0])]
                fig.add_trace(go.Scatterpolar(
                    r=vals, theta=cats, fill="toself", name=nome,
                    line=dict(color=cor_map.get(nome, "#888"), width=2.5), opacity=0.75,
                ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9)),
                           bgcolor="rgba(0,0,0,0)"),
                font=dict(family="Inter, sans-serif", size=11, color="#334155"),
                height=400, margin=dict(t=50, b=30, l=55, r=55),
                title=dict(text="Perfil de desempenho", font=dict(size=13)),
                legend=dict(orientation="h", y=-0.18),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Tabela completa T2 ────────────────────────────────────────────────
        st.markdown("**Tabela completa — T2 Potencial aquífero**")
        cols_t2 = ["Modelo"] + [c for c in ["accuracy", "f1_macro", "kappa", "erro_grave",
                                              "n_treino", "n_teste"] if c in t2.columns]
        df_t2_show = t2[cols_t2].rename(columns={**nomes_pt, "n_treino": "N treino", "n_teste": "N teste"}).round(3)
        st.dataframe(df_t2_show, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Matriz de confusão T2 + Importância ──────────────────────────────
        col_cm, col_imp = st.columns(2)
        with col_cm:
            section("Matriz de confusão", "grid_on", "T2 — melhor modelo (RF)")
            if "T2" in cms:
                cm_df = cms["T2"].copy()
                cm_df.index   = [str(i).capitalize() for i in cm_df.index]
                cm_df.columns = [str(c).capitalize() for c in cm_df.columns]
                fig = px.imshow(cm_df, text_auto=True,
                    color_continuous_scale=[[0, "#f0f4f8"], [0.5, "#6da9d6"], [1, "#0e4c7a"]],
                    labels=dict(x="Classe prevista", y="Classe real", color="N.º SEV"))
                plotly_layout(fig, height=360,
                    title=dict(text="Matriz de confusão — T2 Potencial (RF)", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Matriz de confusão T2 não disponível.")

        with col_imp:
            section("Variáveis mais relevantes", "bar_chart_4_bars", "importância por permutação — T2 RF")
            if not imp.empty:
                imp_t2 = imp[imp["tarefa"] == "T2"].copy() if "tarefa" in imp.columns else imp.copy()
                if "modelo" in imp_t2.columns:
                    imp_t2 = imp_t2[imp_t2["modelo"].str.upper() == "RF"]
                imp_t2 = imp_t2.nlargest(12, "importancia")
                if not imp_t2.empty:
                    fig = px.bar(imp_t2, x="importancia", y="variavel", orientation="h",
                                 color_discrete_sequence=[COR_MODELOS["Random Forest"]])
                    fig.update_yaxes(autorange="reversed")
                    plotly_layout(fig, height=360,
                        title=dict(text="Importância por permutação — RF T2", font=dict(size=13)),
                        xaxis_title="Importância", yaxis_title=None)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Sem dados de importância para T2 RF.")
            else:
                st.info("Ficheiro de importância não encontrado.")

        st.markdown("---")

        # ── T1 e T5 lado a lado ───────────────────────────────────────────────
        col_t1, col_t5 = st.columns(2)
        with col_t1:
            section("T1 — Tipo de camada", "layers", "classificação litológica")
            t1 = metricas[metricas["tarefa"] == "T1_camada"].copy()
            if not t1.empty:
                t1["Modelo"] = t1["modelo"].apply(_nome_modelo).str.replace(r"\s*\(ctx\d+\)", "", regex=True)
                fig = px.bar(t1, x="Modelo", y=["accuracy", "f1_macro"], barmode="group",
                             text_auto=".3f", color_discrete_sequence=["#7c3aed", "#a78bfa"])
                fig.update_xaxes(title=None)
                fig.update_yaxes(range=[0, 1.15], title="Valor")
                plotly_layout(fig, height=340,
                    title=dict(text="T1 — Tipo de camada", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("**Tabela — T1**")
                cols_show = ["Modelo"] + [c for c in ["accuracy", "f1_macro", "kappa"] if c in t1.columns]
                st.dataframe(t1[cols_show].rename(columns=nomes_pt).round(3),
                             use_container_width=True, hide_index=True)

        with col_t5:
            section("T5 — Tipo de aquífero", "water_drop", "livre · semi-confinado · confinado")
            t5 = metricas[metricas["tarefa"] == "T5_tipo_aquifero"].copy()
            if not t5.empty:
                t5["Modelo"] = t5["modelo"].apply(_nome_modelo)
                fig = px.bar(t5, x="Modelo", y=["accuracy", "f1_macro"], barmode="group",
                             text_auto=".3f", color_discrete_sequence=["#0d7366", "#2dd4bf"])
                fig.update_xaxes(title=None)
                fig.update_yaxes(range=[0, 1.15], title="Valor")
                plotly_layout(fig, height=340,
                    title=dict(text="T5 — Tipo de aquífero", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("**Tabela — T5**")
                cols_show5 = ["Modelo"] + [c for c in ["accuracy", "f1_macro", "kappa"] if c in t5.columns]
                st.dataframe(t5[cols_show5].rename(columns=nomes_pt).round(3),
                             use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════════════════════
        # SECÇÃO B — REGRESSÃO
        # ════════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
             margin:12px 0 18px;display:flex;align-items:center;gap:10px">
          <span class="material-symbols-rounded" style="font-size:22px;color:#34d399">trending_down</span>
          <div>
            <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Análise de Regressão</div>
            <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">Tarefas T3a–e · T4 — profundidades e salinidade (dados simulados)</div>
          </div>
        </div>""", unsafe_allow_html=True)

        met_reg = metricas.dropna(subset=["MAE_m"]).copy()
        met_reg["Modelo_limpo"] = met_reg["modelo"].apply(_nome_modelo)

        if met_reg.empty:
            st.info("Sem dados de regressão disponíveis.")
        else:
            # ── Veredito por tarefa de regressão ─────────────────────────────
            section("Melhor modelo por tarefa de regressão", "workspace_premium",
                    "menor MAE no conjunto de teste")

            tarefas_reg_def = [
                ("T3a_profundidade",         "T3a — Profundidade topo", "#1a6fb4"),
                ("T3b_Nível freático",        "T3b — Nível freático",    "#0d7366"),
                ("T3c_Espessura do aquífero", "T3c — Espessura aquífero","#7c3aed"),
                ("T3d_Topo da argila",        "T3d — Topo argila",       "#b45309"),
                ("T3e_Topo do substrato",     "T3e — Topo substrato",    "#be123c"),
            ]
            cols_rw = st.columns(len(tarefas_reg_def))
            for ci, (tarefa, nome_t, cor) in enumerate(tarefas_reg_def):
                df_t = met_reg[met_reg["tarefa"] == tarefa].copy()
                if df_t.empty:
                    cols_rw[ci].info(f"{nome_t}: sem dados")
                    continue
                best = df_t.loc[df_t["MAE_m"].idxmin()]
                r2_str = f"R² = {best['R2']:.3f}" if not pd.isna(best.get("R2")) else ""
                pm3_str = f"±3m = {best.get('within_3m',float('nan')):.0%}" if not pd.isna(best.get("within_3m")) else ""
                with cols_rw[ci]:
                    st.markdown(f"""
                    <div style="border:1.5px solid {cor};border-radius:8px;padding:12px 14px;background:#fff">
                      <div style="font-size:0.65rem;font-weight:700;text-transform:uppercase;
                           letter-spacing:0.07em;color:{cor};margin-bottom:5px">
                        {icon("workspace_premium", 13, cor)}{nome_t}
                      </div>
                      <div style="font-size:1rem;font-weight:700;color:#0f172a">
                        {best['Modelo_limpo'].upper()}
                      </div>
                      <div style="font-size:0.76rem;color:#475569;margin-top:3px">
                        MAE = <strong>{best['MAE_m']:.2f} m</strong>
                        {f"&nbsp;·&nbsp;{r2_str}" if r2_str else ""}
                      </div>
                      <div style="font-size:0.7rem;color:#64748b">{pm3_str}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("---")

            # ── Gráfico MAE por tarefa e modelo ──────────────────────────────
            section("MAE por tarefa e modelo", "bar_chart", "menor = melhor")

            # Simplificar nomes de tarefas para o eixo
            tarefa_map = {
                "T3a_profundidade": "T3a Profundidade",
                "T3b_Nível freático": "T3b Nível freático",
                "T3c_Espessura do aquífero": "T3c Espessura",
                "T3d_Topo da argila": "T3d Argila",
                "T3e_Topo do substrato": "T3e Substrato",
                "T4_salinidade": "T4 Salinidade",
            }
            # Excluir baselines e média simples (outliers que distorcem o eixo)
            df_reg_plot = met_reg[~met_reg["Modelo_limpo"].str.contains(
                "Linha de Base|Média Simples", na=False)].copy()
            df_reg_plot["Tarefa_curta"] = df_reg_plot["tarefa"].map(tarefa_map).fillna(df_reg_plot["tarefa"])
            # Simplificar nome modelo para legibilidade
            df_reg_plot["Modelo_plot"] = df_reg_plot["Modelo_limpo"].str.replace(
                r"Directo — ", "", regex=True).str.replace(r"\s*\(ctx\d+\)", "", regex=True)

            cor_reg = {
                "Random Forest": COR_MODELOS["Random Forest"],
                "XGBoost":       COR_MODELOS["XGBoost"],
                "SVM":           COR_MODELOS["SVM"],
                "SVR":           "#14B8A6",
                "Duas Etapas":   "#f59e0b",
            }
            fig = px.bar(df_reg_plot, x="Tarefa_curta", y="MAE_m", color="Modelo_plot",
                         barmode="group", text_auto=".1f",
                         color_discrete_map=cor_reg)
            fig.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
            plotly_layout(fig, height=420,
                yaxis=dict(title="MAE (m)"),
                xaxis=dict(title=None),
                legend_title="Modelo",
                title=dict(text="Erro médio absoluto (MAE) por tarefa de regressão", font=dict(size=13)))
            st.plotly_chart(fig, use_container_width=True)

            # ── R² por tarefa ────────────────────────────────────────────────
            df_r2 = df_reg_plot.dropna(subset=["R2"])
            if not df_r2.empty:
                col_r2, col_pm3 = st.columns(2)
                with col_r2:
                    section("R² por tarefa", "show_chart", "maior = melhor")
                    fig2 = px.bar(df_r2, x="Tarefa_curta", y="R2", color="Modelo_plot",
                                  barmode="group", text_auto=".3f", color_discrete_map=cor_reg)
                    fig2.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
                    plotly_layout(fig2, height=380, yaxis=dict(title="R²", range=[0, 1.15]),
                                  xaxis=dict(title=None), legend_title="Modelo",
                                  title=dict(text="R² por tarefa de regressão", font=dict(size=13)))
                    st.plotly_chart(fig2, use_container_width=True)

                with col_pm3:
                    df_p3 = df_reg_plot.dropna(subset=["within_3m"])
                    section("% previsões a ±3 m", "percent", "maior = melhor")
                    if not df_p3.empty:
                        fig3 = px.bar(df_p3, x="Tarefa_curta", y="within_3m", color="Modelo_plot",
                                      barmode="group", text_auto=".0%", color_discrete_map=cor_reg)
                        fig3.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
                        plotly_layout(fig3, height=380, yaxis=dict(title="% a ±3 m", tickformat=".0%"),
                                      xaxis=dict(title=None), legend_title="Modelo",
                                      title=dict(text="Previsões dentro de ±3 m", font=dict(size=13)))
                        st.plotly_chart(fig3, use_container_width=True)
                    else:
                        st.info("Sem dados de ±3 m.")

            st.markdown("---")

            # ── Tabela completa de regressão ──────────────────────────────────
            section("Tabela completa de métricas de regressão", "table_chart")
            cols_reg_show = ["tarefa", "Modelo_limpo", "MAE_m", "R2", "within_3m"]
            cols_exist_reg = [c for c in cols_reg_show if c in met_reg.columns]
            df_reg_tab = met_reg[cols_exist_reg].rename(columns={
                "tarefa": "Tarefa", "Modelo_limpo": "Modelo",
                "MAE_m": "MAE (m)", "R2": "R²", "within_3m": "±3 m (%)",
            })
            df_reg_tab["Tarefa"] = df_reg_tab["Tarefa"].map(tarefa_map).fillna(df_reg_tab["Tarefa"])
            st.dataframe(df_reg_tab.round(3), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Análise (por SEV seleccionada)
# ═══════════════════════════════════════════════════════════════════════════════
with aba3:
    section("Análise por SEV", "search_check", "seleccione uma SEV para análise detalhada")

    if f.empty:
        st.info("Sem dados disponíveis. Ajuste os filtros.")
    else:
        sev_lista = sorted(f["SEV_ID"].unique().tolist())
        default_sev = f_sevs[0] if f_sevs else sev_lista[0]
        sev_sel = st.selectbox("Seleccionar SEV", sev_lista,
                               index=sev_lista.index(default_sev) if default_sev in sev_lista else 0,
                               key="analise_sev")

        row = f[f["SEV_ID"] == sev_sel].iloc[0]
        is_real = "real" in str(row.get("Origem", "")).lower()

        # Ficha da SEV
        pot = str(row.get("Potencial", "—")).lower()
        badge_cls = f"badge-{pot}" if pot in ("alto", "medio", "baixo") else "badge-real"
        badge_txt = SEM_PALAVRA.get(pot, pot.upper())
        sem_ico   = SEMAFORO.get(pot, "?")
        cor_pot   = COR.get(pot, "#64748b")

        tipo_aq = str(row.get("Tipo_Aquifero", "—"))
        qual_ag = str(row.get("Qualidade_Agua", "—"))
        conf_v  = row.get("Confianca", None)
        conf_str = f"{float(conf_v):.0%}" if conf_v is not None and not pd.isna(conf_v) else "—"
        dom_ok  = row.get("Dentro_do_dominio", 1)
        rms_v   = row.get("Fit_RMS_Percent", None)

        st.markdown(f"""
        <div class="sev-ficha">
          <div class="sev-ficha-title">
            {icon("water_drop", 18, cor_pot)}{sev_sel}
            <span class="{badge_cls}">{sem_ico} {badge_txt}</span>
            {'<span class="badge-real">CAMPO REAL</span>' if is_real else ''}
          </div>
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:8px">
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Potencial</div>
              <div style="font-size:1.1rem;font-weight:700;color:{cor_pot}">{badge_txt}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Confiança</div>
              <div style="font-size:1.1rem;font-weight:700;color:#0f172a">{conf_str}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Aquífero</div>
              <div style="font-size:1rem;font-weight:600;color:#0f172a">{tipo_aq}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Qualidade água</div>
              <div style="font-size:1rem;font-weight:600;color:#0f172a">{qual_ag}</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if dom_ok == 0:
            st.warning("⚠️ **Fora do domínio de treino.** As previsões podem não ser fiáveis para este perfil de resistividade.")
        if is_real:
            st.info("🔬 **SEV real (campo).** Inversão preliminar, sem validação por furos — resultado orientativo.")

        st.markdown("---")

        # Profundidades desta SEV
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            section("Profundidades geológicas e hidrogeológicas", "straighten")
            profs = {
                "Nível freático (m)":     row.get("Nivel_Freatico_m"),
                "Topo do aquífero (m)":   row.get("Topo_Aquifero_m"),
                "Espessura aquífero (m)": row.get("Espessura_Aquifero_m"),
                "Topo argila (m)":        row.get("Topo_Argila_m"),
                "Topo substrato (m)":     row.get("Topo_Substrato_m"),
            }
            profs_v = {k: v for k, v in profs.items() if v is not None and not pd.isna(v)}
            if profs_v:
                df_profs = pd.DataFrame({"Grandeza": list(profs_v.keys()),
                                         "Profundidade (m)": list(profs_v.values())})
                fig = px.bar(df_profs, x="Profundidade (m)", y="Grandeza",
                             orientation="h", color_discrete_sequence=["#1a6fb4"])
                fig.update_yaxes(autorange="reversed")
                plotly_layout(fig, height=300, xaxis_title="Profundidade (m)", yaxis_title=None)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Profundidades não disponíveis para esta SEV.")

        with col_p2:
            section("Dados gerais", "info")
            infos = {
                "SEV_ID": sev_sel,
                "Origem": str(row.get("Origem", "—")),
                "AB2 máx. (m)": row.get("AB2_max_m"),
                "RMS ajuste (%)": round(float(rms_v), 2) if rms_v and not pd.isna(rms_v) else "—",
                "Domínio": "✓ Dentro" if dom_ok else "⚠ Fora",
                "Latitude": row.get("Latitude", "pendente"),
                "Longitude": row.get("Longitude", "pendente"),
            }
            df_info = pd.DataFrame({"Campo": list(infos.keys()), "Valor": [str(v) for v in infos.values()]})
            st.dataframe(df_info, use_container_width=True, hide_index=True)

        # Pontos desta SEV na tabela de previsoes
        if not pontos.empty and "SEV_ID" in pontos.columns:
            pts_sev = pontos[pontos["SEV_ID"] == sev_sel]
            if not pts_sev.empty:
                st.markdown("---")
                section("Previsões detalhadas (pontos)", "grid_on")
                st.dataframe(pts_sev.round(3), use_container_width=True, hide_index=True, height=300)

        # Mapa centrado nesta SEV
        lat_s = row.get("Latitude"); lon_s = row.get("Longitude")
        if lat_s and lon_s and not pd.isna(lat_s):
            st.markdown("---")
            section("Localização no mapa", "location_on")
            mapa_sev = _gerar_mapa_html(f, seleccionado=sev_sel)
            components.html(mapa_sev, height=420, scrolling=False)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Perfis geoeléctricos
# ═══════════════════════════════════════════════════════════════════════════════
with aba4:
    section("Perfis geoeléctricos por SEV", "layers", "resistividade em função da profundidade")

    # Tentar carregar inversão 5 camadas
    inv5_path = ROOT / "data" / "real" / "sev_reais_inversao_5camadas.csv"
    sim_inv   = ROOT / "data" / "_fonte_simulacao"

    real_inv = pd.read_csv(inv5_path) if inv5_path.exists() else pd.DataFrame()

    sev_perf_lista = sorted(f["SEV_ID"].unique().tolist()) if not f.empty else []
    if not sev_perf_lista:
        st.info("Sem SEVs seleccionadas.")
    else:
        sev_perf = st.selectbox("SEV para perfil", sev_perf_lista, key="perf_sev")

        col_geo, col_lit = st.columns(2)

        with col_geo:
            section("Perfil geoeléctrico", "show_chart")
            df_inv = real_inv[real_inv["SEV_ID"] == sev_perf] if not real_inv.empty else pd.DataFrame()
            if not df_inv.empty:
                fig = go.Figure()
                for _, lr in df_inv.iterrows():
                    rho  = float(lr.get("True_Resistivity_Ohm_m", 1))
                    top  = float(lr.get("Layer_Top_Depth_m", 0))
                    bot  = float(lr.get("Layer_Bottom_Depth_m") or top + 10)
                    fig.add_shape(type="rect",
                                  x0=0, x1=rho, y0=-bot, y1=-top,
                                  line=dict(color="#1a6fb4", width=1),
                                  fillcolor=f"rgba(26,111,180,{min(0.9, rho/300)})")
                    fig.add_annotation(x=rho/2, y=-(top+bot)/2,
                                       text=f"{rho:.0f} Ω·m", showarrow=False,
                                       font=dict(size=10, color="white"), bgcolor="rgba(0,0,0,0.3)")
                fig.update_yaxes(title="Profundidade (m)",
                                 tickvals=[-bot for _, lr in df_inv.iterrows()
                                           for bot in [float(lr.get("Layer_Bottom_Depth_m") or 0)]],
                                 ticktext=[f"{abs(v):.0f}" for v in
                                           [-float(lr.get("Layer_Bottom_Depth_m") or 0)
                                            for _, lr in df_inv.iterrows()]])
                plotly_layout(fig, height=420, xaxis_title="Resistividade verdadeira (Ω·m)",
                              title=dict(text=f"Perfil geoeléctrico — {sev_perf}", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)
            else:
                # Para SEVs simuladas: mostrar camadas do resumo
                row_s = f[f["SEV_ID"] == sev_perf]
                if not row_s.empty:
                    st.info(f"Dados de inversão em camadas não disponíveis para {sev_perf} (SEV simulada). "
                            "Mostrando profundidades previstas:")
                    r = row_s.iloc[0]
                    profs_s = {
                        "Nível freático": r.get("Nivel_Freatico_m"),
                        "Topo aquífero":  r.get("Topo_Aquifero_m"),
                        "Topo argila":    r.get("Topo_Argila_m"),
                        "Topo substrato": r.get("Topo_Substrato_m"),
                    }
                    df_ps = pd.DataFrame([(k, v) for k, v in profs_s.items() if v and not pd.isna(v)],
                                         columns=["Grandeza", "Profundidade (m)"])
                    if not df_ps.empty:
                        fig = px.bar(df_ps, x="Profundidade (m)", y="Grandeza",
                                     orientation="h", color_discrete_sequence=["#1a6fb4"])
                        fig.update_yaxes(autorange="reversed")
                        plotly_layout(fig, height=320)
                        st.plotly_chart(fig, use_container_width=True)

        with col_lit:
            section("Dados da SEV seleccionada", "info")
            if not f.empty:
                row_p = f[f["SEV_ID"] == sev_perf]
                if not row_p.empty:
                    r = row_p.iloc[0]
                    campos = ["SEV_ID", "Origem", "Potencial", "Tipo_Aquifero", "Qualidade_Agua",
                              "Nivel_Freatico_m", "Topo_Aquifero_m", "Espessura_Aquifero_m",
                              "AB2_max_m", "Fit_RMS_Percent"]
                    df_c = pd.DataFrame({"Campo": [c for c in campos if c in r.index],
                                         "Valor": [str(r[c]) for c in campos if c in r.index]})
                    st.dataframe(df_c, use_container_width=True, hide_index=True, height=350)

                    if not real_inv.empty and sev_perf in real_inv["SEV_ID"].values:
                        st.markdown("---")
                        section("Tabela de camadas (inversão)", "table_rows")
                        df_cam = real_inv[real_inv["SEV_ID"] == sev_perf][[
                            "Layer_Index", "True_Resistivity_Ohm_m",
                            "Layer_Top_Depth_m", "Layer_Bottom_Depth_m", "Nota"
                        ]].rename(columns={
                            "Layer_Index": "Camada",
                            "True_Resistivity_Ohm_m": "ρ (Ω·m)",
                            "Layer_Top_Depth_m": "Topo (m)",
                            "Layer_Bottom_Depth_m": "Base (m)",
                        })
                        st.dataframe(df_cam.round(1), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Profundidade
# ═══════════════════════════════════════════════════════════════════════════════
with aba5:
    section("Profundidades previstas", "straighten", "todos os modelos de regressão")

    met_reg = metricas.dropna(subset=["MAE_m"]) if not metricas.empty else pd.DataFrame()
    if not met_reg.empty:
        # Tabela de modelos de regressão
        col_tr1, col_tr2 = st.columns(2)
        with col_tr1:
            section("Desempenho dos modelos de regressão", "bar_chart", "MAE em metros")
            met_reg2 = met_reg.copy()
            met_reg2["Modelo"] = met_reg2["modelo"].apply(
                lambda m: m.replace("T3a_profundidade", "").replace("T3b_", "").replace("T3c_", "")
                           .replace("_", " ").strip().upper() or m)
            met_reg2["Tarefa"] = met_reg2["tarefa"].str.replace("T3", "Profundidade").str.replace("_", " ")
            fig = px.bar(met_reg2, x="Modelo", y="MAE_m", color="Tarefa",
                         barmode="group", text_auto=".1f",
                         color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_yaxes(title="MAE (m)")
            plotly_layout(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        with col_tr2:
            section("R² por modelo", "show_chart")
            met_r2 = met_reg.dropna(subset=["R2"])
            if not met_r2.empty:
                met_r2 = met_r2.copy()
                met_r2["Modelo"] = met_r2["modelo"].apply(
                    lambda m: m.replace("T3a_profundidade", "").replace("_", " ").strip().upper() or m)
                fig = px.bar(met_r2, x="Modelo", y="R2", color="Modelo",
                             color_discrete_sequence=px.colors.qualitative.Pastel,
                             text_auto=".3f")
                fig.update_yaxes(title="R²", range=[0, 1.1])
                plotly_layout(fig, height=380)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("R² não disponível.")

        st.markdown("---")
        st.dataframe(met_reg[["tarefa", "modelo", "MAE_m", "R2", "within_3m"]].rename(
            columns={"tarefa": "Tarefa", "modelo": "Modelo", "MAE_m": "MAE (m)",
                     "R2": "R²", "within_3m": "±3 m (%)"}
        ).round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Sem dados de modelos de regressão.")

    st.markdown("---")
    section("Profundidades das SEVs seleccionadas", "table_chart")
    if not f.empty:
        cols_prof = ["SEV_ID", "Origem", "Potencial", "Nivel_Freatico_m",
                     "Topo_Aquifero_m", "Espessura_Aquifero_m", "Topo_Argila_m", "Topo_Substrato_m"]
        cols_exist = [c for c in cols_prof if c in f.columns]
        df_prof_tab = f[cols_exist].rename(columns={
            "Nivel_Freatico_m": "Nível Freático (m)",
            "Topo_Aquifero_m":  "Topo Aquífero (m)",
            "Espessura_Aquifero_m": "Espessura (m)",
            "Topo_Argila_m":    "Topo Argila (m)",
            "Topo_Substrato_m": "Topo Substrato (m)",
        })
        st.dataframe(df_prof_tab.round(1), use_container_width=True, hide_index=True, height=400)
        st.download_button("⬇ Descarregar profundidades (CSV)",
                           df_prof_tab.to_csv(index=False).encode("utf-8"),
                           "profundidades_sev.csv", "text/csv")
    else:
        st.info("Sem SEVs seleccionadas.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Dados
# ═══════════════════════════════════════════════════════════════════════════════
with aba6:
    section("Base de dados de SEVs", "database", "simuladas e reais")

    if f.empty:
        st.info("Sem dados disponíveis.")
    else:
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("SEVs (filtradas)", len(f))
        col_s2.metric("Reais (campo)", int((f["Origem"].str.contains("real", case=False, na=False)).sum()))
        conf_m = f["Confianca"].mean() if "Confianca" in f.columns else None
        col_s3.metric("Confiança média", f"{conf_m:.0%}" if conf_m else "—")
        col_s4.metric("Origens distintas", f["Origem"].nunique())

        st.markdown("---")

        # Tabela completa
        cols_all = ["SEV_ID", "Origem", "Potencial", "Tipo_Aquifero", "Qualidade_Agua",
                    "Confianca", "Dentro_do_dominio", "Latitude", "Longitude",
                    "Nivel_Freatico_m", "Topo_Aquifero_m", "Espessura_Aquifero_m",
                    "AB2_max_m", "Fit_RMS_Percent"]
        cols_exist_all = [c for c in cols_all if c in f.columns]
        st.dataframe(
            f[cols_exist_all].round(3),
            use_container_width=True, hide_index=True, height=500,
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                "⬇ Descarregar tabela filtrada (CSV)",
                f[cols_exist_all].to_csv(index=False).encode("utf-8"),
                "sev_filtradas.csv", "text/csv",
            )
        with col_d2:
            buf_data = io.BytesIO()
            with pd.ExcelWriter(buf_data, engine="openpyxl") as w:
                f[cols_exist_all].to_excel(w, sheet_name="SEV", index=False)
                if not metricas.empty:
                    metricas.to_excel(w, sheet_name="Métricas", index=False)
            st.download_button(
                "⬇ Descarregar Excel completo",
                buf_data.getvalue(),
                "dados_cabo_ledo.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        # SEVs reais sem GPS
        reais_sem_gps = f[(f["Origem"].str.contains("real", case=False, na=False)) &
                          (f["Latitude"].isna())] if "Latitude" in f.columns else pd.DataFrame()
        if not reais_sem_gps.empty:
            st.markdown("---")
            section("SEVs de campo sem coordenadas GPS", "location_off")
            st.warning(f"{len(reais_sem_gps)} SEV(s) reais sem GPS — não aparecem no mapa.")
            st.dataframe(reais_sem_gps[["SEV_ID", "Origem", "Potencial"]],
                         use_container_width=True, hide_index=True)

        # Upload section em Dados
        st.markdown("---")
        section("Adicionar nova SEV de campo", "upload_file",
                "formatos aceites: .stg (SuperSting), .csv, .xlsx")

        if arq_upload is not None:
            conteudo = arq_upload.getvalue()
            if len(conteudo) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"Ficheiro demasiado grande (máx. {MAX_UPLOAD_MB} MB).")
            elif arq_upload.name.lower().endswith((".exe", ".bat", ".ps1", ".sh", ".py")):
                st.error("Formato não permitido.")
            else:
                dup = _store.verificar_duplicado(conteudo)
                if dup:
                    st.warning(f"Este ficheiro já foi carregado (SEV: {dup}).")
                else:
                    with st.expander("Preencher metadados", expanded=True):
                        nome_sev  = st.text_input("Nome da SEV (ex: SEV05)",
                                                   value=arq_upload.name.rsplit(".", 1)[0])
                        data_sev  = st.date_input("Data da aquisição")
                        lat_sev   = st.number_input("Latitude (opcional)", value=0.0,
                                                    min_value=-90.0, max_value=90.0, format="%.6f")
                        lon_sev   = st.number_input("Longitude (opcional)", value=0.0,
                                                    min_value=-180.0, max_value=180.0, format="%.6f")
                        notas_sev = st.text_area("Notas", placeholder="Condições, operador…", height=70)

                    col_prev2, col_save2 = st.columns(2)
                    with col_prev2:
                        if st.button("👁 Pré-visualizar", use_container_width=True):
                            with st.spinner("A processar e inverter…"):
                                try:
                                    from src.ler_sev_reais import processar_ficheiro_upload
                                    sev_id = f"REAL_{ArmazenamentoDisco._sanear_nome(nome_sev) if nome_sev else 'NOVA'}"
                                    res = processar_ficheiro_upload(conteudo, arq_upload.name, sev_id)
                                    st.session_state["upload_preview"] = res
                                    st.session_state["upload_sev_id"]  = sev_id
                                    if res.get("erro"):
                                        st.error(f"Erro: {res['erro']}")
                                    else:
                                        st.success(f"Processado: {res.get('n_registos',0)} registos · "
                                                   f"RMS = {res.get('rms',0):.1f}%")
                                        for av in res.get("avisos", []):
                                            st.warning(av)
                                        st.dataframe(res["inversao"], use_container_width=True)
                                except Exception as e:
                                    st.error(f"Erro: {e}")

                    with col_save2:
                        can_save = _is_admin()
                        if st.button("💾 Guardar na base", use_container_width=True,
                                     disabled=not can_save,
                                     help="Apenas administradores podem gravar."):
                            preview = st.session_state.get("upload_preview")
                            if preview is None or preview.get("erro"):
                                st.warning("Faça a pré-visualização sem erros primeiro.")
                            else:
                                with st.spinner("A guardar…"):
                                    gps = None
                                    if lat_sev != 0.0 or lon_sev != 0.0:
                                        gps = {"lat": lat_sev, "lon": lon_sev}
                                    sev_id = st.session_state.get("upload_sev_id", "REAL_NOVA")
                                    res_save = _store.guardar_sev_nova(
                                        sev_id=sev_id,
                                        curvas_df=preview.get("curvas", pd.DataFrame()),
                                        inversao_df=preview.get("inversao", pd.DataFrame()),
                                        gps=gps,
                                        metadados={"nome": nome_sev, "data": str(data_sev),
                                                   "notas": notas_sev, "origem_arquivo": arq_upload.name},
                                        conteudo_bytes=conteudo,
                                    )
                                    if res_save["ok"]:
                                        st.success(f"✓ SEV '{sev_id}' guardada na base de dados.")
                                        st.cache_data.clear()
                                    else:
                                        st.error(res_save.get("erro", "Erro desconhecido."))
        else:
            st.info("Carregue um ficheiro na barra lateral para adicionar uma nova SEV.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — Sobre
# ═══════════════════════════════════════════════════════════════════════════════
with aba7:
    section("Metodologia e referências", "info")

    st.markdown("""
## Projecto Cabo Ledo — Modelagem Hidrogeológica de Aquíferos

### Objectivo
Classificação automática do potencial aquífero em Cabo Ledo (Angola) a partir de Sondagens
Eléctricas Verticais (SEV) e modelos de aprendizagem automática.

### Dados
- **1 503 SEVs simuladas** em 9 cenários geológicos distintos (aquífero superficial, argila superficial,
  aquífero salobro, cunha salina, etc.).
- **3 SEVs reais de campo** (SEV01, SEV02, SEV04) com inversão 1D preliminar — sem validação por furos.

### Modelos de aprendizagem automática

| Tarefa | Descrição | Modelos |
|--------|-----------|---------|
| T1 | Classificação de camada (tipo litológico) | Random Forest, XGBoost, SVM |
| T2 | Potencial aquífero (baixo/médio/alto) | Random Forest, XGBoost, SVM |
| T5 | Tipo de aquífero (livre, semi-confinado…) | Random Forest, XGBoost, SVM |
| T3 | Profundidade topo do aquífero (m) | XGBoost, Random Forest, 2 Etapas |
| T4 | Qualidade da água (salinidade) | Random Forest, XGBoost |

### Inversão 1D das SEVs de campo
Método de Schlumberger com MN finito exacto. Multi-início (30 tentativas), selecção automática
do número de camadas (3–5) por BIC. Resultados orientativos — confirmar com IPI2Win/pyGIMLi.

### Limitações
- Os modelos foram treinados em dados simulados: a exactidão de campo é desconhecida.
- As SEVs reais têm inversão preliminar, sem validação por furos de observação.
- As coordenadas GPS das SEVs simuladas são fictícias.
- O retreino dos modelos requer rótulos de furos: `python run_all.py --retreinar`

### Referências
- Schlumberger, C. (1920). *Étude sur la prospection électrique du sous-sol.*
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
- Chen, T. & Guestrin, C. (2016). *XGBoost.* KDD, 785–794.

---
*Dashboard v3.3 · Novembro 2026 · Dados simulados · Inversão preliminar*
    """)
