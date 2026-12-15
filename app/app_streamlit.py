# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard Cabo Ledo (Nova Abordagem SIG + ML por Píxeis 30 m).

Substitui os antigos modelos pontuais 1D de SEV (Classificação T1/T2/T5 e Regressão T3/T4)
pela abordagem espacial contínua medida em píxeis (30 m × 30 m = 900 m² = 0,09 ha):
  - Modelo A — Estrutural (dist_falhas_30m + litologia_30m)
  - Modelo B — Hidrogeomorfológico (elev_dem_30m, declive_30m, twi_30m, ndwi_30m)
  - Modelo C — Integrado (Estrutural + Hidrogeomorfológico)

5 Separadores: Visão Geral · Modelos · Análise · Dados · Sobre
(Removidos: Perfis geoeléctricos 1D e Profundidade em metros.)
"""
from __future__ import annotations

import hmac
import importlib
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

import config as C
C = importlib.reload(C)

from src.geoespacial import carregar_area_estudo
from src.mapa_cartografico import gerar_mapa_cartografico
from src.nova_abordagem_ml import (
    ALGORITMOS_INFO,
    AREA_PIXEL_HA,
    AREA_PIXEL_KM2,
    AREA_PIXEL_M2,
    CLASSE_NOME_PT,
    COLS_NUMERICAS_SIG,
    COLS_OBRIGATORIAS_SIG,
    MODELOS_INFO,
    RESOLUCAO_M,
    VARIAVEIS_SIG_META,
    gerar_template_csv_pixeis,
    prever_lote_pixeis,
    seleccionar_visao_modelo,
    treinar_e_avaliar_nova_abordagem,
)

# ── Autenticação opcional de administrador (via st.secrets / env) ────────────
def _obter_admin_password() -> str | None:
    try:
        if "ADMIN_PASSWORD" in st.secrets:
            val = st.secrets["ADMIN_PASSWORD"]
            if val:
                return str(val)
    except Exception:
        pass
    env_val = os.environ.get("ADMIN_PASSWORD")
    return str(env_val) if env_val else None


def _verificar_admin(pw: str) -> bool:
    expected = _obter_admin_password()
    if not expected or not pw:
        return False
    return hmac.compare_digest(str(pw), expected)


def _is_admin() -> bool:
    return bool(st.session_state.get("admin_ok", False))


# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cabo Ledo — Potencial Aquífero por Píxeis (30 m)",
    page_icon=":material/water_drop:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constantes visuais ────────────────────────────────────────────────────────
COR = {"baixo": "#c0392b", "medio": "#d4a017", "alto": "#1a8a5c"}
COR_MODELOS_AB = {
    "Estrutural": "#f59e0b",
    "Hidrogeomorfológico": "#14B8A6",
    "Integrado": "#1a6fb4",
}
COR_ALGOS = {
    "XGBoost": "#3B82F6",
    "Random Forest": "#8B5CF6",
    "Reg. Logística (ref. MaxEnt)": "#14B8A6",
}
ORD = ["baixo", "medio", "alto"]
ORD_PT = ["Baixo", "Médio", "Alto"]
SEMAFORO = {"alto": "✔", "medio": "!", "baixo": "✖"}
SEM_PALAVRA = {"alto": "ALTO", "medio": "MÉDIO", "baixo": "BAIXO"}
MAX_UPLOAD_MB = 5
MAX_UPLOAD_REG = 50000
LIMIAR_CONFIANCA = 0.55


# ── Helpers UI ────────────────────────────────────────────────────────────────
def icon(name: str, size: int = 20, color: str = "#1F6FB2") -> str:
    return (
        f'<span class="material-symbols-rounded" '
        f'style="font-size:{size}px;color:{color};vertical-align:middle;margin-right:6px">'
        f'{name}</span>'
    )


def section(title: str, icon_name: str, subtitle: str | None = None) -> None:
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">{icon(icon_name, 18, "#1a5276")}{title}{sub}</div>',
        unsafe_allow_html=True,
    )


def plotly_layout(fig: go.Figure, height: int = 360, **kwargs) -> go.Figure:
    base = dict(
        height=height,
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fafbfd",
        margin=dict(l=16, r=16, t=42, b=16),
    )
    base.update(kwargs)
    fig.update_layout(**base)
    fig.update_xaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1")
    return fig


# ── CSS e Fontes ──────────────────────────────────────────────────────────────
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
.hero-text h1{color:#fff;margin:0;font-size:1.24rem;font-weight:600;letter-spacing:-0.01em;line-height:1.35}
.hero-text p{color:#94a3b8;margin:3px 0 0;font-size:0.8rem;font-weight:400;letter-spacing:0.01em}
[data-testid=stMetric]{background:#fff;border-radius:6px;padding:14px 16px 12px;box-shadow:0 1px 2px rgba(0,0,0,0.05);border:1px solid #e2e8f0;transition:box-shadow 0.15s ease}
[data-testid=stMetric]:hover{box-shadow:0 2px 8px rgba(0,0,0,0.08)}
[data-testid=stMetricLabel]{font-size:0.68rem !important;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:#64748b !important}
[data-testid=stMetricValue]{font-size:1.25rem !important;font-weight:700;color:#0f172a !important}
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
.sidebar-section{font-size:0.65rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;margin:16px 0 6px;display:flex;align-items:center;gap:5px;line-height:1}
.sidebar-section .material-symbols-rounded{font-size:13px;color:#94a3b8;line-height:1}
.sidebar-stat{background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;margin-top:8px;display:flex;align-items:center;justify-content:space-between}
.sidebar-stat-label{font-size:0.76rem;color:#64748b}
.sidebar-stat-value{font-size:0.88rem;font-weight:700;color:#0f172a}
[data-testid="stDataFrame"]{border-radius:6px;overflow:hidden;border:1px solid #e2e8f0}
.info-box{background:#f0f7ff;border:1px solid #bfdbfe;border-radius:6px;padding:12px 16px;margin:10px 0;font-size:0.82rem;color:#1e3a5f;display:flex;align-items:flex-start;gap:8px;line-height:1.55}
.info-box .material-symbols-rounded{font-size:16px;color:#3b82f6;margin-top:2px;flex-shrink:0}
.sev-ficha{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px 20px;margin-bottom:12px}
.sev-ficha-title{font-size:1rem;font-weight:700;color:#0f172a;margin-bottom:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.badge-alto{background:#dcfce7;color:#15803d;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-medio{background:#fef9c3;color:#854d0e;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-baixo{background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-teste{background:#dbeafe;color:#1e40af;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-treino{background:#f1f5f9;color:#475569;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-bloco{background:#f3e8ff;color:#6b21a8;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.model-card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin-bottom:8px}
.model-card-top{font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px}
.model-card-algo{font-size:1.05rem;font-weight:700;color:#0f172a;margin-bottom:4px}
.model-card-metrics{font-size:0.8rem;color:#334155}
.model-card-note{font-size:0.73rem;color:#64748b;margin-top:4px}
[data-testid="stDownloadButton"] button{background:#fff !important;border:1px solid #d1d5db !important;color:#374151 !important;font-weight:500 !important;font-size:0.8rem !important;border-radius:6px !important}
[data-testid="stDownloadButton"] button:hover{background:#f9fafb !important;border-color:#9ca3af !important}
hr{border-color:#e2e8f0 !important;margin:16px 0 !important;opacity:1 !important}
#MainMenu{visibility:hidden}
footer{visibility:hidden}
</style>""", unsafe_allow_html=True)


# ── Cache de treino, área e exportações ───────────────────────────────────────
@st.cache_resource(show_spinner="A treinar os modelos SIG 30 m (Estrutural, Hidrogeomorfológico e Integrado)…")
def _obter_bundle_ml() -> dict:
    return treinar_e_avaliar_nova_abordagem()


@st.cache_data(ttl=600)
def _obter_area_estudo() -> dict:
    return carregar_area_estudo()


@st.cache_data(ttl=120)
def _gerar_mapa_cartografico_em_cache(df_json: str, formato: str) -> bytes:
    df_tmp = pd.read_json(io.StringIO(df_json), orient="records") if df_json else pd.DataFrame()
    return gerar_mapa_cartografico(
        df_tmp,
        formato=formato,
        incluir_simuladas=False,
        modo_pixeis=True,
    )


def _gerar_mapa_pixeis_html(
    df_px: pd.DataFrame,
    area_info: dict,
    modelo_rotulo: str,
    seleccionado: str | None = None,
) -> str:
    """Gera mapa Leaflet interactivo para os píxeis 30 m × 30 m na área de Cabo Ledo."""
    df_map = df_px.dropna(subset=["Latitude", "Longitude"]).copy()
    px_list = []
    for _, r in df_map.iterrows():
        px_list.append({
            "id": str(r["Pixel_ID"]),
            "lat": float(r["Latitude"]),
            "lon": float(r["Longitude"]),
            "x": float(r["x_32733"]),
            "y": float(r["y_32733"]),
            "prev": str(r["Potencial"]),
            "obs": str(r["Classe_Real"]),
            "conf": float(r["Confianca"]),
            "split": str(r["Split"]),
            "bloco": str(r["Bloco_Espacial"]),
            "lito": str(r["Litologia_Label"]),
            "elev": float(r["elev_dem_30m"]),
            "declive": float(r["declive_30m"]),
            "twi": float(r["twi_30m"]),
            "ndwi": float(r["ndwi_30m"]),
            "falhas": float(r["dist_falhas_30m"]),
            "dentro": int(r.get("Dentro_da_Area_Estudo", 1)),
            "sel": str(r["Pixel_ID"]) == seleccionado,
        })

    aneis_area = [[[float(pt[1]), float(pt[0])] for pt in ring] for ring in area_info.get("aneis_area", [])]
    data_json = json.dumps({
        "pixeis": px_list,
        "aneis_area": aneis_area,
        "modelo": modelo_rotulo,
        "n_total": len(df_px),
        "n_dentro": sum(1 for p in px_list if p["dentro"] == 1),
    }, ensure_ascii=False)

    html = r"""<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
html,body{height:100%;margin:0;padding:0;overflow:hidden;font-family:'Inter',-apple-system,sans-serif;background:#0d2137}
#map-app{display:flex;flex-direction:column;height:100%;width:100%;background:#f8fafc;border-radius:8px;overflow:hidden;border:1px solid #cbd5e1}
#map-app:fullscreen,#map-app:-webkit-full-screen{border-radius:0;border:none;width:100vw;height:100vh}
#map-topbar{flex-shrink:0;background:#0d2137;color:#f1f5f9;padding:8px 14px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;border-bottom:2px solid #c0392b;z-index:1100}
.tb-left{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.tb-left .title{font-weight:600;font-size:13px;color:#fff}
.tb-left .badge{background:rgba(96,165,250,0.18);color:#93c5fd;padding:3px 9px;border-radius:4px;font-size:11px;font-weight:600;white-space:nowrap}
.tb-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.tb-group{display:flex;align-items:center;gap:4px;background:rgba(255,255,255,0.06);padding:3px 6px;border-radius:6px;border:1px solid rgba(255,255,255,0.12)}
.tb-lbl{color:#94a3b8;font-size:10.5px;font-weight:600;margin-right:2px}
.fbtn,.vbtn{background:transparent;border:1px solid rgba(255,255,255,0.22);color:#cbd5e1;padding:3px 9px;border-radius:4px;font-size:11px;font-weight:600;cursor:pointer;font-family:'Inter',sans-serif;display:inline-flex;align-items:center;gap:4px}
.fbtn:hover,.vbtn:hover{background:rgba(255,255,255,0.12);color:#fff}
.fbtn.a-all{border-color:#60a5fa;color:#93c5fd;background:rgba(96,165,250,0.16)}
.fbtn.a-alto{border-color:#1a8a5c;color:#4ade80;background:rgba(26,138,92,0.22)}
.fbtn.a-medio{border-color:#d4a017;color:#facc15;background:rgba(212,160,23,0.20)}
.fbtn.a-baixo{border-color:#c0392b;color:#f87171;background:rgba(192,57,43,0.22)}
.vbtn.active{border-color:#93c5fd;color:#fff;background:rgba(59,130,246,0.28)}
#btn-fs{background:#1a6fb4;border:1px solid #60a5fa;color:#fff;padding:4px 11px;border-radius:5px;font-size:11.5px;font-weight:600;cursor:pointer}
#map-stage{flex:1;position:relative;min-height:320px;width:100%}
#map{height:100%;width:100%}
.legend{background:rgba(255,255,255,0.96);padding:9px 12px;border-radius:6px;font-size:11px;line-height:1.65;box-shadow:0 2px 8px rgba(0,0,0,0.14);border:1px solid #cbd5e1;color:#334155;max-width:255px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}
.legend .note{font-size:10px;color:#64748b;line-height:1.35;margin-top:5px;border-top:1px solid #f1f5f9;padding-top:4px}
.cabo-ledo-tag{background:rgba(255,255,255,0.92);color:#7f1d1d;border:1.5px solid #c0392b;border-radius:5px;padding:3px 9px;font-size:11px;font-weight:700;text-align:center}
.leaflet-popup-content{margin:10px 14px;font-size:12px;line-height:1.5;color:#1e293b}
.px-id{font-weight:700;font-size:13px;color:#0d2137;margin-bottom:2px}
.px-row{display:flex;justify-content:space-between;gap:12px;margin:2px 0}
.px-lbl{color:#64748b;font-size:11px}
.px-val{font-weight:600}
</style></head><body>
<div id="map-app">
  <div id="map-topbar">
    <div class="tb-left">
      <span class="title">Cabo Ledo &mdash; Mapeamento por Píxeis (30 m &times; 30 m)</span>
      <span class="badge" id="hdr-badge">Píxeis</span>
    </div>
    <div class="tb-controls">
      <div class="tb-group">
        <span class="tb-lbl">Potencial:</span>
        <button class="fbtn a-all" id="fa" onclick="filtrar('all')">Todos</button>
        <button class="fbtn" id="fA" onclick="filtrar('alto')">&#10004; Alto</button>
        <button class="fbtn" id="fM" onclick="filtrar('medio')">! Médio</button>
        <button class="fbtn" id="fB" onclick="filtrar('baixo')">&#10006; Baixo</button>
      </div>
      <div class="tb-group">
        <span class="tb-lbl">Vista:</span>
        <button class="vbtn" id="v-area" onclick="enquadrarArea()">Cabo Ledo</button>
        <button class="vbtn active" id="v-px" onclick="focarPixeis()">Grelha 30 m</button>
      </div>
      <button id="btn-fs" onclick="toggleFullscreen()">Ecrã inteiro</button>
    </div>
  </div>
  <div id="map-stage"><div id="map"></div></div>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const D=__DATA__;
const COL={baixo:'#c0392b',medio:'#d4a017',alto:'#1a8a5c'};
const NM={baixo:'Baixo',medio:'Médio',alto:'Alto'};
const ICO={baixo:'✖',medio:'!',alto:'✔'};
const SAT=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri'});
const OSM=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'OpenStreetMap'});
const map=L.map('map',{layers:[OSM],zoomControl:false});
L.control.zoom({position:'topleft'}).addTo(map);

const zonaGroup=L.layerGroup().addTo(map);
const polyBounds=L.latLngBounds([]);
D.aneis_area.forEach((ring,idx)=>{
  const p=L.polygon(ring,{color:'#c0392b',weight:2.5,opacity:0.9,fillColor:'#fef08a',fillOpacity:0.08}).addTo(zonaGroup);
  polyBounds.extend(p.getBounds());
  if(idx===0){
    const c=p.getBounds().getCenter();
    L.marker([c.lat+0.08,c.lng+0.06],{
      icon:L.divIcon({className:'',html:'<div class="cabo-ledo-tag">CABO LEDO<br><span style="font-weight:500;font-size:9px;color:#475569">Área de estudo</span></div>',iconSize:[110,32],iconAnchor:[55,16]}),
      interactive:false
    }).addTo(zonaGroup);
  }
});

const mgPrev=L.layerGroup().addTo(map);
const mgObs=L.layerGroup();
const mgTeste=L.layerGroup();
const pxBounds=L.latLngBounds([]);
const markersPrev=[];

const buildPopup=(p)=>{
  const pc=COL[p.prev]||'#64748b', oc=COL[p.obs]||'#64748b';
  const okTxt=(p.prev===p.obs)?'<span style="color:#15803d;font-weight:700">✔ Acertou</span>':'<span style="color:#b91c1c;font-weight:700">✖ Diverge</span>';
  const splitBg=p.split==='Teste'?'#dbeafe;color:#1e40af':'#f1f5f9;color:#475569';
  return '<div class="px-id">'+p.id+' <span style="background:'+splitBg+';padding:2px 6px;border-radius:3px;font-size:10px">'+p.split.toUpperCase()+' · '+p.bloco+'</span></div>'+
    '<div style="font-size:11px;color:#64748b;margin-bottom:4px">Célula 30 m &times; 30 m (900 m&sup2; / 0,09 ha)</div>'+
    '<div style="border-top:1px solid #e2e8f0;padding-top:4px">'+
      '<div class="px-row"><span class="px-lbl">Previsto ('+D.modelo+')</span><span class="px-val" style="color:'+pc+'">'+(ICO[p.prev]||'')+' '+(NM[p.prev]||p.prev)+' ('+(p.conf*100).toFixed(0)+'%)</span></div>'+
      '<div class="px-row"><span class="px-lbl">Classe real</span><span class="px-val" style="color:'+oc+'">'+(NM[p.obs]||p.obs)+' · '+okTxt+'</span></div>'+
      '<div class="px-row"><span class="px-lbl">Altitude (DEM)</span><span class="px-val">'+p.elev.toFixed(1)+' m</span></div>'+
      '<div class="px-row"><span class="px-lbl">Declive / TWI</span><span class="px-val">'+p.declive.toFixed(2)+'° · '+p.twi.toFixed(2)+'</span></div>'+
      '<div class="px-row"><span class="px-lbl">NDWI</span><span class="px-val">'+p.ndwi.toFixed(3)+'</span></div>'+
      '<div class="px-row"><span class="px-lbl">Dist. falhas</span><span class="px-val">'+p.falhas.toFixed(0)+' m</span></div>'+
      '<div class="px-row"><span class="px-lbl">Litologia</span><span class="px-val">'+p.lito+'</span></div>'+
      '<div class="px-row"><span class="px-lbl">UTM 33S</span><span class="px-val">'+p.x.toFixed(0)+' E · '+p.y.toFixed(0)+' N</span></div>'+
    '</div>';
};

D.pixeis.forEach((p)=>{
  pxBounds.extend([p.lat,p.lon]);
  const cPrev=COL[p.prev]||'#64748b';
  const m=L.circleMarker([p.lat,p.lon],{
    radius:p.sel?8:4.5,
    fillColor:cPrev,
    color:p.sel?'#0d2137':'#ffffff',
    weight:p.sel?2.2:0.9,
    fillOpacity:0.88
  });
  m.bindPopup(buildPopup(p),{maxWidth:290});
  m._pot=p.prev;
  m.addTo(mgPrev);
  markersPrev.push(m);
  if(p.sel){
    // Pegada geométrica real 30 m x 30 m
    L.rectangle([[p.lat-0.000135,p.lon-0.000137],[p.lat+0.000135,p.lon+0.000137]],{
      color:'#0d2137',weight:1.8,fillColor:cPrev,fillOpacity:0.35
    }).addTo(mgPrev);
  }
  const mObs=L.circleMarker([p.lat,p.lon],{
    radius:4.5,fillColor:COL[p.obs]||'#64748b',color:'#0f172a',weight:0.8,fillOpacity:0.88
  }).bindPopup(buildPopup(p),{maxWidth:290});
  mObs.addTo(mgObs);
  if(p.split==='Teste'){
    L.circleMarker([p.lat,p.lon],{
      radius:6.5,fillColor:'transparent',color:'#1d4ed8',weight:1.6,fillOpacity:0
    }).bindPopup(buildPopup(p),{maxWidth:290}).addTo(mgTeste);
  }
});

function filtrar(cat){
  mgPrev.clearLayers();
  let nVis=0;
  markersPrev.forEach((m)=>{
    if(cat==='all'||m._pot===cat){m.addTo(mgPrev);nVis++;}
  });
  document.getElementById('fa').className='fbtn'+(cat==='all'?' a-all':'');
  document.getElementById('fA').className='fbtn'+(cat==='alto'?' a-alto':'');
  document.getElementById('fM').className='fbtn'+(cat==='medio'?' a-medio':'');
  document.getElementById('fB').className='fbtn'+(cat==='baixo'?' a-baixo':'');
  document.getElementById('hdr-badge').textContent=nVis+' píxeis ('+(nVis*0.09).toFixed(2)+' ha) · '+D.n_dentro+' na área';
}
filtrar('all');

function focarPixeis(){
  if(pxBounds.isValid()) map.fitBounds(pxBounds.pad(0.12));
  document.getElementById('v-px').classList.add('active');
  document.getElementById('v-area').classList.remove('active');
}
function enquadrarArea(){
  if(polyBounds.isValid()) map.fitBounds(polyBounds.pad(0.06));
  document.getElementById('v-area').classList.add('active');
  document.getElementById('v-px').classList.remove('active');
}
focarPixeis();

L.control.layers(
  {'Mapa (OpenStreetMap)':OSM,'Satélite (Esri)':SAT},
  {
    'Previsto (Modelo activo)':mgPrev,
    'Classe real (Referência)':mgObs,
    'Amostra de Teste (fora da amostra)':mgTeste,
    'Limites de Cabo Ledo':zonaGroup
  },
  {position:'topright',collapsed:true}
).addTo(map);

const leg=L.control({position:'bottomright'});
leg.onAdd=()=>{
  const div=L.DomUtil.create('div','legend');
  div.innerHTML='<b>Legenda — Píxeis 30 m</b><br>'+
    '<i style="background:'+COL.alto+'"></i> Alto Potencial (Classe 2)<br>'+
    '<i style="background:'+COL.medio+'"></i> Médio Potencial (Classe 1)<br>'+
    '<i style="background:'+COL.baixo+'"></i> Baixo Potencial (Classe 0)<br>'+
    '<div class="note">1 píxel = 30 m &times; 30 m = 900 m&sup2; (0,09 ha)<br>Modelo: '+D.modelo+'</div>';
  return div;
};
leg.addTo(map);

function toggleFullscreen(){
  const el=document.getElementById('map-app');
  if(!document.fullscreenElement){el.requestFullscreen&&el.requestFullscreen();}
  else{document.exitFullscreen&&document.exitFullscreen();}
}
document.addEventListener('fullscreenchange',()=>{setTimeout(()=>map.invalidateSize(),220);});
</script></body></html>"""
    return html.replace("__DATA__", data_json)


# ── Carregar dados e modelos ──────────────────────────────────────────────────
bundle = _obter_bundle_ml()
area_info = _obter_area_estudo()
df_base = bundle["df_pixeis"]
df_metricas = bundle["metricas"]
df_espacial = bundle["validacao_espacial"]
df_sem_elev = bundle["sensibilidade_sem_elev"]

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="hero-icon"><span class="material-symbols-rounded">grid_on</span></div>
  <div class="hero-text">
    <h1>Modelagem Hidrogeológica por Píxeis (30 m) &mdash; Cabo Ledo, Angola</h1>
    <p>Nova Abordagem SIG + Machine Learning &middot; Modelos Estrutural, Hidrogeomorfológico e Integrado &middot; 900 m&sup2;/píxel (0,09 ha)</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Barra Lateral (Modelo Activo · Upload · Filtros · Exportação) ─────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon"><span class="material-symbols-rounded">grid_view</span></div>
        <div class="sidebar-brand-text">Cabo Ledo<span>Potencial Aquífero &middot; Píxeis 30 m</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<div class="sidebar-section">{icon("tune", 14, "#94a3b8")}Modelo activo</div>', unsafe_allow_html=True)
    mod_chaves = ["integrado", "hidrogeomorfologico", "estrutural"]
    mod_activo = st.selectbox(
        "Abordagem de modelagem",
        mod_chaves,
        index=0,
        format_func=lambda k: MODELOS_INFO[k]["nome"],
        key="sb_modelo",
    )
    algo_chaves = ["xgb", "rf", "logreg"]
    algo_activo = st.selectbox(
        "Algoritmo",
        algo_chaves,
        index=0,
        format_func=lambda k: ALGORITMOS_INFO[k],
        key="sb_algo",
    )

    df_visao = seleccionar_visao_modelo(df_base, mod_activo, algo_activo)

    st.markdown(f'<div class="sidebar-section">{icon("upload_file", 14, "#94a3b8")}Carregar grelha de píxeis</div>', unsafe_allow_html=True)
    arq_upload = st.file_uploader(
        "Carregar CSV/XLSX de píxeis 30 m",
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        help="Colunas SIG obrigatórias: elev_dem_30m, declive_30m, twi_30m, ndwi_30m, dist_falhas_30m, litologia_30m.",
        label_visibility="collapsed",
    )
    st.download_button(
        "Descarregar modelo CSV (30 m)",
        gerar_template_csv_pixeis(),
        "modelo_upload_pixeis_30m.csv",
        "text/csv",
        use_container_width=True,
        help="CSV de exemplo com as colunas SIG de 30 m aceites para predição em lote.",
    )

    st.markdown(f'<div class="sidebar-section">{icon("filter_list", 14, "#94a3b8")}Filtros por píxel</div>', unsafe_allow_html=True)
    f_split = st.selectbox(
        "Divisão (Split)",
        ["Todos (510 px)", "Teste fora da amostra (102 px)", "Treino (408 px)"],
        key="f_split",
    )
    todos_px = df_visao["Pixel_ID"].tolist()
    f_pixeis = st.multiselect(
        "Píxel (deixar vazio = todos)",
        todos_px,
        default=[],
        key="f_pixeis",
        placeholder="Seleccionar Pixel_ID…",
    )
    f_pot = st.selectbox("Potencial previsto", ["Todos", "Alto", "Médio", "Baixo"], key="f_pot")
    f_real = st.selectbox("Classe real (referência)", ["Todas", "Alto", "Médio", "Baixo"], key="f_real")
    lito_opts = ["Todas"] + sorted(df_visao["Litologia_Label"].unique().tolist())
    f_lito = st.selectbox("Litologia (30 m)", lito_opts, key="f_lito")
    bloco_opts = ["Todos", "Q1", "Q2", "Q3", "Q4"]
    f_bloco = st.selectbox("Bloco espacial (quadrante)", bloco_opts, key="f_bloco")
    conf_min = st.slider("Confiança mínima", 0, 100, 0, 5, format="%d%%", key="f_conf")

    def _limpar_filtros():
        st.session_state.update({
            "f_split": "Todos (510 px)",
            "f_pixeis": [],
            "f_pot": "Todos",
            "f_real": "Todas",
            "f_lito": "Todas",
            "f_bloco": "Todos",
            "f_conf": 0,
        })

    st.button("Limpar filtros", use_container_width=True, on_click=_limpar_filtros)

    # Aplicar filtros
    f = df_visao.copy()
    if f_split.startswith("Teste"):
        f = f[f["Split"] == "Teste"]
    elif f_split.startswith("Treino"):
        f = f[f["Split"] == "Treino"]
    if f_pixeis:
        f = f[f["Pixel_ID"].isin(f_pixeis)]
    if f_pot != "Todos":
        f = f[f["Potencial_PT"] == f_pot]
    if f_real != "Todas":
        f = f[f["Classe_Real_PT"] == f_real]
    if f_lito != "Todas":
        f = f[f["Litologia_Label"] == f_lito]
    if f_bloco != "Todos":
        f = f[f["Bloco_Espacial"] == f_bloco]
    if conf_min > 0:
        f = f[f["Confianca"] >= conf_min / 100.0]

    n_tot = len(df_visao)
    n_fil = len(f)
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">{icon("grid_on", 13, "#64748b")} Píxeis seleccionados</span>
        <span class="sidebar-stat-value">{n_fil} / {n_tot} ({n_fil * AREA_PIXEL_HA:.2f} ha)</span>
    </div>""", unsafe_allow_html=True)

    # Exportação
    st.markdown(f'<div class="sidebar-section">{icon("download", 14, "#94a3b8")}Exportar (GIS / Excel)</div>', unsafe_allow_html=True)
    if not f.empty:
        cols_exp = [
            "Pixel_ID", "id_ponto", "x_32733", "y_32733", "Latitude", "Longitude",
            "Split", "Bloco_Espacial", "Classe", "Classe_Real_PT",
            "Classe_Prevista", "Potencial_PT", "Confianca", "Acerto_Potencial",
            "Prob_Baixo", "Prob_Medio", "Prob_Alto",
            "elev_dem_30m", "declive_30m", "twi_30m", "ndwi_30m",
            "dist_falhas_30m", "litologia_30m", "Resolucao_m", "Area_m2", "Area_ha", "Modelo_Activo",
        ]
        cols_exp = [c for c in cols_exp if c in f.columns]
        f_exp = f[cols_exp].copy()

        st.download_button(
            "CSV para QGIS (píxeis filtrados)",
            f_exp.to_csv(index=False).encode("utf-8"),
            f"pixeis_30m_{mod_activo}_{algo_activo}.csv",
            "text/csv",
            use_container_width=True,
        )

        buf_xl = io.BytesIO()
        with pd.ExcelWriter(buf_xl, engine="openpyxl") as w:
            f_exp.to_excel(w, sheet_name="Pixeis_30m", index=False)
            df_metricas.to_excel(w, sheet_name="Metricas_Modelos", index=False)
        st.download_button(
            "Excel (Píxeis + Métricas)",
            buf_xl.getvalue(),
            f"cabo_ledo_pixeis_30m_{mod_activo}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

        st.markdown(f'<div class="sidebar-section">{icon("map", 14, "#94a3b8")}Mapa cartográfico</div>', unsafe_allow_html=True)
        map_sig = f"{mod_activo}_{algo_activo}_{len(f)}_{hash(tuple(f['Pixel_ID'].tolist()))}"
        if st.button("Preparar mapa PNG / PDF", use_container_width=True, key="btn_prep_map"):
            st.session_state["map_ready_sig"] = map_sig
        if st.session_state.get("map_ready_sig") == map_sig:
            try:
                f_json_c = f[["Pixel_ID", "Latitude", "Longitude", "Potencial", "Dentro_da_Area_Estudo"]].to_json(orient="records")
                c_png, c_pdf = st.columns(2)
                c_png.download_button(
                    "PNG",
                    _gerar_mapa_cartografico_em_cache(f_json_c, "png"),
                    f"mapa_pixeis_30m_{mod_activo}.png",
                    "image/png",
                    use_container_width=True,
                )
                c_pdf.download_button(
                    "PDF",
                    _gerar_mapa_cartografico_em_cache(f_json_c, "pdf"),
                    f"mapa_pixeis_30m_{mod_activo}.pdf",
                    "application/pdf",
                    use_container_width=True,
                )
            except Exception as exc_map:
                st.error(f"Erro ao gerar mapa: {exc_map}")
        else:
            st.caption("Clique para renderizar PNG e PDF em alta resolução.")


# ── Cálculo de KPIs globais em píxeis ─────────────────────────────────────────
n_px = len(f)
area_total_ha = n_px * AREA_PIXEL_HA
n_alto = int((f["Potencial"] == "alto").sum()) if not f.empty else 0
n_medio = int((f["Potencial"] == "medio").sum()) if not f.empty else 0
pct_alto = (n_alto / n_px) if n_px > 0 else 0.0
pct_bom_m = ((n_alto + n_medio) / n_px) if n_px > 0 else 0.0
area_alto_ha = n_alto * AREA_PIXEL_HA
conf_med = float(f["Confianca"].mean()) if not f.empty else None

f_teste = f[f["Split"] == "Teste"] if not f.empty else pd.DataFrame()
if not f_teste.empty:
    acc_ref = float(f_teste["Acerto_Potencial"].mean())
    acc_lbl = "Exactidão (Teste)"
    acc_help = f"{int(f_teste['Acerto_Potencial'].sum())} de {len(f_teste)} píxeis de teste fora da amostra ({MODELOS_INFO[mod_activo]['nome_curto']} · {ALGORITMOS_INFO[algo_activo]})."
else:
    acc_ref = float(f["Acerto_Potencial"].mean()) if not f.empty else None
    acc_lbl = "Concordância (Treino)"
    acc_help = "Calculada apenas sobre píxeis de treino seleccionados; seleccione 'Teste' para avaliação fora da amostra."


# ── Separadores (5 separadores adaptados à abordagem por píxeis) ───────────────
aba1, aba2, aba3, aba4, aba5 = st.tabs([
    "Visão Geral",
    "Modelos",
    "Análise",
    "Dados",
    "Sobre",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Visão Geral (100% em píxeis de 30 m)
# ═══════════════════════════════════════════════════════════════════════════════
with aba1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Píxeis analisados", f"{n_px:,}", help=f"Área coberta: {area_total_ha:.2f} ha ({n_px * AREA_PIXEL_KM2:.3f} km²) a 30 m × 30 m.")
    k2.metric(acc_lbl, f"{acc_ref:.1%}" if acc_ref is not None else "—", help=acc_help)
    k3.metric("Píxeis com Alto Potencial", f"{pct_alto:.1%}", help=f"{n_alto} píxeis Alto (✔). Alto + Médio = {pct_bom_m:.1%} ({n_alto + n_medio} píxeis).")
    k4.metric("Área potencial (Alto)", f"{area_alto_ha:.2f} ha", help=f"{n_alto} píxeis × 900 m²/píxel = {area_alto_ha:.2f} ha ({n_alto * AREA_PIXEL_KM2:.3f} km²).")
    k5.metric("Confiança média", f"{conf_med:.1%}" if conf_med is not None else "—", help="Probabilidade média atribuída à classe prevista por píxel.")

    st.markdown("---")
    _c_mhdr, _c_mfs = st.columns([3.2, 1.3])
    with _c_mhdr:
        section(
            "Mapa geográfico por píxeis — Cabo Ledo",
            "map",
            f"modelo activo: {MODELOS_INFO[mod_activo]['nome_curto']} ({ALGORITMOS_INFO[algo_activo]}) · 900 m²/píxel",
        )
    with _c_mfs:
        _expandir_mapa = st.toggle(
            "Expandir mapa (tela cheia)",
            value=False,
            key="vg_expand_map",
        )
    if _expandir_mapa:
        st.markdown(
            "<style>.block-container{max-width:98vw !important;padding-left:1.5rem !important;padding-right:1.5rem !important;}</style>",
            unsafe_allow_html=True,
        )

    if not f.empty:
        sel_px = f_pixeis[0] if len(f_pixeis) == 1 else None
        mapa_html = _gerar_mapa_pixeis_html(
            f,
            area_info=area_info,
            modelo_rotulo=f"{MODELOS_INFO[mod_activo]['nome_curto']} · {ALGORITMOS_INFO[algo_activo]}",
            seleccionado=sel_px,
        )
        components.html(mapa_html, height=780 if _expandir_mapa else 580, scrolling=False)
        n_area_vis = int((f["Dentro_da_Area_Estudo"] == 1).sum())
        st.caption(
            f"{n_area_vis} de {len(f)} píxeis dentro dos limites geográficos de Cabo Ledo ({len(f) * AREA_PIXEL_HA:.2f} ha) · "
            "Use o selector de camadas no canto superior direito do mapa para alternar entre Previsão, Classe Real e Amostra de Teste."
        )
    else:
        st.info("Sem píxeis para mostrar com os filtros actuais.")

    st.markdown("---")
    col_e, col_d = st.columns(2)

    with col_e:
        section("Potencial previsto vs. Classe real (em píxeis)", "bar_chart", f"{MODELOS_INFO[mod_activo]['nome_curto']}")
        if not f.empty:
            dist_p = f["Potencial"].value_counts().reindex(ORD, fill_value=0)
            dist_o = f["Classe_Real"].value_counts().reindex(ORD, fill_value=0)
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Bar(
                x=ORD_PT,
                y=[int(dist_p[c]) for c in ORD],
                name="Previsto (Modelo)",
                marker_color="#1a6fb4",
                text=[f"{int(dist_p[c])} px<br>({int(dist_p[c]) * AREA_PIXEL_HA:.1f} ha)" for c in ORD],
                textposition="outside",
            ))
            fig_dist.add_trace(go.Bar(
                x=ORD_PT,
                y=[int(dist_o[c]) for c in ORD],
                name="Classe Real (Ref.)",
                marker_color="#10b981",
                text=[f"{int(dist_o[c])} px<br>({int(dist_o[c]) * AREA_PIXEL_HA:.1f} ha)" for c in ORD],
                textposition="outside",
            ))
            plotly_layout(
                fig_dist,
                height=360,
                barmode="group",
                title=dict(text="Contagem de píxeis e área equivalente (ha) por classe", font=dict(size=13)),
                yaxis=dict(title="N.º de píxeis (30 m)", range=[0, max(int(dist_p.max()), int(dist_o.max())) * 1.25 + 1]),
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("Sem dados para o gráfico.")

    with col_d:
        section("Distribuição da confiança por píxel", "speed", f"limiar = {LIMIAR_CONFIANCA:.0%}")
        if not f.empty:
            df_c = f.copy()
            fig_conf = px.histogram(
                df_c,
                x="Confianca",
                color="Potencial_PT",
                nbins=20,
                barmode="stack",
                color_discrete_map={"Alto": COR["alto"], "Médio": COR["medio"], "Baixo": COR["baixo"]},
            )
            fig_conf.add_vline(
                x=LIMIAR_CONFIANCA,
                line_dash="dash",
                line_color="#0d2137",
                annotation_text=f"Limiar {LIMIAR_CONFIANCA:.0%}",
            )
            plotly_layout(
                fig_conf,
                height=360,
                title=dict(text="Histograma de probabilidade máxima prevista por píxel", font=dict(size=13)),
                xaxis=dict(title="Confiança prevista", tickformat=".0%", range=[0.3, 1.02]),
                yaxis=dict(title="N.º de píxeis"),
            )
            st.plotly_chart(fig_conf, use_container_width=True)
        else:
            st.info("Sem dados de confiança.")

    st.markdown("---")
    section("Tabela resumo por píxel (30 m × 30 m)", "table_chart", "1 linha por píxel")
    if not f.empty:
        cols_res = [
            "Pixel_ID", "Split", "Bloco_Espacial", "Classe_Real_PT", "Potencial_PT",
            "Confianca", "Acerto_Potencial", "Area_ha",
            "elev_dem_30m", "declive_30m", "twi_30m", "ndwi_30m", "dist_falhas_30m", "Litologia_Label",
        ]
        st.dataframe(f[cols_res].round(3), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Modelos (Estrutural · Hidrogeomorfológico · Integrado)
# ═══════════════════════════════════════════════════════════════════════════════
with aba2:
    st.markdown("""
    <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
         margin:6px 0 18px;display:flex;align-items:center;gap:10px">
      <span class="material-symbols-rounded" style="font-size:22px;color:#5eb8ff">hub</span>
      <div>
        <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Comparação dos Modelos Espaciais por Píxel (30 m)</div>
        <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">
          Modelo A (Estrutural) &middot; Modelo B (Hidrogeomorfológico) &middot; Modelo C (Integrado) &mdash; avaliados sobre 102 píxeis de teste fora da amostra (408 treino)
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    # Cards dos 3 modelos (melhor algoritmo em cada modelo por F1-macro)
    section("Melhor desempenho por abordagem de modelagem", "workspace_premium", "conjunto de teste fora da amostra (n = 102 píxeis)")
    c_m1, c_m2, c_m3 = st.columns(3)
    for col_ui, mk, border_hex in [
        (c_m1, "estrutural", "#f59e0b"),
        (c_m2, "hidrogeomorfologico", "#14B8A6"),
        (c_m3, "integrado", "#1a6fb4"),
    ]:
        sub_m = df_metricas[df_metricas["modelo_chave"] == mk].sort_values(["f1_macro", "auc_ovr_macro"], ascending=False)
        best_r = sub_m.iloc[0]
        second_r = sub_m.iloc[1]
        info_m = MODELOS_INFO[mk]
        with col_ui:
            st.markdown(f"""
            <div class="model-card" style="border-top:3px solid {border_hex}">
              <div class="model-card-top" style="color:{border_hex}">{info_m['codigo']} &mdash; {info_m['nome_curto'].upper()} ({int(best_r['n_variaveis'])} VARIÁVEIS)</div>
              <div class="model-card-algo">{best_r['algoritmo']}</div>
              <div class="model-card-metrics">
                AUC = <b>{best_r['auc_ovr_macro']:.3f}</b> &middot; F1 = <b>{best_r['f1_macro']:.3f}</b> &middot; Exactidão = <b>{best_r['accuracy']:.1%}</b> &middot; Kappa = <b>{best_r['kappa']:.3f}</b>
              </div>
              <div class="model-card-note">
                {info_m['hipotese']} &middot; 2.º lugar: {second_r['algoritmo']} (F1 = {second_r['f1_macro']:.3f})
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    section("Comparação global: Estrutural vs. Hidrogeomorfológico vs. Integrado", "analytics", "Random Forest, XGBoost e Reg. Logística")
    c_g1, c_g2 = st.columns([1.45, 1.0])

    with c_g1:
        met_sel = st.selectbox(
            "Métrica de comparação",
            ["auc_ovr_macro", "f1_macro", "accuracy", "kappa", "mcc"],
            format_func=lambda m: {
                "auc_ovr_macro": "AUC-ROC (Macro OvR)",
                "f1_macro": "F1 (Macro)",
                "accuracy": "Exactidão (píxeis de teste)",
                "kappa": "Kappa de Cohen",
                "mcc": "MCC (Matthews)",
            }[m],
            key="mod_met_comp",
        )
        fig_comp = px.bar(
            df_metricas,
            x="modelo_curto",
            y=met_sel,
            color="algoritmo",
            barmode="group",
            text_auto=".3f",
            color_discrete_map=COR_ALGOS,
            category_orders={"modelo_curto": ["Estrutural", "Hidrogeomorfológico", "Integrado"]},
        )
        plotly_layout(
            fig_comp,
            height=360,
            title=dict(text="Desempenho comparado nos 3 modelos (n = 102 píxeis de teste)", font=dict(size=13)),
            xaxis_title="Abordagem",
            yaxis=dict(title=met_sel, range=[0, 1.12]),
            legend_title="Algoritmo",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_g2:
        # Perfil multidimensional (melhor algoritmo de cada modelo)
        best_rows = (
            df_metricas.sort_values(["f1_macro", "auc_ovr_macro"], ascending=False)
            .groupby("modelo_curto", as_index=False)
            .first()
        )
        eixos = ["AUC-ROC", "Exactidão", "F1 (Macro)", "Kappa", "MCC"]
        cols_eixos = ["auc_ovr_macro", "accuracy", "f1_macro", "kappa", "mcc"]
        fig_rad = go.Figure()
        for _, r_b in best_rows.iterrows():
            vals = [float(r_b[c]) for c in cols_eixos]
            fig_rad.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=eixos + [eixos[0]],
                fill="toself",
                name=f"{r_b['modelo_curto']} ({r_b['algoritmo']})",
                line=dict(color=COR_MODELOS_AB.get(r_b["modelo_curto"], "#1a6fb4"), width=2),
                opacity=0.72,
            ))
        plotly_layout(
            fig_rad,
            height=410,
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title=dict(text="Perfil multidimensional (melhor algoritmo/modelo)", font=dict(size=13)),
        )
        st.plotly_chart(fig_rad, use_container_width=True)

    st.markdown("---")
    section("Inspecção detalhada de matriz de confusão, curva ROC e importância", "manage_search")
    c_sel1, c_sel2 = st.columns(2)
    mod_insp = c_sel1.selectbox(
        "Modelo a inspeccionar",
        ["integrado", "hidrogeomorfologico", "estrutural"],
        index=["integrado", "hidrogeomorfologico", "estrutural"].index(mod_activo),
        format_func=lambda k: MODELOS_INFO[k]["nome"],
        key="insp_mod",
    )
    algo_insp = c_sel2.selectbox(
        "Algoritmo a inspeccionar",
        ["xgb", "rf", "logreg"],
        index=["xgb", "rf", "logreg"].index(algo_activo),
        format_func=lambda k: ALGORITMOS_INFO[k],
        key="insp_algo",
    )

    ev_insp = bundle["avaliacoes"][(mod_insp, algo_insp)]
    m_insp = ev_insp["metricas"]
    st.markdown(
        f'<div class="info-box"><span class="material-symbols-rounded">check_circle</span><div>'
        f'<b>{MODELOS_INFO[mod_insp]["nome"]} &mdash; {ALGORITMOS_INFO[algo_insp]}</b> (teste: 102 píxeis = 9,18 ha): '
        f'Exactidão = <b>{m_insp["accuracy"]:.2%}</b> &middot; F1-Macro = <b>{m_insp["f1_macro"]:.4f}</b> &middot; '
        f'AUC-ROC (Macro OvR) = <b>{m_insp["auc_ovr_macro"]:.4f}</b> &middot; Kappa = <b>{m_insp["kappa"]:.4f}</b>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    c_cm1, c_cm2 = st.columns(2)
    cm_abs = np.array(ev_insp["cm"])
    cm_pct = np.array(ev_insp["cm_norm"])
    with c_cm1:
        fig_cm1 = px.imshow(
            cm_abs,
            x=ORD_PT,
            y=ORD_PT,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Classe prevista (píxeis)", y="Classe real (píxeis)", color="Píxeis"),
        )
        plotly_layout(fig_cm1, height=340, title=dict(text="Matriz de confusão (n.º de píxeis)", font=dict(size=13)))
        st.plotly_chart(fig_cm1, use_container_width=True)

    with c_cm2:
        fig_cm2 = px.imshow(
            cm_pct,
            x=ORD_PT,
            y=ORD_PT,
            text_auto=".1f",
            color_continuous_scale="Greens",
            labels=dict(x="Classe prevista (%)", y="Classe real", color="% Recall"),
        )
        plotly_layout(fig_cm2, height=340, title=dict(text="Normalizada por classe real (% Recall)", font=dict(size=13)))
        st.plotly_chart(fig_cm2, use_container_width=True)

    # Métricas por classe + Curva ROC
    c_roc1, c_roc2 = st.columns([1.1, 1.0])
    with c_roc1:
        fig_roc = go.Figure()
        for c_idx, c_nome, c_cor in [
            (0, "Baixo (Classe 0)", COR["baixo"]),
            (1, "Médio (Classe 1)", COR["medio"]),
            (2, "Alto (Classe 2)", COR["alto"]),
        ]:
            rc = ev_insp["roc_classes"][c_idx]
            fig_roc.add_trace(go.Scatter(
                x=rc["fpr"],
                y=rc["tpr"],
                mode="lines",
                name=f"{c_nome} (AUC = {rc['auc']:.3f})",
                line=dict(color=c_cor, width=2.2),
            ))
        rm = ev_insp["roc_macro"]
        fig_roc.add_trace(go.Scatter(
            x=rm["fpr"],
            y=rm["tpr"],
            mode="lines",
            name=f"Média Macro OvR (AUC = {rm['auc']:.3f})",
            line=dict(color="#0d2137", width=2.5, dash="dash"),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Aleatório (0.500)",
            line=dict(color="#94a3b8", width=1.2, dash="dot"),
        ))
        plotly_layout(
            fig_roc,
            height=360,
            title=dict(text="Curvas ROC multiclasse (One-vs-Rest)", font=dict(size=13)),
            xaxis=dict(title="Taxa de Falsos Positivos (FPR)", range=[0, 1]),
            yaxis=dict(title="Taxa de Verdadeiros Positivos (TPR)", range=[0, 1.03]),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_roc2:
        st.markdown("**Desempenho detalhado por classe (píxeis de teste)**")
        df_pc = pd.DataFrame(ev_insp["por_classe"])
        st.dataframe(
            df_pc.rename(columns={
                "classe": "Classe",
                "precisao": "Precisão",
                "recall": "Recall",
                "f1": "F1-Score",
                "suporte": "Suporte (px)",
                "auc_ovr": "AUC OvR",
            })[["Classe", "Precisão", "Recall", "F1-Score", "AUC OvR", "Suporte (px)"]].round(4),
            use_container_width=True,
            hide_index=True,
        )

        # Importância por permutação (imparcial no conjunto de teste)
        df_imp = ev_insp["importancia"].head(10).iloc[::-1]
        fig_imp = go.Figure(go.Bar(
            x=df_imp["perm_mean"],
            y=df_imp["variavel"],
            orientation="h",
            error_x=dict(type="data", array=df_imp["perm_std"], visible=True),
            marker_color="#1a6fb4",
        ))
        plotly_layout(
            fig_imp,
            height=240,
            title=dict(text="Importância por permutação no teste (± std)", font=dict(size=12)),
            xaxis_title="Queda de exactidão ao permutar",
            yaxis_title=None,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("---")
    section("Auditoria científica: Validação Espacial por Blocos e Sensibilidade ao DEM", "fact_check",
            "controlo contra autocorrelação espacial (30 m) e dependência de altitude")

    c_aud1, c_aud2 = st.columns(2)
    with c_aud1:
        df_sp_plot = pd.melt(
            df_metricas,
            id_vars=["modelo_curto", "algoritmo"],
            value_vars=["accuracy", "spatial_acc_mean"],
            var_name="Protocolo",
            value_name="Exactidão",
        )
        df_sp_plot["Protocolo"] = df_sp_plot["Protocolo"].map({
            "accuracy": "Split aleatório (80/20)",
            "spatial_acc_mean": "Blocos espaciais (4 quadrantes)",
        })
        fig_sp = px.bar(
            df_sp_plot[df_sp_plot["algoritmo"] == ALGORITMOS_INFO[algo_insp]],
            x="modelo_curto",
            y="Exactidão",
            color="Protocolo",
            barmode="group",
            text_auto=".1%",
            color_discrete_map={
                "Split aleatório (80/20)": "#3B82F6",
                "Blocos espaciais (4 quadrantes)": "#f59e0b",
            },
            category_orders={"modelo_curto": ["Estrutural", "Hidrogeomorfológico", "Integrado"]},
        )
        plotly_layout(
            fig_sp,
            height=340,
            title=dict(text=f"Split aleatório vs. Blocos espaciais ({ALGORITMOS_INFO[algo_insp]})", font=dict(size=13)),
            xaxis_title="Modelo",
            yaxis=dict(title="Exactidão", tickformat=".0%", range=[0, 1.12]),
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    with c_aud2:
        df_elev_plot = df_metricas[df_metricas["modelo_chave"].isin(["hidrogeomorfologico", "integrado"])].copy()
        df_elev_m = pd.melt(
            df_elev_plot[df_elev_plot["algoritmo"] == ALGORITMOS_INFO[algo_insp]],
            id_vars=["modelo_curto"],
            value_vars=["accuracy", "acc_sem_elev"],
            var_name="Cenário",
            value_name="Exactidão",
        )
        df_elev_m["Cenário"] = df_elev_m["Cenário"].map({
            "accuracy": "Com elev_dem_30m",
            "acc_sem_elev": "Sem elev_dem_30m",
        })
        fig_el = px.bar(
            df_elev_m,
            x="modelo_curto",
            y="Exactidão",
            color="Cenário",
            barmode="group",
            text_auto=".1%",
            color_discrete_map={
                "Com elev_dem_30m": "#1a8a5c",
                "Sem elev_dem_30m": "#c0392b",
            },
        )
        plotly_layout(
            fig_el,
            height=340,
            title=dict(text=f"Sensibilidade à remoção de elev_dem_30m ({ALGORITMOS_INFO[algo_insp]})", font=dict(size=13)),
            xaxis_title="Modelo",
            yaxis=dict(title="Exactidão no teste", tickformat=".0%", range=[0, 1.12]),
        )
        st.plotly_chart(fig_el, use_container_width=True)

    st.markdown(
        '<div class="info-box"><span class="material-symbols-rounded">warning</span><div>'
        '<b>Nota de rigor para a dissertação:</b> No conjunto actual (<code>dataset_treino_ml_30m.csv</code>), '
        'os píxeis da Classe 0 (Baixo) concentram-se entre <b>125–135 m</b> de altitude e os da Classe 2 (Alto) entre <b>67–113 m</b>, '
        'sem sobreposição altimétrica. Ao remover <code>elev_dem_30m</code>, a exactidão do Modelo B cai de ~80% para ~45–46%. '
        'Isto indica que a definição original das classes no SIG pode ter dependido fortemente da cota topográfica — '
        'recomenda-se validar os rótulos com furos reais/SEVs e extrair as restantes variáveis SIG planeadas (NDVI, Curvatura, Distância à drenagem).'
        '</div></div>',
        unsafe_allow_html=True,
    )

    with st.expander("Tabela numérica completa de todos os modelos e algoritmos"):
        cols_tab_m = [
            "modelo_codigo", "modelo_curto", "algoritmo", "n_variaveis",
            "accuracy", "f1_macro", "auc_ovr_macro", "kappa", "mcc",
            "spatial_acc_mean", "spatial_auc_mean", "acc_sem_elev",
        ]
        st.dataframe(df_metricas[cols_tab_m].round(4), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Análise (Ficha por Píxel + Exploração de Variáveis SIG)
# ═══════════════════════════════════════════════════════════════════════════════
with aba3:
    section("Ficha técnica por píxel (30 m × 30 m)", "search_check", "comparação directa entre os Modelos A, B e C")

    if f.empty:
        st.info("Sem píxeis disponíveis. Ajuste os filtros na barra lateral.")
    else:
        px_lista = f["Pixel_ID"].tolist()
        default_px = f_pixeis[0] if f_pixeis else px_lista[0]
        px_sel = st.selectbox(
            "Seleccionar píxel",
            px_lista,
            index=px_lista.index(default_px) if default_px in px_lista else 0,
            key="analise_px",
        )
        row = f[f["Pixel_ID"] == px_sel].iloc[0]

        pot = str(row["Potencial"])
        badge_cls = f"badge-{pot}"
        badge_txt = SEM_PALAVRA.get(pot, pot.upper())
        cor_pot = COR.get(pot, "#64748b")
        split_cls = "badge-teste" if row["Split"] == "Teste" else "badge-treino"
        ac_txt = "✔ Concorda" if int(row["Acerto_Potencial"]) == 1 else "✖ Diverge"

        st.markdown(f"""
        <div class="sev-ficha">
          <div class="sev-ficha-title">
            {icon("grid_on", 18, cor_pot)}{px_sel}
            <span class="{badge_cls}">{SEMAFORO.get(pot, '')} PREVISTO: {badge_txt}</span>
            <span class="{split_cls}">{row['Split'].upper()}</span>
            <span class="badge-bloco">BLOCO {row['Bloco_Espacial']}</span>
          </div>
          <div style="font-size:0.82rem;color:#475569;margin-bottom:8px">
            Classe real de referência: <b>{row['Classe_Real_PT']}</b> ({ac_txt}) &middot;
            Resolução: <b>30 m &times; 30 m (900 m&sup2; / 0,09 ha)</b> &middot;
            UTM 33S: <b>{row['x_32733']:.0f} E, {row['y_32733']:.0f} N</b> (Lat {row['Latitude']:.5f}, Lon {row['Longitude']:.5f})
          </div>
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px">
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Modelo Activo</div>
              <div style="font-size:0.95rem;font-weight:700;color:#0f172a">{row['Modelo_Activo']}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Confiança</div>
              <div style="font-size:1.05rem;font-weight:700;color:{cor_pot}">{float(row['Confianca']):.1%}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Litologia (30 m)</div>
              <div style="font-size:0.95rem;font-weight:600;color:#0f172a">{row['Litologia_Label']}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Distância a falhas</div>
              <div style="font-size:0.95rem;font-weight:600;color:#0f172a">{float(row['dist_falhas_30m']):.1f} m</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        c_px1, c_px2 = st.columns([1.15, 1.0])
        with c_px1:
            st.markdown(f"**Comparação das previsões dos 3 modelos neste píxel ({ALGORITMOS_INFO[algo_activo]})**")
            rows_cmp = []
            for mk in ("estrutural", "hidrogeomorfologico", "integrado"):
                pref = f"{mk}_{algo_activo}"
                c_p = int(row[f"pred_{pref}"])
                rows_cmp.append({
                    "Modelo": MODELOS_INFO[mk]["nome"],
                    "Previsão": CLASSE_NOME_PT[c_p],
                    "Confiança": float(row[f"conf_{pref}"]),
                    "P(Baixo)": float(row[f"prob_baixo_{pref}"]),
                    "P(Médio)": float(row[f"prob_medio_{pref}"]),
                    "P(Alto)": float(row[f"prob_alto_{pref}"]),
                })
            df_cmp_px = pd.DataFrame(rows_cmp)
            st.dataframe(df_cmp_px.round(3), use_container_width=True, hide_index=True)

            df_probs_melt = pd.melt(
                df_cmp_px,
                id_vars=["Modelo"],
                value_vars=["P(Baixo)", "P(Médio)", "P(Alto)"],
                var_name="Classe",
                value_name="Probabilidade",
            )
            fig_px_p = px.bar(
                df_probs_melt,
                x="Modelo",
                y="Probabilidade",
                color="Classe",
                barmode="group",
                text_auto=".0%",
                color_discrete_map={"P(Baixo)": COR["baixo"], "P(Médio)": COR["medio"], "P(Alto)": COR["alto"]},
            )
            plotly_layout(fig_px_p, height=270, yaxis=dict(tickformat=".0%", range=[0, 1.12]), xaxis_title=None)
            st.plotly_chart(fig_px_p, use_container_width=True)

        with c_px2:
            st.markdown("**Variáveis SIG medidas no píxel vs. medianas globais por classe**")
            rows_sig = []
            for col_v in COLS_NUMERICAS_SIG:
                meta = VARIAVEIS_SIG_META[col_v]
                rows_sig.append({
                    "Variável SIG": f"{meta['nome']} ({meta['unidade']})",
                    "Píxel": float(row[col_v]),
                    "Med. Baixo": float(df_base[df_base["Classe"] == 0][col_v].median()),
                    "Med. Médio": float(df_base[df_base["Classe"] == 1][col_v].median()),
                    "Med. Alto": float(df_base[df_base["Classe"] == 2][col_v].median()),
                })
            st.dataframe(pd.DataFrame(rows_sig).round(3), use_container_width=True, hide_index=True)

    st.markdown("---")
    section("Exploração das variáveis SIG entre classes de potencial", "insights", "análise estatística sobre os píxeis seleccionados")
    if not f.empty:
        c_ex1, c_ex2 = st.columns(2)
        with c_ex1:
            var_sig = st.selectbox(
                "Variável numérica SIG a inspeccionar",
                COLS_NUMERICAS_SIG,
                format_func=lambda c: f"{VARIAVEIS_SIG_META[c]['nome']} ({VARIAVEIS_SIG_META[c]['unidade']})",
                key="ana_var_sig",
            )
            fig_box = px.box(
                f,
                x="Classe_Real_PT",
                y=var_sig,
                color="Classe_Real_PT",
                points="outliers",
                category_orders={"Classe_Real_PT": ORD_PT},
                color_discrete_map={"Alto": COR["alto"], "Médio": COR["medio"], "Baixo": COR["baixo"]},
            )
            plotly_layout(
                fig_box,
                height=350,
                showlegend=False,
                title=dict(text=f"Distribuição de {VARIAVEIS_SIG_META[var_sig]['nome']} por Classe Real", font=dict(size=13)),
                xaxis_title="Classe de Potencial (Referência)",
                yaxis_title=f"{var_sig} ({VARIAVEIS_SIG_META[var_sig]['unidade']})",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with c_ex2:
            ct_lito = (
                f.groupby(["Litologia_Label", "Classe_Real_PT"], as_index=False)
                .size()
                .rename(columns={"size": "Píxeis"})
            )
            fig_lito = px.bar(
                ct_lito,
                x="Litologia_Label",
                y="Píxeis",
                color="Classe_Real_PT",
                barmode="stack",
                category_orders={"Classe_Real_PT": ORD_PT},
                color_discrete_map={"Alto": COR["alto"], "Médio": COR["medio"], "Baixo": COR["baixo"]},
            )
            plotly_layout(
                fig_lito,
                height=395,
                title=dict(text="Distribuição de píxeis por Litologia (30 m) e Classe Real", font=dict(size=13)),
                xaxis_title=None,
                yaxis_title="N.º de píxeis (30 m)",
            )
            st.plotly_chart(fig_lito, use_container_width=True)

        corr_cols = COLS_NUMERICAS_SIG + ["Classe"]
        corr_mat = f[corr_cols].corr(method="spearman").round(3)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
        )
        plotly_layout(fig_corr, height=340, title=dict(text="Correlação de Spearman entre variáveis SIG e a Classe (0/1/2)", font=dict(size=13)))
        st.plotly_chart(fig_corr, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Dados (Base de Píxeis 30 m · Exportação GIS · Predição em Lote)
# ═══════════════════════════════════════════════════════════════════════════════
with aba4:
    section("Base de dados por píxeis (30 m × 30 m)", "database", "Cabo Ledo, Angola · EPSG:32733 / WGS84")

    if f.empty:
        st.info("Sem píxeis disponíveis com os filtros actuais.")
    else:
        c_d1, c_d2, c_d3, c_d4 = st.columns(4)
        c_d1.metric("Píxeis seleccionados", f"{len(f):,}")
        c_d2.metric("Área equivalente", f"{len(f) * AREA_PIXEL_HA:.2f} ha")
        c_d3.metric("Píxeis de teste (fora da amostra)", f"{int((f['Split'] == 'Teste').sum()):,}")
        n_nulos = int(f[COLS_OBRIGATORIAS_SIG].isna().sum().sum())
        c_d4.metric("Valores nulos (QC SIG)", f"{n_nulos}")

        st.markdown("---")
        cols_all = [
            "Pixel_ID", "id_ponto", "x_32733", "y_32733", "Latitude", "Longitude",
            "Split", "Bloco_Espacial", "Dentro_da_Area_Estudo",
            "Classe_Real_PT", "Potencial_PT", "Confianca", "Acerto_Potencial",
            "Prob_Baixo", "Prob_Medio", "Prob_Alto",
            "elev_dem_30m", "declive_30m", "twi_30m", "ndwi_30m",
            "dist_falhas_30m", "Litologia_Label", "Area_m2", "Area_ha",
        ]
        st.dataframe(f[cols_all].round(4), use_container_width=True, hide_index=True)

        with st.expander("Estatísticas descritivas das variáveis SIG (píxeis seleccionados)"):
            st.dataframe(f[COLS_NUMERICAS_SIG].describe().T.round(3), use_container_width=True)

    st.markdown("---")
    section(
        "Predição em lote de novos píxeis / grelha raster (CSV ou Excel)",
        "upload_file",
        f"aplica {MODELOS_INFO[mod_activo]['nome_curto']} ({ALGORITMOS_INFO[algo_activo]})",
    )

    if arq_upload is not None:
        raw_bytes = arq_upload.getvalue()
        nome_arq = arq_upload.name.lower()
        if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Ficheiro demasiado grande (máx. {MAX_UPLOAD_MB} MB).")
        elif nome_arq.endswith((".exe", ".bat", ".ps1", ".sh", ".py", ".zip")):
            st.error("Formato não permitido.")
        else:
            try:
                if nome_arq.endswith(".xlsx"):
                    df_up = pd.read_excel(io.BytesIO(raw_bytes))
                else:
                    df_up = pd.read_csv(io.BytesIO(raw_bytes))

                if len(df_up) > MAX_UPLOAD_REG:
                    st.warning(f"O ficheiro tem {len(df_up):,} linhas; foram processadas as primeiras {MAX_UPLOAD_REG:,}.")
                    df_up = df_up.head(MAX_UPLOAD_REG)

                res_pred = prever_lote_pixeis(df_up, bundle, mod_key=mod_activo, algo_key=algo_activo)
                if not res_pred["ok"]:
                    st.error(res_pred["erro"])
                else:
                    df_out = res_pred["df"]
                    st.success(
                        f"Predição concluída para {res_pred['n_validos']:,} píxeis "
                        f"({res_pred['n_validos'] * AREA_PIXEL_HA:.2f} ha; descartados por nulos: {res_pred['n_descartados']})."
                    )
                    c_u1, c_u2, c_u3 = st.columns(3)
                    n_u_alto = int((df_out["Potencial"] == "alto").sum())
                    n_u_med = int((df_out["Potencial"] == "medio").sum())
                    n_u_bx = int((df_out["Potencial"] == "baixo").sum())
                    c_u1.metric("Alto Potencial", f"{n_u_alto:,} px", f"{n_u_alto * AREA_PIXEL_HA:.2f} ha")
                    c_u2.metric("Médio Potencial", f"{n_u_med:,} px", f"{n_u_med * AREA_PIXEL_HA:.2f} ha")
                    c_u3.metric("Baixo Potencial", f"{n_u_bx:,} px", f"{n_u_bx * AREA_PIXEL_HA:.2f} ha")

                    st.dataframe(df_out.head(200).round(4), use_container_width=True, hide_index=True)

                    c_dl1, c_dl2 = st.columns(2)
                    c_dl1.download_button(
                        "Descarregar predições para QGIS (CSV)",
                        df_out.to_csv(index=False).encode("utf-8"),
                        f"predicao_pixeis_{mod_activo}_{algo_activo}.csv",
                        "text/csv",
                        use_container_width=True,
                    )
                    buf_up_xl = io.BytesIO()
                    with pd.ExcelWriter(buf_up_xl, engine="openpyxl") as w:
                        df_out.to_excel(w, sheet_name="Predicao_Pixeis", index=False)
                    c_dl2.download_button(
                        "Descarregar predições (Excel)",
                        buf_up_xl.getvalue(),
                        f"predicao_pixeis_{mod_activo}_{algo_activo}.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
            except Exception as exc_up:
                st.error(f"Erro ao processar ficheiro carregado: {exc_up}")
    else:
        st.info(
            "Carregue um ficheiro `.csv` ou `.xlsx` na barra lateral com uma grelha contínua de píxeis de 30 m "
            "(colunas: `elev_dem_30m`, `declive_30m`, `twi_30m`, `ndwi_30m`, `dist_falhas_30m`, `litologia_30m`) "
            "para classificar automaticamente toda a área de estudo e exportar para o QGIS."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Sobre (Documentação Técnica + Justificação das Secções)
# ═══════════════════════════════════════════════════════════════════════════════
with aba5:
    section("Metodologia SIG + Machine Learning por Píxeis (30 m)", "info")

    st.markdown("""
### 1. Contextualização e Objectivo
Esta plataforma implementa a **Nova Abordagem espacial em SIG + Machine Learning** para o mapeamento do potencial de águas subterrâneas na área de **Cabo Ledo (Angola)**, substituindo a modelagem pontual exclusiva de Sondagens Eléctricas Verticais (SEVs 1D) por uma unidade espacial contínua medida em **píxeis de 30 m × 30 m** (`900 m²` = `0,09 ha` por píxel).

O desenho experimental testa duas hipóteses hidrogeológicas concorrentes e a sua integração:
* **$H_0$ (Modelo A — Estrutural):** o potencial aquífero é controlado predominantemente pela fracturação tectónica e pela litologia.
* **$H_1$ (Modelo B — Hidrogeomorfológico):** o potencial aquífero é controlado predominantemente pelas condições topográficas e hidrogeomorfológicas.
* **Sinergia (Modelo C — Integrado):** a combinação de condicionantes estruturais e hidrogeomorfológicos oferece maior capacidade discriminativa.

---

### 2. Modelos e Algoritmos Implementados
| Modelo | Variáveis incluídas (total) | Algoritmos comparados |
|---|---|---|
| **Modelo A — Estrutural** | `dist_falhas_30m` + `litologia_30m` codificada em one-hot (`8` variáveis) | XGBoost, Random Forest, Reg. Logística Multinomial |
| **Modelo B — Hidrogeomorfológico** | `elev_dem_30m`, `declive_30m`, `twi_30m`, `ndwi_30m` (`4` variáveis) | XGBoost, Random Forest, Reg. Logística Multinomial |
| **Modelo C — Integrado** | Todas as variáveis estruturais e hidrogeomorfológicas (`12` variáveis) | XGBoost, Random Forest, Reg. Logística Multinomial |

> **Nota sobre "MaxEnt":** Nos notebooks exploratórios originais, o algoritmo linear de referência foi denominado `"MaxEnt"`, mas instanciado como `LogisticRegression` multiclasse sobre as três classes (`0`, `1`, `2`). Aqui é identificado de forma transparente como **Regressão Logística Multinomial (ref. MaxEnt)** com normalização `StandardScaler`, distinguindo-o do algoritmo clássico *presence-only* de Máxima Entropia.

---

### 3. Estrutura do Dashboard: Secções Mantidas vs. Removidas
| Separador | Estado na Nova Abordagem | Justificação técnica |
|---|---|---|
| **Visão Geral** | **Mantido e adaptado** | Apresenta KPIs medidos em píxeis e hectares (`0,09 ha/píxel`), mapa Leaflet da grelha de 30 m dentro do polígono de Cabo Ledo, comparação Previsto vs. Real e distribuição de confiança. |
| **Modelos** | **Reformulado** | Foram removidos os antigos blocos de Classificação (`T1`, `T2`, `T5`) e Regressão (`T3a–e`, `T4`). Passa a comparar exclusivamente os modelos **Estrutural**, **Hidrogeomorfológico** e **Integrado** (AUC-ROC, matrizes de confusão em píxeis, permutação e validação espacial). |
| **Análise** | **Mantido e adaptado** | Substitui a curva geoeléctrica $\rho_a(AB/2)$ pela **Ficha do Píxel** (comparando previsões A/B/C para um mesmo píxel) e pela análise exploratória das variáveis SIG entre classes. |
| **Dados** | **Mantido e adaptado** | Exibe a matriz de píxeis 30 m com coordenadas `EPSG:32733` e WGS84, controlo de nulos, exportação directa para **QGIS/Excel** e classificação em lote de novas grelhas CSV/XLSX. |
| **Sobre** | **Reescrito** | Documenta a metodologia de píxeis, variáveis SIG e critérios de rigor científico. |
| *Perfis* | **Removido** | Representava secções verticais 1D de resistividade verdadeira em 5 camadas, conceito exclusivo das SEVs sem correspondência numa grelha planar 2D de 30 m. |
| *Profundidade* | **Removido** | Reportava regressões 1D (nível freático, espessura do aquífero, topo de argila/substrato e salinidade SDT), alvos inexistentes na nova abordagem por classes de potencial em píxeis. |

---

### 4. Boas Práticas de Validação e Limitações Actuais
1. **Autocorrelação espacial em grelhas de 30 m:** A divisão aleatória (`80/20`) coloca píxeis vizinhos em treino e teste, inflacionando as métricas. Por isso, o separador **Modelos** inclui também **Validação Cruzada por 4 Blocos Espaciais (Q1–Q4)**.
2. **Sensibilidade à Altitude (`elev_dem_30m`):** No dataset actual (`510` píxeis), as classes `0` (`125–135 m`) e `2` (`67–113 m`) não se sobrepõem em altitude. É fundamental confirmar que os rótulos de campo/SIG não foram definidos por limiares altimétricos.
3. **Variáveis planeadas pendentes:** O dataset `dataset_treino_ml_30m.csv` contém 6 variáveis SIG; faltam ainda extrair e incorporar `Curvatura`, `NDVI`, `Distância à drenagem/lagoa`, `Densidade/intersecção de lineamentos` e a eventual calibração geofísica com as SEVs reais.
    """)
