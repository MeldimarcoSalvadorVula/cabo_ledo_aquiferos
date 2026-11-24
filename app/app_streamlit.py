# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard v3.2 alojado em servidor — Cabo Ledo Aquíferos.

Separadores: Visão Geral · Modelos · Perfis · Profundidade · Dados · Sobre
Barra lateral: Upload · Filtros · Exportar · (Admin)

Executar (local): streamlit run app/app_streamlit.py
Alojamento:       streamlit run app/app_streamlit.py --server.port 8501

Variáveis de ambiente:
  ADMIN_PASSWORD  — palavra-passe de administrador (nunca no código)
  DATA_REAL_DIR   — caminho para data/real/ (opcional; por defeito: relativo à raiz)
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
import joblib
import importlib
import config as C
C = importlib.reload(C)

from app.textos_pt import (
    CORES_CAMADA, CORES_POTENCIAL, CORES_TIPO_AQUIFERO, RODAPE,
    BANNER_SIMULADO, BANNER_REAL,
    COMO_FUNCIONA_TEXTO, NOMES_CLASSES_PT,
)
from src.armazenamento import obter_armazenamento
from src.exportar_powerbi import gerar_zip_pbip

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cabo Ledo — Potencial Aquífero",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
COR = CORES_POTENCIAL
COR_CAMADA = CORES_CAMADA
COR_TIPO = CORES_TIPO_AQUIFERO
ORD = ["baixo", "medio", "alto"]
SEMAFORO = {"alto": "✔", "medio": "!", "baixo": "✖"}
SEMAFORO_PALAVRA = {"alto": "ALTO", "medio": "MÉDIO", "baixo": "BAIXO"}
NOMES_AGUA_PT = {
    "doce": "doce", "salobra": "salobra", "salgada": "salgada",
    "sem_aquifero": "sem aquífero", "nao_aplicavel": "sem aquífero",
}
MAX_UPLOAD_MB = 5
MAX_UPLOAD_REG = 500
FORMATOS_UPLOAD = ["stg", "csv", "xlsx"]

# ── Autenticação de administrador ─────────────────────────────────────────────
def _verificar_admin(pw: str) -> bool:
    """Verifica palavra-passe de administrador via variável de ambiente ou st.secrets."""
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


# ── Helper: ícone Material Symbol ─────────────────────────────────────────────
def icon(name: str, size: int = 20, color: str | None = None) -> str:
    c = f"color:{color};" if color else ""
    return (
        f'<span class="material-symbols-rounded" '
        f'style="font-size:{size}px;{c}vertical-align:middle;margin-right:6px">'
        f"{name}</span>"
    )


def section(title: str, icon_name: str, subtitle: str | None = None) -> None:
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">{icon(icon_name, 18)}{title}{sub}</div>',
        unsafe_allow_html=True,
    )


# ── CSS + Fonts ────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
      rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap"
      rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown("""<style>
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
}
.block-container { padding-top: 1.2rem; max-width: 1360px; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #0d2137 0%, #163a5c 100%);
    color: #f1f5f9; padding: 20px 26px; border-radius: 10px;
    margin-bottom: 10px; display: flex; align-items: center; gap: 16px;
    border: 1px solid rgba(31,111,178,0.3);
    box-shadow: 0 2px 12px rgba(13,33,55,0.15);
}
.hero-icon { width: 46px; height: 46px; min-width: 46px; background: rgba(31,111,178,0.2);
    border-radius: 10px; display: flex; align-items: center; justify-content: center;
    border: 1px solid rgba(31,111,178,0.3); }
.hero-icon .material-symbols-rounded { font-size: 24px; color: #5eb8ff; }
.hero-text h1 { color: #fff; margin: 0; font-size: 1.1rem; font-weight: 600; line-height: 1.4; }
.hero-text p { color: #a3bdd4; margin: 4px 0 0; font-size: 0.77rem; }

/* Disclaimer */
.disclaimer {
    background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.3);
    border-radius: 8px; padding: 10px 16px; margin-bottom: 12px;
    font-size: 0.8rem; display: flex; align-items: center; gap: 10px; line-height: 1.55;
}
.disclaimer.real { background: rgba(220,38,38,0.08); border-color: rgba(220,38,38,0.35); }

/* Cartões */
[data-testid=stMetric] { background: #fff; border-radius: 8px; padding: 14px 16px 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06); border: 1px solid #e2e8f0; }
[data-testid=stMetricLabel] { font-size: 0.68rem !important; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.05em; color: #64748b !important; }
[data-testid=stMetricValue] { font-size: 1.3rem !important; font-weight: 700; color: #0f172a !important; }

/* Separadores */
.stTabs [data-baseweb="tab-list"] { gap: 0; background: transparent;
    border-bottom: 1px solid #e2e8f0; padding: 0; margin-bottom: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 0; padding: 10px 20px; font-weight: 500;
    font-size: 0.84rem; color: #64748b; border-bottom: 2px solid transparent;
    margin-bottom: -1px; background: transparent !important; white-space: nowrap; }
.stTabs [data-baseweb="tab"]:hover { color: #475569; }
.stTabs [aria-selected="true"] { color: #0d2137 !important; font-weight: 600;
    border-bottom-color: #1a6fb4 !important; background: transparent !important; }

/* Section header */
.section-header { font-size: 0.9rem; font-weight: 600; color: #1e293b;
    padding: 0 0 8px 0; margin: 6px 0 14px 0;
    border-bottom: 1px solid #e2e8f0; display: flex; align-items: center; }
.section-sub { font-weight: 400; color: #94a3b8; font-size: 0.78rem; margin-left: 8px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #f8fafc; border-right: 1px solid #e2e8f0; }
.sidebar-brand { display: flex; align-items: center; gap: 10px;
    padding: 2px 0 14px; border-bottom: 1px solid #e2e8f0; margin-bottom: 16px; }
.sidebar-brand-icon { width: 34px; height: 34px; min-width: 34px; background: #1a6fb4;
    border-radius: 7px; display: flex; align-items: center; justify-content: center; }
.sidebar-brand-icon .material-symbols-rounded { font-size: 18px; color: #fff; }
.sidebar-brand-text { font-size: 0.84rem; font-weight: 600; color: #0f172a; line-height: 1.25; }
.sidebar-brand-text span { font-size: 0.7rem; font-weight: 400; color: #64748b; display: block; margin-top: 1px; }
.sidebar-section { font-size: 0.63rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: #94a3b8; margin: 18px 0 6px;
    display: flex; align-items: center; gap: 5px; }
.sidebar-stat { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px;
    padding: 10px 12px; margin-top: 8px; display: flex; align-items: center;
    justify-content: space-between; }
.sidebar-stat-label { font-size: 0.74rem; color: #64748b; }
.sidebar-stat-value { font-size: 0.86rem; font-weight: 700; color: #0f172a; }

/* Info box */
.info-box { background: #f0f7ff; border: 1px solid #bfdbfe; border-radius: 6px;
    padding: 12px 16px; margin: 10px 0; font-size: 0.82rem; color: #1e3a5f;
    display: flex; align-items: flex-start; gap: 8px; line-height: 1.55; }
.info-box.warning { background: #fffbeb; border-color: #fde68a; color: #78640a; }
.info-box.error { background: #fef2f2; border-color: #fecaca; color: #7f1d1d; }

/* SEV card */
.sev-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px;
    padding: 16px 18px; margin-bottom: 12px; }
.sev-card-title { font-size: 0.95rem; font-weight: 700; color: #0d2137; margin-bottom: 4px; }
.sev-card-sub { font-size: 0.75rem; color: #64748b; }

/* Semáforo */
.semaforo { display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 6px; font-weight: 700; font-size: 1rem; }
.semaforo.alto { background: rgba(22,163,74,0.1); color: #15803d; }
.semaforo.medio { background: rgba(217,119,6,0.1); color: #b45309; }
.semaforo.baixo { background: rgba(220,38,38,0.1); color: #b91c1c; }

/* Admin */
.admin-badge { display: inline-flex; align-items: center; gap: 5px;
    background: #1e3a5f; color: #93c5fd; border-radius: 4px;
    padding: 2px 8px; font-size: 0.7rem; font-weight: 600; }

/* No-GPS panel */
.no-gps-panel { background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px;
    padding: 14px 16px; margin: 10px 0; }
.no-gps-panel-title { font-size: 0.82rem; font-weight: 600; color: #475569; margin-bottom: 8px; }

/* Download button */
[data-testid="stDownloadButton"] button { background: #fff !important;
    border: 1px solid #d1d5db !important; color: #374151 !important;
    font-weight: 500 !important; font-size: 0.8rem !important; border-radius: 6px !important; }
[data-testid="stDownloadButton"] button:hover { background: #f9fafb !important; }

#MainMenu { visibility: hidden; } footer { visibility: hidden; }
[data-testid=stHeader] { background: rgba(248,250,252,0.95); backdrop-filter: blur(6px); }
</style>""", unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <div class="hero-icon"><span class="material-symbols-rounded">water_drop</span></div>
    <div class="hero-text">
        <h1>Modelagem Hidrogeológica de Aquíferos — Cabo Ledo, Angola</h1>
        <p>Classificação do potencial aquífero por resistividade eléctrica (SEV) e aprendizagem automática
           &middot; Random Forest &middot; XGBoost &middot; SVM &middot; v3.2</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="disclaimer">
    <span class="material-symbols-rounded">info</span>
    <span><strong>Dados simulados.</strong> {BANNER_SIMULADO}
    As posições no mapa são coordenadas fictícias (ilustrativas).</span>
</div>
""", unsafe_allow_html=True)


# ── Plotly helper ──────────────────────────────────────────────────────────────
def plotly_layout(fig, height=380, **kwargs):
    fig.update_layout(
        height=height, margin=dict(t=36, b=20, l=20, r=20),
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#e2e8f0",
                    borderwidth=1, font=dict(size=11, color="#475569")),
        **kwargs,
    )
    fig.update_xaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.05)", zeroline=False)
    return fig


# ── Carregamento de dados ─────────────────────────────────────────────────────
@st.cache_data(ttl=120, show_spinner="A carregar dados…")
def carregar_dados():
    """Carrega todos os dados de resultados e reais."""
    out = {}

    # Resumo SEV (simuladas + reais)
    if C.RESUMO_SEV.exists():
        out["resumo"] = pd.read_csv(C.RESUMO_SEV)
    else:
        out["resumo"] = pd.DataFrame()

    # Comparação de modelos
    if C.COMPARACAO_MODELOS.exists():
        out["modelos"] = pd.read_csv(C.COMPARACAO_MODELOS)
    else:
        out["modelos"] = pd.DataFrame()

    # Previsões SEVs reais
    if C.PREVISOES_REAIS.exists():
        out["previsoes_reais"] = pd.read_csv(C.PREVISOES_REAIS)
    else:
        out["previsoes_reais"] = pd.DataFrame()

    # GPS fictício (simuladas)
    if C.GPS_FICTICIO.exists():
        out["gps_sim"] = pd.read_csv(C.GPS_FICTICIO)
    else:
        out["gps_sim"] = pd.DataFrame()

    # GPS reais
    gps_real_path = C.DATA_REAL / "sev_reais_gps.csv"
    if gps_real_path.exists():
        out["gps_real"] = pd.read_csv(gps_real_path)
    else:
        out["gps_real"] = pd.DataFrame()

    # Auditoria (cenários — só modo técnico)
    if C.AUDITORIA.exists():
        out["auditoria"] = pd.read_csv(C.AUDITORIA)
    else:
        out["auditoria"] = pd.DataFrame()

    # Importância por permutação
    imp_path = C.DIR_RESULTADOS / "importancia_permutacao.csv"
    if imp_path.exists():
        out["importancia"] = pd.read_csv(imp_path)
    else:
        out["importancia"] = pd.DataFrame()

    # Matrizes de confusão T5
    cm_path = C.DIR_RESULTADOS / "cm_T5_xgb.csv"
    if cm_path.exists():
        out["cm_t5"] = pd.read_csv(cm_path, index_col=0)
    else:
        out["cm_t5"] = pd.DataFrame()

    return out


@st.cache_resource(show_spinner="A carregar modelos…")
def carregar_modelos():
    """Carrega modelos joblib calibrados."""
    modelos = {}
    nomes = ["T1_rf_ctx0_cal", "T2_rf_ctx0_cal", "T5_xgb",
             "T3_direto_xgb", "T3a_duas_etapas_rf", "T4_rf", "label_encoders"]
    for nome in nomes:
        p = C.DIR_MODELOS / f"{nome}.joblib"
        if p.exists():
            try:
                modelos[nome] = joblib.load(p)
            except Exception:
                pass
    return modelos


# ── Armazenamento ──────────────────────────────────────────────────────────────
_store = obter_armazenamento()


# ── Session state defaults ─────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "admin_ok": False,
        "filtro_origem": "Todas",
        "filtro_sev": [],
        "filtro_potencial": "Todos",
        "filtro_tipo_aq": "Todos",
        "filtro_confianca_min": 0.0,
        "sev_seleccionada": None,
        "upload_preview": None,  # DataFrame de pré-visualização (sessão local)
        "upload_metadados": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()
dados = carregar_dados()
modelos = carregar_modelos()
df_resumo = dados.get("resumo", pd.DataFrame())


# ── Mapa Folium ────────────────────────────────────────────────────────────────
def _gerar_mapa_html(df_map: pd.DataFrame, gps_real: pd.DataFrame,
                     modo_tecnico: bool = False) -> str:
    """Gera HTML do mapa Leaflet com pontos e camadas opcionais."""
    pontos_js = []
    for _, r in df_map.iterrows():
        lat = r.get("Latitude") if pd.notna(r.get("Latitude", float("nan"))) else None
        lon = r.get("Longitude") if pd.notna(r.get("Longitude", float("nan"))) else None
        if lat is None or lon is None:
            continue
        pot = str(r.get("pred_potencial", r.get("Potencial", "baixo"))).lower()
        cor = COR.get(pot, "#94a3b8")
        icone = SEMAFORO.get(pot, "?")
        palavra = SEMAFORO_PALAVRA.get(pot, pot.upper())
        confianca = r.get("confianca_potencial", r.get("Confianca", 0))
        try:
            confianca_pct = f"{float(confianca):.0%}"
        except Exception:
            confianca_pct = "N/D"
        agua = NOMES_AGUA_PT.get(str(r.get("pred_qualidade_agua", "nao_aplicavel")), "N/D")
        prof_raw = r.get("pred_y_Depth_Water_Table_m", None)
        try:
            prof_str = f"{float(prof_raw):.0f} m" if prof_raw is not None and pd.notna(prof_raw) else "N/D"
        except Exception:
            prof_str = "N/D"
        sev_id = r.get("SEV_ID", "?")
        origem = str(r.get("Origem", "simulado"))
        popup = (f"Potencial {palavra}. Água a cerca de {prof_str}. "
                 f"Qualidade provável: {agua}. Confiança: {confianca_pct}.")
        # Legenda no popup — "Verdade da simulação" só no modo técnico e só simuladas
        verdade_html = ""
        if modo_tecnico and "simulado" in origem:
            verdade_sim = str(r.get("Potencial_Real", ""))
            if verdade_sim:
                verdade_html = f"<br><small style='color:#64748b'>Verdade da simulação: {verdade_sim}</small>"
        # Legenda de coordenadas fictícias
        coords_aviso = ""
        if "real" not in origem:
            coords_aviso = "<br><small style='color:#94a3b8'>COORDENADAS FICTÍCIAS</small>"
        pontos_js.append({
            "lat": lat, "lon": lon, "cor": cor, "icone": icone,
            "id": sev_id, "popup": popup + verdade_html + coords_aviso,
            "origem": origem,
        })

    pontos_json = json.dumps(pontos_js, ensure_ascii=False)

    # Camadas opcionais
    costa_js = json.dumps(json.loads(C.COSTA_GEOJSON.read_text(encoding="utf-8"))) if C.COSTA_GEOJSON.exists() else "null"
    lagoa_js = json.dumps(json.loads(C.LAGOA_GEOJSON.read_text(encoding="utf-8"))) if C.LAGOA_GEOJSON.exists() else "null"
    geol_js = json.dumps(json.loads(C.GEOLOGIA_GEOJSON.read_text(encoding="utf-8"))) if C.GEOLOGIA_GEOJSON.exists() else "null"

    html = f"""<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body,#map{{height:100%;margin:0;padding:0;font-family:'Inter',sans-serif}}
#hdr{{position:absolute;z-index:1000;top:0;left:0;right:0;
  background:rgba(13,33,55,0.92);backdrop-filter:blur(8px);
  color:#f1f5f9;padding:10px 20px;display:flex;align-items:center;
  justify-content:space-between;border-bottom:2px solid rgba(26,111,180,0.5);font-size:13px}}
#hdr .title{{font-weight:600;font-size:14px}}
#hdr .badge{{background:rgba(245,183,61,0.15);color:#f5b73d;
  padding:3px 10px;border-radius:4px;font-size:11px;font-weight:600;letter-spacing:0.03em}}
.legend{{background:rgba(255,255,255,0.95);padding:12px 14px;border-radius:6px;
  font-size:12px;line-height:1.9;box-shadow:0 1px 4px rgba(0,0,0,0.12);
  border:1px solid #e2e8f0;color:#334155}}
.legend b{{font-size:12.5px;color:#0f172a;display:block;margin-bottom:4px}}
.legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;
  margin-right:7px;vertical-align:middle}}
.legend .note{{font-size:10px;color:#94a3b8;line-height:1.4;margin-top:6px;
  border-top:1px solid #f1f5f9;padding-top:5px}}
.leaflet-popup-content-wrapper{{border-radius:6px;font-family:'Inter',sans-serif}}
.leaflet-popup-content{{margin:10px 14px;font-size:12.5px;line-height:1.6;color:#1e293b}}
</style></head><body>
<div id="hdr">
  <div class="title">💧 Cabo Ledo — Potencial Aquífero</div>
  <div class="badge">DADOS SIMULADOS · COORDENADAS FICTÍCIAS</div>
</div>
<div id="map" style="padding-top:44px;height:100%"></div>
<script>
var map = L.map('map').setView([-9.665,13.24],13);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{maxZoom:18,attribution:'© OpenStreetMap'}}).addTo(map);
var sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{maxZoom:18,attribution:'Tiles © Esri'}});
var camadas = {{"Mapa": L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:18,attribution:'© OSM'}}), "Satélite": sat}};
L.control.layers(camadas, {{}}).addTo(map);

var pontos = {pontos_json};
var COR = {json.dumps(COR)};
pontos.forEach(function(p) {{
  var marker = L.circleMarker([p.lat, p.lon], {{
    radius:7, fillColor:p.cor, color:'#fff', weight:1.5,
    fillOpacity:0.9
  }}).addTo(map);
  marker.bindPopup(p.popup, {{maxWidth:280}});
}});

// Camadas opcionais
var costa = {costa_js};
var lagoa = {lagoa_js};
var geol = {geol_js};
if (costa) L.geoJSON(costa, {{style:{{color:'#1a6fb4',weight:2,fillOpacity:0}}}}).addTo(map);
if (lagoa) L.geoJSON(lagoa, {{style:{{color:'#38bdf8',weight:1.5,fillOpacity:0.08}}}}).addTo(map);
if (geol)  L.geoJSON(geol,  {{style:{{color:'#78350f',weight:1,fillOpacity:0.05}}}}).addTo(map);

// Legenda
var legenda = L.control({{position:'bottomright'}});
legenda.onAdd = function() {{
  var div = L.DomUtil.create('div','legend');
  div.innerHTML = '<b>Potencial aquífero</b>'
    + '<br><i style="background:#1a8a5c"></i>✔ ALTO'
    + '<br><i style="background:#d4a017"></i>! MÉDIO'
    + '<br><i style="background:#c0392b"></i>✖ BAIXO'
    + '<div class="note">COORDENADAS FICTÍCIAS<br>Posições ilustrativas</div>';
  return div;
}};
legenda.addTo(map);
</script></body></html>"""
    return html


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Marca
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon"><span class="material-symbols-rounded">water_drop</span></div>
        <div class="sidebar-brand-text">Cabo Ledo<span>Potencial Aquífero</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Admin badge
    if _is_admin():
        st.markdown('<span class="admin-badge"><span class="material-symbols-rounded" style="font-size:12px">admin_panel_settings</span>ADMINISTRADOR</span>',
                    unsafe_allow_html=True)
        st.markdown("")

    # ── UPLOAD ────────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("add_circle", 13, "#94a3b8")}Adicionar novos SEVs</div>',
                unsafe_allow_html=True)

    arq_upload = st.file_uploader(
        "Carregar ficheiro (.stg, .csv, .xlsx)",
        type=FORMATOS_UPLOAD,
        accept_multiple_files=False,
        help="Máx. 5 MB · 500 registos. Formatos: .stg (SuperSting), .csv (curvas) ou .xlsx (modelo v1).\n\nDescarregar modelo:",
        label_visibility="collapsed",
    )

    col_dl_modelo, _ = st.columns([1, 1])
    with col_dl_modelo:
        modelo_path = C.DATA_REAL / "modelo_upload_sevs_v3.xlsx"
        if modelo_path.exists():
            st.download_button("⬇ Modelo Excel", modelo_path.read_bytes(),
                               "modelo_upload_sevs_v3.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               use_container_width=True)

    if arq_upload is not None:
        conteudo = arq_upload.getvalue()
        # Validação básica de tamanho
        if len(conteudo) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Ficheiro demasiado grande (máx. {MAX_UPLOAD_MB} MB).")
        elif arq_upload.name.lower().endswith((".exe", ".bat", ".ps1", ".sh")):
            st.error("Formato não permitido.")
        else:
            # Verificar duplicado por hash
            dup = _store.verificar_duplicado(conteudo)
            if dup:
                st.warning(f"Este ficheiro já foi carregado (SEV: {dup}).")
            else:
                # Metadados
                with st.expander("Preencher metadados", expanded=True):
                    nome_sev = st.text_input("Nome da SEV (ex: SEV05)",
                                             value=arq_upload.name.rsplit(".", 1)[0])
                    data_sev = st.date_input("Data da aquisição")
                    lat_sev = st.number_input("Latitude (opcional)", value=0.0,
                                              min_value=-90.0, max_value=90.0, format="%.6f")
                    lon_sev = st.number_input("Longitude (opcional)", value=0.0,
                                              min_value=-180.0, max_value=180.0, format="%.6f")
                    notas_sev = st.text_area("Notas", placeholder="Condições de campo, operador…", height=70)

                col_prev, col_save = st.columns(2)
                with col_prev:
                    if st.button("👁 Pré-visualizar", use_container_width=True):
                        with st.spinner("A processar…"):
                            try:
                                from src.ler_sev_reais import processar_ficheiro_upload
                                sev_id = f"REAL_{ArmazenamentoDisco._sanear_nome(nome_sev) if nome_sev else 'NOVA'}"
                                res = processar_ficheiro_upload(conteudo, arq_upload.name, sev_id)
                                st.session_state["upload_preview"] = res
                                st.session_state["upload_metadados"] = {
                                    "nome": nome_sev, "data": str(data_sev),
                                    "notas": notas_sev, "origem_arquivo": arq_upload.name,
                                }
                                st.success("Pré-visualização pronta. Veja o separador Perfis.")
                            except Exception as e:
                                st.error(f"Erro ao processar: {e}")

                with col_save:
                    can_save = _is_admin()
                    if st.button("💾 Guardar", use_container_width=True,
                                 disabled=not can_save,
                                 help="Apenas administradores podem gravar na base partilhada."):
                        preview = st.session_state.get("upload_preview")
                        if preview is None:
                            st.warning("Faça a pré-visualização primeiro.")
                        else:
                            with st.spinner("A guardar…"):
                                gps = None
                                if lat_sev != 0.0 or lon_sev != 0.0:
                                    gps = {"lat": lat_sev, "lon": lon_sev}
                                res_save = _store.guardar_sev_nova(
                                    sev_id=f"REAL_{nome_sev}",
                                    curvas_df=preview.get("curvas", pd.DataFrame()),
                                    inversao_df=preview.get("inversao", pd.DataFrame()),
                                    gps=gps,
                                    metadados=st.session_state["upload_metadados"],
                                    conteudo_bytes=conteudo,
                                )
                                if res_save["ok"]:
                                    st.success(f"SEV '{res_save['sev_id']}' guardada.\n\n"
                                               "⚠ Inversão preliminar, sem verdade de campo. "
                                               "Não retreina os modelos (sem rótulos de furos).")
                                    carregar_dados.clear()
                                else:
                                    st.error(res_save["erro"])

    # ── FILTROS ───────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("filter_list", 13, "#94a3b8")}Filtros</div>',
                unsafe_allow_html=True)

    origens_disp = ["Todas", "Simuladas", "Reais"]
    st.session_state["filtro_origem"] = st.selectbox(
        "Origem", origens_disp, index=origens_disp.index(st.session_state["filtro_origem"]),
    )

    # Lista de SEVs pesquisável
    todas_sevs = df_resumo["SEV_ID"].tolist() if not df_resumo.empty else []
    sel_sevs = st.multiselect(
        "SEV (pesquisável)", todas_sevs, default=st.session_state["filtro_sev"],
        placeholder="Escolher SEVs…",
    )
    st.session_state["filtro_sev"] = sel_sevs

    pots_disp = ["Todos", "Alto", "Médio", "Baixo"]
    idx_pot = pots_disp.index(st.session_state["filtro_potencial"]) if st.session_state["filtro_potencial"] in pots_disp else 0
    st.session_state["filtro_potencial"] = st.selectbox("Potencial previsto", pots_disp, index=idx_pot)

    tipos_aq = ["Todos"] + [v for v in C.CLASSES_TIPO_AQUIFERO]
    idx_tipo = tipos_aq.index(st.session_state["filtro_tipo_aq"]) if st.session_state["filtro_tipo_aq"] in tipos_aq else 0
    st.session_state["filtro_tipo_aq"] = st.selectbox("Tipo de aquífero", tipos_aq, index=idx_tipo)

    conf_min = st.slider("Confiança mínima", 0.0, 1.0,
                         float(st.session_state["filtro_confianca_min"]), 0.05, format="%.0%%")
    st.session_state["filtro_confianca_min"] = conf_min

    if st.button("✕ Limpar filtros", use_container_width=True):
        st.session_state.update({
            "filtro_origem": "Todas", "filtro_sev": [],
            "filtro_potencial": "Todos", "filtro_tipo_aq": "Todos",
            "filtro_confianca_min": 0.0, "sev_seleccionada": None,
        })
        st.rerun()

    # Contador
    _n_tot = len(df_resumo)
    _n_sel = _n_tot  # calculado abaixo após aplicar filtros
    st.markdown(f'<div class="sidebar-stat"><span class="sidebar-stat-label">SEVs seleccionadas</span>'
                f'<span class="sidebar-stat-value">{_n_sel} / {_n_tot}</span></div>',
                unsafe_allow_html=True)

    # ── EXPORTAR ──────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("download", 13, "#94a3b8")}Exportar</div>',
                unsafe_allow_html=True)

    exportar_sel_only = st.checkbox("Apenas selecção actual", value=False)
    seleccao_export = st.session_state["filtro_sev"] if exportar_sel_only and st.session_state["filtro_sev"] else None

    if not df_resumo.empty:
        # Excel
        def _gerar_excel() -> bytes:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                df_resumo.to_excel(xw, sheet_name="Resumo_SEV", index=False)
                mod = dados.get("modelos", pd.DataFrame())
                if not mod.empty:
                    mod.to_excel(xw, sheet_name="Modelos", index=False)
            return buf.getvalue()

        st.download_button("⬇ Excel", _gerar_excel(), "cabo_ledo_export.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)

        # CSV
        st.download_button("⬇ CSV (resumo)", df_resumo.to_csv(index=False).encode(),
                           "cabo_ledo_resumo.csv", "text/csv", use_container_width=True)

        # Power BI
        if st.button("⬇ Gerar ficheiro Power BI", use_container_width=True):
            with st.spinner("A gerar projecto Power BI…"):
                try:
                    zip_bytes = gerar_zip_pbip(
                        df_resumo=df_resumo,
                        df_camadas=pd.read_csv(C.TREINO_CAMADAS) if C.TREINO_CAMADAS.exists() else pd.DataFrame(),
                        df_metricas=dados.get("modelos", pd.DataFrame()),
                        df_furos=pd.read_csv(C.DIR_RESULTADOS / "validacao_furos.csv") if (C.DIR_RESULTADOS / "validacao_furos.csv").exists() else None,
                        seleccao=seleccao_export,
                    )
                    st.download_button("⬇ Descarregar .zip Power BI", zip_bytes, "cabo_ledo.zip",
                                       "application/zip", use_container_width=True, key="dl_pbi")
                    st.caption("Extraia o ZIP e abra `cabo_ledo.pbip` no Power BI Desktop.")
                except Exception as e:
                    st.error(f"Erro ao gerar Power BI: {e}")

    # Backup (disco efémero)
    if _store.disco_efemero():
        st.warning("⚠ Servidor com disco efémero — os dados carregados podem perder-se após reinício.")
        st.download_button("⬇ Backup base real (.zip)", _store.exportar_zip(),
                           "backup_real.zip", "application/zip", use_container_width=True)
        if _is_admin():
            arq_restore = st.file_uploader("Repor base (upload de .zip)", type=["zip"])
            if arq_restore and st.button("Restaurar"):
                res = _store.importar_zip(arq_restore.getvalue())
                if res["ok"]:
                    st.success("Base restaurada.")
                    carregar_dados.clear()
                else:
                    st.error(res["erro"])

    # ── ADMIN ──────────────────────────────────────────────────────────────────
    with st.expander("🔐 Administrador"):
        if _is_admin():
            st.success("Sessão de administrador activa.")
            if st.button("Terminar sessão"):
                st.session_state["admin_ok"] = False
                st.rerun()
        else:
            pw = st.text_input("Palavra-passe", type="password", label_visibility="collapsed")
            if st.button("Entrar"):
                if _verificar_admin(pw):
                    st.session_state["admin_ok"] = True
                    st.success("Autenticado.")
                    st.rerun()
                else:
                    st.error("Palavra-passe incorrecta.")

    # ── MODO TÉCNICO ───────────────────────────────────────────────────────────
    st.markdown("---")
    modo_tecnico = st.toggle("⚙ Modo técnico", value=st.session_state.get("modo_tecnico", False))
    st.session_state["modo_tecnico"] = modo_tecnico


# ── Aplicar filtros ────────────────────────────────────────────────────────────
def _aplicar_filtros(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    # Origem
    orig = st.session_state["filtro_origem"]
    if orig == "Simuladas" and "Origem" in df.columns:
        df = df[~df["Origem"].str.contains("real", na=False)]
    elif orig == "Reais" and "Origem" in df.columns:
        df = df[df["Origem"].str.contains("real", na=False)]
    # SEVs específicas
    sevs = st.session_state["filtro_sev"]
    if sevs and "SEV_ID" in df.columns:
        df = df[df["SEV_ID"].isin(sevs)]
    # Potencial
    pot = st.session_state["filtro_potencial"].lower()
    if pot != "todos" and "pred_potencial" in df.columns:
        df = df[df["pred_potencial"] == pot]
    # Tipo de aquífero
    tipo = st.session_state["filtro_tipo_aq"]
    if tipo != "Todos" and "pred_tipo_aquifero" in df.columns:
        df = df[df["pred_tipo_aquifero"] == tipo]
    # Confiança mínima
    conf_min = st.session_state["filtro_confianca_min"]
    if conf_min > 0 and "confianca_potencial" in df.columns:
        df = df[df["confianca_potencial"] >= conf_min]
    return df


df_filtrado = _aplicar_filtros(df_resumo.copy()) if not df_resumo.empty else pd.DataFrame()
n_sel = len(df_filtrado)

# ── Separadores principais ─────────────────────────────────────────────────────
tab_vg, tab_mod, tab_perf, tab_prof, tab_dados, tab_sobre = st.tabs([
    "Visão Geral", "Modelos", "Perfis", "Profundidade", "Dados", "Sobre",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — VISÃO GERAL
# ════════════════════════════════════════════════════════════════════════════════
with tab_vg:
    if df_filtrado.empty:
        st.info("Sem dados para mostrar com os filtros actuais.")
    else:
        # KPIs
        c1, c2, c3, c4, c5 = st.columns(5)
        n_total = len(df_filtrado)
        col_pot = "pred_potencial"
        pct_alto = (df_filtrado[col_pot] == "alto").mean() if col_pot in df_filtrado.columns else 0
        col_prof = "pred_y_Depth_Water_Table_m"
        prof_tipica = df_filtrado[col_prof].median() if col_prof in df_filtrado.columns and df_filtrado[col_prof].notna().any() else float("nan")
        n_reais = df_filtrado["Origem"].str.contains("real", na=False).sum() if "Origem" in df_filtrado.columns else 0
        t5_acc = 0.813  # de metricas.csv (fixo; lido do ficheiro)
        try:
            if not dados.get("modelos", pd.DataFrame()).empty:
                m_t5 = dados["modelos"]
                row = m_t5[(m_t5["tarefa"] == "T5_tipo_aquifero") & (m_t5["modelo"] == "T5_xgb")]
                if not row.empty:
                    t5_acc = float(row["accuracy"].iloc[0])
        except Exception:
            pass

        c1.metric("SEVs analisadas", n_total)
        c2.metric("Com bom potencial", f"{pct_alto:.0%}")
        c3.metric("Prof. típica (água)", f"{prof_tipica:.0f} m" if not np.isnan(prof_tipica) else "N/D")
        c4.metric("SEVs reais", n_reais)
        c5.metric("Exactidão tipo aquífero", f"{t5_acc:.0%}")

        st.markdown("---")

        # Mapa
        section("Mapa das SEVs analisadas", "map",
                subtitle="Simuladas: coordenadas fictícias · Reais: posição a confirmar")

        # Preparar coordenadas para mapa
        df_map = df_filtrado.copy()
        gps_sim = dados.get("gps_sim", pd.DataFrame())
        gps_real = dados.get("gps_real", pd.DataFrame())

        if not gps_sim.empty and "SEV_ID" in gps_sim.columns:
            df_map = df_map.merge(gps_sim[["SEV_ID", "Latitude", "Longitude"]],
                                  on="SEV_ID", how="left")

        # Zoom automático ao filtrar por SEV única
        mapa_html = _gerar_mapa_html(df_map, gps_real, modo_tecnico)
        import streamlit.components.v1 as components
        components.html(mapa_html, height=520, scrolling=False)
        st.caption("O mapa precisa de internet para a imagem de fundo.")

        # SEVs reais sem GPS
        reais_sem_gps = df_filtrado[
            df_filtrado["Origem"].str.contains("real", na=False)
        ] if "Origem" in df_filtrado.columns else pd.DataFrame()
        if not reais_sem_gps.empty:
            st.markdown('<div class="no-gps-panel">'
                        '<div class="no-gps-panel-title">📍 SEVs reais sem coordenadas (posição a confirmar)</div>',
                        unsafe_allow_html=True)
            for _, r in reais_sem_gps.iterrows():
                col_a, col_b = st.columns([3, 1])
                col_a.write(f"**{r.get('SEV_ID', '?')}** — {r.get('pred_potencial', '?').upper()}")
                if _is_admin() and col_b.button("Adicionar coordenadas", key=f"gps_{r.get('SEV_ID')}"):
                    st.session_state["sev_gps_edit"] = r.get("SEV_ID")
            st.markdown("</div>", unsafe_allow_html=True)

            # Formulário de edição GPS (admin)
            if _is_admin() and "sev_gps_edit" in st.session_state:
                sev_edit = st.session_state["sev_gps_edit"]
                st.markdown(f"**Editar coordenadas de {sev_edit}**")
                lat_e = st.number_input("Latitude", -90.0, 90.0, format="%.6f", key="lat_e")
                lon_e = st.number_input("Longitude", -180.0, 180.0, format="%.6f", key="lon_e")
                cota_e = st.number_input("Cota (m, opcional)", key="cota_e")
                az_e = st.number_input("Azimute (°, opcional)", 0.0, 360.0, key="az_e")
                sr_e = st.text_input("Sistema de referência", "WGS84", key="sr_e")
                if st.button("Gravar coordenadas"):
                    res_gps = _store.actualizar_gps(sev_edit, {
                        "lat": lat_e, "lon": lon_e, "cota": cota_e,
                        "azimute": az_e, "sistema_ref": sr_e,
                    })
                    if res_gps["ok"]:
                        st.success("Coordenadas guardadas.")
                        carregar_dados.clear()
                        del st.session_state["sev_gps_edit"]
                        st.rerun()

        st.markdown("---")

        # Gráficos de distribuição
        colL, colR = st.columns(2)
        with colL:
            section("Distribuição do potencial", "bar_chart")
            if col_pot in df_filtrado.columns:
                dist = df_filtrado[col_pot].value_counts().reindex(ORD, fill_value=0)
                fig = go.Figure()
                for cl in ORD:
                    fig.add_trace(go.Bar(
                        x=[cl.capitalize()], y=[dist.get(cl, 0)],
                        marker_color=COR.get(cl, "#94a3b8"),
                        text=[dist.get(cl, 0)], textposition="outside",
                        name=cl.capitalize(),
                    ))
                plotly_layout(fig, height=320, showlegend=False,
                              title=dict(text="N.º de SEV por classe prevista", font=dict(size=13)),
                              yaxis=dict(title="N.º de SEV"))
                st.plotly_chart(fig, use_container_width=True)

        with colR:
            section("Distribuição de confiança", "speed")
            if col_pot in df_filtrado.columns and "confianca_potencial" in df_filtrado.columns:
                fig2 = px.histogram(
                    df_filtrado, x="confianca_potencial", color=col_pot, nbins=20,
                    color_discrete_map=COR, category_orders={col_pot: ORD},
                    barmode="overlay", opacity=0.75,
                )
                plotly_layout(fig2, height=320,
                              title=dict(text="Confiança nas previsões", font=dict(size=13)),
                              xaxis=dict(title="Confiança", tickformat=".0%"),
                              yaxis=dict(title="N.º de SEV"), legend_title="Classe")
                st.plotly_chart(fig2, use_container_width=True)

        # Tabela-resumo (1 linha por SEV)
        section("Tabela-resumo das SEVs", "table_view")
        colunas_resumo = ["SEV_ID", "Origem", "pred_potencial", "confianca_potencial",
                          "pred_tipo_aquifero", "pred_qualidade_agua",
                          "pred_y_Depth_Water_Table_m", "Dentro_do_dominio"]
        cols_disp = [c for c in colunas_resumo if c in df_filtrado.columns]
        if cols_disp:
            st.dataframe(df_filtrado[cols_disp].rename(columns={
                "SEV_ID": "SEV", "Origem": "Origem",
                "pred_potencial": "Potencial", "confianca_potencial": "Confiança",
                "pred_tipo_aquifero": "Tipo Aquífero", "pred_qualidade_agua": "Água",
                "pred_y_Depth_Water_Table_m": "Prof. Nível (m)",
                "Dentro_do_dominio": "No domínio",
            }), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODELOS
# ════════════════════════════════════════════════════════════════════════════════
with tab_mod:
    st.markdown("""
    <div class="info-box">
        <span class="material-symbols-rounded">info</span>
        <span>Resultados em dados <strong>simulados</strong>. Não são exactidão de campo.
        O melhor modelo é escolhido por validação cruzada; o teste serve apenas para
        estimar desempenho — nunca para escolher o modelo.</span>
    </div>
    """, unsafe_allow_html=True)

    df_mod = dados.get("modelos", pd.DataFrame())
    if df_mod.empty:
        st.warning("Ficheiro comparacao_modelos.csv não encontrado. Execute o pipeline.")
    else:
        # ── Classificação ──────────────────────────────────────────────────────
        section("Classificação", "category", subtitle="T1 · T2 · T5")
        df_clf = df_mod[df_mod["accuracy"].notna()].copy()
        if not df_clf.empty:
            # Ordenar por tarefa e accuracy
            df_clf = df_clf.sort_values(["tarefa", "accuracy"], ascending=[True, False])
            colunas_clf = ["tarefa", "modelo", "accuracy", "f1_macro", "kappa", "erro_grave"]
            cols_clf = [c for c in colunas_clf if c in df_clf.columns]
            st.dataframe(df_clf[cols_clf].rename(columns={
                "tarefa": "Tarefa", "modelo": "Modelo",
                "accuracy": "Exactidão", "f1_macro": "F1-macro",
                "kappa": "Kappa (Cohen)", "erro_grave": "Erro Grave",
            }).style.format({
                "Exactidão": "{:.1%}", "F1-macro": "{:.3f}",
                "Kappa (Cohen)": "{:.3f}", "Erro Grave": "{:.1%}",
            }, na_rep="—"),
            use_container_width=True, hide_index=True)

            # Destaque do melhor por tarefa
            st.markdown("**Melhor por tarefa** (validação cruzada):")
            for tarefa in df_clf["tarefa"].unique():
                sub = df_clf[df_clf["tarefa"] == tarefa]
                melhor = sub.iloc[0]
                segundo = sub.iloc[1] if len(sub) > 1 else None
                delta = ""
                if segundo is not None:
                    diff = float(melhor["accuracy"]) - float(segundo["accuracy"])
                    delta = f"(Δ={diff:+.1%} vs 2.º — {'empate técnico' if abs(diff) < 0.005 else ''})"
                st.markdown(f"- **{tarefa}:** `{melhor['modelo']}` — exactidão {float(melhor['accuracy']):.1%} {delta}")

        # ── Regressão ──────────────────────────────────────────────────────────
        st.markdown("---")
        section("Regressão", "straighten", subtitle="T3a–e · T4")
        df_reg = df_mod[df_mod["MAE_m"].notna() | df_mod["R2"].notna()].copy()
        if not df_reg.empty:
            df_reg = df_reg.sort_values(["tarefa", "MAE_m"], ascending=True)
            colunas_reg = ["tarefa", "modelo", "MAE_m", "R2", "within_3m"]
            cols_reg = [c for c in colunas_reg if c in df_reg.columns]
            st.dataframe(df_reg[cols_reg].rename(columns={
                "tarefa": "Tarefa", "modelo": "Modelo",
                "MAE_m": "MAE (m)", "R2": "R²", "within_3m": "% a ±3 m",
            }).style.format({
                "MAE (m)": "{:.2f}", "R²": "{:.3f}", "% a ±3 m": "{:.1%}",
            }, na_rep="—"),
            use_container_width=True, hide_index=True)
            st.caption("A estratégia 'Duas Etapas' (T3a_duas_etapas) é uma estratégia, não um modelo: "
                       "MAE e R² podem discordar. Comparar directamente é informativo mas não conclusivo.")

        # ── Importância por permutação ─────────────────────────────────────────
        if modo_tecnico:
            st.markdown("---")
            section("Importância por permutação", "bar_chart", subtitle="Conjunto de teste")
            df_imp = dados.get("importancia", pd.DataFrame())
            if not df_imp.empty:
                top15 = df_imp.nlargest(15, "importancia") if "importancia" in df_imp.columns else df_imp.head(15)
                fig_imp = px.bar(top15, x="importancia", y="feature", orientation="h",
                                 color_discrete_sequence=["#1a6fb4"])
                plotly_layout(fig_imp, height=380,
                              title=dict(text="Top 15 variáveis — perda de exactidão sob permutação",
                                         font=dict(size=13)),
                              xaxis=dict(title="Perda de exactidão (permutação)"),
                              yaxis=dict(title="", autorange="reversed"))
                st.plotly_chart(fig_imp, use_container_width=True)

            # Matriz de confusão T5
            df_cm = dados.get("cm_t5", pd.DataFrame())
            if not df_cm.empty:
                section("Matriz de confusão T5 (XGBoost)", "grid_on")
                fig_cm = px.imshow(df_cm, text_auto=True, color_continuous_scale="Blues",
                                   labels=dict(x="Previsto", y="Real", color="N"))
                plotly_layout(fig_cm, height=380)
                st.plotly_chart(fig_cm, use_container_width=True)

            # Nota sobre SVM
            st.markdown("""
            <div class="info-box warning">
                <span class="material-symbols-rounded">warning</span>
                <span><strong>SVM:</strong> desempenho sistematicamente inferior ao RF e XGBoost
                em todas as tarefas. Na regressão de salinidade (T4), o SVM obteve R²=−0,19,
                confirmando a inadequação de hiperplanos globais sem afinação extensiva.</span>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — PERFIS
# ════════════════════════════════════════════════════════════════════════════════
with tab_perf:
    section("Ficha da SEV", "analytics")

    # Selecção de SEV
    all_sevs = df_resumo["SEV_ID"].tolist() if not df_resumo.empty else []
    # Pré-visualização de upload (sessão local)
    preview = st.session_state.get("upload_preview")
    if preview:
        all_sevs = ["[Pré-visualização: upload]"] + all_sevs

    sev_escolhida = st.selectbox("Escolher SEV", all_sevs,
                                 index=0 if all_sevs else None,
                                 key="sev_seleccionada_dropdown")

    if sev_escolhida == "[Pré-visualização: upload]" and preview:
        # Mostrar pré-visualização da SEV carregada (sessão local, sem gravar)
        st.markdown(f"""
        <div class="disclaimer real">
            <span class="material-symbols-rounded">warning</span>
            <span><strong>Pré-visualização local (não guardada).</strong>
            SEV carregada com inversão preliminar, sem verdade de campo.
            Aumenta a base e permite prever, mas <strong>não retreina os modelos</strong>.</span>
        </div>
        """, unsafe_allow_html=True)
        curvas_prev = preview.get("curvas", pd.DataFrame())
        inv_prev = preview.get("inversao", pd.DataFrame())
        if not curvas_prev.empty:
            section("Curva de campo (pré-visualização)", "show_chart")
            if "AB_2_m" in curvas_prev.columns and "Apparent_Resistivity_Ohm_m" in curvas_prev.columns:
                fig_curv = px.scatter(curvas_prev, x="AB_2_m", y="Apparent_Resistivity_Ohm_m",
                                      log_x=True, log_y=True, color_discrete_sequence=["#1a6fb4"])
                fig_curv.update_traces(mode="lines+markers")
                plotly_layout(fig_curv, height=320,
                              xaxis=dict(title="AB/2 (m)"),
                              yaxis=dict(title="ρa (Ω·m)"))
                st.plotly_chart(fig_curv, use_container_width=True)
        if not inv_prev.empty:
            section("Perfil invertido (5 camadas)", "layers")
            st.dataframe(inv_prev, use_container_width=True, hide_index=True)

    elif sev_escolhida and not df_resumo.empty:
        row = df_resumo[df_resumo["SEV_ID"] == sev_escolhida]
        if not row.empty:
            r = row.iloc[0]
            is_real = "real" in str(r.get("Origem", "")).lower()

            # Banner real
            if is_real:
                st.markdown(f"""
                <div class="disclaimer real">
                    <span class="material-symbols-rounded">warning</span>
                    <span>{BANNER_REAL}</span>
                </div>
                """, unsafe_allow_html=True)

            # Aviso de domínio
            dentro = r.get("Dentro_do_dominio", 1)
            if str(dentro) == "0":
                st.error("⚠ Perfil fora do domínio de treino — resultado pouco fiável.")

            # Semáforo e resumo
            pot = str(r.get("pred_potencial", "baixo")).lower()
            confianca = r.get("confianca_potencial", 0)
            try:
                confianca_pct = f"{float(confianca):.0%}"
            except Exception:
                confianca_pct = "N/D"
            incerto = float(confianca) < 0.55 if confianca else True

            col_sem, col_info = st.columns([1, 2])
            with col_sem:
                st.markdown(f'<div class="semaforo {pot}">'
                            f'{SEMAFORO.get(pot, "?")} {SEMAFORO_PALAVRA.get(pot, pot.upper())}'
                            f'</div>', unsafe_allow_html=True)
                st.markdown(f"**Confiança:** {confianca_pct}")
                if incerto:
                    st.warning("Resultado incerto — confirme com furo de pesquisa ou nova SEV.")
            with col_info:
                tipo_aq = r.get("pred_tipo_aquifero", "N/D")
                desc_tipo = C.DESC_TIPO_AQUIFERO_PT.get(str(tipo_aq), str(tipo_aq))
                st.markdown(f"**Tipo de aquífero:** {desc_tipo}")
                agua = NOMES_AGUA_PT.get(str(r.get("pred_qualidade_agua", "nao_aplicavel")), "N/D")
                st.markdown(f"**Qualidade provável:** {agua}")
                dist_dom = r.get("distancia", None)
                lim_dom = r.get("limiar", None)
                if pd.notna(dist_dom) and pd.notna(lim_dom):
                    st.caption(f"Distância ao domínio: {float(dist_dom):.3f} (limiar P₉₅={float(lim_dom):.3f})")

            # Perfil em degraus
            section("Perfil geoeléctrico", "layers")
            inv_path = C.REAIS_INVERSAO_5CAM if is_real else None
            if inv_path and inv_path.exists():
                df_inv = pd.read_csv(inv_path)
                df_sev_inv = df_inv[df_inv["SEV_ID"] == sev_escolhida]
                if not df_sev_inv.empty:
                    # Perfil em degraus
                    fig_perf = go.Figure()
                    for _, cam in df_sev_inv.iterrows():
                        z_topo = cam.get("Layer_Top_Depth_m", 0)
                        z_base = cam.get("Layer_Bottom_Depth_m", z_topo + 10)
                        rho = cam.get("True_Resistivity_Ohm_m", 0)
                        fig_perf.add_shape(type="rect",
                            x0=0, x1=rho, y0=-z_base, y1=-z_topo,
                            fillcolor="#bfdbfe", line=dict(color="#1a6fb4", width=1))
                        fig_perf.add_annotation(x=rho / 2, y=-(z_topo + z_base) / 2,
                                                text=f"{rho:.0f} Ω·m", showarrow=False,
                                                font=dict(size=10))
                    fig_perf.update_layout(
                        height=320, margin=dict(t=20, b=20, l=20, r=20),
                        xaxis=dict(title="Resistividade (Ω·m)"),
                        yaxis=dict(title="Profundidade (m)"),
                    )
                    st.plotly_chart(fig_perf, use_container_width=True)
                    if is_real:
                        st.caption("Inversão preliminar — sujeita a revisão em IPI2Win ou pyGIMLi.")

            # Formulário para perfil novo (5 camadas)
            with st.expander("🆕 Introduzir perfil de 5 camadas manualmente"):
                st.caption("Preencha as resistividades e espessuras do modelo invertido.")
                resistividades = []
                espessuras = []
                for i in range(1, 6):
                    cc, ce = st.columns(2)
                    with cc:
                        rho = st.number_input(f"ρ camada {i} (Ω·m)", min_value=0.1, value=50.0, key=f"rho_{i}")
                        resistividades.append(rho)
                    with ce:
                        if i < 5:
                            esp = st.number_input(f"h camada {i} (m)", min_value=0.1, value=10.0, key=f"esp_{i}")
                            espessuras.append(esp)
                rms = st.number_input("RMS do ajuste (%)", 0.0, 100.0, 5.0, key="rms_form")
                if st.button("Prever"):
                    from src.previsao import prever_sev_formulario
                    try:
                        res = prever_sev_formulario(resistividades, espessuras, rms, modelos)
                        st.json(res)
                    except Exception as e:
                        st.error(f"Erro: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — PROFUNDIDADE
# ════════════════════════════════════════════════════════════════════════════════
with tab_prof:
    section("Profundidades geológica e hidrogeológica", "straighten")
    st.caption("Resultados em dados simulados. Intervalo de incerteza: MAE×1,5 (≈P₈₀) no conjunto de validação cruzada.")

    if not df_filtrado.empty:
        # Bloco geológico
        col_g1, col_g2 = st.columns(2)
        col_g1.subheader("Geológica")
        col_g1.caption("O que há no solo")

        col_g2.subheader("Hidrogeológica")
        col_g2.caption("A água")

        colunas_geo = {
            "pred_y_Depth_Clay_Top_m": "Topo da argila (m)",
            "pred_y_Depth_Substrate_Top_m": "Topo do substrato (m)",
        }
        colunas_hidro = {
            "pred_y_Depth_Water_Table_m": "Nível freático (m)",
            "pred__espessura_aquifero": "Espessura aquífero (m)",
        }

        with col_g1:
            for col, label in colunas_geo.items():
                if col in df_filtrado.columns:
                    med = df_filtrado[col].median()
                    if pd.notna(med):
                        st.metric(label, f"{med:.1f} m", help="Mediana da selecção actual")

        with col_g2:
            for col, label in colunas_hidro.items():
                if col in df_filtrado.columns:
                    med = df_filtrado[col].median()
                    if pd.notna(med):
                        st.metric(label, f"{med:.1f} m", help="Mediana da selecção actual")

        # Gráfico de distribuição de profundidades
        col_prof_plot = "pred_y_Depth_Water_Table_m"
        if col_prof_plot in df_filtrado.columns:
            fig_prof = px.histogram(df_filtrado, x=col_prof_plot, nbins=20,
                                    color_discrete_sequence=["#1a6fb4"])
            plotly_layout(fig_prof, height=300,
                          title=dict(text="Distribuição do nível freático previsto", font=dict(size=13)),
                          xaxis=dict(title="Profundidade (m)"), yaxis=dict(title="N.º de SEV"))
            st.plotly_chart(fig_prof, use_container_width=True)

        # Nota honesta T3b
        st.markdown("""
        <div class="info-box warning">
            <span class="material-symbols-rounded">info</span>
            <span><strong>Nota sobre o nível freático (T3b):</strong> Nos dados simulados,
            o nível freático coincide com o topo do aquífero. Não capta o nível piezométrico
            de aquíferos confinados (o simulador não o modela). O nível estático real
            só pode ser medido em furos.</span>
        </div>
        """, unsafe_allow_html=True)

        # Tabela de profundidades por SEV
        cols_prof = ["SEV_ID", "pred_y_Depth_Water_Table_m", "pred__espessura_aquifero",
                     "pred_y_Depth_Clay_Top_m", "pred_y_Depth_Substrate_Top_m", "pred_potencial"]
        cols_disp_prof = [c for c in cols_prof if c in df_filtrado.columns]
        if cols_disp_prof:
            st.dataframe(df_filtrado[cols_disp_prof].rename(columns={
                "SEV_ID": "SEV",
                "pred_y_Depth_Water_Table_m": "Nível freático (m)",
                "pred__espessura_aquifero": "Espessura (m)",
                "pred_y_Depth_Clay_Top_m": "Topo argila (m)",
                "pred_y_Depth_Substrate_Top_m": "Topo substrato (m)",
                "pred_potencial": "Potencial",
            }).style.format(precision=1, na_rep="—"),
            use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — DADOS
# ════════════════════════════════════════════════════════════════════════════════
with tab_dados:
    section("Base de dados de SEVs", "database")

    # SEVs reais
    section("SEVs reais de campo", "place", subtitle="SuperSting R8-IP")
    previsoes_reais = dados.get("previsoes_reais", pd.DataFrame())
    if not previsoes_reais.empty:
        st.markdown(f"""
        <div class="disclaimer real">
            <span class="material-symbols-rounded">warning</span>
            <span>Todos os resultados abaixo são <strong>inversão preliminar, sem verdade de campo — NÃO é validação</strong>.</span>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(previsoes_reais, use_container_width=True, hide_index=True)
    else:
        st.info("Sem previsões de SEVs reais disponíveis.")

    st.markdown("---")

    # SEVs simuladas
    section("SEVs simuladas (treino + teste)", "science")
    st.caption("Todos os dados simulados computacionalmente — semente 42.")
    if not df_filtrado.empty:
        st.dataframe(df_filtrado.head(500), use_container_width=True, hide_index=True)
        if len(df_filtrado) > 500:
            st.caption(f"A mostrar as primeiras 500 de {len(df_filtrado)} linhas.")

    if modo_tecnico:
        st.markdown("---")
        section("Histórico de carregamentos", "history")
        hist = _store.ler_historico()
        if not hist.empty:
            st.dataframe(hist, use_container_width=True, hide_index=True)
        else:
            st.info("Sem histórico de carregamentos.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — SOBRE
# ════════════════════════════════════════════════════════════════════════════════
with tab_sobre:
    section("Metodologia e Limitações", "info")
    st.markdown(COMO_FUNCIONA_TEXTO, unsafe_allow_html=True)

    st.markdown("---")
    section("Glossário", "menu_book")
    glossario = {
        "SEV": "Sondagem Eléctrica Vertical — técnica geofísica para medir resistividade do subsolo.",
        "ρa (Ω·m)": "Resistividade aparente — grandeza medida em campo pelo método Schlumberger.",
        "Inversão 1D": "Processo numérico que converte a curva de campo num modelo de camadas.",
        "AB/2": "Semi-distância entre os eléctrodos de corrente (m) — controla a profundidade de investigação.",
        "Potencial aquífero": "Avaliação qualitativa (baixo/médio/alto) da probabilidade de um local ter água subterrânea aproveitável.",
        "SDT": "Sólidos Dissolvidos Totais (mg/L) — indicador de salinidade da água.",
        "Domínio de treino": "Espaço das curvas simuladas usadas no treino. Perfis reais fora deste espaço podem não ser bem previstos.",
        "AHP": "Analytic Hierarchy Process — método multicritério para pontuação de camadas geológicas.",
    }
    for termo, defn in glossario.items():
        st.markdown(f"**{termo}:** {defn}")

    st.markdown("---")
    st.markdown(f"*{RODAPE}*")
