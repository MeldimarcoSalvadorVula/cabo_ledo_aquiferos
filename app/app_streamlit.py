# -*- coding: utf-8 -*-
"""
app_streamlit.py — Dashboard v3.6 / v3.3 — Cabo Ledo Aquíferos.
Foco exclusivo nas SEVs reais de campo, área de estudo GeoJSON e mapa cartográfico em memória.
7 Separadores: Visão Geral · Modelos · Análise · Perfis · Profundidade · Dados · Sobre
Barra lateral: Upload · Filtros (SEVs reais) · Exportar (CSV, Excel, Power BI, Mapa PNG/PDF) · Administrador
"""
import hmac
import importlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

import config as C
C = importlib.reload(C)

from src.armazenamento import ArmazenamentoDisco, obter_armazenamento
from src.exportar_powerbi import gerar_zip_pbip
from src.geoespacial import (
    carregar_area_estudo,
    converter_kml_para_geojson,
    converter_shp_para_geojson,
    linha_dispositivo_coords,
    ponto_na_area,
    validar_coordenadas,
)
from src.mapa_cartografico import gerar_mapa_cartografico

# ── Autenticação de administrador (via st.secrets ou ADMIN_PASSWORD) ─────────
def _obter_admin_password() -> str | None:
    """Lê palavra-passe de administração de st.secrets ou variável de ambiente."""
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

FONTE_DADOS = getattr(C, "FONTE_DADOS", "sintetico")
MOSTRAR_AVISO_DADOS = bool(getattr(C, "MOSTRAR_AVISO_DADOS", False))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=(
        "Cabo Ledo — Potencial Aquífero"
        if FONTE_DADOS == "sintetico"
        else "Cabo Ledo — Potencial Aquífero (SEVs Reais)"
    ),
    page_icon=":material/water_drop:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
COR          = {"baixo": "#c0392b", "medio": "#d4a017", "alto": "#1a8a5c"}
COR_MODELOS  = {
    "Random Forest": "#8B5CF6",
    "XGBoost": "#3B82F6",
    "SVM": "#14B8A6",
    "SVR": "#14B8A6",
    "Duas Etapas": "#f59e0b",
    "Linha de Base": "#94A3B8",
}
ORD          = ["baixo", "medio", "alto"]
SEMAFORO     = {"alto": "✔", "medio": "!", "baixo": "✖"}
SEM_PALAVRA  = {"alto": "ALTO", "medio": "MÉDIO", "baixo": "BAIXO"}
MAX_UPLOAD_MB  = 5
MAX_UPLOAD_REG = 500

# ── Storage ───────────────────────────────────────────────────────────────────
_store = obter_armazenamento()


# ── Material Symbol helper ────────────────────────────────────────────────────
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


# ── CSS + Fonts (herdado da v1) ───────────────────────────────────────────────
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
.sev-ficha{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px 20px;margin-bottom:12px}
.sev-ficha-title{font-size:1rem;font-weight:700;color:#0f172a;margin-bottom:8px;display:flex;align-items:center;gap:8px}
.badge-alto{background:#dcfce7;color:#15803d;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-medio{background:#fef9c3;color:#854d0e;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-baixo{background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-real{background:#dbeafe;color:#1e40af;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-sim{background:#e0f2fe;color:#0369a1;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-carregada{background:#f3e8ff;color:#6b21a8;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-estavel{background:#dcfce7;color:#166534;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
.badge-sensivel{background:#fef3c7;color:#92400e;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:600}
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
_hero_sub = (
    "Análise de Sondagens Eléctricas Verticais · Random Forest · XGBoost · SVM"
    if FONTE_DADOS == "sintetico"
    else "Análise de Sondagens Eléctricas Verticais (SEVs reais de campo) · Random Forest · XGBoost · SVM"
)
st.markdown(f"""
<div class="hero">
    <div class="hero-icon"><span class="material-symbols-rounded">water_drop</span></div>
    <div class="hero-text">
        <h1>Modelagem Hidrogeológica de Aquíferos &mdash; Cabo Ledo, Angola</h1>
        <p>{_hero_sub}</p>
    </div>
</div>
""", unsafe_allow_html=True)

if MOSTRAR_AVISO_DADOS:
    _aviso_txt = (
        "<strong>AVISO — DADOS SINTÉTICOS.</strong> Os perfis apresentados provêm do conjunto de teste "
        "simulado (fora da amostra de treino). Não utilizar isoladamente para decisões definitivas de perfuração."
        if FONTE_DADOS == "sintetico"
        else "<strong>Dados reais de campo com inversão 1D preliminar.</strong> Este painel opera com as "
             "SEVs reais medidas em Cabo Ledo (sem validação por furos de sondagem) e modelos treinados "
             "num conjunto de referência simulado &mdash; resultados orientativos."
    )
    st.markdown(f"""
    <div class="disclaimer">
        <span class="material-symbols-rounded">info</span>
        <span>{_aviso_txt}</span>
    </div>
    """, unsafe_allow_html=True)


# ── Plotly layout helper (herdado da v1) ──────────────────────────────────────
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


# ── Data loading (controlado por C.FONTE_DADOS) ──────────────────────────────
@st.cache_data(ttl=120)
def carregar_dados(fonte: str | None = None):
    """Carrega dados de SEVs segundo `FONTE_DADOS` ('sintetico', 'real', 'ambos')."""
    fonte_at = (fonte or getattr(C, "FONTE_DADOS", "sintetico")).lower().strip()
    base = ROOT / "resultados"
    real_dir = ROOT / "data" / "real"
    sim_dir = getattr(C, "DIR_FONTE_SIM", ROOT / "data" / "_fonte_simulacao")

    def _csv(pasta: Path, nome: str, **kw):
        p = pasta / nome
        return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()

    resumo_all = _csv(base, "resumo_sev.csv")
    metricas   = _csv(base, "metricas.csv")
    comp       = _csv(base, "comparacao_modelos.csv")
    imp        = _csv(base, "importancia_variaveis.csv")
    pontos     = _csv(base, "previsoes_pontos.csv")
    brier_ece  = _csv(base, "brier_ece.csv")
    t4_classes = _csv(base, "t4_log10_classes.csv")
    comp_cal   = _csv(base, "comparacao_calibrado.csv")
    area_info  = carregar_area_estudo(getattr(C, "AREA_ESTUDO_GEOJSON", real_dir / "area_estudo.geojson"))

    gps_reais  = _store.ler_gps()
    reg_reais  = _store.ler_registo()
    hist_reais = _store.ler_historico()

    if fonte_at == "sintetico":
        # Modo normal sintético: NUNCA lê os ficheiros de SEVs reais em data/real/
        reais_prev     = _csv(base, "previsoes_sev_demo.csv")
        cam_reais_prev = _csv(base, "previsoes_camadas_demo.csv")
        dominio_cal    = pd.DataFrame()
        inv_prelim     = pd.DataFrame()

        # Construir tabela de camadas (demo + eventuais carregadas no _store)
        inv5_partes = []
        if not cam_reais_prev.empty:
            inv5_c = cam_reais_prev.copy()
            if "RMS_ajuste_pct" not in inv5_c.columns and not resumo_all.empty and "Fit_RMS_Percent" in resumo_all.columns:
                rms_m = resumo_all.set_index("SEV_ID")["Fit_RMS_Percent"]
                inv5_c["RMS_ajuste_pct"] = inv5_c["SEV_ID"].map(rms_m).fillna(0.0)
            inv5_partes.append(inv5_c)

        inv5_up = _store._ler_csv(_store._inversao)
        if not inv5_up.empty:
            inv5_partes.append(inv5_up)
        inv5_reais = pd.concat(inv5_partes, ignore_index=True) if inv5_partes else pd.DataFrame()

        # Resumo sintético (420 SEVs de teste)
        if not resumo_all.empty and "Origem" in resumo_all.columns:
            resumo = resumo_all[resumo_all["Origem"].isin(["simulado", "carregada"])].copy()
        else:
            resumo = resumo_all.copy()

        # Fallback: se resumo_sev ainda não tem as 420 demo, montar a partir de previsoes_sev_demo.csv
        if resumo.empty and not reais_prev.empty:
            resumo = pd.DataFrame({"SEV_ID": reais_prev["SEV_ID"], "Origem": "simulado"})
            if "Fonte_Simulacao" in reais_prev.columns:
                resumo["Fonte_Simulacao"] = reais_prev["Fonte_Simulacao"]

        # Curvas sintéticas filtradas apenas às SEVs de demo + curvas carregadas no _store
        ids_demo = set(resumo["SEV_ID"].astype(str).tolist()) if not resumo.empty else set()
        cur_partes = []
        for fn_c in ("sev_curvas.csv", "calibrado_curvas.csv"):
            dfc = _csv(sim_dir, fn_c)
            if not dfc.empty and ids_demo:
                dfc = dfc[dfc["SEV_ID"].astype(str).isin(ids_demo)].copy()
                if "QC" not in dfc.columns:
                    dfc["QC"] = "ok"
                cur_partes.append(dfc)
        cur_up = _store._ler_csv(_store._curvas)
        if not cur_up.empty:
            if "QC" not in cur_up.columns:
                cur_up["QC"] = "ok"
            cur_partes.append(cur_up)
        curvas_reais = pd.concat(cur_partes, ignore_index=True) if cur_partes else pd.DataFrame()

    else:
        # Modo real ou ambos (comportamento v3/v3.2/v3.3 intacto)
        reais_prev     = _csv(base, "previsoes_sev_reais.csv")
        cam_reais_prev = _csv(base, "previsoes_camadas_reais.csv")
        dominio_cal    = _csv(base, "dominio_calibrado.csv")
        curvas_reais   = _csv(real_dir, "sev_reais_curvas.csv")
        inv5_reais     = _csv(real_dir, "sev_reais_inversao_5camadas.csv")
        inv_prelim     = _csv(real_dir, "sev_reais_inversao_preliminar.csv")

        if not resumo_all.empty and "Origem" in resumo_all.columns:
            if fonte_at == "ambos":
                resumo = resumo_all.copy()
            else:
                resumo = resumo_all[resumo_all["Origem"].astype(str).str.contains("real", case=False, na=False)].copy()
        else:
            resumo = pd.DataFrame()

        if fonte_at == "ambos":
            demo_prev = _csv(base, "previsoes_sev_demo.csv")
            demo_cam  = _csv(base, "previsoes_camadas_demo.csv")
            if not demo_prev.empty:
                ids_dem = set(demo_prev["SEV_ID"].astype(str).tolist())
                if not resumo.empty:
                    ids_ex = set(resumo["SEV_ID"].astype(str).tolist())
                    falta = demo_prev[~demo_prev["SEV_ID"].astype(str).isin(ids_ex)]
                else:
                    falta = demo_prev
                if not falta.empty:
                    gps_sim = _csv(sim_dir, "gps_ficticio.csv")
                    res_dem = pd.DataFrame({"SEV_ID": falta["SEV_ID"], "Origem": "simulado"})
                    if not gps_sim.empty:
                        res_dem = res_dem.merge(gps_sim[["SEV_ID", "Latitude", "Longitude"]].drop_duplicates("SEV_ID"),
                                                on="SEV_ID", how="left")
                    resumo = pd.concat([resumo, res_dem], ignore_index=True)
                reais_prev = pd.concat([reais_prev, demo_prev], ignore_index=True).drop_duplicates("SEV_ID", keep="first")
            if not demo_cam.empty:
                cam_reais_prev = pd.concat([cam_reais_prev, demo_cam], ignore_index=True)
                inv5_reais = pd.concat([inv5_reais, demo_cam], ignore_index=True)
            cur_sim_l = []
            ids_tot = set(resumo["SEV_ID"].astype(str).tolist()) if not resumo.empty else set()
            for fn_c in ("sev_curvas.csv", "calibrado_curvas.csv"):
                dfc = _csv(sim_dir, fn_c)
                if not dfc.empty and ids_tot:
                    dfc = dfc[dfc["SEV_ID"].astype(str).isin(ids_tot)].copy()
                    if "QC" not in dfc.columns:
                        dfc["QC"] = "ok"
                    cur_sim_l.append(dfc)
            if cur_sim_l:
                curvas_reais = pd.concat([curvas_reais] + cur_sim_l, ignore_index=True)

    # Incluir SEVs novas registadas pelo utilizador no registo do _store
    if not reg_reais.empty and "SEV_ID" in reg_reais.columns:
        existentes = set(resumo["SEV_ID"].astype(str).tolist()) if not resumo.empty else set()
        novas = reg_reais[~reg_reais["SEV_ID"].astype(str).isin(existentes)].copy()
        if not novas.empty:
            novas_rows = []
            for _, nr in novas.iterrows():
                sid_n = str(nr["SEV_ID"])
                estado_n = str(nr.get("Estado", "inversao_preliminar"))
                prev_n = {}
                if estado_n != "parcial" and not inv5_reais.empty and "SEV_ID" in inv5_reais.columns:
                    inv_n = inv5_reais[inv5_reais["SEV_ID"] == sid_n]
                    if len(inv_n) == 5:
                        try:
                            from src.previsao import prever_sev_formulario
                            prev_n = prever_sev_formulario(inv_n)
                        except Exception:
                            prev_n = {}
                ok_p = prev_n and not prev_n.get("erro")
                orig_def = "carregada" if fonte_at == "sintetico" else "real_campo"
                novas_rows.append({
                    "SEV_ID": sid_n,
                    "Origem": nr.get("Origem", orig_def),
                    "Fonte_Simulacao": "carregada",
                    "Estado": estado_n,
                    "Latitude": np.nan,
                    "Longitude": np.nan,
                    "Cota_m": np.nan,
                    "Azimute_graus": np.nan,
                    "Sistema_Referencia": "WGS84",
                    "Origem_GPS": "pendente",
                    "Linha_AB2_max_m": np.nan,
                    "Dentro_da_Area_Estudo": 0,
                    "AB2_max_m": np.nan,
                    "Fit_RMS_Percent": np.nan,
                    "Potencial": prev_n.get("potencial", "—") if ok_p else ("parcial" if estado_n == "parcial" else "—"),
                    "Confianca": prev_n.get("confianca", np.nan) if ok_p else np.nan,
                    "Tipo_Aquifero": prev_n.get("tipo_aquifero", "—") if ok_p else "—",
                    "Qualidade_Agua": "—",
                    "Topo_Aquifero_m": prev_n.get("profundidade_m", np.nan) if ok_p and prev_n.get("profundidade_m") is not None else np.nan,
                    "Nivel_Freatico_m": np.nan,
                    "Espessura_Aquifero_m": np.nan,
                    "Topo_Argila_m": np.nan,
                    "Topo_Substrato_m": np.nan,
                    "Dentro_do_dominio": 0 if ok_p and prev_n.get("aviso_dominio") else 1,
                    "N9_estabilidade": "Não avaliada (carregada)",
                })
            resumo = pd.concat([resumo, pd.DataFrame(novas_rows)], ignore_index=True)

    # Garantir colunas esperadas
    if not resumo.empty:
        for col in ("Topo_Aquifero_m", "Nivel_Freatico_m", "Espessura_Aquifero_m",
                    "Topo_Argila_m", "Topo_Substrato_m", "Latitude", "Longitude",
                    "Cota_m", "Azimute_graus", "Linha_AB2_max_m",
                    "AB2_max_m", "Fit_RMS_Percent", "Confianca", "N9_consenso_T2"):
            if col not in resumo.columns:
                resumo[col] = np.nan
        for col_s, def_s in [
            ("Sistema_Referencia", "WGS84"),
            ("Origem_GPS", "simulado" if fonte_at == "sintetico" else "pendente"),
            ("Origem", "simulado" if fonte_at == "sintetico" else "real_campo"),
            ("N9_estabilidade", "—"),
        ]:
            if col_s not in resumo.columns:
                resumo[col_s] = def_s
        if "Dentro_da_Area_Estudo" not in resumo.columns:
            resumo["Dentro_da_Area_Estudo"] = 0

        # Merge previsões (somente onde aplicável)
        if not reais_prev.empty and "SEV_ID" in reais_prev.columns:
            for src, dst in [
                ("pred_potencial", "Potencial"),
                ("confianca_potencial", "Confianca"),
                ("pred_tipo_aquifero", "Tipo_Aquifero"),
                ("pred_qualidade_agua", "Qualidade_Agua"),
                ("pred_y_Depth_To_Aquifer_Top_m", "Topo_Aquifero_m"),
                ("pred_y_Depth_Water_Table_m", "Nivel_Freatico_m"),
                ("pred__espessura_aquifero", "Espessura_Aquifero_m"),
                ("pred_y_Depth_Clay_Top_m", "Topo_Argila_m"),
                ("pred_y_Depth_Substrate_Top_m", "Topo_Substrato_m"),
                ("Dentro_do_dominio", "Dentro_do_dominio"),
                ("N9_estabilidade", "N9_estabilidade"),
                ("N9_consenso_T2", "N9_consenso_T2"),
                ("obs_potencial", "Potencial_Observado"),
                ("Acerto_Potencial", "Acerto_Potencial"),
            ]:
                if src in reais_prev.columns:
                    m = reais_prev.drop_duplicates("SEV_ID").set_index("SEV_ID")[src]
                    mask = resumo["SEV_ID"].isin(m.index)
                    if dst not in resumo.columns:
                        resumo[dst] = np.nan
                    # Em resumo já preenchido em modo sintético, só completa onde está vazio
                    if fonte_at != "sintetico" or resumo.loc[mask, dst].isna().any():
                        mapped = resumo.loc[mask, "SEV_ID"].map(m)
                        if dst in resumo.columns and fonte_at == "sintetico":
                            resumo.loc[mask, dst] = resumo.loc[mask, dst].fillna(mapped)
                        else:
                            resumo.loc[mask, dst] = mapped

        # Preencher AB2_max_m a partir de curvas
        if not curvas_reais.empty and "SEV_ID" in curvas_reais.columns:
            c_ok = curvas_reais[curvas_reais.get("QC", pd.Series("ok", index=curvas_reais.index)) == "ok"]
            if not c_ok.empty and "AB_2_m" in c_ok.columns:
                ab2_max = c_ok.groupby("SEV_ID")["AB_2_m"].max()
                mask_ab = resumo["SEV_ID"].isin(ab2_max.index) & resumo["AB2_max_m"].isna()
                resumo.loc[mask_ab, "AB2_max_m"] = resumo.loc[mask_ab, "SEV_ID"].map(ab2_max)

        # Preencher Fit_RMS_Percent a partir das camadas 5L
        if not inv5_reais.empty and "SEV_ID" in inv5_reais.columns and "RMS_ajuste_pct" in inv5_reais.columns:
            rms_map = inv5_reais.groupby("SEV_ID")["RMS_ajuste_pct"].first()
            mask_rms = resumo["SEV_ID"].isin(rms_map.index) & resumo["Fit_RMS_Percent"].isna()
            resumo.loc[mask_rms, "Fit_RMS_Percent"] = resumo.loc[mask_rms, "SEV_ID"].map(rms_map)

        # Merge posições GPS gravadas no _store
        if not gps_reais.empty and "SEV_ID" in gps_reais.columns:
            g_idx = gps_reais.drop_duplicates(subset=["SEV_ID"], keep="last").set_index("SEV_ID")
            mask_g = resumo["SEV_ID"].isin(g_idx.index)
            if mask_g.any():
                for col_g in ("Latitude", "Longitude", "Cota_m", "Azimute_graus",
                              "Sistema_Referencia", "Origem_GPS", "Linha_AB2_max_m", "Dentro_da_Area_Estudo"):
                    if col_g in g_idx.columns:
                        resumo.loc[mask_g, col_g] = resumo.loc[mask_g, "SEV_ID"].map(g_idx[col_g])
            # Recalcular Dentro_da_Area_Estudo sobre polígono actual
            for idx_r, row_r in resumo.iterrows():
                lat_v, lon_v = row_r.get("Latitude"), row_r.get("Longitude")
                orig_g = str(row_r.get("Origem_GPS", "pendente")).lower()
                if orig_g == "pendente" or pd.isna(lat_v) or pd.isna(lon_v):
                    resumo.at[idx_r, "Latitude"] = np.nan
                    resumo.at[idx_r, "Longitude"] = np.nan
                    resumo.at[idx_r, "Dentro_da_Area_Estudo"] = 0
                else:
                    resumo.at[idx_r, "Dentro_da_Area_Estudo"] = ponto_na_area(float(lat_v), float(lon_v), area_info)

    # Todas as matrizes de confusão disponíveis
    cms = {}
    cm_files = {
        "T2 — Potencial (Random Forest)": "cm_T2.csv",
        "T1 — Tipo de Camada (Random Forest)": "cm_T1.csv",
        "T5 — Tipo de Aquífero (XGBoost)": "cm_T5_xgb.csv",
        "T5 — Tipo de Aquífero (Random Forest)": "cm_T5_rf.csv",
        "T5 — Tipo de Aquífero (SVM)": "cm_T5_svm.csv",
        "T4 — Qualidade da Água (Random Forest)": "cm_T4_rf.csv",
        "T4 — Qualidade da Água (XGBoost)": "cm_T4_xgb.csv",
    }
    for label, fname in cm_files.items():
        p = base / fname
        if p.exists():
            cms[label] = pd.read_csv(p, index_col=0)

    return (
        resumo, metricas, comp, imp, pontos, reais_prev,
        cms, brier_ece, t4_classes, curvas_reais, inv5_reais, inv_prelim,
        comp_cal, dominio_cal, cam_reais_prev, area_info, hist_reais, gps_reais, reg_reais,
    )


(
    resumo, metricas, comp, imp, pontos, reais_prev,
    cms, brier_ece, t4_classes, curvas_reais, inv5_reais, inv_prelim,
    comp_cal, dominio_cal, cam_reais_prev, area_info, hist_reais, gps_reais, reg_reais,
) = carregar_dados(FONTE_DADOS)


# ── Helpers para análises reais dos modelos (.joblib) ─────────────────────────
def _features_camadas_reais(inv5_df: pd.DataFrame, sev_id: str) -> pd.DataFrame:
    """Constrói as 15 features de camadas_base para uma SEV real (5 camadas)."""
    sub = inv5_df[inv5_df["SEV_ID"] == sev_id].sort_values("Layer_Index").reset_index(drop=True)
    if len(sub) != 5:
        return pd.DataFrame()

    rhos = sub["True_Resistivity_Ohm_m"].astype(float).values
    tops = sub["Layer_Top_Depth_m"].astype(float).values
    bots = sub["Layer_Bottom_Depth_m"].astype(float).values
    rms = float(sub["RMS_ajuste_pct"].iloc[0]) if "RMS_ajuste_pct" in sub.columns and pd.notna(sub["RMS_ajuste_pct"].iloc[0]) else 10.0

    log_rhos = np.log10(np.clip(rhos, 0.1, None))
    med_log_rho = float(np.median(log_rhos))
    ranks = pd.Series(rhos).rank(method="min").values

    thicks = []
    for i in range(5):
        if i < 4 and np.isfinite(bots[i]):
            thicks.append(max(bots[i] - tops[i], 0.1))
        else:
            thicks.append(np.nan)

    s_vals = [thicks[i] / max(rhos[i], 0.01) if i < 4 else 0.0 for i in range(5)]
    t_vals = [thicks[i] * rhos[i] if i < 4 else 0.0 for i in range(5)]

    rows = []
    cum_s = 0.0
    for i in range(5):
        grad_above = (rhos[i] - rhos[i - 1]) / max(thicks[i - 1], 0.5) if i > 0 else 0.0
        grad_below = (rhos[i + 1] - rhos[i]) / max(thicks[i], 0.5) if i < 4 else 0.0
        lcon_above = float(log_rhos[i] - log_rhos[i - 1]) if i > 0 else 0.0
        lcon_below = float(log_rhos[i + 1] - log_rhos[i]) if i < 4 else 0.0
        rows.append({
            "Layer_Index": i + 1,
            "log10_Resistivity": float(log_rhos[i]),
            "Layer_Top_Depth_m": float(tops[i]),
            "Layer_Thickness_m": float(thicks[i]) if i < 4 else np.nan,
            "Is_Substrate": 1 if i == 4 else 0,
            "Longitudinal_Conductance_S": float(s_vals[i]),
            "Transverse_Resistance_Ohm_m2": float(t_vals[i]),
            "Resistivity_Gradient_Above": float(grad_above),
            "Resistivity_Gradient_Below": float(grad_below),
            "Log_Contrast_Above": lcon_above,
            "Log_Contrast_Below": lcon_below,
            "Rho_Rank_In_Profile": float(ranks[i]),
            "Rho_Rel_To_Profile_Median": float(log_rhos[i] - med_log_rho),
            "Cumulative_S_Above": float(cum_s),
            "Fit_RMS_Percent": rms,
        })
        cum_s += s_vals[i]
    return pd.DataFrame(rows)


@st.cache_data(ttl=600)
def analisar_regressao_no_teste():
    """Avalia os modelos reais (.joblib) no conjunto de teste determinístico (SEED=42)."""
    S_all_p = C.TREINO_SEV
    C_all_p = C.TREINO_CAMADAS
    if not S_all_p.exists() or not C_all_p.exists():
        return {}

    S_all = pd.read_csv(S_all_p)
    C_all = pd.read_csv(C_all_p)
    with open(C.VARIAVEIS_JSON, encoding="utf-8") as fp:
        fl = json.load(fp)

    ids = S_all["SEV_ID"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=C.SEED)
    _, te_i = next(gss.split(ids, groups=ids))
    te_ids = set(ids[te_i])

    S_te = S_all[S_all.SEV_ID.isin(te_ids)].copy()
    C_te = C_all[C_all.SEV_ID.isin(te_ids)].copy()

    # Calcular espessura do aquífero
    if "y_Depth_Aquifer_Base_m" in S_te.columns and "y_Depth_To_Aquifer_Top_m" in S_te.columns:
        m_aq = S_te["y_Depth_Aquifer_Base_m"].notna() & S_te["y_Depth_To_Aquifer_Top_m"].notna()
        S_te.loc[m_aq, "_espessura_aquifero"] = (
            S_te.loc[m_aq, "y_Depth_Aquifer_Base_m"] - S_te.loc[m_aq, "y_Depth_To_Aquifer_Top_m"]
        )

    out = {}

    # T3a — Topo do aquífero (XGBoost Directo, Duas Etapas, SVM)
    S_aq_te = S_te[S_te["y_Has_Aquifer"] == 1].copy()
    feats_t3a = fl["sev_base"] + fl["contexto"]
    y_t3a = S_aq_te["y_Depth_To_Aquifer_Top_m"].values
    recs_t3a = []
    for m_file, m_label in [("T3_xgb.joblib", "XGBoost"), ("T3a_svm.joblib", "SVM")]:
        mp = C.DIR_MODELOS / m_file
        if mp.exists():
            m = joblib.load(mp)
            pred = m.predict(S_aq_te[feats_t3a].values)
            for sid, yr, yp in zip(S_aq_te["SEV_ID"], y_t3a, pred):
                recs_t3a.append({"SEV_ID": sid, "Modelo": m_label, "Real": float(yr), "Previsto": float(yp)})

    mp_cand = C.DIR_MODELOS / "T3_clf_candidata.joblib"
    if mp_cand.exists():
        clf_cand = joblib.load(mp_cand)
        fc = fl["camadas_base"] + fl["contexto"]
        C_aq_te = C_te[C_te.SEV_ID.isin(S_aq_te["SEV_ID"])].copy()
        C_aq_te["p_cand"] = clf_cand.predict_proba(C_aq_te[fc].values)[:, 1]
        best_idx = C_aq_te.groupby("SEV_ID")["p_cand"].idxmax()
        pred_2e = C_aq_te.loc[best_idx].set_index("SEV_ID")["Layer_Top_Depth_m"].reindex(S_aq_te["SEV_ID"]).values
        for sid, yr, yp in zip(S_aq_te["SEV_ID"], y_t3a, pred_2e):
            recs_t3a.append({"SEV_ID": sid, "Modelo": "Duas Etapas", "Real": float(yr), "Previsto": float(yp)})

    if recs_t3a:
        out["T3a — Topo do aquífero (m)"] = {
            "df": pd.DataFrame(recs_t3a),
            "unidade": "m",
            "banda_tol": 3.0,
        }

    # T3b–T3e
    labels_t3 = {
        "T3b": ("T3b — Nível freático (m)", "y_Depth_Water_Table_m", "notna"),
        "T3c": ("T3c — Espessura do aquífero (m)", "_espessura_aquifero", "has_aquifer"),
        "T3d": ("T3d — Topo da argila (m)", "y_Depth_Clay_Top_m", "notna"),
        "T3e": ("T3e — Topo do substrato (m)", "y_Depth_Substrate_Top_m", "notna"),
    }
    feats_b = fl["sev_base"]
    for tkey, (tlabel, alvo, filtro) in labels_t3.items():
        sub = S_te[S_te["y_Has_Aquifer"] == 1].copy() if filtro == "has_aquifer" else S_te.copy()
        sub = sub[sub[alvo].notna()]
        y_true = sub[alvo].values
        recs = []
        for kind, m_label in [("xgb", "XGBoost"), ("rf", "Random Forest"), ("svm", "SVM")]:
            mp = C.DIR_MODELOS / f"{tkey}_{kind}.joblib"
            if mp.exists():
                m = joblib.load(mp)
                pred = m.predict(sub[feats_b].values)
                for sid, yr, yp in zip(sub["SEV_ID"], y_true, pred):
                    recs.append({"SEV_ID": sid, "Modelo": m_label, "Real": float(yr), "Previsto": float(yp)})
        if recs:
            out[tlabel] = {"df": pd.DataFrame(recs), "unidade": "m", "banda_tol": 3.0}

    # T4 — Salinidade (log10 SDT)
    C_sat_te = C_te[C_te["y_Water_Class"] != "nao_aplicavel"].copy()
    fc4 = fl["camadas_base"] + fl["contexto"]
    y_sdt = C_sat_te["y_SDT_mg_L"].values
    recs4 = []
    for kind, m_label in [("rf", "Random Forest"), ("xgb", "XGBoost"), ("svm", "SVM")]:
        mp = C.DIR_MODELOS / f"T4_{kind}.joblib"
        if mp.exists():
            m = joblib.load(mp)
            pred = np.clip(m.predict(C_sat_te[fc4].values), 1.0, None)
            for sid, yr, yp in zip(C_sat_te["SEV_ID"], y_sdt, pred):
                recs4.append({
                    "SEV_ID": sid,
                    "Modelo": m_label,
                    "Real": float(np.log10(max(yr, 1.0))),
                    "Previsto": float(np.log10(max(yp, 1.0))),
                })
    if recs4:
        out["T4 — Salinidade log10(SDT mg/L)"] = {"df": pd.DataFrame(recs4), "unidade": "log10(mg/L)", "banda_tol": 0.3}

    return out


@st.cache_data(ttl=600)
def analisar_modelos_nas_sevs_reais(fonte: str | None = None):
    """Compara previsões de RF, XGBoost e SVM nas SEVs seleccionadas segundo `FONTE_DADOS`."""
    fonte_at = (fonte or getattr(C, "FONTE_DADOS", "sintetico")).lower().strip()
    if not (C.DIR_MODELOS / "label_encoders.joblib").exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if fonte_at == "sintetico":
        demo_cam_p = getattr(C, "PREVISOES_CAMADAS_DEMO", ROOT / "resultados" / "previsoes_camadas_demo.csv")
        if not demo_cam_p.exists():
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        cam_all = pd.read_csv(demo_cam_p)
        if cam_all.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        # Seleccionar até 8 SEVs representativas do conjunto de teste (v2 e calibrado)
        sevs_rep = []
        if "Fonte_Simulacao" in cam_all.columns:
            for f_sim in ("v2_guiada", "v3_calibrada_real"):
                s_ids = cam_all[cam_all["Fonte_Simulacao"] == f_sim]["SEV_ID"].drop_duplicates().head(4).tolist()
                sevs_rep.extend(s_ids)
        if not sevs_rep:
            sevs_rep = cam_all["SEV_ID"].drop_duplicates().head(8).tolist()
        inv5 = cam_all[cam_all["SEV_ID"].isin(sevs_rep)].copy()
        if "RMS_ajuste_pct" not in inv5.columns:
            inv5["RMS_ajuste_pct"] = 0.0
        from src.features import construir_features_reais
        _, df_feat = construir_features_reais(inv5, None, excluir_parciais=False)
    else:
        from src.prever_reais import _preparar_features_reais
        if not C.REAIS_INVERSAO_5CAM.exists():
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        df_feat = _preparar_features_reais()
        inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM)
        inv5 = inv5[inv5["SEV_ID"] != "SEV3_parcial"].copy()

    if df_feat.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    with open(C.VARIAVEIS_JSON, encoding="utf-8") as fp:
        fl = json.load(fp)
    feats_sev = fl["sev_base"]
    X = df_feat[feats_sev].values
    les = joblib.load(C.DIR_MODELOS / "label_encoders.joblib")

    # 1. Comparação Classificação (T2 e T5)
    cls_rows = []
    for kind, m_label in [("rf", "Random Forest"), ("xgb", "XGBoost"), ("svm", "SVM")]:
        mp2 = C.DIR_MODELOS / f"T2_{kind}_ctx0.joblib"
        mp5 = C.DIR_MODELOS / f"T5_{kind}.joblib"
        if mp2.exists() and "potencial" in les:
            m2 = joblib.load(mp2)
            p2 = les["potencial"].inverse_transform(m2.predict(X))
            pr2 = m2.predict_proba(X)
            c2 = np.max(pr2, axis=1)
        else:
            p2 = ["—"] * len(df_feat)
            c2 = [np.nan] * len(df_feat)

        if mp5.exists() and "tipo_aquifero" in les:
            m5 = joblib.load(mp5)
            p5 = les["tipo_aquifero"].inverse_transform(m5.predict(X))
            pr5 = m5.predict_proba(X)
            c5 = np.max(pr5, axis=1)
        else:
            p5 = ["—"] * len(df_feat)
            c5 = [np.nan] * len(df_feat)

        for i, sid in enumerate(df_feat["SEV_ID"]):
            cls_rows.append({
                "SEV_ID": sid,
                "Modelo": m_label,
                "Potencial (T2)": str(p2[i]).upper(),
                "Confiança T2": round(float(c2[i]), 3) if pd.notna(c2[i]) else np.nan,
                "Tipo Aquífero (T5)": str(p5[i]),
                "Confiança T5": round(float(c5[i]), 3) if pd.notna(c5[i]) else np.nan,
            })

    # 2. Comparação Regressão (T3b–T3e)
    reg_rows = []
    t3_defs = [
        ("T3b", "Nível freático (m)"),
        ("T3c", "Espessura aquífero (m)"),
        ("T3d", "Topo argila (m)"),
        ("T3e", "Topo substrato (m)"),
    ]
    for tkey, tnome in t3_defs:
        for kind, m_label in [("xgb", "XGBoost"), ("rf", "Random Forest"), ("svm", "SVM")]:
            mp = C.DIR_MODELOS / f"{tkey}_{kind}.joblib"
            if mp.exists():
                m = joblib.load(mp)
                pred = m.predict(X)
                for sid, pv in zip(df_feat["SEV_ID"], pred):
                    reg_rows.append({
                        "SEV_ID": sid,
                        "Grandeza": tnome,
                        "Modelo": m_label,
                        "Previsto (m)": round(float(pv), 1),
                    })

    # 3. Classificação T1 camada-a-camada
    t1_rows = []
    mp_t1 = C.DIR_MODELOS / "T1_rf_ctx0.joblib"
    if mp_t1.exists() and "camada" in les and not inv5.empty:
        m_t1 = joblib.load(mp_t1)
        fc1 = fl["camadas_base"]
        for sid in inv5["SEV_ID"].unique():
            df_c = _features_camadas_reais(inv5, sid)
            if df_c.empty:
                continue
            Xc = df_c[fc1].values
            p_cam = les["camada"].inverse_transform(m_t1.predict(Xc))
            pr_cam = np.max(m_t1.predict_proba(Xc), axis=1)
            sub_inv = inv5[inv5["SEV_ID"] == sid].sort_values("Layer_Index").reset_index(drop=True)
            for idx_r in range(len(sub_inv)):
                cls_raw = str(p_cam[idx_r])
                t1_rows.append({
                    "SEV_ID": sid,
                    "Camada": int(sub_inv.at[idx_r, "Layer_Index"]),
                    "Classe_Prevista": C.NOMES_CLASSES_PT.get(cls_raw, cls_raw),
                    "Confianca_T1": round(float(pr_cam[idx_r]), 3),
                })

    return pd.DataFrame(cls_rows), pd.DataFrame(reg_rows), pd.DataFrame(t1_rows)


@st.cache_data(ttl=600)
def ler_loso_resultados():
    """Lê os valores reais da validação LOSO a partir de resultados/relatorio_automatico.md."""
    p = ROOT / "resultados" / "relatorio_automatico.md"
    if not p.exists():
        return pd.DataFrame()
    txt = p.read_text(encoding="utf-8", errors="ignore")
    rows = []
    em_loso = False
    for line in txt.splitlines():
        if "## LOSO" in line:
            em_loso = True
            continue
        if em_loso:
            if line.startswith("## "):
                break
            if line.startswith("|") and "---" not in line and "Média" not in line and "Accuracy" not in line:
                parts = [c.strip() for c in line.strip("|").split("|")]
                if len(parts) >= 2:
                    try:
                        acc = float(parts[1])
                        nome = parts[0].replace("_", " ").capitalize()
                        rows.append({"Contexto": nome, "Accuracy": acc})
                    except ValueError:
                        pass
    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def _gerar_pbip_em_cache(sev_ids_tuple: tuple, f_json: str, inv_json: str, met_json: str, cur_json: str) -> bytes:
    """Gera o ZIP da aplicação Power BI em memória com cache por selecção."""
    df_r = pd.read_json(io.StringIO(f_json))
    df_c = pd.read_json(io.StringIO(inv_json)) if inv_json else pd.DataFrame()
    df_m = pd.read_json(io.StringIO(met_json)) if met_json else pd.DataFrame()
    df_cv = pd.read_json(io.StringIO(cur_json)) if cur_json else None
    return gerar_zip_pbip(
        df_resumo=df_r,
        df_camadas=df_c,
        df_metricas=df_m,
        df_curvas=df_cv,
        seleccao=list(sev_ids_tuple) if sev_ids_tuple else None,
        incluir_csvs=False,
    )


# ── Mapa HTML — modo normal sintético (camada Classe observada + legenda v1) ─
def _gerar_mapa_html(
    df: pd.DataFrame,
    area_info: dict | None = None,
    seleccionado: str | None = None,
    fonte: str | None = None,
) -> str:
    """Gera mapa Leaflet interactivo com polígono da área de estudo, Classe prevista e Classe observada."""
    fonte_at = (fonte or getattr(C, "FONTE_DADOS", "sintetico")).lower().strip()
    mostrar_aviso = bool(getattr(C, "MOSTRAR_AVISO_DADOS", False))
    modo_normal_v1 = (fonte_at == "sintetico") and (not mostrar_aviso)

    info_a = area_info if area_info is not None else carregar_area_estudo()
    df_map = df.dropna(subset=["Latitude", "Longitude"]).copy()

    pot_col  = "Potencial" if "Potencial" in df.columns else "classe_prevista"
    conf_col = "Confianca" if "Confianca" in df.columns else "confianca"

    sev_list = []
    coord_seen: dict[tuple[float, float], int] = {}
    for _, r in df_map.iterrows():
        lat_v = float(r["Latitude"])
        lon_v = float(r["Longitude"])
        pot  = str(r.get(pot_col, "")).lower().strip() or "medio"
        obs_raw = r.get("Potencial_Observado")
        obs = str(obs_raw).lower().strip() if pd.notna(obs_raw) and str(obs_raw).strip() in ("baixo", "medio", "alto") else None
        conf_raw = r.get(conf_col, np.nan)
        conf = float(conf_raw) if pd.notna(conf_raw) else 0.0
        origem_reg = str(r.get("Origem", "simulado" if fonte_at == "sintetico" else "real_campo")).strip()
        orig_gps = str(r.get("Origem_GPS", "simulado" if fonte_at == "sintetico" else "ficticio_placeholder")).strip()
        eh_ph = False if modo_normal_v1 else (orig_gps == "ficticio_placeholder")
        ab2_m = r.get("Linha_AB2_max_m", r.get("AB2_max_m", np.nan))
        az_g  = r.get("Azimute_graus", np.nan)
        linha_pts = linha_dispositivo_coords(lat_v, lon_v, ab2_m, az_g)
        dentro_a = int(r.get("Dentro_da_Area_Estudo", ponto_na_area(lat_v, lon_v, info_a)))

        key_c = (round(lat_v, 5), round(lon_v, 5))
        idx_mesmo = coord_seen.get(key_c, 0)
        coord_seen[key_c] = idx_mesmo + 1

        fonte_sim = str(r.get("Fonte_Simulacao", "")).strip()
        if origem_reg == "carregada":
            orig_lbl = "SEV carregada (upload)"
        elif fonte_sim:
            orig_lbl = f"Simulado ({fonte_sim})"
        elif fonte_at == "sintetico":
            orig_lbl = "Simulado (teste)"
        else:
            orig_lbl = "Campo real"

        sev_list.append({
            "id":    str(r["SEV_ID"]),
            "lat":   lat_v,
            "lon":   lon_v,
            "prev":  pot if pot in ("baixo", "medio", "alto") else "medio",
            "obs":   obs,
            "conf":  conf,
            "origem": origem_reg,
            "orig_gps": orig_gps,
            "eh_ph": eh_ph,
            "ab2":   float(ab2_m) if pd.notna(ab2_m) else None,
            "az":    float(az_g) if pd.notna(az_g) else None,
            "linha": [[p[0], p[1]] for p in linha_pts] if (linha_pts and (len(df_map) <= 25 or r["SEV_ID"] == seleccionado)) else None,
            "dentro": dentro_a,
            "tt_dir": "right" if idx_mesmo % 2 == 0 else "left",
            "orig":  orig_lbl,
            "aquif": str(r.get("Tipo_Aquifero", "—")),
            "agua":  str(r.get("Qualidade_Agua", "—")),
            "nf":    str(round(float(r["Nivel_Freatico_m"]), 1)) + " m" if pd.notna(r.get("Nivel_Freatico_m")) else "—",
            "sel":   r["SEV_ID"] == seleccionado,
        })

    aneis_area_latlon = [[[float(pt[1]), float(pt[0])] for pt in ring] for ring in info_a.get("aneis_area", [])]
    aneis_legal_latlon = [[[float(pt[1]), float(pt[0])] for pt in ring] for ring in info_a.get("aneis_legais", [])]

    n_total = len(df)
    n_gps = len(sev_list)
    n_dentro = sum(1 for s in sev_list if s["dentro"] == 1)
    n_ph = 0 if modo_normal_v1 else sum(1 for s in sev_list if s["eh_ph"])
    tem_obs = any(s["obs"] is not None for s in sev_list)
    data_json = json.dumps({
        "sev": sev_list,
        "aneis_area": aneis_area_latlon,
        "aneis_legal": aneis_legal_latlon,
        "area_rotulo": "Limites geográficos de Cabo Ledo" if modo_normal_v1 else info_a.get("rotulo", "Limites geográficos de Cabo Ledo"),
        "area_ph": False if modo_normal_v1 else bool(info_a.get("eh_placeholder")),
        "modo_normal": modo_normal_v1,
        "mostrar_aviso": mostrar_aviso,
        "tem_obs": tem_obs,
        "n_total": n_total,
        "n_gps": n_gps,
        "n_dentro": n_dentro,
        "n_ph": n_ph,
    }, ensure_ascii=False)

    hdr_title = (
        "Cabo Ledo &mdash; Limites Geográficos e Potencial Aquífero"
        if modo_normal_v1
        else "Cabo Ledo &mdash; SEVs reais e limites geográficos da área de estudo"
    )

    html = (
        r"""<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
html,body{height:100%;margin:0;padding:0;overflow:hidden;font-family:'Inter',-apple-system,sans-serif;-webkit-font-smoothing:antialiased;background:#0d2137}
#map-app{display:flex;flex-direction:column;height:100%;width:100%;background:#f8fafc;border-radius:8px;overflow:hidden;border:1px solid #cbd5e1}
#map-app:fullscreen,#map-app:-webkit-full-screen{border-radius:0;border:none;width:100vw;height:100vh}
#map-topbar{flex-shrink:0;background:#0d2137;color:#f1f5f9;padding:8px 14px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;border-bottom:2px solid #c0392b;z-index:1100}
.tb-left{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.tb-left .title{font-weight:600;font-size:13px;letter-spacing:-0.01em;color:#fff}
.tb-left .badge{background:rgba(96,165,250,0.18);color:#93c5fd;padding:3px 9px;border-radius:4px;font-size:11px;font-weight:600;white-space:nowrap}
.tb-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.tb-group{display:flex;align-items:center;gap:4px;background:rgba(255,255,255,0.06);padding:3px 6px;border-radius:6px;border:1px solid rgba(255,255,255,0.12)}
.tb-lbl{color:#94a3b8;font-size:10.5px;font-weight:600;margin-right:2px;white-space:nowrap}
.fbtn,.vbtn{background:transparent;border:1px solid rgba(255,255,255,0.22);color:#cbd5e1;padding:3px 9px;border-radius:4px;font-size:11px;font-weight:600;cursor:pointer;font-family:'Inter',sans-serif;transition:all 0.15s;line-height:1.45;white-space:nowrap;display:inline-flex;align-items:center;gap:5px}
.fbtn:hover,.vbtn:hover{background:rgba(255,255,255,0.12);color:#fff}
.fbtn.a-all{border-color:#60a5fa;color:#93c5fd;background:rgba(96,165,250,0.16)}
.fbtn.a-alto{border-color:#1a8a5c;color:#4ade80;background:rgba(26,138,92,0.22)}
.fbtn.a-medio{border-color:#d4a017;color:#facc15;background:rgba(212,160,23,0.20)}
.fbtn.a-baixo{border-color:#c0392b;color:#f87171;background:rgba(192,57,43,0.22)}
.vbtn.active{border-color:#93c5fd;color:#fff;background:rgba(59,130,246,0.28)}
#btn-fs{background:#1a6fb4;border:1px solid #60a5fa;color:#fff;padding:4px 11px;border-radius:5px;font-size:11.5px;font-weight:600;cursor:pointer;font-family:'Inter',sans-serif;display:flex;align-items:center;gap:5px;white-space:nowrap;transition:background 0.15s}
#btn-fs:hover{background:#155a93}
#map-stage{flex:1;position:relative;min-height:320px;width:100%}
#map{height:100%;width:100%}
#fict-banner{position:absolute;z-index:998;bottom:14px;left:50%;transform:translateX(-50%);
  background:rgba(120,53,15,0.92);color:#fef3c7;border:1px solid rgba(245,158,11,0.7);
  padding:6px 14px;border-radius:6px;font-size:11px;font-weight:600;text-align:center;
  box-shadow:0 4px 12px rgba(0,0,0,0.3);display:none}
#fs-hint{position:absolute;z-index:1001;top:12px;left:50%;transform:translateX(-50%);
  background:rgba(15,23,42,0.92);color:#e2e8f0;padding:7px 14px;border-radius:6px;font-size:11.5px;
  border:1px solid #3b82f6;box-shadow:0 4px 12px rgba(0,0,0,0.25);display:none;max-width:90%;text-align:center}
.loc-tag{background:rgba(13,33,55,0.9);color:#f8fafc;border:1px solid rgba(255,255,255,0.25);
  border-radius:5px;padding:3px 8px;font-size:11px;font-weight:600;
  box-shadow:0 2px 8px rgba(0,0,0,0.25);letter-spacing:0.01em}
.loc-tag::before{display:none}
.cabo-ledo-tag{background:rgba(255,255,255,0.92);color:#7f1d1d;border:1.5px solid #c0392b;
  border-radius:5px;padding:3px 9px;font-size:11px;font-weight:700;
  box-shadow:0 2px 6px rgba(0,0,0,0.18);text-align:center}
.cabo-ledo-tag::before{display:none}
.ph-marker{width:16px;height:16px;transform:rotate(45deg);border:2.5px dashed #fef3c7;
  box-shadow:0 1px 4px rgba(0,0,0,0.45);border-radius:2px}
.leaflet-control-layers{border-radius:6px !important;border:1px solid #cbd5e1 !important;box-shadow:0 2px 8px rgba(0,0,0,0.12) !important;font-family:'Inter',sans-serif;font-size:11.5px}
.leaflet-control-layers-expanded{padding:8px 11px !important;max-width:255px}
.legend{background:rgba(255,255,255,0.96);backdrop-filter:blur(4px);padding:9px 12px;
  border-radius:6px;font-size:11px;line-height:1.65;box-shadow:0 2px 8px rgba(0,0,0,0.14);
  border:1px solid #cbd5e1;color:#334155;max-width:250px}
.legend-hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px}
.legend-hdr b{font-size:11.5px;color:#0f172a}
.lg-btn{background:#f1f5f9;border:1px solid #cbd5e1;color:#334155;border-radius:4px;width:20px;height:20px;line-height:16px;text-align:center;cursor:pointer;font-weight:700;font-size:12px;padding:0}
.lg-btn:hover{background:#e2e8f0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.legend .note{font-size:10px;color:#64748b;line-height:1.35;margin-top:5px;border-top:1px solid #f1f5f9;padding-top:4px}
.leaflet-popup-content-wrapper{border-radius:6px;box-shadow:0 2px 10px rgba(0,0,0,0.18);font-family:'Inter',sans-serif}
.leaflet-popup-content{margin:10px 14px;font-size:12.5px;line-height:1.55;color:#1e293b}
.leaflet-popup-content .sev-id{font-weight:700;font-size:13px;color:#0d2137}
.leaflet-popup-content .sev-local{color:#64748b;font-size:11.5px;margin-bottom:4px}
.leaflet-popup-content .sev-row{display:flex;justify-content:space-between;gap:14px;margin:3px 0}
.leaflet-popup-content .sev-label{color:#64748b;font-size:11.5px}
.leaflet-popup-content .sev-val{font-weight:600}
</style></head><body>
<div id="map-app">
  <div id="map-topbar">
    <div class="tb-left">
      <span class="title">__HDR_TITLE__</span>
      <span class="badge" id="hdr-badge">SEVs</span>
    </div>
    <div class="tb-controls">
      <div class="tb-group" id="filter-bar">
        <span class="tb-lbl">Potencial:</span>
        <button class="fbtn a-all" id="fa" onclick="filtrar('all')">Todas</button>
        <button class="fbtn"       id="fA" onclick="filtrar('alto')">✔ Alto</button>
        <button class="fbtn"       id="fM" onclick="filtrar('medio')">! Médio</button>
        <button class="fbtn"       id="fB" onclick="filtrar('baixo')">✖ Baixo</button>
      </div>
      <div class="tb-group">
        <span class="tb-lbl">Vista:</span>
        <button class="vbtn active" id="v-area" onclick="enquadrarArea()" title="Mostra os limites geográficos completos de Cabo Ledo"><svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="2.5 5 6.5 2.5 13.5 4.5 12 12.5 6.5 13.5 2.5 10.5"/></svg>Cabo Ledo</button>
        <button class="vbtn"        id="v-sev"  onclick="focarSondagens()" title="Aproxima o mapa ao sector das sondagens seleccionadas"><svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="4.5"/><circle cx="8" cy="8" r="1.4" fill="currentColor" stroke="none"/><line x1="8" y1="1.5" x2="8" y2="3.5"/><line x1="8" y1="12.5" x2="8" y2="14.5"/><line x1="1.5" y1="8" x2="3.5" y2="8"/><line x1="12.5" y1="8" x2="14.5" y2="8"/></svg>Sondagens</button>
      </div>
      <button id="btn-fs" onclick="toggleFullscreen()" title="Expandir mapa para ecrã inteiro mantendo filtros, camadas e legenda"><svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="10 2.5 13.5 2.5 13.5 6"/><polyline points="6 13.5 2.5 13.5 2.5 10"/><line x1="13.5" y1="2.5" x2="9.5" y2="6.5"/><line x1="2.5" y1="13.5" x2="6.5" y2="9.5"/></svg>Ecrã inteiro</button>
    </div>
  </div>
  <div id="map-stage">
    <div id="fict-banner"></div>
    <div id="fs-hint">Para ecrã total completo no navegador, ative também o interruptor <b>Expandir mapa (tela cheia)</b> imediatamente acima do mapa.</div>
    <div id="map"></div>
  </div>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const D=__DATA__;
const COL={baixo:'#c0392b',medio:'#d4a017',alto:'#1a8a5c'};
const NM={baixo:'Baixo',medio:'Médio',alto:'Alto'};
const ICO={baixo:'✖',medio:'!',alto:'✔'};
const SAT=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Imagem (c) Esri'});
const OSM=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'(c) OpenStreetMap contributors'});
const map=L.map('map',{layers:[OSM],zoomControl:false});
L.control.zoom({position:'topleft'}).addTo(map);

const mascaraGroup=L.layerGroup().addTo(map);
const zonaGroup=L.layerGroup().addTo(map);
const polyBounds=L.latLngBounds([]);

if(D.aneis_area && D.aneis_area.length){
  // Máscara inversa para destacar Cabo Ledo em relação às regiões envolventes
  const worldRing=[[-85,-180],[85,-180],[85,180],[-85,180],[-85,-180]];
  const maskRings=[worldRing].concat(D.aneis_area);
  L.polygon(maskRings,{color:'none',fillColor:'#0f172a',fillOpacity:0.28,interactive:false}).addTo(mascaraGroup);
}

D.aneis_area.forEach((ring, idx)=>{
  const p=L.polygon(ring,{color:'#c0392b',weight:2.8,opacity:0.95,fillColor:'#fef08a',fillOpacity:0.10}).addTo(zonaGroup);
  p.bindTooltip(D.area_rotulo,{permanent:false,direction:'top',className:'loc-tag'});
  polyBounds.extend(p.getBounds());
  if(idx===0){
    const c=p.getBounds().getCenter();
    const lbl=L.marker([c.lat + 0.08, c.lng + 0.06],{
      icon:L.divIcon({className:'',html:'<div class="cabo-ledo-tag">CABO LEDO<br><span style="font-weight:500;font-size:9.5px;color:#475569">Área de estudo</span></div>',iconSize:[115,34],iconAnchor:[57,17]}),
      interactive:false
    });
    lbl.addTo(zonaGroup);
  }
});

const markersPrev=[];
const markersObs=[];
const mg=L.layerGroup().addTo(map);
const mgObs=L.layerGroup();
const muitas=D.sev.length>25;

const buildPopup=(s)=>{
  const pot=NM[s.prev]||s.prev, ico=ICO[s.prev]||'•', pc=COL[s.prev]||'#64748b';
  let origTag='';
  if(D.modo_normal){
    origTag=s.origem==='carregada'
      ?'<span style="background:#f3e8ff;color:#6b21a8;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">CARREGADA</span>'
      :'<span style="background:#e0f2fe;color:#0369a1;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">SIMULADO</span>';
  }else if(s.eh_ph){
    origTag='<span style="background:#fef3c7;color:#92400e;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">POSIÇÃO FICTÍCIA / A CONFIRMAR</span>';
  }else{
    origTag='<span style="background:#dcfce7;color:#166534;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:600">GPS '+s.orig_gps.toUpperCase()+'</span>';
  }
  const obsRow=s.obs
    ?'<div class="sev-row" title="valor conhecido no simulador"><span class="sev-label">Classe observada (simulador)</span>'+
      '<span class="sev-val" style="color:'+(COL[s.obs]||'#64748b')+'">'+(ICO[s.obs]||'•')+' '+(NM[s.obs]||s.obs)+(s.obs===s.prev?' ✔':' ✖')+'</span></div>'
    :'';
  const areaTxt=s.dentro===1?'✔ Dentro de Cabo Ledo':'⚠ Fora dos limites de Cabo Ledo';
  const azTxt=s.az!==null?(s.az.toFixed(0)+'° (AB/2 máx '+(s.ab2||'—')+' m)'):'—';
  return '<div class="sev-id">'+s.id+' '+origTag+'</div>'+
    '<div class="sev-local">'+s.orig+'</div>'+
    '<div style="margin-top:6px;border-top:1px solid #e2e8f0;padding-top:6px">'+
      '<div class="sev-row"><span class="sev-label">Potencial previsto</span>'+
        '<span class="sev-val" style="color:'+pc+'">'+ico+' '+pot+' ('+(s.conf*100).toFixed(0)+'%)</span></div>'+
      obsRow+
      '<div class="sev-row"><span class="sev-label">Área geográfica</span><span class="sev-val">'+areaTxt+'</span></div>'+
      '<div class="sev-row"><span class="sev-label">Azimute / linha</span><span class="sev-val">'+azTxt+'</span></div>'+
      '<div class="sev-row"><span class="sev-label">Nível freático</span><span class="sev-val">'+s.nf+'</span></div>'+
      '<div class="sev-row"><span class="sev-label">Aquífero</span><span class="sev-val">'+s.aquif+'</span></div>'+
      '<div class="sev-row"><span class="sev-label">Qualidade água</span><span class="sev-val">'+s.agua+'</span></div>'+
    '</div>';
};

const mk=(s, usarObs)=>{
  const grp=L.layerGroup();
  const clsVal=usarObs ? (s.obs||s.prev) : s.prev;
  const fc=usarObs && !s.obs ? '#94a3b8' : (COL[clsVal]||'#60a5fa');
  if(!usarObs && s.linha){
    const ln=L.polyline(s.linha,{color:s.eh_ph?'#d97706':'#0d2137',weight:2.5,dashArray:s.eh_ph?'5 4':null,opacity:0.9});
    ln.bindTooltip(s.id+' · linha '+(s.ab2? (2*s.ab2).toFixed(0)+' m':'')+(s.eh_ph?' (posição a confirmar)':''),{sticky:true});
    ln.addTo(grp);
  }
  let m;
  if(s.eh_ph){
    const sz=s.sel?18:15;
    const ic=L.divIcon({className:'',html:'<div class="ph-marker" style="width:'+sz+'px;height:'+sz+'px;background:'+fc+'"></div>',iconSize:[sz,sz],iconAnchor:[sz/2,sz/2]});
    m=L.marker([s.lat,s.lon],{icon:ic});
  }else if(s.origem==='carregada'){
    m=L.circleMarker([s.lat,s.lon],{radius:s.sel?11:9,weight:3,color:'#0d2137',fillColor:fc,fillOpacity:0.95});
  }else{
    const rad=s.sel?11:(muitas?5.5:8.5);
    const wt=s.sel?3:(muitas?1.2:2.2);
    m=L.circleMarker([s.lat,s.lon],{radius:rad,weight:wt,color:'#ffffff',fillColor:fc,fillOpacity:0.92});
  }
  m.bindPopup(buildPopup(s));
  const tagTxt=s.eh_ph?(s.id+' (a confirmar)'):s.id;
  const ttPerm=Boolean(s.sel || D.sev.length<=20);
  m.bindTooltip(tagTxt,{permanent:ttPerm,direction:s.tt_dir||'right',offset:[10,0],className:'loc-tag'});
  m.addTo(grp);
  grp._d=s; return grp;
};

D.sev.forEach(s=>{
  const gP=mk(s,false); markersPrev.push(gP); mg.addLayer(gP);
  if(D.tem_obs){
    const gO=mk(s,true); markersObs.push(gO); mgObs.addLayer(gO);
  }
});

const sevBounds=D.sev.length?L.latLngBounds(D.sev.map(s=>[s.lat,s.lon])):null;
const selItem=D.sev.find(s=>s.sel);

function setVistaBtn(activeId){
  document.getElementById('v-area').className='vbtn'+(activeId==='v-area'?' active':'');
  document.getElementById('v-sev').className='vbtn'+(activeId==='v-sev'?' active':'');
}
function enquadrarArea(){
  setVistaBtn('v-area');
  if(polyBounds.isValid()){
    map.fitBounds(polyBounds.pad(0.08));
  }else if(sevBounds){
    map.fitBounds(sevBounds.pad(0.25));
  }
}
function focarSondagens(){
  setVistaBtn('v-sev');
  if(selItem){
    map.setView([selItem.lat, selItem.lon], 14);
  }else if(sevBounds && sevBounds.isValid()){
    map.fitBounds(sevBounds.pad(0.28));
  }else if(polyBounds.isValid()){
    map.fitBounds(polyBounds.pad(0.08));
  }
}

const BTNS={all:'fa',alto:'fA',medio:'fM',baixo:'fB'};
const CLS={all:'a-all',alto:'a-alto',medio:'a-medio',baixo:'a-baixo'};
function filtrar(cls){
  Object.entries(BTNS).forEach(([k,id])=>{
    const b=document.getElementById(id);
    if(b) b.className='fbtn'+(k===cls?' '+CLS[k]:'');
  });
  let vis=0;
  mg.clearLayers();
  markersPrev.forEach(g=>{
    if(cls==='all'||g._d.prev===cls){ mg.addLayer(g); vis++; }
  });
  if(D.tem_obs){
    mgObs.clearLayers();
    markersObs.forEach(g=>{
      const v=g._d.obs||g._d.prev;
      if(cls==='all'||v===cls) mgObs.addLayer(g);
    });
  }
  const bEl=document.getElementById('hdr-badge');
  if(bEl){
    bEl.innerText=(cls==='all'? D.n_dentro+' na área · '+D.n_gps+'/'+D.n_total+' c/ GPS' : vis+' visíveis (filtro '+cls+')');
  }
}

document.getElementById('hdr-badge').innerText = D.n_dentro + ' na área · ' + D.n_gps + '/' + D.n_total + ' c/ GPS';
if((!D.modo_normal || D.mostrar_aviso) && (D.area_ph || D.n_ph>0)){
  const bn=document.getElementById('fict-banner');
  bn.style.display='block';
  bn.innerText='COORDENADAS FICTÍCIAS (PLACEHOLDER) · ' + D.area_rotulo + ' · substituir pelos valores reais de GPS.';
}

if(selItem){
  focarSondagens();
}else if(polyBounds.isValid()){
  enquadrarArea();
}else if(sevBounds){
  focarSondagens();
}else{
  map.setView([-9.655, 13.233], 11);
}

const ovLayers={'Sondagens — Classe prevista': mg};
if(D.tem_obs){
  ovLayers['Classe observada <span title="valor conhecido no simulador">(simulador)</span>']=mgObs;
}
ovLayers['Limites geográficos de Cabo Ledo']=zonaGroup;
ovLayers['Destacar Cabo Ledo (envolvente)']=mascaraGroup;
L.control.layers({'Mapa de ruas (OSM)':OSM,'Satélite (Esri)':SAT},ovLayers,{collapsed:true,position:'topright'}).addTo(map);
L.control.scale({imperial:false,position:'bottomleft'}).addTo(map);

const lg=L.control({position:'bottomright'});
lg.onAdd=()=>{
  const d=L.DomUtil.create('div','legend');
  L.DomEvent.disableClickPropagation(d);
  const tituloLeg=D.modo_normal?'Legenda — Cabo Ledo':'Legenda — SEVs reais';
  const extraPh=(!D.modo_normal || D.mostrar_aviso)
    ? '<span style="display:inline-block;width:10px;height:10px;background:#d4a017;transform:rotate(45deg);border:1.5px dashed #78350f;margin-right:6px"></span>Posição fictícia / a confirmar<br>'
    : '';
  d.innerHTML='<div class="legend-hdr"><b>'+tituloLeg+'</b><button type="button" class="lg-btn" id="lg-btn" title="Minimizar/expandir legenda">−</button></div>'+
    '<div id="lg-body">'+
      ['alto','medio','baixo'].map(k=>'<div><i style="background:'+COL[k]+'"></i>'+ICO[k]+' Potencial '+NM[k]+'</div>').join('')+
      '<div style="margin-top:5px;border-top:1px solid #e2e8f0;padding-top:4px;font-size:10.5px">' +
        extraPh +
        '<span style="color:#c0392b;font-weight:700">━━</span> '+D.area_rotulo+'<br>'+
        '<span style="display:inline-block;width:10px;height:10px;background:rgba(15,23,42,0.28);border:1px solid #64748b;margin-right:6px;vertical-align:middle"></span>Regiões envolventes (fora da área)'+
      '</div>'+
      '<div class="note">' + D.n_dentro + ' de ' + D.n_gps + ' SEVs dentro de Cabo Ledo</div>'+
    '</div>';
  setTimeout(()=>{
    const b=document.getElementById('lg-btn'), body=document.getElementById('lg-body');
    if(b && body){
      b.onclick=()=>{
        const hidden=body.style.display==='none';
        body.style.display=hidden?'block':'none';
        b.innerText=hidden?'−':'+';
      };
    }
  }, 50);
  return d;
};
lg.addTo(map);

const SVG_FS_ENTER='<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="10 2.5 13.5 2.5 13.5 6"/><polyline points="6 13.5 2.5 13.5 2.5 10"/><line x1="13.5" y1="2.5" x2="9.5" y2="6.5"/><line x1="2.5" y1="13.5" x2="6.5" y2="9.5"/></svg>Ecrã inteiro';
const SVG_FS_EXIT='<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="13.5 6 10 6 10 2.5"/><polyline points="2.5 10 6 10 6 13.5"/><line x1="10" y1="6" x2="14" y2="2"/><line x1="6" y1="10" x2="2" y2="14"/></svg>Sair do ecrã inteiro';
function syncFsUi(){
  const btn=document.getElementById('btn-fs');
  const fsEl=document.fullscreenElement||document.webkitFullscreenElement||document.mozFullScreenElement;
  if(btn){
    btn.innerHTML=fsEl?SVG_FS_EXIT:SVG_FS_ENTER;
  }
  setTimeout(()=>{ map.invalidateSize(); }, 120);
}
document.addEventListener('fullscreenchange', syncFsUi);
document.addEventListener('webkitfullscreenchange', syncFsUi);

function showFsHint(){
  const h=document.getElementById('fs-hint');
  if(h){ h.style.display='block'; setTimeout(()=>{ h.style.display='none'; }, 4500); }
}
function toggleFullscreen(){
  const el=document.getElementById('map-app');
  const fsEl=document.fullscreenElement||document.webkitFullscreenElement||document.mozFullScreenElement;
  if(fsEl){
    const ex=document.exitFullscreen||document.webkitExitFullscreen||document.mozCancelFullScreen;
    if(ex) ex.call(document);
    return;
  }
  try{
    if(window.frameElement){
      window.frameElement.setAttribute('allowfullscreen','true');
      window.frameElement.setAttribute('allow','fullscreen');
    }
  }catch(e){}
  const req=el.requestFullscreen||el.webkitRequestFullscreen||el.mozRequestFullScreen||el.msRequestFullscreen;
  if(req){
    try{
      const p=req.call(el);
      if(p && typeof p.catch==='function'){ p.catch(()=>showFsHint()); }
    }catch(e){ showFsHint(); }
  }else{
    showFsHint();
  }
}
</script></body></html>"""
    )
    return html.replace("__HDR_TITLE__", hdr_title).replace("__DATA__", data_json)


# ── Helper partilhado para campos de posição (WGS84 / UTM 33S / pendente) ─────
def _render_campos_posicao(
    prefix: str,
    lat_def: float = -9.65,
    lon_def: float = 13.233,
    cota_def: float = 0.0,
    az_def: float = 90.0,
    permite_pendente: bool = True,
) -> dict:
    """Renderiza controlos de posição em WGS84 ou UTM 33S e devolve validação + coordenadas."""
    opcoes = ["WGS84 (graus decimais)", "UTM 33S (EPSG:32733)"]
    if permite_pendente:
        opcoes.append("GPS pendente")
    modo_c = st.radio("Sistema de coordenadas", opcoes, horizontal=True, key=f"{prefix}_sist")

    if modo_c == "GPS pendente":
        c1, c2 = st.columns(2)
        cota_v = c1.number_input("Cota (m, opcional)", value=float(cota_def), min_value=-500.0, max_value=6000.0, key=f"{prefix}_cota_p")
        az_v = c2.number_input("Azimute (° N=0, E=90)", value=float(az_def), min_value=0.0, max_value=360.0, key=f"{prefix}_az_p")
        val = validar_coordenadas(None, None, cota_m=cota_v, azimute_graus=az_v, pendente=True)
        return {"pendente": True, "val": val, "sistema": "WGS84", "origem_default": "pendente"}

    if "UTM" in modo_c:
        from src.geoespacial import wgs84_para_utm
        e_def, n_def = wgs84_para_utm(lat_def, lon_def, 33, "S")
        c1, c2, c3, c4 = st.columns(4)
        e_in = c1.number_input("Easting (m)", value=float(e_def), format="%.2f", key=f"{prefix}_east")
        n_in = c2.number_input("Northing (m)", value=float(n_def), format="%.2f", key=f"{prefix}_north")
        cota_v = c3.number_input("Cota (m)", value=float(cota_def), min_value=-500.0, max_value=6000.0, key=f"{prefix}_cota_u")
        az_v = c4.number_input("Azimute (°)", value=float(az_def), min_value=0.0, max_value=360.0, key=f"{prefix}_az_u")
        val = validar_coordenadas(e_in, n_in, sistema="EPSG:32733", cota_m=cota_v, azimute_graus=az_v)
        if val["ok"]:
            st.caption(f"Conversão WGS84: Latitude `{val['lat']:.6f}°`, Longitude `{val['lon']:.6f}°` (EPSG:32733)")
        else:
            st.error(val["erro"])
        return {"pendente": False, "val": val, "sistema": "EPSG:32733", "easting": e_in, "northing": n_in, "origem_default": "medido_gps"}

    c1, c2, c3, c4 = st.columns(4)
    lat_in = c1.number_input("Latitude (°)", value=float(lat_def), format="%.6f", key=f"{prefix}_lat")
    lon_in = c2.number_input("Longitude (°)", value=float(lon_def), format="%.6f", key=f"{prefix}_lon")
    cota_v = c3.number_input("Cota (m)", value=float(cota_def), min_value=-500.0, max_value=6000.0, key=f"{prefix}_cota_w")
    az_v = c4.number_input("Azimute (°)", value=float(az_def), min_value=0.0, max_value=360.0, key=f"{prefix}_az_w")
    val = validar_coordenadas(lat_in, lon_in, sistema="WGS84", cota_m=cota_v, azimute_graus=az_v)
    if not val["ok"]:
        st.error(val["erro"])
    return {"pendente": False, "val": val, "sistema": "WGS84", "origem_default": "medido_gps"}


@st.cache_data(ttl=120)
def _gerar_mapa_cartografico_em_cache(f_json: str, fmt: str, incluir_sim: bool = True) -> bytes:
    df_r = pd.read_json(io.StringIO(f_json))
    return gerar_mapa_cartografico(df_r, formato=fmt, incluir_simuladas=incluir_sim)


# ── Sidebar (Upload · Filtros · Exportar · Mapa Cartográfico · Admin) ────────
with st.sidebar:
    _sb_sub = "Potencial Aquífero · SEVs" if FONTE_DADOS == "sintetico" else "SEVs Reais de Campo"
    st.markdown(f"""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon"><span class="material-symbols-rounded">water_drop</span></div>
        <div class="sidebar-brand-text">Cabo Ledo<span>{_sb_sub}</span></div>
    </div>
    """, unsafe_allow_html=True)

    if _is_admin():
        st.markdown(
            '<div style="background:#dcfce7;color:#166534;padding:5px 10px;border-radius:6px;'
            'font-size:0.74rem;font-weight:700;margin-bottom:10px;display:flex;align-items:center;gap:6px">'
            '<span class="material-symbols-rounded" style="font-size:15px">admin_panel_settings</span>ADMINISTRADOR ACTIVO</div>',
            unsafe_allow_html=True,
        )

    # ── Upload ────────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("add_circle", 14, "#94a3b8")}Carregar nova SEV</div>',
                unsafe_allow_html=True)

    arq_upload = st.file_uploader(
        "Carregar ficheiro de sondagem",
        type=["stg", "csv", "xlsx"],
        accept_multiple_files=False,
        help="Formatos: .stg (SuperSting), .csv, .xlsx.\nMáx. 5 MB · 500 registos.",
        label_visibility="collapsed",
    )
    st.download_button(
        "Descarregar modelo",
        b"AB_2_m,MN_2_m,Apparent_Resistivity_Ohm_m\n",
        "modelo_upload_sev.csv",
        "text/csv",
        icon=":material/download:",
        use_container_width=True,
        help="CSV vazio com as colunas AB_2_m, MN_2_m e Apparent_Resistivity_Ohm_m.",
    )
    if FONTE_DADOS != "sintetico":
        modelo_path = ROOT / "data" / "real" / "modelo_upload_sevs_v3.xlsx"
        if modelo_path.exists():
            st.download_button(
                "Descarregar modelo Excel v3",
                modelo_path.read_bytes(),
                "modelo_upload_sevs_v3.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                use_container_width=True,
            )

    # ── Filtros ───────────────────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("filter_list", 14, "#94a3b8")}Filtros</div>',
                unsafe_allow_html=True)

    if not resumo.empty:
        todas_sevs = sorted(resumo["SEV_ID"].dropna().unique().tolist())
        f_sevs = st.multiselect(
            "SEV (deixar vazio = todas)",
            todas_sevs,
            default=[],
            key="f_sevs",
            placeholder="Seleccionar SEV…",
        )

        orig_opts = ["Todas"] + sorted(resumo["Origem"].dropna().astype(str).unique().tolist()) if "Origem" in resumo.columns else ["Todas"]
        f_orig = st.selectbox("Origem", orig_opts, key="f_orig")

        fonte_opts = (
            ["Todas"] + sorted(resumo["Fonte_Simulacao"].dropna().astype(str).unique().tolist())
            if "Fonte_Simulacao" in resumo.columns and resumo["Fonte_Simulacao"].dropna().nunique() > 1
            else []
        )
        f_fonte_sim = st.selectbox("Fonte da curva", fonte_opts, key="f_fonte_sim") if fonte_opts else "Todas"

        pot_opts = ["Todos"] + [p.capitalize() for p in ORD]
        f_pot = st.selectbox("Potencial previsto", pot_opts, key="f_pot")

        tipos_disp = ["Todos"] + sorted(resumo["Tipo_Aquifero"].dropna().astype(str).unique().tolist())
        f_tipo = st.selectbox("Tipo de aquífero", tipos_disp, key="f_tipo")

        conf_min = st.slider("Confiança mínima", 0, 100, 0, 5, format="%d%%", key="f_conf")
        def _limpar_filtros():
            updates = {"f_sevs": [], "f_orig": "Todas", "f_pot": "Todos", "f_tipo": "Todos", "f_conf": 0}
            if fonte_opts:
                updates["f_fonte_sim"] = "Todas"
            st.session_state.update(updates)
        st.button(
            "Limpar filtros",
            icon=":material/filter_alt_off:",
            use_container_width=True,
            on_click=_limpar_filtros,
        )
    else:
        f_sevs, f_orig, f_fonte_sim, f_pot, f_tipo, conf_min = [], "Todas", "Todas", "Todos", "Todos", 0

    # ── Aplicar filtros ────────────────────────────────────────────────────────
    if not resumo.empty:
        f = resumo.copy()
        if f_sevs:
            f = f[f["SEV_ID"].isin(f_sevs)]
        if f_orig != "Todas" and "Origem" in f.columns:
            f = f[f["Origem"].astype(str) == f_orig]
        if f_fonte_sim != "Todas" and "Fonte_Simulacao" in f.columns:
            f = f[f["Fonte_Simulacao"].astype(str) == f_fonte_sim]
        if f_pot != "Todos":
            f = f[f["Potencial"].astype(str).str.lower() == f_pot.lower()]
        if f_tipo != "Todos":
            f = f[f["Tipo_Aquifero"].astype(str) == f_tipo]
        if conf_min > 0 and "Confianca" in f.columns:
            f = f[f["Confianca"].fillna(0) >= conf_min / 100]
    else:
        f = pd.DataFrame()

    # Contador
    n_tot = len(resumo) if not resumo.empty else 0
    n_fil = len(f)
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">{icon("filter_alt", 13, "#64748b")} SEVs seleccionadas</span>
        <span class="sidebar-stat-value">{n_fil} / {n_tot}</span>
    </div>""", unsafe_allow_html=True)

    # ── Exportar & Mapa cartográfico (sempre em memória) ──────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("download", 14, "#94a3b8")}Exportar</div>',
                unsafe_allow_html=True)

    if not f.empty:
        f_exp = f.copy()
        if "Origem" not in f_exp.columns:
            f_exp["Origem"] = "simulado" if FONTE_DADOS == "sintetico" else "real_campo"

        st.download_button(
            "CSV (selecção)",
            f_exp.to_csv(index=False).encode("utf-8"),
            "sevs_seleccionadas.csv",
            "text/csv",
            icon=":material/table_view:",
            use_container_width=True,
        )

        buf_xl = io.BytesIO()
        with pd.ExcelWriter(buf_xl, engine="openpyxl") as w:
            f_exp.to_excel(w, sheet_name="SEVs", index=False)
        st.download_button(
            "Excel (selecção)",
            buf_xl.getvalue(),
            "sevs_seleccionadas.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/description:",
            use_container_width=True,
        )

        try:
            inv_sub = inv5_reais[inv5_reais["SEV_ID"].isin(f_exp["SEV_ID"])] if not inv5_reais.empty else pd.DataFrame()
            cur_sub = curvas_reais[curvas_reais["SEV_ID"].isin(f_exp["SEV_ID"])] if not curvas_reais.empty else pd.DataFrame()
            df_met = metricas if not metricas.empty else pd.DataFrame()
            pbip_bytes = _gerar_pbip_em_cache(
                tuple(sorted(f_exp["SEV_ID"].tolist())),
                f_exp.to_json(orient="records"),
                inv_sub.to_json(orient="records") if not inv_sub.empty else "",
                df_met.to_json(orient="records") if not df_met.empty else "",
                cur_sub.to_json(orient="records") if not cur_sub.empty else "",
            )
            st.download_button(
                "Aplicação Power BI (.pbip)",
                pbip_bytes,
                "cabo_ledo_powerbi.zip",
                "application/zip",
                icon=":material/analytics:",
                use_container_width=True,
                help="Descarrega os ficheiros da aplicação Power BI (modelo embutido + relatório com coluna Origem).",
            )
        except Exception as e:
            st.error(f"Erro ao preparar Power BI: {e}")

        st.markdown(f'<div class="sidebar-section">{icon("map", 14, "#94a3b8")}Gerar mapa da área de estudo</div>',
                    unsafe_allow_html=True)
        incluir_sim_cart = st.checkbox(
            "Incluir malha de referência no mapa impresso",
            value=(FONTE_DADOS != "sintetico"),
            key="cart_sim",
        )
        try:
            f_json_c = f_exp.to_json(orient="records")
            c_png, c_pdf = st.columns(2)
            c_png.download_button(
                "PNG",
                _gerar_mapa_cartografico_em_cache(f_json_c, "png", incluir_sim_cart),
                "mapa_area_estudo_cabo_ledo.png",
                "image/png",
                icon=":material/image:",
                use_container_width=True,
            )
            c_pdf.download_button(
                "PDF",
                _gerar_mapa_cartografico_em_cache(f_json_c, "pdf", incluir_sim_cart),
                "mapa_area_estudo_cabo_ledo.pdf",
                "application/pdf",
                icon=":material/picture_as_pdf:",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Erro ao gerar mapa cartográfico: {e}")

    # ── Administrador (gravação, edição GPS e backup) ─────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("lock", 14, "#94a3b8")}Administração</div>',
                unsafe_allow_html=True)
    with st.expander("Administrador", icon=":material/admin_panel_settings:", expanded=False):
        if _is_admin():
            st.success("Sessão de administrador activa.")
            if _store.disco_efemero():
                st.warning("Disco efémero detectado: faça backup regular em ZIP.")
            _lbl_zip = "Descarregar base carregada (.zip)" if FONTE_DADOS == "sintetico" else "Descarregar base real (.zip)"
            _nm_zip = "base_carregadas_cabo_ledo.zip" if FONTE_DADOS == "sintetico" else "base_real_cabo_ledo.zip"
            st.download_button(
                _lbl_zip,
                _store.exportar_zip(),
                _nm_zip,
                "application/zip",
                use_container_width=True,
            )
            if st.button("Terminar sessão", use_container_width=True, key="btn_admin_logout"):
                st.session_state["admin_ok"] = False
                st.rerun()
        else:
            pw_in = st.text_input("Palavra-passe (ADMIN_PASSWORD)", type="password", key="admin_pw_input")
            if st.button("Entrar como administrador", use_container_width=True, key="btn_admin_login"):
                if _obter_admin_password() is None:
                    st.error("ADMIN_PASSWORD não configurada no servidor (st.secrets ou variável de ambiente).")
                elif _verificar_admin(pw_in):
                    st.session_state["admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Palavra-passe incorrecta.")
            st.caption("Visitantes podem explorar, pré-visualizar ficheiros carregados e exportar.")


# ── KPIs globais ──────────────────────────────────────────────────────────────
n_sev     = len(f) if not f.empty else 0
pct_alto  = f["Potencial"].astype(str).str.lower().eq("alto").mean() if not f.empty and "Potencial" in f.columns else 0.0
pct_bom_m = f["Potencial"].astype(str).str.lower().isin(["alto", "medio"]).mean() if not f.empty and "Potencial" in f.columns else 0.0
conf_med  = f["Confianca"].mean() if not f.empty and "Confianca" in f.columns and f["Confianca"].notna().any() else None
prof_med  = f["Nivel_Freatico_m"].mean() if not f.empty and "Nivel_Freatico_m" in f.columns and f["Nivel_Freatico_m"].notna().any() else None

acerto_med = None
n_acerto_ok, n_acerto_tot = 0, 0
if not f.empty and "Acerto_Potencial" in f.columns and f["Acerto_Potencial"].notna().any():
    _ac = f["Acerto_Potencial"].dropna()
    acerto_med = float(_ac.mean())
    n_acerto_ok = int(_ac.sum())
    n_acerto_tot = int(len(_ac))
elif not f.empty and "Potencial_Observado" in f.columns and f["Potencial_Observado"].notna().any():
    _sub_ac = f.dropna(subset=["Potencial_Observado"]).copy()
    _eq = _sub_ac["Potencial"].astype(str).str.lower() == _sub_ac["Potencial_Observado"].astype(str).str.lower()
    if len(_eq) > 0:
        acerto_med = float(_eq.mean())
        n_acerto_ok = int(_eq.sum())
        n_acerto_tot = int(len(_eq))

melhor_T2 = "—"
if not metricas.empty:
    _t2 = metricas[metricas["tarefa"] == "T2_potencial"].copy()
    if not _t2.empty:
        melhor_T2 = (
            _t2.loc[_t2["f1_macro"].idxmax(), "modelo"]
            .replace("T2_", "").replace("_ctx0", "").upper()
        )


# ── Tabs (7) ──────────────────────────────────────────────────────────────────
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
    k1.metric("SEVs analisadas", f"{n_sev:,}")
    if acerto_med is not None:
        k2.metric(
            "Acertos do potencial",
            f"{acerto_med:.1%}",
            help=f"{n_acerto_ok} de {n_acerto_tot} SEVs com verdade conhecida no simulador.",
        )
    else:
        k2.metric("Melhor modelo (T2)", melhor_T2)
    k3.metric(
        "SEVs com bom potencial",
        f"{pct_alto:.0%}",
        help=f"Potencial Alto (✔). Alto + Médio = {pct_bom_m:.0%}.",
    )
    k4.metric("Profundidade típica da água", f"{prof_med:.1f} m" if prof_med is not None else "—")
    k5.metric("Confiança média", f"{conf_med:.0%}" if conf_med is not None else "—")

    st.markdown("---")
    _sub_mapa = (
        "limites geográficos de Cabo Ledo e potencial aquífero por sondagem (previsto e observado)"
        if FONTE_DADOS == "sintetico"
        else "limites geográficos de Cabo Ledo e georreferenciação das SEVs reais"
    )
    _c_mhdr, _c_mfs = st.columns([3.2, 1.3])
    with _c_mhdr:
        section("Mapa geográfico — Cabo Ledo", "map", _sub_mapa)
    with _c_mfs:
        _expandir_mapa = st.toggle(
            "⛶ Expandir mapa (tela cheia)",
            value=False,
            key="vg_expand_map",
            help="Alarga a área útil do painel e amplia a altura do mapa. Também pode usar o botão 'Ecrã inteiro' dentro da barra superior do mapa.",
        )

    if _expandir_mapa:
        st.markdown(
            "<style>.block-container{max-width:98vw !important;padding-left:1.5rem !important;padding-right:1.5rem !important;}</style>",
            unsafe_allow_html=True,
        )

    if area_info.get("aviso"):
        st.warning(area_info["aviso"], icon=":material/warning:")
    elif area_info.get("eh_placeholder") and (FONTE_DADOS != "sintetico" or MOSTRAR_AVISO_DADOS):
        st.info("Área de estudo esquemática (fictícia / placeholder) carregada de `data/real/area_estudo.geojson`. "
                "Posições marcadas como `ficticio_placeholder` são provisórias até receber o GPS real.", icon=":material/info:")

    if not f.empty:
        sel_sev = f_sevs[0] if len(f_sevs) == 1 else None
        mapa_html = _gerar_mapa_html(f, area_info=area_info, seleccionado=sel_sev, fonte=FONTE_DADOS)
        components.html(mapa_html, height=840 if _expandir_mapa else 620, scrolling=False)
        n_area_vis = int((f.get("Dentro_da_Area_Estudo", pd.Series(0, index=f.index)) == 1).sum())
        _dica_obs = " Alterne 'Classe observada (simulador)' no selector de camadas (canto superior direito)." if FONTE_DADOS == "sintetico" else ""
        st.caption(f"{n_area_vis} SEVs dentro dos limites geográficos de Cabo Ledo · Barra superior do mapa sem sobreposições para filtrar classes, alternar enquadramento e activar ecrã inteiro.{_dica_obs}")
    else:
        st.info("Sem SEVs para mostrar com os filtros actuais.")

    # Painel "Editar informações" (administrador)
    reais_todos_ids = sorted(resumo["SEV_ID"].dropna().unique().tolist()) if not resumo.empty else []
    if reais_todos_ids and (FONTE_DADOS != "sintetico" or not reg_reais.empty):
        n_pend_gps = int((resumo["Latitude"].isna() | resumo["Longitude"].isna()).sum()) if "Latitude" in resumo.columns else 0
        titulo_edit = "Editar informações e posição GPS (administrador)" + (
            f" — {n_pend_gps} pendente(s)" if n_pend_gps else ""
        )
        with st.expander(titulo_edit, icon=":material/edit_location_alt:", expanded=False):
            if not _is_admin():
                st.info("Modo leitura: inicie sessão como **administrador** na barra lateral para editar coordenadas (WGS84 / UTM 33S) ou actualizar a área de estudo.")
            else:
                edit_ids = sorted(reg_reais["SEV_ID"].dropna().unique().tolist()) if (FONTE_DADOS == "sintetico" and not reg_reais.empty) else reais_todos_ids
                sev_edit_sel = st.selectbox("SEV a editar", edit_ids, key="vg_edit_sev")
                row_e = resumo[resumo["SEV_ID"] == sev_edit_sel].iloc[0]
                lat_d = float(row_e["Latitude"]) if pd.notna(row_e.get("Latitude")) else -9.65
                lon_d = float(row_e["Longitude"]) if pd.notna(row_e.get("Longitude")) else 13.233
                cota_d = float(row_e["Cota_m"]) if pd.notna(row_e.get("Cota_m")) else 0.0
                az_d = float(row_e["Azimute_graus"]) if pd.notna(row_e.get("Azimute_graus")) else 90.0

                pos_e = _render_campos_posicao("vg_ed", lat_d, lon_d, cota_d, az_d, permite_pendente=True)
                col_eo1, col_eo2 = st.columns(2)
                orig_opts = ["medido_gps", "digitalizado", "ficticio_placeholder", "pendente"]
                orig_e = col_eo1.selectbox("Origem do GPS", orig_opts, index=0 if not pos_e["pendente"] else 3, key="vg_ed_orig")
                notas_e = col_eo2.text_input("Notas / observações", value="", key="vg_ed_notas")

                if st.button("Guardar alterações (GPS e metadados)", icon=":material/save:", key="vg_save_edit"):
                    if not pos_e["val"]["ok"]:
                        st.error(pos_e["val"]["erro"])
                    else:
                        v = pos_e["val"]
                        res_g = _store.editar_informacoes_sev(sev_edit_sel, {
                            "lat": None if pos_e["pendente"] else v["lat"],
                            "lon": None if pos_e["pendente"] else v["lon"],
                            "easting": pos_e.get("easting"),
                            "northing": pos_e.get("northing"),
                            "cota_m": v["cota_m"],
                            "azimute_graus": v["azimute_graus"],
                            "sistema_ref": pos_e["sistema"],
                            "origem_gps": "pendente" if pos_e["pendente"] else orig_e,
                            "pendente": pos_e["pendente"],
                            "notas": notas_e or None,
                        })
                        if res_g.get("ok"):
                            st.cache_data.clear()
                            st.success(f"Informações de {sev_edit_sel} actualizadas (Origem={res_g['origem_gps']}, na área={res_g['dentro_area']}).")
                            st.rerun()
                        else:
                            st.error(res_g.get("erro", "Erro ao gravar."))

    st.markdown("---")
    col_e, col_d = st.columns(2)

    with col_e:
        tem_obs_vg = (not f.empty) and ("Potencial_Observado" in f.columns) and f["Potencial_Observado"].notna().any()
        section(
            "Potencial previsto vs. Classe observada" if tem_obs_vg else "Distribuição das previsões",
            "bar_chart",
            "valor conhecido no simulador" if tem_obs_vg else None,
        )
        if not f.empty and "Potencial" in f.columns:
            dist_p = f["Potencial"].astype(str).str.lower().value_counts().reindex(ORD, fill_value=0)
            fig = go.Figure()
            if tem_obs_vg:
                dist_o = f["Potencial_Observado"].dropna().astype(str).str.lower().value_counts().reindex(ORD, fill_value=0)
                fig.add_trace(go.Bar(
                    x=[c.capitalize() for c in ORD], y=[dist_p.get(c, 0) for c in ORD],
                    name="Previsto", marker_color="#1a6fb4",
                    text=[dist_p.get(c, 0) for c in ORD], textposition="outside",
                ))
                fig.add_trace(go.Bar(
                    x=[c.capitalize() for c in ORD], y=[dist_o.get(c, 0) for c in ORD],
                    name="Observado (simulador)", marker_color="#10b981",
                    text=[dist_o.get(c, 0) for c in ORD], textposition="outside",
                ))
                plotly_layout(fig, height=340, barmode="group",
                              title=dict(text="Previsto vs. Observado (simulador)", font=dict(size=13)),
                              yaxis=dict(title="N.º de SEVs"))
            else:
                for cls in ORD:
                    fig.add_trace(go.Bar(
                        x=[cls.capitalize()], y=[dist_p.get(cls, 0)],
                        name=cls.capitalize(), marker_color=COR[cls], marker_line=dict(width=0),
                        text=[dist_p.get(cls, 0)], textposition="outside",
                        textfont=dict(size=14, color=COR[cls]),
                    ))
                plotly_layout(fig, height=340, showlegend=False,
                              title=dict(text="N.º de SEVs por classe prevista", font=dict(size=13)),
                              yaxis=dict(title="N.º de SEVs", dtick=1))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sem dados de potencial.")

    with col_d:
        section("Distribuição da confiança (T2)", "speed")
        if not f.empty and "Confianca" in f.columns and f["Confianca"].notna().any():
            df_c = f.dropna(subset=["Confianca"]).copy()
            if len(df_c) <= 15:
                df_c["Cor"] = df_c["Potencial"].astype(str).str.lower().map(COR).fillna("#64748b")
                df_c["Pot_Label"] = df_c["Potencial"].astype(str).str.upper()
                fig = go.Figure(go.Bar(
                    x=df_c["SEV_ID"],
                    y=df_c["Confianca"],
                    marker_color=df_c["Cor"],
                    text=[f"{v:.0%} ({p})" for v, p in zip(df_c["Confianca"], df_c["Pot_Label"])],
                    textposition="outside",
                ))
                fig.add_hline(y=C.LIMIAR_CONFIANCA, line_dash="dash", line_color="#64748b",
                              annotation_text=f"Limiar ({C.LIMIAR_CONFIANCA:.0%})")
                plotly_layout(fig, height=340,
                              title=dict(text="Confiança do modelo T2 por SEV", font=dict(size=13)),
                              yaxis=dict(title="Confiança", range=[0, 1.12], tickformat=".0%"),
                              xaxis=dict(title=None))
            else:
                df_c["Pot_lbl"] = df_c["Potencial"].astype(str).str.lower().map({
                    "alto": "Alto", "medio": "Médio", "baixo": "Baixo"
                }).fillna("Outro")
                fig = px.histogram(
                    df_c, x="Confianca", color="Pot_lbl", nbins=20,
                    barmode="stack",
                    color_discrete_map={"Alto": COR["alto"], "Médio": COR["medio"], "Baixo": COR["baixo"]},
                )
                fig.add_vline(x=C.LIMIAR_CONFIANCA, line_dash="dash", line_color="#0d2137",
                              annotation_text=f"Limiar {C.LIMIAR_CONFIANCA:.0%}")
                plotly_layout(fig, height=340,
                              title=dict(text="Histograma de confiança T2 (conjunto filtrado)", font=dict(size=13)),
                              xaxis=dict(title="Confiança", tickformat=".0%", range=[0.3, 1.02]),
                              yaxis=dict(title="N.º de SEVs"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sem dados de confiança.")

    st.markdown("---")
    section("Resumo das SEVs seleccionadas", "table_chart", "1 linha por sondagem")
    if not f.empty:
        cols_res = ["SEV_ID", "Origem", "Fonte_Simulacao", "Potencial", "Potencial_Observado",
                    "Acerto_Potencial", "Confianca", "N9_estabilidade", "Tipo_Aquifero",
                    "Qualidade_Agua", "Nivel_Freatico_m", "Espessura_Aquifero_m",
                    "Topo_Argila_m", "Topo_Substrato_m", "AB2_max_m", "Fit_RMS_Percent", "Dentro_do_dominio"]
        cols_ex = [c for c in cols_res if c in f.columns]
        st.dataframe(f[cols_ex].round(2), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Modelos: Classificação + Regressão (com ilustrações reais)
# ═══════════════════════════════════════════════════════════════════════════════
with aba2:
    nomes_pt = {
        "accuracy": "Exactidão", "f1_macro": "F1 (macro)",
        "kappa": "Kappa de Cohen", "precisao_macro": "Precisão (macro)",
        "recall_macro": "Recall (macro)", "mcc": "MCC", "auc_ovr_macro": "AUC (macro)",
        "MAE_m": "MAE (m)", "R2": "R²", "within_3m": "±3 m (%)", "erro_grave": "Erro grave",
    }

    def _nome_modelo(m: str) -> str:
        return (
            m.replace("T2_", "").replace("T1_", "").replace("T5_", "").replace("T4_", "")
             .replace("T3a_", "").replace("T3b_", "").replace("T3c_", "")
             .replace("T3d_", "").replace("T3e_", "")
             .replace("_ctx0", " (ctx0)").replace("_ctx1", " (ctx1)")
             .replace("direto_", "Directo — ").replace("duas_etapas", "Duas Etapas")
             .replace("media_simples", "Média Simples").replace("baseline", "Linha de Base")
             .replace("rf", "Random Forest").replace("xgb", "XGBoost")
             .replace("svm", "SVM").replace("svr", "SVR")
        )

    if metricas.empty:
        st.info("Ficheiro de métricas não encontrado. Execute `python run_all.py` primeiro.")
    else:
        _cap_mod = (
            "Métricas avaliadas no conjunto de teste fora da amostra (300 sondagens v2 + 120 calibradas, sem fugas de treino) e comparação entre algoritmos."
            if FONTE_DADOS == "sintetico"
            else "Métricas calculadas sobre o conjunto de teste (300 sondagens v2; as SEVs reais não possuem furos de validação) + aplicação ao campo."
        )
        st.caption(_cap_mod)

        # Carregar avaliações comparativas em cache
        cls_reais_df, reg_reais_df, _ = analisar_modelos_nas_sevs_reais(FONTE_DADOS)
        reg_test_dict = analisar_regressao_no_teste()
        loso_df = ler_loso_resultados()

        # ══════════════════════════════════════════════════════════════════════
        # SECÇÃO A — ANÁLISE DE CLASSIFICAÇÃO
        # ══════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
             margin:12px 0 18px;display:flex;align-items:center;gap:10px">
          <span class="material-symbols-rounded" style="font-size:22px;color:#5eb8ff">model_training</span>
          <div>
            <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Secção 1 — Análise de Modelos de Classificação</div>
            <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">
              Tarefas T1 (Camada), T2 (Potencial), T5 (Tipo de Aquífero) &mdash; desempenho no teste, matrizes de confusão, calibração e aplicação às SEVs reais
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Melhor modelo por tarefa ──────────────────────────────────────────
        section("Melhor modelo por tarefa de classificação", "workspace_premium",
                "selecção baseada em F1 (macro) e Exactidão no conjunto de teste")

        tarefas_class = [
            ("T2_potencial",     "T2 — Potencial aquífero (3 classes)",  "#1a6fb4"),
            ("T1_camada",        "T1 — Tipo de camada (7 classes)",       "#7c3aed"),
            ("T5_tipo_aquifero", "T5 — Tipo de aquífero (6 classes)",     "#0d7366"),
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
            dif_str = f"Vantagem: +{(best['f1_macro'] - segundo['f1_macro']):.3f} F1 sobre o 2.º ({segundo['nome']})" if segundo is not None else ""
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
                    &nbsp;·&nbsp; Exactidão = <strong>{best['accuracy']:.1%}</strong>
                    &nbsp;·&nbsp; Kappa = <strong>{best.get('kappa', float('nan')):.3f}</strong>
                  </div>
                  <div style="font-size:0.72rem;color:#64748b;margin-top:3px">{dif_str}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ── Comparação visual T2 + Radar ─────────────────────────────────────
        section("Comparação comparativa — Potencial aquífero (T2)", "leaderboard",
                "Random Forest vs. XGBoost vs. SVM")

        t2 = metricas[metricas["tarefa"] == "T2_potencial"].copy()
        t2["Modelo_full"] = t2["modelo"].apply(_nome_modelo)
        t2["Modelo"] = t2["Modelo_full"].str.replace(r"\s*\(ctx\d+\)", "", regex=True)

        # Manter uma linha por algoritmo (ctx0) para o gráfico principal
        t2_ctx0 = t2[t2["modelo"].str.contains("ctx0")].copy()
        if t2_ctx0.empty:
            t2_ctx0 = t2.copy()

        col_bar, col_radar = st.columns([3, 2])
        with col_bar:
            cols_b = [c for c in ["accuracy", "f1_macro", "kappa"] if c in t2_ctx0.columns]
            melt = t2_ctx0.melt(id_vars="Modelo", value_vars=cols_b)
            melt["Métrica"] = melt["variable"].map(nomes_pt)
            melt["Valor"]   = melt["value"].fillna(0)
            fig = px.bar(melt, x="Métrica", y="Valor", color="Modelo",
                         barmode="group", text_auto=".3f", color_discrete_map=COR_MODELOS)
            fig.update_traces(textposition="outside", textfont_size=11, marker_line_width=0)
            plotly_layout(fig, height=380, yaxis=dict(range=[0, 1.15], title=None),
                          xaxis=dict(title=None), legend_title="Modelo",
                          title=dict(text="Desempenho por métrica — T2 (Random Forest vence)", font=dict(size=13)))
            st.plotly_chart(fig, use_container_width=True)

        with col_radar:
            radar_cols = [c for c in ["accuracy", "f1_macro", "kappa"] if c in t2_ctx0.columns]
            fig = go.Figure()
            for _, row in t2_ctx0.iterrows():
                nome = row["Modelo"]
                vals = [float(row.get(c, 0) or 0) for c in radar_cols]
                vals.append(vals[0])
                cats = [nomes_pt.get(c, c) for c in radar_cols] + [nomes_pt.get(radar_cols[0], radar_cols[0])]
                fig.add_trace(go.Scatterpolar(
                    r=vals, theta=cats, fill="toself", name=nome,
                    line=dict(color=COR_MODELOS.get(nome, "#888"), width=2.5), opacity=0.75,
                ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9)),
                           bgcolor="rgba(0,0,0,0)"),
                font=dict(family="Inter, sans-serif", size=11, color="#334155"),
                height=380, margin=dict(t=50, b=30, l=55, r=55),
                title=dict(text="Perfil multidimensional T2", font=dict(size=13)),
                legend=dict(orientation="h", y=-0.18),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Ilustração 1: Matrizes de Confusão Reais ─────────────────────────
        st.markdown("---")
        section("Ilustração 1 — Matrizes de confusão reais (conjunto de teste)", "grid_on",
                "comprovação classe-a-classe onde os modelos acertam e confundem")

        if cms:
            col_cm_sel, col_cm_info = st.columns([2, 3])
            cm_key = col_cm_sel.selectbox("Seleccionar matriz de confusão real", list(cms.keys()), key="cm_sel_key")
            cm_df = cms[cm_key].copy()
            cm_df.index   = [str(i).replace("_", " ").capitalize() for i in cm_df.index]
            cm_df.columns = [str(c).replace("_", " ").capitalize() for c in cm_df.columns]

            total_cm = int(cm_df.values.sum())
            acertos_cm = int(np.trace(cm_df.values)) if cm_df.shape[0] == cm_df.shape[1] else 0
            acc_cm = acertos_cm / total_cm if total_cm > 0 else 0
            erro_grave_html = ""
            if "T2" in cm_key and "Alto" in cm_df.index and "Baixo" in cm_df.columns and total_cm > 0:
                eg = (cm_df.loc["Alto", "Baixo"] + cm_df.loc["Baixo", "Alto"]) / total_cm
                erro_grave_html = f" Erro grave (Alto confundido com Baixo e vice-versa): <strong>{eg:.1%}</strong>."
            col_cm_info.markdown(f"""
            <div class="info-box">
              <span class="material-symbols-rounded">fact_check</span>
              <div>
                <strong>Evidência empírica ({cm_key}):</strong><br>
                Total de amostras avaliadas no teste: <strong>{total_cm}</strong> &nbsp;·&nbsp;
                Acertos na diagonal principal: <strong>{acertos_cm} ({acc_cm:.1%})</strong>.{erro_grave_html}
              </div>
            </div>""", unsafe_allow_html=True)

            col_cm_abs, col_cm_pct = st.columns(2)
            with col_cm_abs:
                fig_cm = px.imshow(
                    cm_df, text_auto=True,
                    color_continuous_scale=[[0, "#f8fafc"], [0.45, "#60a5fa"], [1, "#0d2137"]],
                    labels=dict(x="Classe prevista", y="Classe real", color="N.º"),
                )
                plotly_layout(fig_cm, height=380,
                              title=dict(text="Contagem absoluta (amostras de teste)", font=dict(size=13)))
                st.plotly_chart(fig_cm, use_container_width=True)
            with col_cm_pct:
                cm_norm = cm_df.div(cm_df.sum(axis=1).replace(0, 1), axis=0) * 100
                fig_cmp = px.imshow(
                    cm_norm.round(1), text_auto=".1f",
                    color_continuous_scale=[[0, "#f8fafc"], [0.5, "#34d399"], [1, "#065f46"]],
                    labels=dict(x="Classe prevista", y="Classe real", color="% Recall"),
                )
                plotly_layout(fig_cmp, height=380,
                              title=dict(text="Normalizada por classe real (% Recall)", font=dict(size=13)))
                st.plotly_chart(fig_cmp, use_container_width=True)
        else:
            st.info("Matrizes de confusão não encontradas.")

        # ── Ilustração 2: Fiabilidade Empírica + Calibração (Brier/ECE) ──────
        st.markdown("---")
        section("Ilustração 2 — Fiabilidade real da confiança e calibração (Brier / ECE)", "verified",
                "comprovação de que maior confiança prevista corresponde a maior exactidão")

        col_cal1, col_cal2 = st.columns(2)
        with col_cal1:
            if not pontos.empty and "SEV_no_teste" in pontos.columns:
                pts_te = pontos[pontos["SEV_no_teste"] == 1].copy()
                if not pts_te.empty:
                    pts_te["Acertou"] = (pts_te["real_potencial"] == pts_te["pred_potencial"]).astype(int)
                    bins = [0.0, 0.55, 0.65, 0.75, 0.85, 1.01]
                    labels_b = ["< 55% (incerto)", "55–65%", "65–75%", "75–85%", "≥ 85%"]
                    pts_te["Faixa"] = pd.cut(pts_te["confianca_potencial"], bins=bins, labels=labels_b, right=False)
                    calib_emp = pts_te.groupby("Faixa", observed=False).agg(
                        Exactidao=("Acertou", "mean"),
                        N=("Acertou", "count"),
                    ).reset_index()
                    calib_emp = calib_emp[calib_emp["N"] > 0]
                    fig_rel = go.Figure(go.Bar(
                        x=calib_emp["Faixa"].astype(str),
                        y=calib_emp["Exactidao"],
                        marker_color=["#ef4444" if "<" in str(x) else "#1a6fb4" for x in calib_emp["Faixa"]],
                        text=[f"{e:.0%}<br>(n={n})" for e, n in zip(calib_emp["Exactidao"], calib_emp["N"])],
                        textposition="outside",
                    ))
                    plotly_layout(fig_rel, height=370,
                                  title=dict(text="Exactidão real por faixa de confiança (teste T2, n=300)", font=dict(size=13)),
                                  yaxis=dict(title="Taxa de acerto real", range=[0, 1.15], tickformat=".0%"),
                                  xaxis=dict(title="Confiança prevista pelo modelo"))
                    st.plotly_chart(fig_rel, use_container_width=True)
            else:
                st.info("Dados de previsões de teste indisponíveis.")

        with col_cal2:
            if not brier_ece.empty:
                be_df = brier_ece.copy()
                be_df["Estado"] = be_df["modelo"].apply(lambda x: "Calibrado (Isotónico)" if "_cal" in x else "Original (sem calib.)")
                be_df["Tarefa_lbl"] = be_df["tarefa"] + " — " + be_df["Estado"]
                fig_be = px.bar(
                    be_df, x="tarefa", y="ECE", color="Estado", barmode="group", text_auto=".4f",
                    color_discrete_map={"Original (sem calib.)": "#94A3B8", "Calibrado (Isotónico)": "#10B981"},
                )
                fig_be.update_traces(textposition="outside")
                plotly_layout(fig_be, height=370,
                              title=dict(text="Erro de Calibração (ECE) antes vs. após calibração", font=dict(size=13)),
                              yaxis=dict(title="ECE (menor = melhor)", range=[0, max(be_df["ECE"].max() * 1.25, 0.1)]),
                              xaxis=dict(title="Tarefa"))
                st.plotly_chart(fig_be, use_container_width=True)
            else:
                st.info("Dados Brier/ECE não encontrados.")

        # ── Ilustração 3: Importância por Permutação + Validação LOSO ─────────
        st.markdown("---")
        section("Ilustração 3 — Variáveis físicas determinantes e generalização (LOSO)", "analytics",
                "importância por permutação no teste (± std) e desempenho fora do domínio")

        col_perm, col_loso = st.columns(2)
        with col_perm:
            if not imp.empty:
                t_imp = st.radio("Tarefa para importância", ["T2", "T1"], horizontal=True, key="imp_task_rad")
                sub_imp = imp[imp["tarefa"] == t_imp].copy()
                perm_sub = sub_imp[sub_imp["modelo"].str.contains("perm", case=False, na=False)]
                if perm_sub.empty:
                    perm_sub = sub_imp
                top_imp = perm_sub.nlargest(12, "importancia")
                if not top_imp.empty:
                    has_std = "std" in top_imp.columns and top_imp["std"].notna().any()
                    fig_ip = px.bar(
                        top_imp,
                        x="importancia",
                        y="variavel",
                        error_x="std" if has_std else None,
                        orientation="h",
                        color_discrete_sequence=[COR_MODELOS["Random Forest"]],
                    )
                    fig_ip.update_yaxes(autorange="reversed")
                    plotly_layout(fig_ip, height=380,
                                  title=dict(text=f"Importância por permutação — {t_imp} Random Forest", font=dict(size=13)),
                                  xaxis_title="Queda de exactidão ao permutar (± std)", yaxis_title=None)
                    st.plotly_chart(fig_ip, use_container_width=True)
            else:
                st.info("Importância de variáveis indisponível.")

        with col_loso:
            if not loso_df.empty:
                mean_acc = float(loso_df["Accuracy"].mean())
                fig_ls = px.bar(
                    loso_df, x="Contexto", y="Accuracy", text_auto=".2f",
                    color="Accuracy",
                    color_continuous_scale=[[0, "#ef4444"], [0.5, "#f59e0b"], [1, "#10b981"]],
                )
                fig_ls.add_hline(y=mean_acc, line_dash="dash", line_color="#0d2137",
                                 annotation_text=f"Média LOSO: {mean_acc:.3f}")
                fig_ls.update_traces(textposition="outside")
                plotly_layout(fig_ls, height=420,
                              title=dict(text="Validação LOSO — Exactidão por contexto geológico retido", font=dict(size=13)),
                              yaxis=dict(title="Exactidão", range=[0, 1.12]),
                              xaxis=dict(title=None, tickangle=-30),
                              coloraxis_showscale=False)
                st.plotly_chart(fig_ls, use_container_width=True)
            else:
                st.info("Dados de validação LOSO não disponíveis.")

        # ── Ilustração 4: Comparação RF vs XGBoost vs SVM ─────────────────────
        st.markdown("---")
        _il4_tit = (
            "Ilustração 4 — Comparação directa entre RF, XGBoost e SVM (amostra de teste)"
            if FONTE_DADOS == "sintetico"
            else "Ilustração 4 — Aplicação directa às SEVs reais de campo (Cabo Ledo)"
        )
        _il4_sub = (
            "algoritmos base v2 (RF, XGBoost e SVM) numa amostra de teste v2 + calibrado; o painel usa modelos finais v2+calibrado"
            if FONTE_DADOS == "sintetico"
            else "algoritmos base v2 (RF, XGBoost e SVM) em SEV01, SEV02 e SEV04; o painel usa modelos finais v2+calibrado"
        )
        section(_il4_tit, "science", _il4_sub)

        if not cls_reais_df.empty:
            col_cr1, col_cr2 = st.columns([3, 2])
            with col_cr1:
                fig_cr = px.bar(
                    cls_reais_df,
                    x="SEV_ID",
                    y="Confiança T2",
                    color="Modelo",
                    barmode="group",
                    text=[f"{p} ({c:.0%})" for p, c in zip(cls_reais_df["Potencial (T2)"], cls_reais_df["Confiança T2"])],
                    color_discrete_map=COR_MODELOS,
                )
                fig_cr.update_traces(textposition="outside", textfont_size=10)
                plotly_layout(fig_cr, height=340,
                              title=dict(text="Previsão de potencial (T2) e confiança por modelo base", font=dict(size=13)),
                              yaxis=dict(title="Confiança", range=[0, 1.18], tickformat=".0%"),
                              xaxis=dict(title=None))
                st.plotly_chart(fig_cr, use_container_width=True)
            with col_cr2:
                st.markdown("**Tabela comparativa por modelo**")
                st.dataframe(cls_reais_df, use_container_width=True, hide_index=True, height=300)

        # ── T1 e T5 comparativos + Tabela completa de Classificação ───────────
        st.markdown("---")
        col_t1, col_t5 = st.columns(2)
        with col_t1:
            section("T1 — Tipo de camada", "layers")
            t1 = metricas[metricas["tarefa"] == "T1_camada"].copy()
            if not t1.empty:
                t1["Modelo"] = t1["modelo"].apply(_nome_modelo)
                t1_best = t1.loc[t1["f1_macro"].idxmax()]
                fig = px.bar(t1, x="Modelo", y=["accuracy", "f1_macro"], barmode="group",
                             text_auto=".3f", color_discrete_sequence=["#7c3aed", "#a78bfa"])
                fig.update_yaxes(range=[0, 1.15], title="Valor")
                plotly_layout(fig, height=320, xaxis_title=None,
                              title=dict(text=f"Métricas T1 ({t1_best['Modelo']} com F1={t1_best['f1_macro']:.3f})", font=dict(size=12)))
                st.plotly_chart(fig, use_container_width=True)
        with col_t5:
            section("T5 — Tipo de aquífero", "water_drop")
            t5 = metricas[metricas["tarefa"] == "T5_tipo_aquifero"].copy()
            if not t5.empty:
                t5["Modelo"] = t5["modelo"].apply(_nome_modelo)
                t5_best = t5.loc[t5["f1_macro"].idxmax()]
                fig = px.bar(t5, x="Modelo", y=["accuracy", "f1_macro"], barmode="group",
                             text_auto=".3f", color_discrete_sequence=["#0d7366", "#2dd4bf"])
                fig.update_yaxes(range=[0, 1.15], title="Valor")
                plotly_layout(fig, height=320, xaxis_title=None,
                              title=dict(text=f"Métricas T5 ({t5_best['Modelo']} com F1={t5_best['f1_macro']:.3f})", font=dict(size=12)))
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Tabela completa de métricas — Classificação (T1 · T2 · T5)**")
        cls_tab = metricas[metricas["tarefa"].isin(["T1_camada", "T2_potencial", "T5_tipo_aquifero"])].copy()
        cls_tab["Modelo"] = cls_tab["modelo"].apply(_nome_modelo)
        cols_cls_show = ["tarefa", "Modelo"] + [c for c in ["accuracy", "f1_macro", "kappa", "erro_grave", "features"] if c in cls_tab.columns]
        st.dataframe(cls_tab[cols_cls_show].rename(columns={"tarefa": "Tarefa", "features": "Variáveis", **nomes_pt}).round(4),
                     use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════
        # SECÇÃO B — ANÁLISE DE REGRESSÃO
        # ══════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
             margin:12px 0 18px;display:flex;align-items:center;gap:10px">
          <span class="material-symbols-rounded" style="font-size:22px;color:#34d399">trending_down</span>
          <div>
            <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Secção 2 — Análise de Modelos de Regressão</div>
            <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">
              Tarefas T3a–e (Profundidades) &amp; T4 (Salinidade) &mdash; dispersão Real vs. Previsto, resíduos e estimativas nas SEVs reais
            </div>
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
                ("T3a_profundidade",          "T3a — Topo aquífero",     "#1a6fb4"),
                ("T3b_Nível freático",        "T3b — Nível freático",    "#0d7366"),
                ("T3c_Espessura do aquífero", "T3c — Espessura",         "#7c3aed"),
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
                bl = df_t[df_t["Modelo_limpo"].str.contains("Linha de Base|Média Simples", na=False)]
                ganho = f"Ganho vs base: -{bl['MAE_m'].iloc[0] - best['MAE_m']:.1f} m" if not bl.empty else ""
                r2_str = f"R² = {best['R2']:.3f}" if pd.notna(best.get("R2")) else ""
                with cols_rw[ci]:
                    st.markdown(f"""
                    <div style="border:1.5px solid {cor};border-radius:8px;padding:12px 14px;background:#fff">
                      <div style="font-size:0.65rem;font-weight:700;text-transform:uppercase;
                           letter-spacing:0.07em;color:{cor};margin-bottom:5px">
                        {icon("workspace_premium", 13, cor)}{nome_t}
                      </div>
                      <div style="font-size:0.95rem;font-weight:700;color:#0f172a">
                        {best['Modelo_limpo'].upper()}
                      </div>
                      <div style="font-size:0.76rem;color:#475569;margin-top:3px">
                        MAE = <strong>{best['MAE_m']:.2f} m</strong>
                        {f"&nbsp;·&nbsp;{r2_str}" if r2_str else ""}
                      </div>
                      <div style="font-size:0.7rem;color:#64748b;margin-top:2px">{ganho}</div>
                    </div>""", unsafe_allow_html=True)

            # T4 card resumo
            t4_reg = metricas[metricas["tarefa"] == "T4_salinidade"].copy()
            if not t4_reg.empty:
                t4_best = t4_reg.loc[t4_reg["R2"].idxmax()]
                t4_log_txt = ""
                if not t4_classes.empty and "modelo" in t4_classes.columns:
                    row_t4c = t4_classes[t4_classes["modelo"] == t4_best["modelo"]]
                    if row_t4c.empty:
                        row_t4c = t4_classes.iloc[[0]]
                    r_c = row_t4c.iloc[0]
                    t4_log_txt = (
                        f"; em escala log10: MAE = {float(r_c['MAE_log10_SDT']):.4f} "
                        f"com {float(r_c['accuracy_classe_agua']):.1%} de acerto nas classes Doce / Salobra / Salgada"
                    )
                t4_svm = t4_reg[t4_reg["modelo"] == "T4_svm"]
                svm_txt = f" SVM falhou gravemente na regressão linear de SDT (R² = {float(t4_svm.iloc[0]['R2']):.4f})." if not t4_svm.empty else ""
                st.markdown(f"""
                <div class="info-box" style="margin-top:10px">
                  <span class="material-symbols-rounded">water</span>
                  <div>
                    <strong>T4 — Salinidade da água (SDT mg/L):</strong> Melhor modelo é <strong>{_nome_modelo(t4_best['modelo'])}</strong>
                    (R² = <strong>{t4_best['R2']:.4f}</strong>, MAE = <strong>{t4_best['MAE_SDT']:.0f} mg/L</strong>{t4_log_txt}).{svm_txt}
                  </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("---")

            # ── Gráficos de comparação agregados (MAE, R², ±3m) ───────────────
            section("Comparação global — MAE, R² e precisão ±3 m", "bar_chart",
                    "XGBoost vs. Random Forest vs. SVM vs. Duas Etapas")

            tarefa_map = {
                "T3a_profundidade": "T3a Topo aquífero",
                "T3b_Nível freático": "T3b Nível freático",
                "T3c_Espessura do aquífero": "T3c Espessura",
                "T3d_Topo da argila": "T3d Argila",
                "T3e_Topo do substrato": "T3e Substrato",
            }
            df_reg_plot = met_reg[~met_reg["Modelo_limpo"].str.contains("Linha de Base|Média Simples", na=False)].copy()
            df_reg_plot["Tarefa_curta"] = df_reg_plot["tarefa"].map(tarefa_map).fillna(df_reg_plot["tarefa"])
            df_reg_plot["Modelo_plot"] = df_reg_plot["Modelo_limpo"].str.replace(r"Directo — ", "", regex=True)

            col_mae, col_r2 = st.columns(2)
            with col_mae:
                fig_mae = px.bar(df_reg_plot, x="Tarefa_curta", y="MAE_m", color="Modelo_plot",
                                 barmode="group", text_auto=".1f", color_discrete_map=COR_MODELOS)
                fig_mae.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
                plotly_layout(fig_mae, height=370, yaxis=dict(title="MAE (m) — menor é melhor"),
                              xaxis=dict(title=None), legend_title="Modelo",
                              title=dict(text="Erro Médio Absoluto (MAE)", font=dict(size=13)))
                st.plotly_chart(fig_mae, use_container_width=True)

            with col_r2:
                df_r2 = df_reg_plot.dropna(subset=["R2"])
                fig_r2 = px.bar(df_r2, x="Tarefa_curta", y="R2", color="Modelo_plot",
                                barmode="group", text_auto=".3f", color_discrete_map=COR_MODELOS)
                fig_r2.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
                plotly_layout(fig_r2, height=370, yaxis=dict(title="R² — maior é melhor", range=[0, 1.15]),
                              xaxis=dict(title=None), legend_title="Modelo",
                              title=dict(text="Coeficiente de Determinação (R²)", font=dict(size=13)))
                st.plotly_chart(fig_r2, use_container_width=True)

            # ── Ilustração Real 1 & 2: Dispersão Real vs Previsto + Resíduos ───
            st.markdown("---")
            section("Ilustrações reais — Dispersão Real vs. Previsto e Análise de Resíduos", "scatter_plot",
                    "calculado directamente sobre as sondagens reais do conjunto de teste com os modelos treinados")

            if reg_test_dict:
                reg_task_sel = st.selectbox(
                    "Seleccionar tarefa de regressão para inspeccionar pontos reais vs. previstos",
                    list(reg_test_dict.keys()),
                    key="reg_proof_task",
                )
                pack = reg_test_dict[reg_task_sel]
                df_pts = pack["df"].copy()
                df_pts["Erro"] = df_pts["Previsto"] - df_pts["Real"]
                tol = pack["banda_tol"]
                unid = pack["unidade"]

                # Estatísticas comprovadas por modelo
                stats_rows = []
                for mod, grp in df_pts.groupby("Modelo"):
                    mae_v = mean_absolute_error(grp["Real"], grp["Previsto"])
                    r2_v = r2_score(grp["Real"], grp["Previsto"])
                    w_tol = np.mean(np.abs(grp["Erro"]) <= tol)
                    bias_v = np.mean(grp["Erro"])
                    stats_rows.append({
                        "Modelo": mod, "N teste": len(grp),
                        f"MAE ({unid})": round(mae_v, 3),
                        "R²": round(r2_v, 4),
                        f"% dentro de ±{tol} {unid}": f"{w_tol:.1%}",
                        f"Viés médio ({unid})": round(bias_v, 3),
                    })
                st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

                col_sc, col_res = st.columns([3, 2])
                with col_sc:
                    mn = float(min(df_pts["Real"].min(), df_pts["Previsto"].min()))
                    mx = float(max(df_pts["Real"].max(), df_pts["Previsto"].max()))
                    pad = (mx - mn) * 0.05
                    lim_lo, lim_hi = mn - pad, mx + pad

                    fig_sc = px.scatter(
                        df_pts, x="Real", y="Previsto", color="Modelo",
                        color_discrete_map=COR_MODELOS, opacity=0.62,
                        hover_data=["SEV_ID"],
                    )
                    fig_sc.update_traces(marker=dict(size=6))
                    # Banda ±tol e diagonal ideal y=x
                    xs_line = np.array([lim_lo, lim_hi])
                    fig_sc.add_trace(go.Scatter(
                        x=np.concatenate([xs_line, xs_line[::-1]]),
                        y=np.concatenate([xs_line + tol, (xs_line - tol)[::-1]]),
                        fill="toself", fillcolor="rgba(26,138,92,0.12)",
                        line=dict(color="rgba(26,138,92,0)"),
                        name=f"Faixa ±{tol} {unid}", showlegend=True, hoverinfo="skip",
                    ))
                    fig_sc.add_trace(go.Scatter(
                        x=[lim_lo, lim_hi], y=[lim_lo, lim_hi],
                        mode="lines", line=dict(color="#0d2137", width=1.8, dash="dash"),
                        name="Ideal (y = x)",
                    ))
                    plotly_layout(fig_sc, height=430,
                                  title=dict(text=f"Real vs. Previsto — {reg_task_sel}", font=dict(size=13)),
                                  xaxis_title=f"Valor real ({unid})",
                                  yaxis_title=f"Valor previsto ({unid})")
                    st.plotly_chart(fig_sc, use_container_width=True)

                with col_res:
                    fig_bx = px.box(
                        df_pts, x="Modelo", y="Erro", color="Modelo",
                        color_discrete_map=COR_MODELOS, points="outliers",
                    )
                    fig_bx.add_hline(y=0, line_color="#0d2137", line_width=1.5)
                    fig_bx.add_hline(y=tol, line_dash="dot", line_color="#1a8a5c",
                                     annotation_text=f"+{tol}")
                    fig_bx.add_hline(y=-tol, line_dash="dot", line_color="#1a8a5c",
                                     annotation_text=f"-{tol}")
                    plotly_layout(fig_bx, height=430, showlegend=False,
                                  title=dict(text=f"Distribuição dos erros (Previsto - Real)", font=dict(size=13)),
                                  xaxis_title=None, yaxis_title=f"Erro ({unid})")
                    st.plotly_chart(fig_bx, use_container_width=True)
            else:
                st.info("Conjunto de teste ou modelos não disponíveis para dispersão.")

            # ── Ilustração Reg: Profundidades previstas por algoritmo ───────────
            if not reg_reais_df.empty:
                st.markdown("---")
                _rg_sub = (
                    "XGBoost vs. Random Forest vs. SVM em SEVs de teste"
                    if FONTE_DADOS == "sintetico"
                    else "XGBoost vs. Random Forest vs. SVM em SEV01, SEV02 e SEV04"
                )
                section("Ilustração — Comparação de profundidades previstas por modelo", "straighten", _rg_sub)
                sev_reg_pick = st.selectbox("Seleccionar SEV", sorted(reg_reais_df["SEV_ID"].unique()), key="reg_real_sev_sel")
                sub_rr = reg_reais_df[reg_reais_df["SEV_ID"] == sev_reg_pick]
                fig_rr = px.bar(
                    sub_rr, x="Grandeza", y="Previsto (m)", color="Modelo",
                    barmode="group", text_auto=".1f", color_discrete_map=COR_MODELOS,
                )
                fig_rr.update_traces(textposition="outside", textfont_size=10)
                plotly_layout(fig_rr, height=360,
                              title=dict(text=f"Concordância de profundidades entre modelos — {sev_reg_pick}", font=dict(size=13)),
                              xaxis_title=None, yaxis_title="Profundidade / Espessura prevista (m)")
                st.plotly_chart(fig_rr, use_container_width=True)

            # ── Tabela completa de regressão ──────────────────────────────────
            st.markdown("**Tabela completa de métricas — Regressão (T3a–T3e · T4)**")
            reg_tab_all = metricas[metricas["tarefa"].str.startswith(("T3", "T4"))].copy()
            reg_tab_all["Modelo"] = reg_tab_all["modelo"].apply(_nome_modelo)
            cols_reg_show = ["tarefa", "Modelo", "MAE_m", "R2", "within_3m", "within_20pct", "MAE_SDT"]
            cols_exist_reg = [c for c in cols_reg_show if c in reg_tab_all.columns]
            reg_tab_all = reg_tab_all[cols_exist_reg].rename(columns={
                "tarefa": "Tarefa",
                "MAE_m": "MAE (m)", "R2": "R²", "within_3m": "±3 m (%)",
                "within_20pct": "±20% (%)", "MAE_SDT": "MAE SDT (mg/L)",
            })
            st.dataframe(reg_tab_all.round(3), use_container_width=True, hide_index=True)

        # ══════════════════════════════════════════════════════════════════════
        # SECÇÃO C — DADOS CALIBRADOS: Comparação v2 vs Calibrado vs v2+Calibrado
        # ══════════════════════════════════════════════════════════════════════
        st.markdown(f"""
        <div style="background:#0d2137;color:#f1f5f9;padding:14px 20px;border-radius:8px;
             margin:12px 0 18px;display:flex;align-items:center;gap:10px">
          <span class="material-symbols-rounded" style="font-size:22px;color:#f59e0b">compare_arrows</span>
          <div>
            <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em">Secção 3 — Impacto dos Dados Calibrados com as SEVs Reais</div>
            <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px">
              Comparação treino v2 (original) vs. calibrado (600 SEVs com geometria e ruído das reais) vs. v2+calibrado &mdash; domínio e desempenho
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        if not comp_cal.empty:
            st.markdown("""
            <div class="info-box">
              <span class="material-symbols-rounded">science</span>
              <div>
                <strong>O que são dados calibrados?</strong><br>
                600 SEVs simuladas que usam a <strong>geometria de abertura</strong> (AB/2, MN/2) das SEVs reais de campo, com
                ruído realista (5% gaussiano + desvios estáticos por MN + heterogeneidade lateral) e inversão <strong>livre por BIC</strong>
                (3-4 camadas → 5 camadas), como nas SEVs reais. Os rótulos são transferidos por sobreposição — <strong>nunca</strong>
                são dados de campo reais.
              </div>
            </div>""", unsafe_allow_html=True)

            # ── Tabela comparativa de desempenho ──
            section("Desempenho por conjunto de treino — 3 estratégias", "table_chart",
                    "Random Forest sem contexto geográfico")

            comp_cal_disp = comp_cal.copy()
            comp_cal_disp["Treino"] = comp_cal_disp["treino"].map({
                "v2": "Treino v2 (original)",
                "calibrado": "Treino calibrado (600 SEVs)",
                "v2+calibrado": "Treino v2 + calibrado (2100 SEVs)",
            })
            comp_cal_disp["Teste"] = comp_cal_disp["teste"].map({
                "teste_v2": "Teste v2 (300 sondagens)",
                "teste_calibrado": "Teste calibrado (120 sondagens)",
            })
            comp_cal_disp["Tarefa"] = comp_cal_disp["tarefa"].map({
                "T1_camada": "T1 — Tipo de camada",
                "T2_potencial": "T2 — Potencial aquífero",
            })
            st.dataframe(
                comp_cal_disp[["Tarefa", "Treino", "Teste", "accuracy", "f1_macro", "n_teste"]]
                .rename(columns={"accuracy": "Exactidão", "f1_macro": "F1 (macro)", "n_teste": "N teste"})
                .round(3),
                use_container_width=True, hide_index=True,
            )

            # ── Gráficos para T1 e T2 ──
            col_cal_t1, col_cal_t2 = st.columns(2)

            for ci, (col_c, tarefa_lbl, tarefa_id) in enumerate([
                (col_cal_t1, "T1 — Tipo de camada", "T1_camada"),
                (col_cal_t2, "T2 — Potencial aquífero", "T2_potencial"),
            ]):
                with col_c:
                    sub_c = comp_cal[comp_cal["tarefa"] == tarefa_id].copy()
                    if not sub_c.empty:
                        sub_c["label"] = sub_c["treino"] + " → " + sub_c["teste"]
                        fig_cal = px.bar(
                            sub_c, x="label", y="f1_macro", color="treino",
                            barmode="group", text_auto=".3f",
                            color_discrete_map={
                                "v2": "#3B82F6", "calibrado": "#F59E0B",
                                "v2+calibrado": "#10B981",
                            },
                        )
                        fig_cal.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
                        plotly_layout(fig_cal, height=360,
                                      title=dict(text=f"F1 (macro) por estratégia — {tarefa_lbl}", font=dict(size=12)),
                                      yaxis=dict(title="F1 (macro)", range=[0, 1.15]),
                                      xaxis=dict(title=None, tickangle=-20), showlegend=False)
                        st.plotly_chart(fig_cal, use_container_width=True)

            # ── Interpretação ──
            st.markdown("""
            <div class="info-box" style="margin-top:8px">
              <span class="material-symbols-rounded">lightbulb</span>
              <div>
                <strong>Interpretação:</strong> O treino v2 (original) vence no teste v2 (esperado — têm a mesma distribuição).
                O treino <strong>v2+calibrado</strong> preserva praticamente o mesmo desempenho no teste v2 e melhora
                de forma expressiva no teste calibrado (mais próximo das SEVs reais). O benchmark principal
                (<code>metricas.csv</code>) reporta <code>teste_v2</code> separadamente sem misturar amostras;
                para a inferência final nas SEVs reais (<code>modelos/v2cal/</code>), usam-se os modelos <strong>v2+calibrado</strong>.
              </div>
            </div>""", unsafe_allow_html=True)

        else:
            st.info("Execute `python docs/eval_calibrado.py` para gerar os dados de comparação calibrado vs. v2.")

        # ── Verificação de domínio: v2 vs calibrado ──
        if not dominio_cal.empty:
            st.markdown("---")
            section("Verificação de domínio — SEVs reais vs. simuladas", "radar",
                    "distância no espaço log10 ρa em AB/2 = 5, 20, 100, 300 m")

            col_dom_tbl, col_dom_bar = st.columns([2, 3])
            with col_dom_tbl:
                dominio_disp = dominio_cal.copy()
                dominio_disp = dominio_disp.rename(columns={
                    "dominio_v2_min_dist": "Distância mín. (v2)",
                    "dominio_cal_min_dist": "Distância mín. (calibrado)",
                    "dominio_v2_n_vizinhos_025": "Vizinhos < 0.25 (v2)",
                    "dominio_cal_n_vizinhos_025": "Vizinhos < 0.25 (calibrado)",
                })
                st.dataframe(
                    dominio_disp[["SEV_ID", "Distância mín. (v2)", "Distância mín. (calibrado)",
                                  "Vizinhos < 0.25 (v2)", "Vizinhos < 0.25 (calibrado)"]].round(3),
                    use_container_width=True, hide_index=True,
                )

            with col_dom_bar:
                dom_melt = dominio_cal.melt(
                    id_vars="SEV_ID",
                    value_vars=["dominio_v2_min_dist", "dominio_cal_min_dist"],
                )
                dom_melt["Conjunto"] = dom_melt["variable"].map({
                    "dominio_v2_min_dist": "v2 (original)",
                    "dominio_cal_min_dist": "Calibrado",
                })
                fig_dom = px.bar(
                    dom_melt, x="SEV_ID", y="value", color="Conjunto",
                    barmode="group", text_auto=".3f",
                    color_discrete_map={"v2 (original)": "#3B82F6", "Calibrado": "#F59E0B"},
                )
                fig_dom.update_traces(textposition="outside", marker_line_width=0)
                plotly_layout(fig_dom, height=340,
                              title=dict(text="Distância mínima ao vizinho simulado (menor = melhor)", font=dict(size=12)),
                              yaxis=dict(title="Distância euclidiana (log10 ρa)"),
                              xaxis=dict(title=None))
                st.plotly_chart(fig_dom, use_container_width=True)

            melhor_dom = dominio_cal.loc[dominio_cal["dominio_cal_min_dist"].idxmin()]
            reduz_sevs = dominio_cal[dominio_cal["dominio_cal_min_dist"] < dominio_cal["dominio_v2_min_dist"]]["SEV_ID"].tolist()
            reduz_txt = (
                f"O conjunto calibrado reduz a distância mínima em {', '.join(reduz_sevs)}"
                if reduz_sevs else "As distâncias mantêm-se comparáveis entre conjuntos"
            )
            dens_partes = [
                f"{r['SEV_ID']} ({int(r['dominio_v2_n_vizinhos_025'])}/{int(r['dominio_v2_n_total'])} → {int(r['dominio_cal_n_vizinhos_025'])}/{int(r['dominio_cal_n_total'])})"
                for _, r in dominio_cal.iterrows()
            ]
            st.markdown(f"""
            <div class="info-box">
              <span class="material-symbols-rounded">verified</span>
              <div>
                {reduz_txt}. A <strong>{melhor_dom['SEV_ID']}</strong> apresenta a menor distância no conjunto calibrado
                (<strong>{float(melhor_dom['dominio_cal_min_dist']):.3f}</strong>), e a densidade relativa de vizinhos próximos
                (&lt; 0,25) aumenta em todas as SEVs reais: {'; '.join(dens_partes)}.
              </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Análise (Ficha da SEV seleccionada)
# ═══════════════════════════════════════════════════════════════════════════════
with aba3:
    _tit_a3 = "Ficha técnica e análise por SEV" if FONTE_DADOS == "sintetico" else "Análise detalhada por SEV real"
    section(_tit_a3, "search_check", "seleccione uma sondagem")

    if f.empty:
        st.info("Sem SEVs disponíveis. Ajuste os filtros.")
    else:
        sev_lista = sorted(f["SEV_ID"].unique().tolist())
        default_sev = f_sevs[0] if f_sevs else sev_lista[0]
        sev_sel = st.selectbox("Seleccionar SEV", sev_lista,
                               index=sev_lista.index(default_sev) if default_sev in sev_lista else 0,
                               key="analise_sev")

        row = f[f["SEV_ID"] == sev_sel].iloc[0]

        pot = str(row.get("Potencial", "—")).lower()
        badge_cls = f"badge-{pot}" if pot in ("alto", "medio", "baixo") else "badge-real"
        badge_txt = SEM_PALAVRA.get(pot, pot.upper())
        sem_ico   = SEMAFORO.get(pot, "?")
        cor_pot   = COR.get(pot, "#64748b")

        origem_r = str(row.get("Origem", "simulado" if FONTE_DADOS == "sintetico" else "real_campo")).lower().strip()
        if origem_r == "carregada":
            orig_badge = '<span class="badge-carregada">CARREGADA</span>'
        elif origem_r == "simulado":
            fsim = str(row.get("Fonte_Simulacao", "")).strip()
            orig_badge = f'<span class="badge-sim">SIMULADO{f" ({fsim})" if fsim else ""}</span>'
        else:
            orig_badge = '<span class="badge-real">CAMPO REAL</span>'

        # Selo de estabilidade da previsão (N9)
        n9_raw = row.get("N9_estabilidade", "—")
        n9_txt = str(n9_raw).strip() if pd.notna(n9_raw) and str(n9_raw).strip() else "—"
        n9_cons = row.get("N9_consenso_T2", np.nan)
        n9_cons_str = ""
        if pd.notna(n9_cons):
            cons_s = str(n9_cons).strip()
            if cons_s and cons_s not in ("—", "nan", "None"):
                n9_cons_str = f" ({cons_s})" if "/" in cons_s else f" ({int(float(cons_s))}/3)"
        n9_low = n9_txt.lower()
        if "estavel" in n9_low or "estável" in n9_low or n9_low == "alta":
            n9_badge = f'<span class="badge-estavel">N9: {n9_txt}{n9_cons_str}</span>'
        elif "sensivel" in n9_low or "sensível" in n9_low or "moderada" in n9_low or "baixa" in n9_low:
            n9_badge = f'<span class="badge-sensivel">N9: {n9_txt}{n9_cons_str}</span>'
        elif n9_txt not in ("—", "nan"):
            n9_badge = f'<span class="badge-real">N9: {n9_txt}{n9_cons_str}</span>'
        else:
            n9_badge = ""

        obs_raw = row.get("Potencial_Observado")
        obs_str = ""
        if pd.notna(obs_raw) and str(obs_raw).strip() in ("baixo", "medio", "alto"):
            obs_low = str(obs_raw).strip().lower()
            obs_cor = COR.get(obs_low, "#475569")
            ac_flag = obs_low == pot
            obs_str = (
                f' · Observado (simulador): <strong style="color:{obs_cor}">{SEM_PALAVRA.get(obs_low, obs_low.upper())}</strong> '
                f'({"✔ Acertou" if ac_flag else "✖ Diverge"})'
            )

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
            {orig_badge}
            {n9_badge}
          </div>
          {f'<div style="font-size:0.82rem;color:#475569;margin-bottom:6px">Classe conhecida no simulador{obs_str}</div>' if obs_str else ''}
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:8px">
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Potencial previsto</div>
              <div style="font-size:1.1rem;font-weight:700;color:{cor_pot}">{badge_txt}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Confiança</div>
              <div style="font-size:1.1rem;font-weight:700;color:#0f172a">{conf_str}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Tipo de aquífero</div>
              <div style="font-size:1rem;font-weight:600;color:#0f172a">{tipo_aq}</div></div>
            <div><div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;font-weight:600">Qualidade da água</div>
              <div style="font-size:1rem;font-weight:600;color:#0f172a">{qual_ag}</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if dom_ok == 0:
            st.warning("Fora do domínio de treino: as previsões podem ter incerteza elevada para este perfil.", icon=":material/warning:")
        if (FONTE_DADOS != "sintetico" or MOSTRAR_AVISO_DADOS) and origem_r == "real_campo":
            st.info("SEV real de campo com inversão 1D preliminar, sem validação por furos — resultados orientativos.", icon=":material/science:")

        st.markdown("---")

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            section("Curva de resistividade aparente", "show_chart")
            cur_sev = curvas_reais[curvas_reais["SEV_ID"] == sev_sel].copy() if not curvas_reais.empty else pd.DataFrame()
            if not cur_sev.empty and "AB_2_m" in cur_sev.columns:
                qc_series = cur_sev["QC"] if "QC" in cur_sev.columns else pd.Series("ok", index=cur_sev.index)
                cur_ok = cur_sev[qc_series == "ok"].sort_values("AB_2_m")
                cur_bad = cur_sev[qc_series != "ok"]
                fig_cur = go.Figure()
                if not cur_ok.empty:
                    med = cur_ok.groupby("AB_2_m")["Apparent_Resistivity_Ohm_m"].median().reset_index()
                    fig_cur.add_trace(go.Scatter(
                        x=cur_ok["AB_2_m"], y=cur_ok["Apparent_Resistivity_Ohm_m"],
                        mode="markers", name="Medições QC OK",
                        marker=dict(color="#1a6fb4", size=7, opacity=0.65),
                    ))
                    fig_cur.add_trace(go.Scatter(
                        x=med["AB_2_m"], y=med["Apparent_Resistivity_Ohm_m"],
                        mode="lines", name="Mediana por AB/2",
                        line=dict(color="#0d2137", width=2),
                    ))
                if not cur_bad.empty:
                    fig_cur.add_trace(go.Scatter(
                        x=cur_bad["AB_2_m"], y=cur_bad["Apparent_Resistivity_Ohm_m"],
                        mode="markers", name="Excluídos QC",
                        marker=dict(color="#c0392b", symbol="x", size=9),
                    ))
                fig_cur.update_xaxes(type="log", title="AB/2 (m)")
                fig_cur.update_yaxes(type="log", title="Resistividade aparente ρa (Ω·m)")
                plotly_layout(fig_cur, height=340,
                              title=dict(text=f"Curva Schlumberger — {sev_sel}", font=dict(size=13)))
                st.plotly_chart(fig_cur, use_container_width=True)
            else:
                st.info("Curvas não encontradas para esta SEV.")

        with col_p2:
            section("Profundidades e dados técnicos", "straighten")
            profs_pairs = [
                ("Nível freático (m)",     row.get("Nivel_Freatico_m"),     row.get("Nivel_Freatico_Obs_m")),
                ("Espessura aquífero (m)", row.get("Espessura_Aquifero_m"), row.get("Espessura_Aquifero_Obs_m")),
                ("Topo argila (m)",        row.get("Topo_Argila_m"),        row.get("Topo_Argila_Obs_m")),
                ("Topo substrato (m)",     row.get("Topo_Substrato_m"),     row.get("Topo_Substrato_Obs_m")),
            ]
            rows_pr = []
            for nome_g, v_p, v_o in profs_pairs:
                if pd.notna(v_p):
                    rows_pr.append({"Grandeza": nome_g, "Série": "Previsto", "Valor (m)": float(v_p)})
                if pd.notna(v_o):
                    rows_pr.append({"Grandeza": nome_g, "Série": "Observado (simulador)", "Valor (m)": float(v_o)})
            if rows_pr:
                df_profs = pd.DataFrame(rows_pr)
                tem_obs_pr = (df_profs["Série"] == "Observado (simulador)").any()
                fig = px.bar(
                    df_profs, x="Valor (m)", y="Grandeza",
                    color="Série" if tem_obs_pr else None,
                    barmode="group", orientation="h", text_auto=".1f",
                    color_discrete_map={"Previsto": "#1a6fb4", "Observado (simulador)": "#10b981"},
                    color_discrete_sequence=["#1a6fb4"],
                )
                fig.update_yaxes(autorange="reversed")
                plotly_layout(fig, height=240, xaxis_title="Metros (m)", yaxis_title=None)
                st.plotly_chart(fig, use_container_width=True)

            lat_val = f"{row['Latitude']:.5f}" if pd.notna(row.get("Latitude")) else "Pendente"
            lon_val = f"{row['Longitude']:.5f}" if pd.notna(row.get("Longitude")) else "Pendente"
            infos = {
                "SEV_ID": sev_sel,
                "Origem": origem_r,
                "Estabilidade (N9)": n9_txt + n9_cons_str,
                "AB/2 máximo (m)": f"{row['AB2_max_m']:.1f}" if pd.notna(row.get("AB2_max_m")) else "—",
                "Erro ajuste RMS (%)": f"{float(rms_v):.1f}%" if rms_v is not None and not pd.isna(rms_v) and float(rms_v) > 0 else "—",
                "Verificação domínio": "Dentro do domínio" if dom_ok else "Fora do domínio",
                "Latitude / Longitude": f"{lat_val} / {lon_val}",
            }
            st.dataframe(pd.DataFrame({"Parâmetro": list(infos.keys()), "Valor": list(infos.values())}),
                         use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Perfis geoeléctricos e litologia (Previsto vs. Classe observada)
# ═══════════════════════════════════════════════════════════════════════════════
with aba4:
    section("Perfis geoeléctricos e litologia (T1)", "layers",
            "resistividade verdadeira vs. profundidade — previsão ao lado da classe observada")

    _, _, t1_cam_reais = analisar_modelos_nas_sevs_reais(FONTE_DADOS)

    sev_perf_lista = sorted(f["SEV_ID"].unique().tolist()) if not f.empty else []
    if not sev_perf_lista:
        st.info("Sem SEVs seleccionadas.")
    else:
        def_perf = f_sevs[0] if f_sevs and f_sevs[0] in sev_perf_lista else sev_perf_lista[0]
        sev_perf = st.selectbox("Seleccionar SEV para perfil", sev_perf_lista,
                                index=sev_perf_lista.index(def_perf), key="perf_sev")

        # Resumo global da SEV seleccionada (Previsto vs Observado)
        row_p = f[f["SEV_ID"] == sev_perf].iloc[0]
        pot_p = str(row_p.get("Potencial", "—")).upper()
        obs_p_raw = row_p.get("Potencial_Observado")
        obs_p_str = str(obs_p_raw).upper() if pd.notna(obs_p_raw) else "—"
        tipo_p = str(row_p.get("Tipo_Aquifero", "—"))
        tipo_o_raw = row_p.get("Tipo_Aquifero_Observado")
        tipo_o_str = str(tipo_o_raw) if pd.notna(tipo_o_raw) else "—"
        c_pf1, c_pf2, c_pf3, c_pf4 = st.columns(4)
        c_pf1.metric("Potencial previsto (T2)", pot_p)
        c_pf2.metric("Classe observada (T2)", obs_p_str, help="valor conhecido no simulador")
        c_pf3.metric("Tipo aquífero previsto", tipo_p)
        c_pf4.metric("Tipo observado (simulador)", tipo_o_str, help="valor conhecido no simulador")

        col_geo, col_lit = st.columns(2)

        with col_geo:
            section("Modelo geoeléctrico 1D em profundidade", "show_chart")
            df_inv = inv5_reais[inv5_reais["SEV_ID"] == sev_perf].sort_values("Layer_Index") if not inv5_reais.empty else pd.DataFrame()
            if not df_inv.empty:
                fig = go.Figure()
                xs_step, ys_step = [], []
                for _, lr in df_inv.iterrows():
                    rho = float(lr.get("True_Resistivity_Ohm_m", 1))
                    top = float(lr.get("Layer_Top_Depth_m", 0))
                    bot_raw = lr.get("Layer_Bottom_Depth_m")
                    bot = float(bot_raw) if pd.notna(bot_raw) else top + 30.0
                    xs_step.extend([rho, rho])
                    ys_step.extend([top, bot])

                    fig.add_shape(
                        type="rect", x0=0.5, x1=rho, y0=top, y1=bot,
                        line=dict(color="#1a6fb4", width=1.2),
                        fillcolor=f"rgba(26,111,180,{min(0.85, max(0.15, np.log10(max(rho,1))/3.0))})",
                    )
                    fig.add_annotation(
                        x=max(rho * 0.55, 1.5), y=(top + bot) / 2,
                        text=f"C{int(lr['Layer_Index'])}: {rho:.1f} Ω·m",
                        showarrow=False, font=dict(size=10, color="#0f172a"),
                        bgcolor="rgba(255,255,255,0.8)",
                    )

                fig.add_trace(go.Scatter(x=xs_step, y=ys_step, mode="lines",
                                         line=dict(color="#0d2137", width=2.5), name="Modelo 5 camadas"))
                fig.update_xaxes(type="log", title="Resistividade verdadeira ρ (Ω·m)")
                fig.update_yaxes(autorange="reversed", title="Profundidade (m)")
                plotly_layout(fig, height=440, showlegend=False,
                              title=dict(text=f"Perfil geoeléctrico 1D — {sev_perf}", font=dict(size=13)))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"Perfil em 5 camadas não encontrado para {sev_perf}.")

        with col_lit:
            section("Camadas: Previsão (T1) vs. Classe observada", "table_rows", "valor conhecido no simulador")
            if not df_inv.empty:
                cols_inv_keep = [c for c in ["Layer_Index", "True_Resistivity_Ohm_m",
                                             "Layer_Top_Depth_m", "Layer_Bottom_Depth_m", "RMS_ajuste_pct"] if c in df_inv.columns]
                df_cam = df_inv[cols_inv_keep].copy()

                if not cam_reais_prev.empty and sev_perf in cam_reais_prev["SEV_ID"].values:
                    c_sub = cam_reais_prev[cam_reais_prev["SEV_ID"] == sev_perf].copy()
                    c_sub["Classe_Prevista"] = c_sub["pred_T1_Layer_Class"].apply(
                        lambda cls_raw: C.NOMES_CLASSES_PT.get(str(cls_raw), str(cls_raw))
                    )
                    if "y_Layer_Class" in c_sub.columns:
                        c_sub["Classe observada"] = c_sub["y_Layer_Class"].apply(
                            lambda cls_raw: C.NOMES_CLASSES_PT.get(str(cls_raw), str(cls_raw)) if pd.notna(cls_raw) else "—"
                        )
                    if "Acerto_Camada" in c_sub.columns:
                        c_sub["Acerto"] = c_sub["Acerto_Camada"].apply(
                            lambda v: ("✔" if int(v) == 1 else "✖") if pd.notna(v) else "—"
                        )
                    c_sub = c_sub.rename(columns={
                        "Layer_Index": "Camada",
                        "conf_T1": "Confianca_T1",
                        "AHP_Potencial_Camada": "Potencial_AHP",
                    })
                    cols_m = [c for c in ["Camada", "Classe_Prevista", "Classe observada", "Acerto", "Confianca_T1", "Potencial_AHP"] if c in c_sub.columns]
                    df_cam = df_cam.merge(c_sub[cols_m], left_on="Layer_Index", right_on="Camada", how="left").drop(columns=["Camada"], errors="ignore")
                elif not t1_cam_reais.empty and sev_perf in t1_cam_reais["SEV_ID"].values:
                    t1_sub = t1_cam_reais[t1_cam_reais["SEV_ID"] == sev_perf][["Camada", "Classe_Prevista", "Confianca_T1"]]
                    df_cam = df_cam.merge(t1_sub, left_on="Layer_Index", right_on="Camada", how="left").drop(columns=["Camada"], errors="ignore")
                else:
                    try:
                        from src.features import construir_features_reais
                        from src.potencial_ahp import pipeline_hibrido_ahp
                        df_cf, _ = construir_features_reais(df_inv, None, excluir_parciais=False)
                        mp_t1 = C.DIR_MODELOS / "T1_rf_ctx0.joblib"
                        if mp_t1.exists() and (C.DIR_MODELOS / "label_encoders.joblib").exists() and not df_cf.empty:
                            with open(C.VARIAVEIS_JSON, encoding="utf-8") as fp_v:
                                fc1 = json.load(fp_v)["camadas_base"]
                            les_l = joblib.load(C.DIR_MODELOS / "label_encoders.joblib")
                            m_t1 = joblib.load(mp_t1)
                            Xc = df_cf[fc1].values
                            p_cam = les_l["camada"].inverse_transform(m_t1.predict(Xc))
                            pr_cam = np.max(m_t1.predict_proba(Xc), axis=1)
                            df_cam["Classe_Prevista"] = [C.NOMES_CLASSES_PT.get(str(c), str(c)) for c in p_cam]
                            df_cam["Confianca_T1"] = np.round(pr_cam, 3)
                    except Exception:
                        pass

                df_cam = df_cam.rename(columns={
                    "Layer_Index": "Camada",
                    "True_Resistivity_Ohm_m": "ρ (Ω·m)",
                    "Layer_Top_Depth_m": "Topo (m)",
                    "Layer_Bottom_Depth_m": "Base (m)",
                    "RMS_ajuste_pct": "RMS (%)",
                    "Classe_Prevista": "Litologia prevista (T1)",
                    "Confianca_T1": "Conf. T1",
                    "Potencial_AHP": "Potencial camada (AHP)",
                })
                st.dataframe(df_cam.round(2), use_container_width=True, hide_index=True)
                if "Classe observada" in df_cam.columns:
                    st.caption("Nota: 'Classe observada' corresponde ao valor conhecido no simulador.")

            # Inversão preliminar BIC original (apenas modo real/ambos)
            if not inv_prelim.empty and sev_perf in inv_prelim["SEV_ID"].values:
                st.markdown("**Inversão preliminar BIC (antes da divisão em 5 camadas)**")
                df_pr = inv_prelim[inv_prelim["SEV_ID"] == sev_perf][[
                    "Layer_Index", "True_Resistivity_Ohm_m",
                    "Layer_Top_Depth_m", "Layer_Bottom_Depth_m", "Nota",
                ]].rename(columns={
                    "Layer_Index": "Camada",
                    "True_Resistivity_Ohm_m": "ρ (Ω·m)",
                    "Layer_Top_Depth_m": "Topo (m)",
                    "Layer_Bottom_Depth_m": "Base (m)",
                })
                st.dataframe(df_pr.round(1), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Profundidade
# ═══════════════════════════════════════════════════════════════════════════════
with aba5:
    section("Profundidades hidrogeológicas", "straighten",
            "nível freático, espessura do aquífero, topo de argila e substrato")

    if f.empty:
        st.info("Sem SEVs seleccionadas.")
    else:
        cols_prof = ["SEV_ID", "Origem", "Potencial", "Nivel_Freatico_m",
                     "Espessura_Aquifero_m", "Topo_Argila_m", "Topo_Substrato_m"]
        cols_exist = [c for c in cols_prof if c in f.columns]
        df_pplot = f[cols_exist].copy()
        if "Origem" not in df_pplot.columns:
            df_pplot["Origem"] = "simulado" if FONTE_DADOS == "sintetico" else "real_campo"

        p_vars = [c for c in ["Nivel_Freatico_m", "Espessura_Aquifero_m", "Topo_Argila_m", "Topo_Substrato_m"] if c in df_pplot.columns]
        if p_vars:
            nome_map = {
                "Nivel_Freatico_m": "Nível freático (m)",
                "Espessura_Aquifero_m": "Espessura aquífero (m)",
                "Topo_Argila_m": "Topo argila (m)",
                "Topo_Substrato_m": "Topo substrato (m)",
            }
            if len(df_pplot) == 1 and "Nivel_Freatico_Obs_m" in f.columns and pd.notna(f["Nivel_Freatico_Obs_m"].iloc[0]):
                r0 = f.iloc[0]
                comp_rows = []
                for pcol, ocol in [
                    ("Nivel_Freatico_m", "Nivel_Freatico_Obs_m"),
                    ("Espessura_Aquifero_m", "Espessura_Aquifero_Obs_m"),
                    ("Topo_Argila_m", "Topo_Argila_Obs_m"),
                    ("Topo_Substrato_m", "Topo_Substrato_Obs_m"),
                ]:
                    if pd.notna(r0.get(pcol)):
                        comp_rows.append({"Grandeza": nome_map[pcol], "Série": "Previsto", "Valor (m)": float(r0[pcol])})
                    if pd.notna(r0.get(ocol)):
                        comp_rows.append({"Grandeza": nome_map[pcol], "Série": "Observado (simulador)", "Valor (m)": float(r0[ocol])})
                fig_pr = px.bar(pd.DataFrame(comp_rows), x="Grandeza", y="Valor (m)", color="Série",
                                barmode="group", text_auto=".1f",
                                color_discrete_map={"Previsto": "#1a6fb4", "Observado (simulador)": "#10b981"})
                fig_pr.update_traces(textposition="outside")
                plotly_layout(fig_pr, height=380,
                              title=dict(text=f"Previsto vs. Observado (simulador) — {r0['SEV_ID']}", font=dict(size=13)),
                              yaxis_title="Metros (m)", xaxis_title=None)
                st.plotly_chart(fig_pr, use_container_width=True)
            elif len(df_pplot) <= 20:
                melt_p = df_pplot.melt(id_vars="SEV_ID", value_vars=p_vars)
                melt_p["Grandeza"] = melt_p["variable"].map(nome_map)
                fig_pr = px.bar(
                    melt_p.dropna(subset=["value"]),
                    x="SEV_ID", y="value", color="Grandeza", barmode="group", text_auto=".1f",
                    color_discrete_sequence=["#1a6fb4", "#10b981", "#f59e0b", "#64748b"],
                )
                fig_pr.update_traces(textposition="outside")
                plotly_layout(fig_pr, height=390,
                              title=dict(text="Comparação de profundidades e espessura previstas", font=dict(size=13)),
                              yaxis_title="Metros (m)", xaxis_title=None)
                st.plotly_chart(fig_pr, use_container_width=True)
            else:
                melt_p = df_pplot.melt(id_vars="SEV_ID", value_vars=p_vars)
                melt_p["Grandeza"] = melt_p["variable"].map(nome_map)
                fig_pr = px.box(
                    melt_p.dropna(subset=["value"]),
                    x="Grandeza", y="value", color="Grandeza",
                    color_discrete_sequence=["#1a6fb4", "#10b981", "#f59e0b", "#64748b"],
                )
                plotly_layout(fig_pr, height=380, showlegend=False,
                              title=dict(text=f"Distribuição das profundidades previstas ({len(df_pplot)} SEVs)", font=dict(size=13)),
                              yaxis_title="Metros (m)", xaxis_title=None)
                st.plotly_chart(fig_pr, use_container_width=True)

        st.markdown("---")
        df_prof_tab = df_pplot.rename(columns={
            "Nivel_Freatico_m": "Nível Freático (m)",
            "Espessura_Aquifero_m": "Espessura Aquífero (m)",
            "Topo_Argila_m": "Topo Argila (m)",
            "Topo_Substrato_m": "Topo Substrato (m)",
        })
        st.dataframe(df_prof_tab.round(1), use_container_width=True, hide_index=True)
        st.download_button(
            "Descarregar profundidades (CSV)",
            df_prof_tab.to_csv(index=False).encode("utf-8"),
            "profundidades_sevs.csv",
            "text/csv",
            icon=":material/download:",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Dados (Base de dados + Upload + Rastreabilidade Origem)
# ═══════════════════════════════════════════════════════════════════════════════
with aba6:
    _tit_a6 = "Base de dados — Sondagens (SEVs)" if FONTE_DADOS == "sintetico" else "Base de dados — SEVs reais de campo"
    section(_tit_a6, "database", "Cabo Ledo, Angola")

    if f.empty:
        st.info("Sem SEVs disponíveis.")
    else:
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("SEVs seleccionadas", len(f))
        col_s2.metric("Com posição definida", int(f["Latitude"].notna().sum()) if "Latitude" in f.columns else 0)
        conf_m = f["Confianca"].mean() if "Confianca" in f.columns and f["Confianca"].notna().any() else None
        col_s3.metric("Confiança média", f"{conf_m:.0%}" if conf_m is not None else "—")
        col_s4.metric("Dentro do domínio", int((f["Dentro_do_dominio"] == 1).sum()) if "Dentro_do_dominio" in f.columns else 0)

        st.markdown("---")

        f_d = f.copy()
        if "Origem" not in f_d.columns:
            f_d["Origem"] = "simulado" if FONTE_DADOS == "sintetico" else "real_campo"

        cols_all = ["SEV_ID", "Origem", "Fonte_Simulacao", "Estado",
                    "Potencial", "Potencial_Observado", "Acerto_Potencial",
                    "Tipo_Aquifero", "Qualidade_Agua",
                    "Confianca", "N9_estabilidade", "Dentro_do_dominio", "Dentro_da_Area_Estudo",
                    "Latitude", "Longitude", "Cota_m", "Azimute_graus",
                    "Sistema_Referencia", "Origem_GPS",
                    "Nivel_Freatico_m", "Espessura_Aquifero_m", "Topo_Argila_m",
                    "Topo_Substrato_m", "AB2_max_m", "Fit_RMS_Percent"]
        cols_exist_all = [c for c in cols_all if c in f_d.columns]
        st.dataframe(f_d[cols_exist_all].round(4), use_container_width=True, hide_index=True)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                "Descarregar tabela filtrada (CSV)",
                f_d[cols_exist_all].to_csv(index=False).encode("utf-8"),
                "sevs_filtradas.csv",
                "text/csv",
                icon=":material/table_view:",
            )
        with col_d2:
            buf_data = io.BytesIO()
            with pd.ExcelWriter(buf_data, engine="openpyxl") as w:
                f_d[cols_exist_all].to_excel(w, sheet_name="SEVs", index=False)
                if not inv5_reais.empty:
                    inv5_reais[inv5_reais["SEV_ID"].isin(f_d["SEV_ID"])].to_excel(w, sheet_name="Camadas_5L", index=False)
                if not metricas.empty:
                    metricas.to_excel(w, sheet_name="Métricas", index=False)
            st.download_button(
                "Descarregar Excel completo",
                buf_data.getvalue(),
                "dados_cabo_ledo.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/description:",
            )

    # Controlo de qualidade (QC) das curvas seleccionadas
    if not curvas_reais.empty and not f.empty:
        cur_f = curvas_reais[curvas_reais["SEV_ID"].isin(f["SEV_ID"])]
        if not cur_f.empty:
            st.markdown("---")
            section("Registos de curvas e controlo de qualidade (QC)", "fact_check")
            qc_col = cur_f["QC"] if "QC" in cur_f.columns else pd.Series("ok", index=cur_f.index)
            qc_summary = cur_f.assign(QC=qc_col).groupby(["SEV_ID", "QC"]).size().unstack(fill_value=0)
            st.dataframe(qc_summary.head(100), use_container_width=True)

    # SEVs sem GPS — só administrador grava
    reais_sem_gps = (
        f[f["Latitude"].isna() | f["Longitude"].isna()]
        if not f.empty and "Latitude" in f.columns else pd.DataFrame()
    )
    if not reais_sem_gps.empty:
        st.markdown("---")
        section("SEVs sem coordenadas GPS (pendentes)", "location_off")
        st.warning(f"{len(reais_sem_gps)} SEV(s) com posição GPS pendente.")
        if _is_admin():
            sev_gps_d = st.selectbox("SEV", reais_sem_gps["SEV_ID"].tolist(), key="dados_gps_sev")
            pos_d = _render_campos_posicao("dados_pend", -9.65, 13.233, 0.0, 90.0, permite_pendente=False)
            if st.button("Guardar coordenadas", icon=":material/save:", key="dados_save_gps"):
                if not pos_d["val"]["ok"]:
                    st.error(pos_d["val"]["erro"])
                else:
                    v = pos_d["val"]
                    res_dg = _store.actualizar_gps(sev_gps_d, {
                        "lat": v["lat"], "lon": v["lon"],
                        "easting": pos_d.get("easting"), "northing": pos_d.get("northing"),
                        "cota": v["cota_m"], "azimute": v["azimute_graus"],
                        "sistema_ref": pos_d["sistema"], "origem_gps": "medido_gps",
                    })
                    if res_dg.get("ok"):
                        st.cache_data.clear()
                        st.success(f"Coordenadas actualizadas para {sev_gps_d}.")
                        st.rerun()
        else:
            st.caption("Inicie sessão como administrador para adicionar coordenadas.")

    # Upload section em Dados (pré-visualização aberta a todos; gravação exclusiva de administrador)
    st.markdown("---")
    section("Carregar nova SEV", "upload_file",
            "pré-visualização livre; gravação na base exclusiva do administrador (.stg, .csv, .xlsx) · sem retreino")

    if arq_upload is not None:
        conteudo = arq_upload.getvalue()
        if len(conteudo) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Ficheiro demasiado grande (máx. {MAX_UPLOAD_MB} MB).")
        elif arq_upload.name.lower().endswith((".exe", ".bat", ".ps1", ".sh", ".py", ".zip")):
            st.error("Formato não permitido.")
        else:
            dup = _store.verificar_duplicado(conteudo)
            if dup:
                st.warning(f"Este ficheiro já foi carregado (duplicado por SHA-256 de {dup}).")
            else:
                with st.expander("Preencher metadados e posição da sondagem", expanded=True):
                    c_m1, c_m2 = st.columns(2)
                    nome_sev  = c_m1.text_input("Nome da SEV (ex: SEV05 ou exemplo_1)",
                                                value=arq_upload.name.rsplit(".", 1)[0])
                    data_sev  = c_m2.date_input("Data da aquisição")
                    pos_up = _render_campos_posicao("upload_pos", -9.65, 13.233, 0.0, 90.0, permite_pendente=True)
                    notas_sev = st.text_area("Notas", placeholder="Condições, operador…", height=70)

                fora_area_flag = False
                if pos_up["val"]["ok"] and not pos_up["pendente"] and area_info.get("aneis_area"):
                    dentro_up = ponto_na_area(pos_up["val"]["lat"], pos_up["val"]["lon"], area_info)
                    if dentro_up == 0:
                        fora_area_flag = True
                        st.warning("**fora da área de estudo: resultado fora do domínio geográfico do projecto.**", icon=":material/wrong_location:")

                col_prev2, col_save2 = st.columns(2)
                with col_prev2:
                    if st.button("Pré-visualizar inversão", icon=":material/visibility:", use_container_width=True):
                        with st.spinner("A processar QC e inversão 1D…"):
                            try:
                                from src.ler_sev_reais import processar_ficheiro_upload
                                s_clean = ArmazenamentoDisco._sanear_nome(nome_sev) if nome_sev else "NOVA"
                                if FONTE_DADOS == "sintetico":
                                    sev_id = s_clean
                                else:
                                    sev_id = s_clean if s_clean.upper().startswith("REAL_") else f"REAL_{s_clean}"
                                res = processar_ficheiro_upload(conteudo, arq_upload.name, sev_id)
                                st.session_state["upload_preview"] = res
                                st.session_state["upload_sev_id"]  = sev_id
                                if res.get("erro"):
                                    st.error(f"Erro: {res['erro']}")
                                elif res.get("parcial"):
                                    st.warning(f"SEV incompleta (parcial): {res.get('n_registos', 0)} registos válidos. Sem inversão nem previsão.")
                                    for av in res.get("avisos", []):
                                        st.warning(av)
                                else:
                                    st.success(f"Processado: {res.get('n_registos', 0)} registos · RMS = {res.get('rms', 0):.1f}%")
                                    if FONTE_DADOS != "sintetico" or MOSTRAR_AVISO_DADOS:
                                        for av in res.get("avisos", []):
                                            st.warning(av)
                                    try:
                                        from src.previsao import prever_sev_formulario
                                        prev_up = prever_sev_formulario(res["inversao"])
                                        if not prev_up.get("erro"):
                                            c_u1, c_u2, c_u3 = st.columns(3)
                                            c_u1.metric("Potencial previsto (T2)", str(prev_up.get("potencial", "—")).upper(),
                                                        f"Confiança {prev_up.get('confianca', 0):.0%}")
                                            c_u2.metric("Tipo de aquífero (T5)", str(prev_up.get("tipo_aquifero", "—")))
                                            p_m = prev_up.get("profundidade_m")
                                            c_u3.metric("Topo aquífero (T3a)", f"{p_m:.1f} m" if p_m is not None else "—")
                                            if prev_up.get("aviso_dominio"):
                                                st.warning(prev_up["aviso_dominio"])
                                    except Exception:
                                        pass
                                    st.dataframe(res["inversao"], use_container_width=True)
                            except Exception as e:
                                st.error(f"Erro: {e}")

                with col_save2:
                    confirm_out = False
                    if _is_admin() and fora_area_flag:
                        confirm_out = st.checkbox("Confirmar gravação fora da área de estudo (administrador)", key="chk_fora_area")
                    if st.button(
                        "Guardar na base de dados",
                        icon=":material/save:",
                        use_container_width=True,
                        disabled=not _is_admin(),
                        help="Apenas administradores podem gravar na base partilhada." if not _is_admin() else None,
                    ):
                        preview = st.session_state.get("upload_preview")
                        if not pos_up["val"]["ok"]:
                            st.error(pos_up["val"]["erro"])
                        elif preview is None or preview.get("erro"):
                            st.warning("Faça a pré-visualização sem erros primeiro.")
                        else:
                            with st.spinner("A guardar…"):
                                gps_payload = None
                                if not pos_up["pendente"]:
                                    v = pos_up["val"]
                                    gps_payload = {
                                        "lat": v["lat"],
                                        "lon": v["lon"],
                                        "easting": pos_up.get("easting"),
                                        "northing": pos_up.get("northing"),
                                        "cota": v["cota_m"],
                                        "azimute": v["azimute_graus"],
                                        "sistema_ref": pos_up["sistema"],
                                        "origem_gps": "medido_gps",
                                    }
                                sev_id = st.session_state.get("upload_sev_id", "NOVA_SEV")
                                estado_up = "parcial" if preview.get("parcial") else "inversao_preliminar"
                                orig_up = "carregada" if FONTE_DADOS == "sintetico" else "real_campo"
                                res_save = _store.guardar_sev_nova(
                                    sev_id=sev_id,
                                    curvas_df=preview.get("curvas", pd.DataFrame()),
                                    inversao_df=preview.get("inversao", pd.DataFrame()),
                                    gps=gps_payload,
                                    metadados={
                                        "nome": nome_sev,
                                        "data": str(data_sev),
                                        "cota_m": pos_up["val"]["cota_m"],
                                        "azimute_graus": pos_up["val"]["azimute_graus"],
                                        "notas": notas_sev,
                                        "origem_arquivo": arq_upload.name,
                                    },
                                    conteudo_bytes=conteudo,
                                    estado=estado_up,
                                    confirmar_fora_area=confirm_out,
                                    origem=orig_up,
                                )
                                if res_save["ok"]:
                                    st.success(f"SEV '{sev_id}' guardada na base de dados (Origem={orig_up}, sem retreino).")
                                    st.cache_data.clear()
                                    st.rerun()
                                else:
                                    st.error(res_save.get("erro", "Erro desconhecido."))
    else:
        st.info("Carregue um ficheiro (.stg, .csv, .xlsx) na barra lateral para pré-visualizar e adicionar uma nova SEV.")

    # Painel administrativo: gestão da área GeoJSON, histórico e remoção de SEVs adicionadas
    if _is_admin():
        st.markdown("---")
        section("Painel administrativo — Área de estudo e histórico", "admin_panel_settings")
        col_ad1, col_ad2 = st.columns(2)
        with col_ad1:
            arq_area = st.file_uploader("Substituir polígono da área (.geojson, .kml, .shp)", type=["geojson", "json", "kml", "shp"], key="up_area_admin")
            if arq_area is not None and st.button("Actualizar area_estudo.geojson", key="btn_up_area"):
                try:
                    raw_b = arq_area.getvalue()
                    nm_a = arq_area.name.lower()
                    if nm_a.endswith(".kml"):
                        gj_new = converter_kml_para_geojson(raw_b, origem="digitalizado")
                    elif nm_a.endswith(".shp"):
                        gj_new = converter_shp_para_geojson(raw_b, origem="digitalizado")
                    else:
                        gj_new = json.loads(raw_b.decode("utf-8"))
                    ArmazenamentoDisco._escrever_atomico(ROOT / "data" / "real" / "area_estudo.geojson", json.dumps(gj_new, ensure_ascii=False, indent=2))
                    st.cache_data.clear()
                    st.success("Área de estudo actualizada em data/real/area_estudo.geojson.")
                    st.rerun()
                except Exception as exc_a:
                    st.error(f"Erro ao converter polígono: {exc_a}")

        with col_ad2:
            if not reg_reais.empty and "SEV_ID" in reg_reais.columns:
                sevs_added = reg_reais["SEV_ID"].dropna().tolist()
                if sevs_added:
                    sev_del = st.selectbox("Remover SEV adicionada", sevs_added, key="admin_del_sev")
                    if st.button("Apagar SEV seleccionada", icon=":material/delete:", key="btn_admin_del"):
                        res_d = _store.apagar_sev(sev_del)
                        if res_d.get("ok"):
                            st.cache_data.clear()
                            st.success(f"SEV {sev_del} removida.")
                            st.rerun()

    if not hist_reais.empty:
        st.markdown("---")
        section("Histórico de alterações (sev_historico.csv)", "history")
        st.dataframe(hist_reais.tail(25), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — Sobre (documentação metodológica em texto corrido)
# ═══════════════════════════════════════════════════════════════════════════════
with aba7:
    section("Metodologia e documentação técnica", "info")

    st.markdown("""
### Contextualização e Objectivo
Este sistema apoia a prospecção hidrogeológica em **Cabo Ledo (Angola)** através da interpretação automática de Sondagens Eléctricas Verticais (SEVs) com arranjo Schlumberger. O objectivo é estimar, a partir da curva de resistividade aparente e do correspondente perfil geoeléctrico 1D em 5 camadas, a litologia de cada camada (**T1**), o potencial aquífero global da sondagem (**T2**), o tipo de aquífero (**T5**), as profundidades hidrogeológicas de interesse (**T3a–e**) e a mineralização indicativa da água em SDT (**T4**), reduzindo o risco de perfuração improdutiva.

### Simulação com Física e Calibração com SEVs Reais
Como não existem furos de sondagem com descrição litológica e condutividade da água em número suficiente para treino supervisionado directo (estão disponíveis apenas 4 ficheiros `.stg` reais de campo adquiridos com equipamento SuperSting em dois locais, sem verdade de furo), construiu-se um simulador hidrogeofísico baseado na modelagem directa exacta de Schlumberger com eléctrodos MN finitos (transformada de Hankel). O conjunto de referência base (**v2**) compreende 1 500 SEVs sintéticas representativas dos principais contextos sedimentares e hidrogeológicos locais.

A partir da análise das 3 SEVs reais completas medidas em campo (`SEV01`, `SEV02` e `SEV04`), gerou-se um segundo conjunto calibrado de 600 SEVs (**v3 calibrado**) que reproduz a geometria exacta de abertura (`AB/2`, `MN/2`), ruído de medição realista (5 % gaussiano e desvios estáticos por espaçamento MN) e heterogeneidade lateral, seguido de inversão 1D livre controlada pelo critério BIC (3–4 camadas expandidas de forma compatível para 5 camadas). Modelos treinados apenas na simulação original **v2** caem de cerca de 90 % para aproximadamente 55 % ao avaliar perfis com esta geometria e ruído calibrados; a integração **v2 + calibrado** (2 100 sondagens totais) recupera a robustez mantendo o desempenho no conjunto v2.

### Protocolo de Treino, Avaliação e Estabilidade (N9)
Os dados simulados (1 500 **v2** + 600 **calibradas**) são particionados por `SEV_ID` com `GroupShuffleSplit(test_size=0.20, random_state=42)` de forma independente em cada fonte, reservando **1 680 SEVs** para treino e **420 SEVs fora da amostra** (300 v2 + 120 calibradas) exclusivamente para avaliação e visualização neste painel, garantindo ausência de fuga de dados. As entradas dos modelos operacionais (`modelos/v2cal/`) restringem-se às grandezas físicas geoeléctricas sem coordenadas geográficas (`ctx0`). Cada previsão inclui verificação de distância no espaço log-espectral (`Dentro_do_dominio`) e o ensaio de sensibilidade **N9**, que perturba as resistividades e profundidades dentro da incerteza típica de equivalência 1D para classificar o prognóstico como **Estável** ou **Sensível**.

### Modelos Avaliados
| Tarefa | Alvo Preditivo | Principais Algoritmos |
|---|---|---|
| **T1** | Classificação litológica por camada (7 classes) | Random Forest, XGBoost, SVM |
| **T2** | Potencial aquífero global (Baixo / Médio / Alto) | Random Forest, XGBoost, SVM |
| **T5** | Tipo de aquífero (Livre, Semiconfinado, Confinado, etc.) | XGBoost, Random Forest, SVM |
| **T3a–e** | Profundidades (topo do aquífero, nível freático, espessura, argila, substrato) | XGBoost, Random Forest, Duas Etapas |
| **T4** | Qualidade indicativa e SDT (mg/L) | Random Forest, XGBoost, SVM |
| **T6** | Potencial por camada e transmissividade indicativa | Random Forest + AHP híbrido |

### Carregamento de Novas Curvas, Exportação e Limitações
Na barra lateral e no separador **Dados**, é possível pré-visualizar novos ficheiros (`.stg`, `.csv` e `.xlsx`) com controlo de qualidade automático (limites de 5 MB e 500 registos) e inversão 1D Schlumberger multi-início. Os utilizadores autenticados como administrador podem gravar novas SEVs na base (registadas com `Origem = carregada`, com detecção de duplicados por hash SHA-256), sem desencadear retreino automático dos modelos. As exportações em CSV, Excel e projecto Power BI (`.pbip`) preservam a selecção activa e a coluna `Origem`, acompanhadas por mapas cartográficos em memória (PNG e PDF).

Permanece uma limitação física inerente ao método eléctrico DC: **camadas de argila condutora e areias saturadas com água salobra ou salgada exibem baixas resistividades semelhantes** (equivalência geoeléctrica). Esta ambiguidade, bem como a calibração absoluta em profundidade e mineralização, só pode ser reduzida mediante calibração futura com perfurações de sondagem, perfilagem geofísica e análises hidroquímicas medidas in situ.

---
*Documentação técnica do sistema Cabo Ledo — Modelagem Hidrogeológica de Aquíferos (v3.4).*
    """)
