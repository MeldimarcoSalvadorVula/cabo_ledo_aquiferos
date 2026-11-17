"""
Interface web (Streamlit) do projecto Cabo Ledo — Aquíferos.
Dashboard profissional: mapa interactivo, indicadores (KPIs), comparação de modelos,
análise de variáveis e exportação de dados.

Executar:  streamlit run app_streamlit.py
           (ou duplo clique em EXECUTAR_APP.bat)

Lê os ficheiros gerados por:  python run_all.py --parceiro
"""
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["PIPELINE_MODO"] = "relativas"

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import config as C

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cabo Ledo — Potencial Aquífero",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>💧</text></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ───────────────────────────────────────────────────────────────────
COR = {"baixo": "#c0392b", "medio": "#d4a017", "alto": "#1a8a5c"}
COR_MODELOS = {"XGBoost": "#3B82F6", "Random Forest": "#8B5CF6", "SVM": "#14B8A6"}
ORD = ["baixo", "medio", "alto"]
EXCEL = C.POWERBI / "dados_dashboard.xlsx"
MAPA = C.POWERBI / "mapa_cabo_ledo.html"
FICHEIROS = ["sev_camadas.csv", "sev_resumo.csv", "sev_curvas_brutas.csv"]
COLUNAS_OBRIG = {
    "sev_camadas.csv": {"id_sev", "camada", "resistividade_ohm_m", "espessura_m"},
    "sev_resumo.csv": {"id_sev", "origem", "perfil_base", "local", "x_relativo_m", "y_relativo_m", "classe_maxima"},
    "sev_curvas_brutas.csv": {"id_sev"},
}

# ── Helper: inline Material Symbol icon ─────────────────────────────────────────
def icon(name, size=20, color="#1F6FB2"):
    return f'<span class="material-symbols-rounded" style="font-size:{size}px;color:{color};vertical-align:middle;margin-right:6px">{name}</span>'

def section(title, icon_name, subtitle=None):
    sub = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(f'<div class="section-header">{icon(icon_name, 18, "#1a5276")}{title}{sub}</div>', unsafe_allow_html=True)

# ── CSS ─────────────────────────────────────────────────────────────────────────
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
[data-testid="stDownloadButton"] button{background:#fff !important;border:1px solid #d1d5db !important;color:#374151 !important;font-weight:500 !important;font-size:0.8rem !important;border-radius:6px !important}
[data-testid="stDownloadButton"] button:hover{background:#f9fafb !important;border-color:#9ca3af !important}
hr{border-color:#e2e8f0 !important;margin:16px 0 !important;opacity:1 !important}
[data-testid="stSelectbox"] label{font-size:0.82rem !important}
#MainMenu{visibility:hidden}
footer{visibility:hidden}
[data-testid=stHeader]{background:rgba(248,250,252,0.95);backdrop-filter:blur(6px)}
[data-testid="stSidebar"] button[kind="header"]{display:block !important;visibility:visible !important}
[data-testid="collapsedControl"]{display:flex !important;visibility:visible !important;position:fixed;top:8px;left:8px;z-index:999}
</style>""", unsafe_allow_html=True)

# ── Hero ────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <div class="hero-icon"><span class="material-symbols-rounded">water_drop</span></div>
    <div class="hero-text">
        <h1>Modelagem Hidrogeológica de Aquíferos — Cabo Ledo, Angola</h1>
        <p>Classificação do potencial aquífero por resistividade eléctrica (SEV) e aprendizagem automática
           &middot; Random Forest &middot; XGBoost &middot; SVM</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="disclaimer">
    <span class="material-symbols-rounded">info</span>
    <span><strong>Dados simulados.</strong> Não são medições reais de campo. As posições das SEV no mapa são provisórias e ilustrativas.</span>
</div>
""", unsafe_allow_html=True)


# ── Helpers ─────────────────────────────────────────────────────────────────────
def correr_pipeline(timeout=900):
    """Executa o pipeline completo e limpa a cache. Timeout de 15 minutos por segurança."""
    try:
        r = subprocess.run(
            [sys.executable, "run_all.py", "--parceiro", "--sem-abrir"],
            cwd=str(C.BASE),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        class _R:
            returncode = 1
            stderr = "O pipeline excedeu o tempo limite (15 minutos). Verifique se os dados estão correctos."
        r = _R()
    st.cache_data.clear()
    return r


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


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon"><span class="material-symbols-rounded">water_drop</span></div>
        <div class="sidebar-brand-text">Cabo Ledo<span>Potencial Aquífero</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload de novos SEVs ────────────────────────────────────────────────
    st.markdown(f'<div class="sidebar-section">{icon("add_circle", 14, "#94a3b8")}Adicionar novos SEVs</div>',
                unsafe_allow_html=True)
    st.caption("Os novos dados são adicionados aos existentes (nada é perdido).")

    ups = st.file_uploader(
        "Carregar ficheiro Excel ou CSV",
        type=["xlsx", "xls", "csv"],
        accept_multiple_files=True,
        help="Excel (.xlsx/.xls) com folhas sev_resumo e sev_camadas, ou ficheiros CSV individuais.",
        label_visibility="collapsed",
    )
    if ups and st.button("Importar e recalcular", use_container_width=True, type="primary"):
        guardados, erros = [], []
        for u in ups:
            fname = u.name.lower()
            if fname.endswith((".xlsx", ".xls")):
                try:
                    excel_sheets = pd.read_excel(io.BytesIO(u.getvalue()), sheet_name=None)
                except Exception as e:
                    erros.append(f"{u.name}: erro ao abrir Excel ({e})")
                    continue

                sheets_map = {str(k).strip().lower(): k for k in excel_sheets.keys()}

                # sev_resumo
                if "sev_resumo" in sheets_map:
                    df_new = excel_sheets[sheets_map["sev_resumo"]]
                    faltam = COLUNAS_OBRIG["sev_resumo.csv"] - set(df_new.columns)
                    if faltam:
                        erros.append(f"{u.name} [sev_resumo]: faltam colunas {sorted(faltam)}")
                    else:
                        dest = C.DATA_RAW / "parceiro" / "sev_resumo.csv"
                        if dest.exists():
                            shutil.copy2(dest, dest.with_suffix(".csv.bak"))
                            df_old = pd.read_csv(dest)
                            df_merged = pd.concat([df_old, df_new], ignore_index=True)
                            df_merged.drop_duplicates(subset=["id_sev"], keep="last", inplace=True)
                        else:
                            df_merged = df_new
                        df_merged.to_csv(dest, index=False)
                        guardados.append("sev_resumo")
                else:
                    erros.append(f"{u.name}: falta a folha 'sev_resumo'")

                # sev_camadas
                if "sev_camadas" in sheets_map:
                    df_new = excel_sheets[sheets_map["sev_camadas"]]
                    faltam = COLUNAS_OBRIG["sev_camadas.csv"] - set(df_new.columns)
                    if faltam:
                        erros.append(f"{u.name} [sev_camadas]: faltam colunas {sorted(faltam)}")
                    else:
                        dest = C.DATA_RAW / "parceiro" / "sev_camadas.csv"
                        if dest.exists():
                            shutil.copy2(dest, dest.with_suffix(".csv.bak"))
                            df_old = pd.read_csv(dest)
                            # Remover camadas antigas dos SEVs que estão a ser actualizados
                            ids_novos = set(df_new["id_sev"].unique())
                            df_old = df_old[~df_old["id_sev"].isin(ids_novos)]
                            df_merged = pd.concat([df_old, df_new], ignore_index=True)
                        else:
                            df_merged = df_new
                        df_merged.to_csv(dest, index=False)
                        guardados.append("sev_camadas")
                else:
                    erros.append(f"{u.name}: falta a folha 'sev_camadas'")

                # sev_curvas_brutas (opcional)
                if "sev_curvas_brutas" in sheets_map:
                    df_new = excel_sheets[sheets_map["sev_curvas_brutas"]]
                    dest = C.DATA_RAW / "parceiro" / "sev_curvas_brutas.csv"
                    if dest.exists():
                        shutil.copy2(dest, dest.with_suffix(".csv.bak"))
                        df_old = pd.read_csv(dest)
                        ids_novos = set(df_new["id_sev"].unique())
                        df_old = df_old[~df_old["id_sev"].isin(ids_novos)]
                        df_merged = pd.concat([df_old, df_new], ignore_index=True)
                    else:
                        df_merged = df_new
                    df_merged.to_csv(dest, index=False)
                    guardados.append("sev_curvas_brutas")

            elif u.name in FICHEIROS:
                try:
                    df_new = pd.read_csv(io.BytesIO(u.getvalue()))
                except Exception as e:
                    erros.append(f"{u.name}: ficheiro ilegível ({e})")
                    continue
                falta = COLUNAS_OBRIG[u.name] - set(df_new.columns)
                if falta:
                    erros.append(f"{u.name}: faltam colunas {sorted(falta)}")
                    continue
                destino = C.DATA_RAW / "parceiro" / u.name
                if destino.exists():
                    shutil.copy2(destino, destino.with_suffix(".csv.bak"))
                    df_old = pd.read_csv(destino)
                    id_col = "id_sev"
                    if u.name == "sev_resumo.csv":
                        df_merged = pd.concat([df_old, df_new], ignore_index=True)
                        df_merged.drop_duplicates(subset=[id_col], keep="last", inplace=True)
                    else:
                        ids_novos = set(df_new[id_col].unique())
                        df_old = df_old[~df_old[id_col].isin(ids_novos)]
                        df_merged = pd.concat([df_old, df_new], ignore_index=True)
                else:
                    df_merged = df_new
                df_merged.to_csv(destino, index=False)
                guardados.append(u.name.replace(".csv", ""))

        for e in erros:
            st.error(e)
        if guardados:
            with st.spinner("A recalcular modelos e indicadores..."):
                r = correr_pipeline()
            if r.returncode == 0:
                st.success(f"Adicionados com sucesso: {', '.join(guardados)}")
                st.rerun()
            else:
                st.error(r.stderr[-1200:])
        elif not erros:
            st.warning("Nenhum ficheiro válido detectado.")

    # ── Opções avançadas (discreto) ─────────────────────────────────────────
    with st.expander("Opções avançadas"):
        tpl_path = C.BASE / "modelo_upload_sevs.xlsx"
        if tpl_path.exists():
            st.download_button(
                "Descarregar modelo Excel",
                data=tpl_path.read_bytes(),
                file_name="modelo_upload_sevs.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        if st.button("Recalcular tudo", use_container_width=True):
            with st.spinner("A executar o pipeline..."):
                r = correr_pipeline()
            if r.returncode == 0:
                st.success("Pipeline concluído.")
                st.rerun()
            else:
                st.error(r.stderr[-1200:])

        backup_dir = C.BASE / "data" / "raw" / "parceiro_original_backup"
        if backup_dir.exists():
            if st.button("Restaurar dados originais", use_container_width=True):
                with st.spinner("A restaurar e recalcular..."):
                    for f in ["sev_resumo.csv", "sev_camadas.csv", "sev_curvas_brutas.csv"]:
                        s = backup_dir / f
                        d = C.DATA_RAW / "parceiro" / f
                        if s.exists():
                            shutil.copy2(s, d)
                    r = correr_pipeline()
                if r.returncode == 0:
                    st.success("Dados originais restaurados.")
                    st.rerun()
                else:
                    st.error(r.stderr[-1200:])


# ── Check data ──────────────────────────────────────────────────────────────────
if not EXCEL.exists():
    st.markdown(f"""
    <div class="info-box">
        <span class="material-symbols-rounded">search</span>
        <span>Ainda não há resultados processados. Clique em <strong>Recalcular tudo</strong>
        na barra lateral ou execute <code>python run_all.py --parceiro</code> no terminal.</span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Load data ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def carregar(_mtime):
    return pd.read_excel(EXCEL, sheet_name=None)


T = carregar(EXCEL.stat().st_mtime)
pts = T["pontos_previsoes"]
met = T["metricas_modelos"]
kpi = T["kpis"].iloc[0]
cm_df = T["matrizes_confusao"]
imp_df = T["importancia_variaveis"]
resumo = T.get("resumo_por_local", pd.DataFrame())

locais = sorted(pts["local"].unique())
modelos_nomes = list(met["modelo"])

# ── Sidebar filters ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div class="sidebar-section">{icon("filter_alt", 14, "#94a3b8")}Filtros</div>',
                unsafe_allow_html=True)
    sel_locais = st.multiselect("Local", locais, default=locais)
    sel_classes = st.multiselect("Classe prevista", ORD, default=ORD)
    conf_min = st.slider("Confiança mínima", 0, 100, 0, 5, format="%d%%",
                         help="Filtrar SEV pela confiança da previsão") / 100

f = pts[
    pts["local"].isin(sel_locais)
    & pts["classe_prevista"].isin(sel_classes)
    & (pts["confianca"] >= conf_min)
]

with st.sidebar:
    n_filt = len(f)
    n_total = len(pts)
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">SEV seleccionadas</span>
        <span class="sidebar-stat-value">{n_filt} / {n_total}</span>
    </div>
    """, unsafe_allow_html=True)


# ── Tabs ────────────────────────────────────────────────────────────────────────
aba1, aba2, aba3, abaP, abaR, aba4, aba5 = st.tabs([
    "Visão Geral",
    "Modelos",
    "Análise",
    "Perfis",
    "Profundidade",
    "Dados",
    "Sobre",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ════════════════════════════════════════════════════════════════════════════════
with aba1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SEV analisadas", int(kpi["n_sev"]))
    k2.metric("Melhor modelo", kpi["modelo"])
    k3.metric("F1-macro (teste)", f"{kpi['f1_macro']:.3f}")
    k4.metric("Exatidão (teste)", f"{kpi['exatidao_teste']:.1%}")
    f1_val = kpi.get("f1_validacao_por_perfil", None)
    k5.metric("F1 val. por perfil", f"{f1_val:.3f}" if pd.notna(f1_val) else "N/D")

    st.markdown("---")

    section("Mapa da zona de estudo", "map")
    if MAPA.exists():
        components.html(MAPA.read_text(encoding="utf-8"), height=560, scrolling=False)
        st.caption(
            "O mapa precisa de internet para a imagem de fundo. "
            "As SEV de cenário genérico não têm posição real e não aparecem."
        )
    else:
        st.info("Mapa HTML não encontrado. Execute o pipeline para o gerar.")

    st.markdown("---")

    col_e, col_d = st.columns(2)

    with col_e:
        section("Distribuição das previsões", "bar_chart")
        dist = f["classe_prevista"].value_counts().reindex(ORD, fill_value=0)
        fig = go.Figure()
        for classe in ORD:
            fig.add_trace(go.Bar(
                x=[classe.capitalize()],
                y=[dist.get(classe, 0)],
                name=classe.capitalize(),
                marker_color=COR[classe],
                marker_line=dict(width=0),
                text=[dist.get(classe, 0)],
                textposition="outside",
                textfont=dict(size=14, color=COR[classe]),
            ))
        plotly_layout(fig, height=360, showlegend=False,
                      title=dict(text="N.º de SEV por classe prevista", font=dict(size=13)),
                      yaxis=dict(title="N.º de SEV"))
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        section("Distribuição de confiança", "speed")
        fig = px.histogram(
            f, x="confianca", color="classe_prevista", nbins=25,
            color_discrete_map=COR, category_orders={"classe_prevista": ORD},
            barmode="overlay", opacity=0.75,
        )
        plotly_layout(fig, height=360,
                      title=dict(text="Confiança do modelo nas previsões", font=dict(size=13)),
                      xaxis=dict(title="Confiança", tickformat=".0%"),
                      yaxis=dict(title="N.º de SEV"),
                      legend_title="Classe prevista")
        st.plotly_chart(fig, use_container_width=True)

    section("Posições relativas por local", "pin_drop")
    f_com_pos = f[f["local"].isin(["P01", "P02"])]
    if not f_com_pos.empty:
        fig = px.scatter(
            f_com_pos, x="X_m", y="Y_m", color="classe_prevista",
            facet_col="local", facet_col_wrap=2,
            color_discrete_map=COR, category_orders={"classe_prevista": ORD},
            hover_data=["id_sev", "classe_observada", "confianca"],
            opacity=0.8,
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
        fig.update_xaxes(matches=None, title="x relativo (m)")
        fig.update_yaxes(matches=None, title="y relativo (m)")
        plotly_layout(fig, height=420, legend_title="Classe prevista")
        st.plotly_chart(fig, use_container_width=True)

    if not resumo.empty:
        section("Observada vs Prevista", "compare_arrows", "por local")
        r = resumo[resumo["agrupamento"] == "local"].copy()
        m = r.melt(id_vars="grupo", value_vars=[f"{p}_{k}" for p in ("obs", "prev") for k in ORD])
        m["tipo"] = m["variable"].str.split("_").str[0].map({"obs": "Observada", "prev": "Prevista"})
        m["classe"] = m["variable"].str.split("_", n=1).str[1].str.capitalize()
        fig = px.bar(
            m, x="classe", y="value", color="tipo", barmode="group", facet_col="grupo",
            category_orders={"classe": ["Baixo", "Medio", "Alto"]},
            color_discrete_sequence=["#94A3B8", "#1F6FB2"],
        )
        fig.update_yaxes(tickformat=".0%", title="% das SEV")
        plotly_layout(fig, height=380, legend_title="Tipo")
        st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Models
# ════════════════════════════════════════════════════════════════════════════════
with aba2:
    section("Comparação dos modelos", "leaderboard", "conjunto de teste")

    nomes_pt = {
        "exatidao": "Exatidão", "precisao_macro": "Precisão (macro)",
        "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)",
        "f1_ponderado": "F1 (ponderado)", "kappa": "Kappa de Cohen",
        "mcc": "MCC", "auc_ovr_macro": "AUC (macro)",
    }

    col_bar, col_radar = st.columns([3, 2])

    with col_bar:
        cols_bar = [c for c in ["exatidao", "precisao_macro", "recall_macro", "f1_macro"] if c in met]
        melt = met.melt(id_vars="modelo", value_vars=cols_bar)
        melt["variable"] = melt["variable"].map(nomes_pt)
        fig = px.bar(
            melt, x="variable", y="value", color="modelo",
            barmode="group", text_auto=".2f",
            color_discrete_map=COR_MODELOS,
        )
        fig.update_traces(textposition="outside", textfont_size=11)
        plotly_layout(fig, height=420,
                      yaxis=dict(range=[0, 1.12], title=None),
                      xaxis=dict(title=None),
                      legend_title="Modelo",
                      title=dict(text="Métricas principais", font=dict(size=13)))
        st.plotly_chart(fig, use_container_width=True)

    with col_radar:
        radar_cols = [c for c in ["exatidao", "precisao_macro", "recall_macro",
                                   "f1_macro", "kappa", "auc_ovr_macro"] if c in met]
        fig = go.Figure()
        for _, row in met.iterrows():
            vals = [row[c] for c in radar_cols]
            vals.append(vals[0])
            cats = [nomes_pt.get(c, c) for c in radar_cols]
            cats.append(cats[0])
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=cats, fill="toself",
                name=row["modelo"],
                line=dict(color=COR_MODELOS.get(row["modelo"], "#888"), width=2),
                opacity=0.7,
            ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9)),
                bgcolor="rgba(0,0,0,0)",
            ),
            font=dict(family="Inter, sans-serif", size=11, color="#334155"),
            height=420,
            margin=dict(t=50, b=30, l=60, r=60),
            title=dict(text="Perfil de desempenho", font=dict(size=13)),
            legend=dict(orientation="h", y=-0.1),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    mod = st.selectbox(
        "Seleccionar modelo para análise detalhada",
        modelos_nomes,
        index=int(met.reset_index().query("seleccionado == 1").index[0]),
    )

    col_cm, col_imp = st.columns(2)

    with col_cm:
        section("Matriz de confusão", "grid_on")
        cm = cm_df.query("modelo == @mod").pivot(
            index="classe_real", columns="classe_prevista", values="n"
        )
        cm = cm.reindex(index=ORD, columns=ORD, fill_value=0)
        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale=[[0, "#f0f4f8"], [0.5, "#6da9d6"], [1, "#0e4c7a"]],
            labels=dict(x="Classe prevista", y="Classe real", color="N.º SEV"),
            x=[c.capitalize() for c in ORD],
            y=[c.capitalize() for c in ORD],
        )
        plotly_layout(fig, height=380,
                      title=dict(text=f"Matriz de confusão — {mod}", font=dict(size=13)))
        fig.update_traces(textfont=dict(size=16, color="white"))
        st.plotly_chart(fig, use_container_width=True)

    with col_imp:
        section("Variáveis mais importantes", "insights")
        im = imp_df.query("modelo == @mod").nlargest(12, "importancia").sort_values("importancia")
        fig = go.Figure(go.Bar(
            x=im["importancia"],
            y=im["variavel"],
            orientation="h",
            marker=dict(
                color=im["importancia"],
                colorscale=[[0, "#b3d4f0"], [1, "#1F6FB2"]],
                line=dict(width=0),
            ),
            error_x=dict(type="data", array=im["desvio"].tolist(), color="#94A3B8", thickness=1.5),
            text=im["importancia"].apply(lambda v: f"{v:.3f}"),
            textposition="outside",
            textfont=dict(size=10),
        ))
        plotly_layout(fig, height=380,
                      title=dict(text=f"Importância por permutação — {mod}", font=dict(size=13)),
                      yaxis=dict(title=None),
                      xaxis=dict(title="Queda no F1-macro"))
        st.plotly_chart(fig, use_container_width=True)

    section("Tabela completa de métricas", "table_chart")
    met_display = met.copy()
    rename_map = {
        "modelo": "Modelo", "cv_f1_macro_media": "CV F1 (média)",
        "cv_f1_macro_desvio": "CV F1 (desvio)", "exatidao": "Exatidão",
        "precisao_macro": "Precisão", "recall_macro": "Recall",
        "f1_macro": "F1 (macro)", "f1_ponderado": "F1 (ponderado)",
        "kappa": "Kappa", "mcc": "MCC", "auc_ovr_macro": "AUC",
        "exatidao_cv_grupos": "Exat. CV grupos", "f1_macro_cv_grupos": "F1 CV grupos",
        "seleccionado": "Seleccionado",
    }
    met_display = met_display.rename(columns={k: v for k, v in rename_map.items() if k in met_display.columns})
    met_display = met_display.drop(columns=["melhores_parametros", "Seleccionado"], errors="ignore")
    st.dataframe(
        met_display.round(3).style.highlight_max(
            subset=[c for c in met_display.columns if c not in ("Modelo", "CV F1 (desvio)")],
            color="#d4edda",
        ),
        use_container_width=True,
        hide_index=True,
    )

    if "exatidao_cv_grupos" in met.columns:
        st.markdown("---")
        section("Validação cruzada por perfil de origem", "shuffle")
        cv_cols = [c for c in ["f1_macro", "f1_macro_cv_grupos"] if c in met]
        if len(cv_cols) == 2:
            cv_melt = met.melt(id_vars="modelo", value_vars=cv_cols)
            cv_melt["variable"] = cv_melt["variable"].map({
                "f1_macro": "F1 (teste padrão)",
                "f1_macro_cv_grupos": "F1 (CV por perfil)",
            })
            fig = px.bar(
                cv_melt, x="modelo", y="value", color="variable",
                barmode="group", text_auto=".3f",
                color_discrete_sequence=["#3B82F6", "#F59E0B"],
            )
            fig.update_traces(textposition="outside")
            plotly_layout(fig, height=350,
                          yaxis=dict(range=[0, 1.1], title="F1-macro"),
                          xaxis=dict(title=None),
                          legend_title="Tipo de avaliação",
                          title=dict(text="Teste padrão vs Validação cruzada por perfil", font=dict(size=13)))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"""
            <div class="info-box">
                <span class="material-symbols-rounded">lightbulb</span>
                <span>A validação cruzada por perfil (StratifiedGroupKFold) garante
                que todas as SEV de um mesmo perfil ficam juntas no mesmo fold, evitando fuga de informação
                entre treino e teste. O F1 por perfil é uma estimativa menos optimista do que o teste padrão (continua a ser sobre dados simulados).</span>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Analysis
# ════════════════════════════════════════════════════════════════════════════════
with aba3:
    section("Análise exploratória das previsões", "analytics")
    st.caption("As SEV de treino (cenários genéricos) são memorizadas pelo modelo, por isso a sua exatidão (100%) "
               "não mede desempenho. Só as SEV de teste (P01 e P02) são avaliação.")

    col_a, col_b = st.columns(2)

    with col_a:
        section("Probabilidade de alto potencial", "trending_up", "por local")
        if "prob_alto" in f.columns:
            fig = px.box(
                f, x="local", y="prob_alto", color="classe_prevista",
                color_discrete_map=COR, category_orders={"classe_prevista": ORD},
                points="outliers",
            )
            plotly_layout(fig, height=380,
                          yaxis=dict(title="P(alto)", tickformat=".0%"),
                          xaxis=dict(title="Local"),
                          legend_title="Classe prevista")
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        section("Taxa de acerto", "check_circle", "por local · treino vs teste")
        if "acertou" in f.columns and not resumo.empty:
            # separa treino de teste: a exatidão em dados de treino (memorizados) não mede desempenho
            r_loc = f.groupby(["local", "conjunto"], as_index=False)["acertou"].mean().rename(columns={"acertou": "exatidao"})
            r_loc["grupo"] = r_loc["local"] + " (" + r_loc["conjunto"] + ")"
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=r_loc["grupo"],
                y=r_loc["exatidao"],
                text=r_loc["exatidao"].apply(lambda v: f"{v:.0%}"),
                textposition="outside",
                marker=dict(
                    color=r_loc["exatidao"],
                    colorscale=[[0, "#fca5a5"], [0.5, "#fcd34d"], [1, "#6ee7b7"]],
                    line=dict(width=0),
                ),
            ))
            plotly_layout(fig, height=380, showlegend=False,
                          yaxis=dict(title="Exatidão", range=[0, 1.15], tickformat=".0%"),
                          xaxis=dict(title="Local"))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    if not resumo.empty and "perfil_base" in resumo["agrupamento"].values:
        section("Desempenho por perfil geoeléctrico", "stacked_bar_chart")
        r_perfil = f.groupby(["perfil_base", "conjunto"], as_index=False)["acertou"].mean().rename(columns={"acertou": "exatidao"})
        r_perfil["grupo"] = r_perfil["perfil_base"] + " (" + r_perfil["conjunto"] + ")"
        r_perfil = r_perfil.sort_values("exatidao", ascending=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=r_perfil["grupo"],
            x=r_perfil["exatidao"],
            orientation="h",
            text=r_perfil["exatidao"].apply(lambda v: f"{v:.0%}"),
            textposition="outside",
            marker=dict(
                color=r_perfil["exatidao"],
                colorscale=[[0, "#fca5a5"], [0.5, "#fcd34d"], [1, "#6ee7b7"]],
                line=dict(width=0),
            ),
        ))
        plotly_layout(fig, height=max(300, len(r_perfil) * 42), showlegend=False,
                      xaxis=dict(title="Exatidão", range=[0, 1.15], tickformat=".0%"),
                      yaxis=dict(title=None),
                      title=dict(text="Exatidão por perfil geoeléctrico de base", font=dict(size=13)))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    section("Variáveis hidrogeológicas vs. classe prevista", "science")
    hydro_vars = [v for v in ["cond_long_S", "res_transv_T", "prof_total_m"] if v in f.columns]
    nomes_hydro = {
        "cond_long_S": "Condutância longitudinal (S)",
        "res_transv_T": "Resistência transversal (Ω·m²)",
        "prof_total_m": "Profundidade total (m)",
    }
    if hydro_vars:
        sel_var = st.selectbox("Seleccionar variável", hydro_vars,
                                format_func=lambda v: nomes_hydro.get(v, v))
        fig = px.violin(
            f, x="classe_prevista", y=sel_var, color="classe_prevista",
            color_discrete_map=COR, category_orders={"classe_prevista": ORD},
            box=True, points="outliers",
        )
        plotly_layout(fig, height=400, showlegend=False,
                      xaxis=dict(title="Classe prevista"),
                      yaxis=dict(title=nomes_hydro.get(sel_var, sel_var)),
                      title=dict(text=f"Distribuição de {nomes_hydro.get(sel_var, sel_var)} por classe",
                                 font=dict(size=13)))
        st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB — Perfis (SEV1, SEV2, … e cenários genéricos)
# ════════════════════════════════════════════════════════════════════════════════
with abaP:
    section("Análise por perfil", "layers", "SEV1, SEV2, … e cenários genéricos")
    if "perfis_resumo" not in T:
        st.info("Ainda não há a análise por perfil. Corra `python run_all.py --parceiro` e recarregue.")
    else:
        pr, pm = T["perfis_resumo"], T["perfis_modelo_medio"]
        st.caption("Cada perfil é previsto por modelos que **não o viram no treino** (deixar o perfil de fora). "
                   "SEV1 e SEV2 pertencem ao local P01; SEV3 e SEV4 ao local P02; os restantes são cenários genéricos.")
        mostra = pr[["perfil_base", "nome_local", "n_sev", "exatidao_lopo", "prof_obs_media", "prof_prev_media_lopo", "mae_prof_lopo"]].rename(columns={
            "perfil_base": "Perfil", "nome_local": "Local", "n_sev": "SEV", "exatidao_lopo": "Exatidão da classe",
            "prof_obs_media": "Prof. observada média (m)", "prof_prev_media_lopo": "Prof. prevista média (m)", "mae_prof_lopo": "Erro médio prof. (m)"})
        st.dataframe(mostra.style.format({"Exatidão da classe": "{:.0%}", "Prof. observada média (m)": "{:.1f}",
                                          "Prof. prevista média (m)": "{:.1f}", "Erro médio prof. (m)": "{:.1f}"}),
                     use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            section("Modelo geoeléctrico típico", "layers", "mediana das camadas")
            pf = st.selectbox("Perfil", list(pr["perfil_base"]), index=list(pr["perfil_base"]).index("SEV1") if "SEV1" in set(pr["perfil_base"]) else 0)
            d = pm[pm["perfil_base"] == pf].sort_values("camada")
            xs, ys = [], []
            for _, r in d.iterrows():
                base = r["prof_base_m"] if pd.notna(r["prof_base_m"]) else r["prof_topo_m"] + 30     # substrato: espessura assumida de 30 m
                xs += [r["rho_mediana_ohm_m"], r["rho_mediana_ohm_m"]]; ys += [r["prof_topo_m"], base]
            fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#0A2F57", width=3), fill="tozerox", fillcolor="rgba(31,111,178,.25)"))
            fig.update_xaxes(type="log", title="resistividade (Ω·m)"); fig.update_yaxes(autorange="reversed", title="profundidade (m)")
            st.plotly_chart(plotly_layout(fig, height=400), use_container_width=True)
            st.dataframe(d[["camada", "tipo_camada", "rho_mediana_ohm_m", "espessura_mediana_m", "prof_topo_m"]].round(1).rename(columns={
                "camada": "Camada", "tipo_camada": "Tipo", "rho_mediana_ohm_m": "ρ (Ω·m)", "espessura_mediana_m": "Espessura (m)", "prof_topo_m": "Topo (m)"}),
                use_container_width=True, hide_index=True)
        with c2:
            section("Classes por perfil", "analytics", "observada vs prevista (perfil de fora)")
            m = pr.melt(id_vars="perfil_base", value_vars=[f"{a}_{k}" for a in ("obs", "prev_lopo") for k in ORD])
            m["tipo"] = m["variable"].str.startswith("obs").map({True: "observada", False: "prevista"})
            m["classe"] = m["variable"].str.split("_").str[-1]
            fig = px.bar(m, x="perfil_base", y="value", color="classe", facet_row="tipo", color_discrete_map=COR,
                         category_orders={"classe": ORD, "perfil_base": list(pr["perfil_base"])}, barmode="stack")
            fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title=None)
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            st.plotly_chart(plotly_layout(fig, height=520), use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB — Profundidade (regressão)
# ════════════════════════════════════════════════════════════════════════════════
with abaR:
    section("Previsão da profundidade", "straighten", "profundidade do topo da melhor camada aquífera em cada SEV")
    if "metricas_regressao" not in T:
        st.info("Ainda não há resultados de regressão. Corra `python run_all.py --parceiro` e recarregue.")
    else:
        mr, dp = T["metricas_regressao"], T["profundidade_pontos"]
        mel = mr[mr["seleccionado"] == 1].iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Melhor modelo", mel["modelo"])
        k2.metric("Erro médio (fora da amostra)", f"{mel['mae_lopo_m']:.1f} m")
        k3.metric("RMSE (fora da amostra)", f"{mel['rmse_lopo_m']:.1f} m")
        k4.metric("Referência: prever a média", f"{mel['mae_referencia_lopo_m']:.1f} m")
        st.info("**Como ler:** o alvo é a profundidade do topo da camada que a tabela de regras provisória considera a melhor. "
                "O erro **fora da amostra** vem de prever cada perfil com modelos que não o viram. Um modelo só é útil se o erro for "
                "claramente menor do que o da referência (prever sempre a média). O modelo **RF 2 etapas** primeiro classifica a camada "
                "aquífera (1 a 5) e depois lê a profundidade da geometria do perfil.", icon="ℹ️")
        c1, c2 = st.columns(2)
        with c1:
            section("Observada vs prevista", "analytics")
            modo = st.radio("Avaliação", ["Fora da amostra (todas as SEV)", "Teste (perfis do relatório)"], horizontal=True)
            dd = dp[dp["id_sev"].isin(f["id_sev"])]
            col = "prof_prev_lopo_m" if modo.startswith("Fora") else "prof_prev_m"
            if not modo.startswith("Fora"):
                dd = dd[dd["conjunto"] == "teste"]
            fig = px.scatter(dd, x="prof_obs_m", y=col, color="perfil_base", hover_data=["id_sev", "local", "classe_observada"])
            lim = max(dd["prof_obs_m"].max(), dd[col].max()) * 1.05 if len(dd) else 1
            fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(color="#475569", dash="dash"))
            fig.update_xaxes(title="profundidade observada (m)"); fig.update_yaxes(title="profundidade prevista (m)")
            st.plotly_chart(plotly_layout(fig, height=420), use_container_width=True)
            st.caption("Quanto mais perto da linha tracejada, melhor a previsão.")
        with c2:
            section("Erro médio por modelo", "bar_chart", "em metros")
            mm = mr.melt(id_vars="modelo", value_vars=["mae_lopo_m", "mae_teste_m"])
            mm["avaliação"] = mm["variable"].map({"mae_lopo_m": "fora da amostra", "mae_teste_m": "teste"})
            fig = px.bar(mm, x="modelo", y="value", color="avaliação", barmode="group", text_auto=".0f", color_discrete_sequence=["#1F6FB2", "#94A3B8"])
            fig.add_hline(y=mel["mae_referencia_lopo_m"], line_dash="dash", line_color="#E5484D", annotation_text="referência (média)")
            fig.update_yaxes(title="erro médio (m)"); fig.update_xaxes(title=None)
            st.plotly_chart(plotly_layout(fig, height=420), use_container_width=True)
        section("Erro por perfil", "analytics", "fora da amostra")
        e = T["perfis_resumo"].sort_values("mae_prof_lopo")
        fig = px.bar(e, x="mae_prof_lopo", y="perfil_base", orientation="h", text_auto=".0f", color_discrete_sequence=["#8B5CF6"])
        fig.update_xaxes(title="erro médio (m)"); fig.update_yaxes(title=None)
        st.plotly_chart(plotly_layout(fig, height=360), use_container_width=True)
        section("Profundidade por ponto de medição", "table_chart")
        tab = dp[dp["id_sev"].isin(f["id_sev"])][["id_sev", "local", "perfil_base", "classe_observada", "prof_obs_m", "prof_prev_lopo_m", "erro_lopo_m"]]
        st.dataframe(tab.round(1).rename(columns={"prof_obs_m": "Observada (m)", "prof_prev_lopo_m": "Prevista (m)", "erro_lopo_m": "Erro (m)"}),
                     use_container_width=True, hide_index=True, height=360)
        st.download_button("⬇️ Descarregar profundidades (CSV)", tab.to_csv(index=False).encode("utf-8"), "profundidades_sev.csv", "text/csv")



# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Data
# ════════════════════════════════════════════════════════════════════════════════
with aba4:
    section("SEV e previsões", "database")

    cols_show = [
        "id_sev", "local", "perfil_base", "conjunto",
        "classe_observada", "classe_prevista", "acertou",
        "confianca", "prob_baixo", "prob_medio", "prob_alto",
        "cond_long_S", "res_transv_T", "prof_total_m",
        "Latitude", "Longitude",
    ]
    cols_exist = [c for c in cols_show if c in f.columns]

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.metric("SEV filtradas", len(f))
    if "acertou" in f.columns:
        ft = f[f["conjunto"] == "teste"]
        col_s2.metric("Acertos (só teste)", f"{ft['acertou'].mean():.1%}" if len(ft) else "—")
    col_s3.metric("Confiança média", f"{f['confianca'].mean():.1%}" if len(f) else "—")
    col_s4.metric("Locais", f["local"].nunique())

    st.dataframe(
        f[cols_exist].round(3),
        use_container_width=True,
        hide_index=True,
        height=500,
    )

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "Descarregar tabela filtrada (CSV)",
            f[cols_exist].to_csv(index=False).encode("utf-8"),
            "previsoes_sev.csv",
            "text/csv",
            use_container_width=True,
        )
    with col_d2:
        st.download_button(
            "Descarregar Excel completo",
            EXCEL.read_bytes(),
            "dados_dashboard.xlsx",
            use_container_width=True,
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — About
# ════════════════════════════════════════════════════════════════════════════════
with aba5:
    section("Sobre o projecto", "info")

    st.markdown("""
    #### Objectivo

    Classificar o **potencial aquífero** na região de Cabo Ledo, Angola, usando dados de
    **Sondagem Eléctrica Vertical (SEV)** e modelos de aprendizagem automática.

    #### Metodologia

    1. **Dados de entrada:** Resistividades e espessuras de 5 camadas geoeléctricas interpretadas para cada SEV
    2. **Engenharia de variáveis:** Parâmetros de Dar-Zarrouk (condutância longitudinal, resistência transversal),
       profundidades, anisotropia, resistividade mínima e máxima
    3. **Treino:** 200 SEV de cenários genéricos (5 perfis-tipo) com classes atribuídas por uma tabela de regras provisória
    4. **Teste:** 400 SEV simuladas a partir de 4 perfis ajustados às curvas de um relatório (locais P01 e P02)
    5. **Modelos:** Random Forest, XGBoost e SVM com GridSearchCV e validação cruzada estratificada
    6. **Classificação:** Cada SEV é classificada como potencial **baixo**, **médio** ou **alto**
    """)

    st.markdown("---")

    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown("""
        #### Limitações

        - **Dados simulados** — não são medições reais de campo
        - Apenas 2 locais reais por trás dos perfis calibrados
        - Tabela de classes provisória (baseada em regras heurísticas)
        - Posições no mapa ilustrativas (sem coordenadas GPS reais)
        - O local do relatório não está confirmado como Cabo Ledo
        """)

    with col_l2:
        st.markdown("""
        #### Como usar dados reais

        1. Preparar os 3 ficheiros CSV com os dados das SEV reais
        2. Carregar na barra lateral (secção Importar dados)
        3. Clicar em **Guardar e recalcular**
        4. O pipeline processa tudo automaticamente
        5. Os resultados actualizam-se no dashboard
        """)

    st.markdown("---")
    st.markdown("""
    #### Modelos utilizados

    | Modelo | Tipo | Vantagens |
    |--------|------|-----------|
    | **Random Forest** | Ensemble (bagging) | Robusto, pouco sobreajuste, interpretável |
    | **XGBoost** | Ensemble (boosting) | Alta precisão, bom com dados tabulares |
    | **SVM** | Margem máxima | Bom com poucos dados, kernel não-linear |
    """)

    st.markdown("---")
    st.caption("Cabo Ledo — Modelagem hidrogeológica de aquíferos · Angola")
