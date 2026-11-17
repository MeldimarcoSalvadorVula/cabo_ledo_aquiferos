# -*- coding: utf-8 -*-
"""app_streamlit.py — Dashboard único do projecto Cabo Ledo v2.

4 separadores: Resumo, Mapa, Consultar SEV, Como Funciona.
Banner permanente "dados simulados". Modo técnico opcional.
"""
import sys
from pathlib import Path

# Garantir que a raiz do projecto está no path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go

import config as C
from app.textos_pt import *

# ── Configuração da página ──
st.set_page_config(
    page_title="Cabo Ledo — Aquíferos",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Banner obrigatório (sempre visível) ──
st.warning(BANNER_SIMULADO)
st.title(TITULO_APP)
st.caption(SUBTITULO)


# ── Funções auxiliares de carregamento ──
@st.cache_data
def carregar_dados():
    """Carrega dados de treino e resultados."""
    cam = pd.read_csv(C.TREINO_CAMADAS)
    sev = pd.read_csv(C.TREINO_SEV)

    # Resultados (se existirem)
    metricas_path = C.DIR_RESULTADOS / "metricas.csv"
    metricas = pd.read_csv(metricas_path) if metricas_path.exists() else None

    prev_path = C.DIR_RESULTADOS / "previsoes_pontos.csv"
    previsoes = pd.read_csv(prev_path) if prev_path.exists() else None

    imp_path = C.DIR_RESULTADOS / "importancia_variaveis.csv"
    importancias = pd.read_csv(imp_path) if imp_path.exists() else None

    return cam, sev, metricas, previsoes, importancias


cam, sev, metricas, previsoes, importancias = carregar_dados()

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Configurações")
    modo_tecnico = st.toggle(MODO_TECNICO_LABEL, value=False, help=MODO_TECNICO_HELP)
    st.divider()
    st.caption(RODAPE)

# ── Separadores ──
tab_resumo, tab_mapa, tab_consultar, tab_como = st.tabs(
    [TAB_RESUMO, TAB_MAPA, TAB_CONSULTAR, TAB_COMO_FUNCIONA]
)

# ════════════════════════════════════════════
# SEPARADOR 1: RESUMO
# ════════════════════════════════════════════
with tab_resumo:
    st.markdown(RESUMO_INTRO)
    st.divider()

    # Distribuição de classes
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribuição — Classe de Camada")
        dist_cam = cam["y_Layer_Class"].value_counts()
        fig = px.bar(
            x=dist_cam.index, y=dist_cam.values,
            labels={"x": "Classe", "y": "Contagem"},
            color=dist_cam.index,
            color_discrete_map=CORES_CAMADA,
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Distribuição — Potencial")
        dist_pot = sev["y_Potencial"].value_counts()
        fig = px.bar(
            x=dist_pot.index, y=dist_pot.values,
            labels={"x": "Potencial", "y": "Contagem"},
            color=dist_pot.index,
            color_discrete_map=CORES_POTENCIAL,
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Métricas (se existirem)
    if metricas is not None:
        st.divider()
        st.subheader(RESUMO_METRICAS_TITULO)
        st.markdown(RESUMO_METRICAS_TEXTO)
        st.dataframe(metricas, use_container_width=True, hide_index=True)

    if modo_tecnico and importancias is not None:
        st.divider()
        st.subheader("🔬 Importância das Variáveis (modo técnico)")
        top_n = min(15, len(importancias))
        top = importancias.nlargest(top_n, "importancia")
        fig = px.bar(
            top, x="importancia", y="variavel", orientation="h",
            labels={"importancia": "Importância", "variavel": "Variável"},
        )
        fig.update_layout(height=400, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    if modo_tecnico:
        # Mostrar figuras (matrizes de confusão, etc.)
        figuras_dir = C.DIR_FIGURAS
        if figuras_dir.exists():
            pngs = sorted(figuras_dir.glob("*.png"))
            if pngs:
                st.divider()
                st.subheader("🔬 Figuras de Avaliação (modo técnico)")
                cols = st.columns(2)
                for i, png in enumerate(pngs):
                    with cols[i % 2]:
                        st.image(str(png), caption=png.stem.replace("_", " ").title())


# ════════════════════════════════════════════
# SEPARADOR 2: MAPA
# ════════════════════════════════════════════
with tab_mapa:
    st.subheader(MAPA_TITULO)
    st.info(MAPA_TEXTO)

    # Mapa com coordenadas relativas
    if "x_rel_m" in sev.columns and "y_rel_m" in sev.columns:
        # Usar previsões se existirem, senão os rótulos reais
        if previsoes is not None and "pred_potencial" in previsoes.columns:
            mapa_df = sev.merge(previsoes[["SEV_ID", "pred_potencial", "confianca_potencial"]],
                                on="SEV_ID", how="left")
            cor_col = "pred_potencial"
        else:
            mapa_df = sev.copy()
            cor_col = "y_Potencial"

        fig = px.scatter(
            mapa_df, x="x_rel_m", y="y_rel_m",
            color=cor_col,
            color_discrete_map=CORES_POTENCIAL,
            hover_data=["SEV_ID", "Zona", "Dist_Costa_m", "Dist_Lagoa_m"],
            labels={"x_rel_m": "X (m)", "y_rel_m": "Y (m)", cor_col: "Potencial"},
            title="Distribuição Espacial das SEVs",
            category_orders={cor_col: ["baixo", "medio", "alto"]},
        )
        fig.update_layout(height=600)
        fig.update_traces(marker=dict(size=6, opacity=0.7))
        st.plotly_chart(fig, use_container_width=True)

        # Legenda de zonas
        if modo_tecnico:
            st.markdown("""
            **Zonas:**
            - **Lagoa**: distância < 400 m do centro da lagoa
            - **Costa**: distância < 700 m da linha costeira
            - **Interior**: restante
            """)
    else:
        st.warning("Coordenadas relativas não disponíveis nos dados.")


# ════════════════════════════════════════════
# SEPARADOR 3: CONSULTAR SEV
# ════════════════════════════════════════════
with tab_consultar:
    st.subheader(CONSULTAR_TITULO)
    st.markdown(CONSULTAR_TEXTO)

    # Seleccionar SEV
    sev_ids = sorted(sev["SEV_ID"].unique())
    sev_sel = st.selectbox("Seleccione uma SEV:", sev_ids)

    if sev_sel:
        st.divider()

        # Perfil de camadas
        cam_sel = cam[cam["SEV_ID"] == sev_sel].sort_values("Layer_Index")
        sev_info = sev[sev["SEV_ID"] == sev_sel].iloc[0]

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown(f"### {CONSULTAR_CAMADA_HEADER}")
            # Tabela de camadas
            colunas_mostrar = [
                "Layer_Index", "log10_Resistivity", "Layer_Top_Depth_m",
                "Layer_Thickness_m", "y_Layer_Class"
            ]
            colunas_disponiveis = [c for c in colunas_mostrar if c in cam_sel.columns]
            df_mostrar = cam_sel[colunas_disponiveis].copy()
            df_mostrar.columns = ["Camada", "log10(ρ)", "Topo (m)", "Espessura (m)", "Classe"]
            st.dataframe(df_mostrar, use_container_width=True, hide_index=True)

            # Perfil visual
            if len(cam_sel) > 0:
                fig = go.Figure()
                for _, row in cam_sel.iterrows():
                    classe = row.get("y_Layer_Class", "desconhecido")
                    cor = CORES_CAMADA.get(classe, "#cccccc")
                    nome = C.NOMES_CLASSES_PT.get(classe, classe)
                    topo = row.get("Layer_Top_Depth_m", 0)
                    esp = row.get("Layer_Thickness_m", 10)
                    if pd.isna(esp):
                        esp = 20  # substrato

                    fig.add_trace(go.Bar(
                        x=[10 ** row.get("log10_Resistivity", 1)],
                        y=[esp],
                        base=[topo],
                        orientation="h",
                        marker_color=cor,
                        name=f"L{int(row['Layer_Index'])} — {nome}",
                        hovertemplate=f"Camada {int(row['Layer_Index'])}<br>"
                                      f"Classe: {nome}<br>"
                                      f"ρ: {10**row.get('log10_Resistivity', 0):.1f} Ω·m<br>"
                                      f"Topo: {topo:.1f} m<br>"
                                      f"Espessura: {esp:.1f} m<extra></extra>",
                    ))
                fig.update_layout(
                    title=f"Perfil de Resistividade — {sev_sel}",
                    xaxis_title="Resistividade (Ω·m)",
                    yaxis_title="Profundidade (m)",
                    xaxis_type="log",
                    yaxis_autorange="reversed",
                    barmode="stack",
                    height=400,
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown(f"### {CONSULTAR_POTENCIAL_HEADER}")
            potencial = sev_info.get("y_Potencial", "?")
            cor = CORES_POTENCIAL.get(potencial, "#999999")
            nome_pt = C.NOMES_CLASSES_PT.get(potencial, potencial)

            st.markdown(
                f'<div style="background-color:{cor}; padding:20px; '
                f'border-radius:10px; text-align:center; color:white; '
                f'font-size:24px; font-weight:bold;">'
                f'{nome_pt}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("---")
            st.markdown(f"**Zona:** {sev_info.get('Zona', '?')}")
            st.markdown(f"**Dist. Costa:** {sev_info.get('Dist_Costa_m', '?'):.0f} m")
            st.markdown(f"**Dist. Lagoa:** {sev_info.get('Dist_Lagoa_m', '?'):.0f} m")
            st.markdown(f"**Aquífero:** {'Sim' if sev_info.get('y_Has_Aquifer', 0) == 1 else 'Não'}")

            if sev_info.get("y_Has_Aquifer", 0) == 1:
                st.markdown(f"**Profundidade aquífero:** {sev_info.get('y_Depth_To_Aquifer_Top_m', '?'):.1f} m")
                st.markdown(f"**Qualidade água:** {sev_info.get('y_Water_Quality_Best', '?')}")

            # Previsões do modelo (se existirem)
            if previsoes is not None:
                prev_sel = previsoes[previsoes["SEV_ID"] == sev_sel]
                if len(prev_sel) > 0:
                    st.markdown("---")
                    st.markdown("**📊 Previsão do Modelo:**")
                    for col_name in prev_sel.columns:
                        if col_name != "SEV_ID":
                            val = prev_sel.iloc[0][col_name]
                            st.markdown(f"- {col_name}: {val}")


# ════════════════════════════════════════════
# SEPARADOR 4: COMO FUNCIONA
# ════════════════════════════════════════════
with tab_como:
    st.subheader(COMO_FUNCIONA_TITULO)
    st.markdown(COMO_FUNCIONA_TEXTO)

    if modo_tecnico:
        st.divider()
        st.subheader("🔬 Informação Técnica (modo técnico)")

        # Referências baseline
        ref_path = C.DIR_DOCS / "baseline_referencia.json"
        if ref_path.exists():
            with open(ref_path, "r") as f:
                ref = json.load(f)
            st.json(ref)

        # Info dos modelos
        info_path = C.DIR_MODELOS / "modelo_info.json"
        if info_path.exists():
            with open(info_path, "r") as f:
                info = json.load(f)
            st.markdown("### Modelos Treinados")
            st.json(info)
