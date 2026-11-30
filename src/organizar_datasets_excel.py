# -*- coding: utf-8 -*-
"""src/organizar_datasets_excel.py — Organiza os datasets (reais e treino/teste) em Excel legível.

IMPORTANTE:
  - NÃO modifica nenhum ficheiro em `data/real/` nem cria pastas novas dentro de `data/`.
  - Lê os ficheiros brutos (.stg separados por vírgulas) e os CSVs processados, separando
    cada campo em colunas próprias com descrições em português, formatação profissional,
    filtros e cabeçalhos congelados.
  - Grava os resultados em `docs/dados_organizados/`:
      1. `dados_reais_organizados.xlsx`
      2. `datasets_treino_teste_organizados.xlsx`
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
import sys

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.dicionario_colunas import gerar_catalogo_completo_dataframe
from src.ler_sev_reais import controlo_qualidade

logger = logging.getLogger(__name__)

OUT_DIR = C.ROOT / "docs" / "dados_organizados"

# Paleta visual sóbria
_FILL_HDR = PatternFill("solid", fgColor="0F2A44")
_FONT_HDR = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
_FILL_ZEBRA = PatternFill("solid", fgColor="F8FAFC")
_FILL_OK = PatternFill("solid", fgColor="DCFCE7")
_FILL_WARN = PatternFill("solid", fgColor="FEF9C3")
_FILL_BAD = PatternFill("solid", fgColor="FEE2E2")
_BORDER_THIN = Border(
    bottom=Side(style="thin", color="CBD5E1"),
    right=Side(style="hair", color="E2E8F0"),
)


def _hashes_real() -> dict[str, str]:
    out = {}
    for p in sorted(C.DATA_REAL.iterdir()):
        if p.is_file():
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _ler_stg_completo(path: Path) -> list[dict]:
    """Lê todos os campos do ficheiro .stg SuperSting separando as vírgulas em colunas claras."""
    rows = []
    txt = path.read_text(encoding="latin-1", errors="replace").replace("\r", "")
    lines = txt.split("\n")
    for ln in lines[3:]:
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 21 and re.fullmatch(r"\d+", p[0]):
            try:
                xA = float(p[9])
                xB = float(p[12])
                xM = float(p[15])
                xN = float(p[18])
                extras = ", ".join(p[21:]) if len(p) > 21 else ""
                etiqueta = p[8]
                sev_attr = "SEV3_parcial" if (etiqueta.upper().startswith("SEV3") or path.stem.upper() == "SEV3") else path.stem
                rows.append({
                    "Ficheiro_Origem": path.name,
                    "SEV_Atribuida": sev_attr,
                    "N_Registo": int(p[0]),
                    "Operador": p[1],
                    "Data_YYYYMMDD": p[2],
                    "Hora": p[3],
                    "Resistencia_V_I_Ohm": float(p[4]),
                    "Desvio_col6": float(p[5]),
                    "Corrente_mA_col7": float(p[6]),
                    "Resistividade_Aparente_Ohm_m": float(p[7]),
                    "Etiqueta_Equipamento": etiqueta,
                    "Pos_xA_m": xA,
                    "Pos_xB_m": xB,
                    "Pos_xM_m": xM,
                    "Pos_xN_m": xN,
                    "AB_2_m": round((xB - xA) / 2.0, 2),
                    "MN_2_m": round((xN - xM) / 2.0, 2),
                    "Parametros_SuperSting": extras,
                })
            except ValueError:
                continue
    return rows


def _formatar_folha(ws, max_width: int = 42, status_col_name: str | None = None) -> None:
    """Aplica cabeçalho azul-marinho, filtros, congelamento, zebra e ajuste de largura."""
    ws.freeze_panes = "A2"
    ws.views.sheetView[0].showGridLines = True
    if ws.max_row >= 1 and ws.max_column >= 1:
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

    status_col_idx = None
    headers = []
    for c_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=c_idx)
        hdr_txt = str(cell.value or "")
        headers.append(hdr_txt)
        if status_col_name and hdr_txt == status_col_name:
            status_col_idx = c_idx
        cell.fill = _FILL_HDR
        cell.font = _FONT_HDR
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    for r_idx in range(2, ws.max_row + 1):
        zebra = (r_idx % 2 == 0)
        for c_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.font = Font(name="Calibri", size=9.5, color="111827")
            cell.border = _BORDER_THIN
            if max_width >= 55:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
            if zebra:
                cell.fill = _FILL_ZEBRA
            if isinstance(cell.value, float):
                cell.number_format = "0.###" if abs(cell.value) < 100 else "0.##"
            if status_col_idx == c_idx:
                sv = str(cell.value or "").lower()
                if sv in ("ok", "teste (20%)", "sim", "true", "alto", "alta"):
                    cell.fill = _FILL_OK
                elif "excluido" in sv or sv in ("baixo", "baixa (incerta)"):
                    cell.fill = _FILL_BAD
                elif sv in ("medio", "moderada", "treino (80%)"):
                    cell.fill = _FILL_WARN

    for c_idx in range(1, ws.max_column + 1):
        col_let = get_column_letter(c_idx)
        max_len = len(headers[c_idx - 1])
        sample_limit = min(ws.max_row, 200)
        for r_idx in range(2, sample_limit + 1):
            v = ws.cell(row=r_idx, column=c_idx).value
            if v is not None:
                s = f"{v:.3f}" if isinstance(v, float) else str(v)
                max_len = max(max_len, len(s))
        ws.column_dimensions[col_let].width = min(max(max_len + 3, 11), max_width)


def _escrever_excel_multi_aba(caminho: Path, abas: list[tuple[str, pd.DataFrame, str | None]]) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        for nome, df, _ in abas:
            df_out = df if not df.empty else pd.DataFrame({"Informacao": ["Sem registos"]})
            df_out.to_excel(writer, sheet_name=nome[:31], index=False)

    wb = openpyxl.load_workbook(caminho)
    for nome, _, status_col in abas:
        ws = wb[nome[:31]]
        mw = 58 if "Dicionario" in nome or "Guia" in nome or "Inventario" in nome else 42
        _formatar_folha(ws, max_width=mw, status_col_name=status_col)
    wb.save(caminho)
    return caminho


def gerar_excel_dados_reais() -> Path:
    """Cria docs/dados_organizados/dados_reais_organizados.xlsx a partir de data/real/ sem alterar os originais."""
    stg_rows = []
    for stg in sorted(C.DATA_REAL.glob("SEV*.stg")):
        stg_rows.extend(_ler_stg_completo(stg))
    df_stg = pd.DataFrame(stg_rows)

    if not df_stg.empty:
        # Avaliar QC sem modificar ficheiros originais
        df_qc_in = pd.DataFrame({
            "SEV": df_stg["SEV_Atribuida"],
            "AB2": df_stg["AB_2_m"],
            "MN2": df_stg["MN_2_m"],
            "rhoa": df_stg["Resistividade_Aparente_Ohm_m"],
            "R": df_stg["Resistencia_V_I_Ohm"],
            "c6": df_stg["Desvio_col6"],
        })
        df_qc_out = controlo_qualidade(df_qc_in.copy())
        qc_map = {
            "ok": "ok",
            "negativa": "excluido_negativa (V/I <= 0)",
            "desvio_alto": "excluido_desvio_alto (col6 > 100)",
            "outlier": "excluido_outlier (|Δlog10 ρa| > 0,45)",
        }
        df_stg["Estado_QC"] = df_qc_out["flag"].map(qc_map).fillna("ok")
        df_stg["Profundidade_Indicativa_04xAB2_m"] = (0.4 * df_stg["AB_2_m"]).round(1)

    df_curvas = pd.read_csv(C.REAIS_CURVAS) if C.REAIS_CURVAS.exists() else pd.DataFrame()
    if not df_curvas.empty:
        df_curvas = df_curvas.rename(columns={
            "SEV_ID": "SEV_ID",
            "Ficheiro": "Ficheiro_STG",
            "AB_2_m": "AB_2_m",
            "MN_2_m": "MN_2_m",
            "Resistance_V_I_Ohm": "Resistencia_V_I_Ohm",
            "Apparent_Resistivity_Ohm_m": "Resistividade_Aparente_Ohm_m",
            "Estimated_Depth_m": "Profundidade_Estimada_m",
            "Col6_desvio_provavel": "Desvio_col6",
            "Col7_corrente_mA_provavel": "Corrente_mA_col7",
            "QC": "Estado_QC",
        })

    df_prelim = pd.read_csv(C.DATA_REAL / "sev_reais_inversao_preliminar.csv") if (C.DATA_REAL / "sev_reais_inversao_preliminar.csv").exists() else pd.DataFrame()
    df_inv5 = pd.read_csv(C.REAIS_INVERSAO_5CAM) if C.REAIS_INVERSAO_5CAM.exists() else pd.DataFrame()
    df_gps = pd.read_csv(C.REAIS_GPS) if C.REAIS_GPS.exists() else pd.DataFrame()

    guia = pd.DataFrame([
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Ficheiro_Origem", "Significado_Simples": "Ficheiro SuperSting original lido em data/real/ (.stg separado por vírgula).", "Unidade_Formato": "Texto"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "SEV_Atribuida", "Significado_Simples": "Sondagem atribuída após separar etiquetas SEV3.* contidas em SEV01.stg.", "Unidade_Formato": "SEV01 / SEV02 / SEV04 / SEV3_parcial"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "N_Registo / Operador / Data / Hora", "Significado_Simples": "Número sequencial da leitura no aparelho, utilizador e data/hora da medição em campo.", "Unidade_Formato": "Inteiro / YYYYMMDD / HH:MM:SS"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Resistencia_V_I_Ohm", "Significado_Simples": "Razão tensão/corrente medida directamente pelo resistivímetro (valores <= 0 são inválidos).", "Unidade_Formato": "Ohm (Ω)"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Desvio_col6 / Corrente_mA_col7", "Significado_Simples": "Indicador de erro de repetição/ruído (col6 > 100 excluído) e corrente injectada no terreno (mA).", "Unidade_Formato": "% / mA"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Resistividade_Aparente_Ohm_m", "Significado_Simples": "Resistividade aparente ρa = K · (V/I), onde K = π(L² − a²)/(2a).", "Unidade_Formato": "Ω·m"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Pos_xA_m .. Pos_xN_m", "Significado_Simples": "Coordenadas lineares dos eléctrodos de corrente (A, B) e potencial (M, N) no terreno.", "Unidade_Formato": "Metros (m)"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "AB_2_m / MN_2_m", "Significado_Simples": "Semidistâncias do arranjo Schlumberger calculadas a partir dos eléctrodos: AB/2 = (xB−xA)/2; MN/2 = (xN−xM)/2.", "Unidade_Formato": "Metros (m)"},
        {"Aba": "STG_Bruto_Organizado", "Coluna": "Estado_QC", "Significado_Simples": "Resultado da limpeza automática: ok, excluido_negativa, excluido_desvio_alto ou excluido_outlier.", "Unidade_Formato": "Categoria"},
        {"Aba": "Inversao_3a4_Camadas_BIC", "Coluna": "True_Resistivity_Ohm_m / Topo / Base", "Significado_Simples": "Modelo geoeléctrico livre (3–4 camadas por BIC) com melhor ajuste matemático da curva limpa.", "Unidade_Formato": "Ω·m / m"},
        {"Aba": "Inversao_5_Camadas_Modelo", "Coluna": "Layer_Index (1..5)", "Significado_Simples": "Mesmo modelo dividido de forma neutra em 5 camadas (entrada exigida pelos modelos de ML).", "Unidade_Formato": "1 a 5"},
    ])

    out_path = OUT_DIR / "dados_reais_organizados.xlsx"
    return _escrever_excel_multi_aba(
        out_path,
        [
            ("Guia_Colunas", guia, None),
            ("STG_Bruto_Organizado", df_stg, "Estado_QC"),
            ("Curvas_Limpas_QC", df_curvas, "Estado_QC"),
            ("Inversao_3a4_Camadas_BIC", df_prelim, None),
            ("Inversao_5_Camadas_Modelo", df_inv5, None),
            ("GPS_e_Metadados", df_gps, None),
        ],
    )


def _catalogo_variaveis() -> pd.DataFrame:
    """Devolve o dicionário exaustivo de TODAS as colunas (pasta treino + dashboard)."""
    return gerar_catalogo_completo_dataframe()


def _inventario_ficheiros() -> pd.DataFrame:
    """Resume todos os CSVs da pasta de treino (`data/treino/`) e os usados agora na dashboard (`resultados/`)."""
    itens = [
        ("Treino (pasta data/treino/)", "data/treino/treino_camadas.csv", C.TREINO_CAMADAS,
         "Conjunto base por camadas (v2_guiada: 1 500 SEVs × 5 = 7 500 linhas; 80% treino / 20% teste)."),
        ("Treino (pasta data/treino/)", "data/treino/treino_camadas_calibrado.csv", C.TREINO_CAMADAS_CALIBRADO,
         "Conjunto calibrado ao ruído e geometria SuperSting real (600 SEVs × 5 = 3 000 linhas; inclui Fonte_Simulacao)."),
        ("Treino (pasta data/treino/)", "data/treino/treino_sev.csv", C.TREINO_SEV,
         "Tabela consolidada por sondagem (v2_guiada: 1 500 SEVs; 28 features sev_base + contexto + 10 alvos y_*)."),
        ("Treino (pasta data/treino/)", "data/treino/treino_sev_calibrado.csv", C.TREINO_SEV_CALIBRADO,
         "Tabela consolidada por sondagem calibrada (600 SEVs; inclui Fonte_Simulacao)."),
        ("Dashboard (agora activo)", "resultados/resumo_sev.csv", C.RESUMO_SEV,
         "Tabela mestre lida na Visão Geral, mapa Leaflet, KPIs, filtros e exportação Excel/Power BI (420 SEVs cegas de teste)."),
        ("Dashboard (agora activo)", "resultados/previsoes_sev_demo.csv", C.DIR_RESULTADOS / "previsoes_sev_demo.csv",
         "Saídas detalhadas das 420 SEVs demo: inclui intervalos quantílicos IC Q10–Q90, profundidade sugerida de furo, distância P95 e 30 vizinhos."),
        ("Dashboard (agora activo)", "resultados/previsoes_camadas_demo.csv", C.PREVISOES_CAMADAS_DEMO,
         "2 100 camadas das 420 SEVs demo exibidas na tabela estratigráfica do separador Detalhe SEV (previsões + classe observada)."),
        ("Dashboard (agora activo)", "resultados/sevs_demo.csv", C.DIR_RESULTADOS / "sevs_demo.csv",
         "Índice filtro garantindo que apenas as 420 SEVs fora da amostra (300 v2 + 120 calibradas) entram na demonstração."),
        ("Dashboard (histórico v2)", "resultados/previsoes_pontos.csv", C.DIR_RESULTADOS / "previsoes_pontos.csv",
         "Resumo T2 das 1 500 SEVs v2 com marcador SEV_no_teste (0 treino / 1 teste)."),
        ("Curvas & GPS Dashboard", "data/_fonte_simulacao/sev_curvas.csv & calibrado_curvas.csv & gps_ficticio.csv", C.ROOT / "data" / "_fonte_simulacao" / "gps_ficticio.csv",
         "Pontos AB/2, MN/2, ρa para gráficos ρa(AB/2) do Detalhe SEV e coordenadas sintéticas dentro de Cabo Ledo para o mapa."),
    ]
    rows = []
    for cat, rel, path, desc in itens:
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            n_lin, n_col = len(df), len(df.columns)
            cols_str = ", ".join(df.columns[:8]) + (" ..." if n_col > 8 else "")
        else:
            n_lin, n_col, cols_str = 0, 0, "(ausente)"
        rows.append({
            "Categoria": cat,
            "Caminho_Ficheiro": rel,
            "Linhas": n_lin,
            "Colunas": n_col,
            "Primeiras_Colunas": cols_str,
            "Funcao_no_Projecto_e_Dashboard": desc,
        })
    return pd.DataFrame(rows)


def gerar_excel_treino_teste() -> Path:
    """Cria docs/dados_organizados/datasets_treino_teste_organizados.xlsx separando Treino (80%) vs Teste (20%)."""
    df_dic = _catalogo_variaveis()

    sev_v2 = pd.read_csv(C.TREINO_SEV)
    sev_cal = pd.read_csv(C.TREINO_SEV_CALIBRADO)
    sev_v2["Fonte_Simulacao"] = "v2_guiada"
    if "Fonte_Simulacao" not in sev_cal.columns:
        sev_cal["Fonte_Simulacao"] = "v3_calibrada_real"

    cam_v2 = pd.read_csv(C.TREINO_CAMADAS)
    cam_cal = pd.read_csv(C.TREINO_CAMADAS_CALIBRADO)
    cam_v2["Fonte_Simulacao"] = "v2_guiada"
    if "Fonte_Simulacao" not in cam_cal.columns:
        cam_cal["Fonte_Simulacao"] = "v3_calibrada_real"

    # Mesma divisão determinística GroupShuffleSplit(test_size=0.20, random_state=42)
    gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=C.SEED)
    tr1, te1 = next(gss.split(sev_v2, groups=sev_v2["SEV_ID"]))
    tr2, te2 = next(gss.split(sev_cal, groups=sev_cal["SEV_ID"]))
    ids_tr = set(sev_v2.iloc[tr1]["SEV_ID"]) | set(sev_cal.iloc[tr2]["SEV_ID"])
    ids_te = set(sev_v2.iloc[te1]["SEV_ID"]) | set(sev_cal.iloc[te2]["SEV_ID"])

    sev_all = pd.concat([sev_v2, sev_cal], ignore_index=True)
    sev_all.insert(1, "Particao", np.where(sev_all["SEV_ID"].isin(ids_te), "TESTE (20%)", "TREINO (80%)"))

    # Treino (1680 SEVs) e Teste (420 SEVs enriquecido com previsões + N9)
    df_treino_sev = sev_all[sev_all["Particao"] == "TREINO (80%)"].copy()
    if C.RESUMO_SEV.exists() and getattr(C, "FONTE_DADOS", "sintetico") == "sintetico":
        df_teste_sev = pd.read_csv(C.RESUMO_SEV)
        df_teste_sev.insert(1, "Particao", "TESTE (20%)")
    else:
        df_teste_sev = sev_all[sev_all["Particao"] == "TESTE (20%)"].copy()

    df_teste_cam = pd.read_csv(C.PREVISOES_CAMADAS_DEMO) if C.PREVISOES_CAMADAS_DEMO.exists() else pd.DataFrame()
    if not df_teste_cam.empty:
        df_teste_cam.insert(1, "Particao", "TESTE (20%)")

    # Amostra legível de treino por camadas (primeiras 100 SEVs v2 + primeiras 100 SEVs calibrado = 1 000 linhas)
    ids_am_v2 = sev_v2.iloc[tr1]["SEV_ID"].head(100).tolist()
    ids_am_cal = sev_cal.iloc[tr2]["SEV_ID"].head(100).tolist()
    df_treino_cam_amostra = pd.concat([
        cam_v2[cam_v2["SEV_ID"].isin(ids_am_v2)],
        cam_cal[cam_cal["SEV_ID"].isin(ids_am_cal)],
    ], ignore_index=True)
    df_treino_cam_amostra.insert(1, "Particao", "TREINO (80% — Amostra 1 000 camadas)")

    resumo_div = pd.DataFrame([
        {
            "Fonte": "v2_guiada (simulador MAP com prior geológico)",
            "Total_SEVs": len(sev_v2),
            "Treino_80pct_SEVs": len(tr1),
            "Treino_Camadas": len(tr1) * 5,
            "Teste_20pct_SEVs": len(te1),
            "Teste_Camadas": len(te1) * 5,
            "Finalidade": "Ensinar leis petrofísicas limpas (Lei de Archie + Dar-Zarrouk).",
        },
        {
            "Fonte": "v3_calibrada_real (geometria e ruído das .stg reais)",
            "Total_SEVs": len(sev_cal),
            "Treino_80pct_SEVs": len(tr2),
            "Treino_Camadas": len(tr2) * 5,
            "Teste_20pct_SEVs": len(te2),
            "Teste_Camadas": len(te2) * 5,
            "Finalidade": "Adaptar os modelos à inversão livre BIC (3–4 camadas → 5L) e ruído de campo.",
        },
        {
            "Fonte": "TOTAL COMBINADO (v2 + calibrado -> modelos/v2cal/)",
            "Total_SEVs": len(sev_all),
            "Treino_80pct_SEVs": len(ids_tr),
            "Treino_Camadas": len(ids_tr) * 5,
            "Teste_20pct_SEVs": len(ids_te),
            "Teste_Camadas": len(ids_te) * 5,
            "Finalidade": "1 680 SEVs no treino (GroupKFold 5x) e 420 SEVs cegas no teste (zero interseção).",
        },
    ])

    df_prev_det = pd.read_csv(C.DIR_RESULTADOS / "previsoes_sev_demo.csv") if (C.DIR_RESULTADOS / "previsoes_sev_demo.csv").exists() else pd.DataFrame()
    df_inv = _inventario_ficheiros()

    out_path = OUT_DIR / "datasets_treino_teste_organizados.xlsx"
    return _escrever_excel_multi_aba(
        out_path,
        [
            ("Dicionario_Variaveis", df_dic, None),
            ("Inventario_Ficheiros", df_inv, None),
            ("Divisao_Treino_vs_Teste", resumo_div, None),
            ("Teste_SEVs_420", df_teste_sev, "Particao"),
            ("Dashboard_Previsoes_62col", df_prev_det, "N9_estabilidade"),
            ("Teste_Camadas_2100", df_teste_cam, "Particao"),
            ("Treino_SEVs_1680", df_treino_sev, "Particao"),
            ("Treino_Camadas_Amostra", df_treino_cam_amostra, "Particao"),
        ],
    )


def gerar_todos_excels_organizados() -> tuple[Path, Path]:
    h_antes = _hashes_real()
    p_reais = gerar_excel_dados_reais()
    p_tt = gerar_excel_treino_teste()
    h_depois = _hashes_real()
    assert h_antes == h_depois, "ERRO CRÍTICO: ficheiros em data/real/ foram alterados!"
    logger.info("Excels organizados gerados em %s (data/real/ 100%% intacta):", OUT_DIR)
    logger.info("  1. %s (%d KB)", p_reais, p_reais.stat().st_size // 1024)
    logger.info("  2. %s (%d KB)", p_tt, p_tt.stat().st_size // 1024)
    return p_reais, p_tt


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    gerar_todos_excels_organizados()
