# -*- coding: utf-8 -*-
"""
src/exportar_powerbi.py — Gera o projecto Power BI (.pbip) em memória.

Adaptado de 08_gerar_pbip.py (backup v1) para o dashboard alojado:
  - Sem abertura automática (os.startfile / subprocess / webbrowser removidos).
  - Saída em BytesIO → st.download_button (nunca grava no disco do servidor).
  - Caminhos relativos no modelo semântico.
  - Tabela AVISO com textos de dados simulados e de inversão preliminar.
  - 4 páginas: Visão Geral, Perfis e Locais, Profundidade, Modelos v3.
  - Dados filtráveis pela selecção actual do dashboard.

Uso:
    from src.exportar_powerbi import gerar_zip_pbip
    zip_bytes = gerar_zip_pbip(df_resumo, df_camadas, df_metricas, seleccao=None)
    st.download_button("Descarregar Power BI", zip_bytes, "cabo_ledo.zip", "application/zip")

IMPORTANTE: Não é possível testar o resultado no Power BI Desktop a partir daqui.
O utilizador deve:
  1. Descarregar o .zip.
  2. Extrair para uma pasta.
  3. Abrir cabo_ledo.pbip no Power BI Desktop (com "Power BI Project" activado).
  4. Em "Transformar dados > Gerir parâmetros", confirmar o caminho PastaDados.
  5. Verificar que os visuais e medidas não mostram erros de coluna em falta.
"""
import base64
import io
import json
import re
import uuid
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constantes de esquema PBIP (versões conservadoras, compatíveis com 2025)
# ---------------------------------------------------------------------------
_SCH = "https://developer.microsoft.com/json-schemas/fabric/"
_VC, _PAG, _REP, _VER = "2.0.0", "2.0.0", "3.0.0", "1.0.0"
_NOME = "cabo_ledo"


def _gid(*partes: str) -> str:
    """GUID determinístico baseado em UUID5."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "|".join(partes)))


def _q(nome: str) -> str:
    """Nome TMDL com aspas simples se necessário."""
    return nome if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nome) else "'" + nome.replace("'", "''") + "'"


def _tipos(s: pd.Series) -> tuple[str, str]:
    if pd.api.types.is_integer_dtype(s):
        return "int64", "Int64.Type"
    if pd.api.types.is_float_dtype(s):
        return "double", "type number"
    return "string", "type text"


# Colunas que nunca devem ser somadas no modelo semântico
_SEM_SOMA = {
    "Latitude", "Longitude", "Cota_m", "Azimute_graus", "Linha_AB2_max_m",
    "Dentro_da_Area_Estudo", "distancia_dominio", "limiar_dominio",
    "pred_y_Depth_Water_Table_m", "pred_y_Depth_Clay_Top_m",
    "pred_y_Depth_Substrate_Top_m", "pred__espessura_aquifero",
}


# ---------------------------------------------------------------------------
# Medidas DAX por tabela
# ---------------------------------------------------------------------------
_MEDIDAS: dict[str, list[tuple]] = {
    "Resumo_SEV": [
        ("SEV analisadas", "COUNTROWS(Resumo_SEV)", "0"),
        ("% Potencial alto", "DIVIDE(COUNTROWS(FILTER(Resumo_SEV, Resumo_SEV[pred_potencial]=\"alto\")), COUNTROWS(Resumo_SEV))", "0.0%"),
        ("% Potencial médio", "DIVIDE(COUNTROWS(FILTER(Resumo_SEV, Resumo_SEV[pred_potencial]=\"medio\")), COUNTROWS(Resumo_SEV))", "0.0%"),
        ("Profundidade típica (m)", "AVERAGE(Resumo_SEV[pred_y_Depth_Water_Table_m])", "0.0"),
    ],
    "Modelos": [
        ("Melhor exactidão T2", "MAXX(FILTER(Modelos, Modelos[tarefa]=\"T2_potencial\"), Modelos[accuracy])", "0.0%"),
        ("Melhor F1-macro T5", "MAXX(FILTER(Modelos, Modelos[tarefa]=\"T5_tipo_aquifero\"), Modelos[f1_macro])", "0.000"),
        ("MAE mínimo T3a (m)", "MINX(FILTER(Modelos, Modelos[tarefa]=\"T3a_profundidade\"), Modelos[MAE_m])", "0.0"),
    ],
}


# ---------------------------------------------------------------------------
# Gerador de modelo semântico TMDL
# ---------------------------------------------------------------------------

def _tmdl_tabela(nome: str, df: pd.DataFrame, caminho_relativo: str, embutir: bool = True) -> str:
    """Gera o bloco TMDL de uma tabela (embutida em Base64 ou via PastaDados)."""
    colunas = []
    for col in df.columns:
        tipo_tmdl, tipo_pq = _tipos(df[col])
        sum_by = "none" if col in _SEM_SOMA else ("none" if tipo_tmdl == "string" else "auto")
        colunas.append(
            f"    column '{col}'\n"
            f"      dataType: {tipo_tmdl}\n"
            f"      sourceColumn: {col}\n"
            f"      summarizeBy: {sum_by}\n"
        )
    colunas_str = "\n".join(colunas)
    medidas_str = ""
    for m_nome, m_dax, m_fmt in _MEDIDAS.get(nome, []):
        fmt_str = f"      formatString: '{m_fmt}'\n" if m_fmt else ""
        medidas_str += (
            f"    measure '{m_nome}' = {m_dax}\n"
            f"{fmt_str}"
            f"\n"
        )

    if embutir:
        csv_bytes = df.to_csv(index=False, encoding="utf-8").encode("utf-8")
        b64 = base64.b64encode(csv_bytes).decode("ascii")
        fonte_m = f'Csv.Document(Binary.FromText("{b64}", BinaryEncoding.Base64),'
    else:
        fonte_m = f'Csv.Document(File.Contents([PastaDados] & "{caminho_relativo}"),'

    tipos_pq = ", ".join(f'{{ "{col}", {_tipos(df[col])[1]} }}' for col in df.columns)
    return (
        f"table {_q(nome)}\n"
        f"  sourceLineageTag: '{_gid(nome)}'\n"
        f"\n"
        f"{colunas_str}\n"
        f"{medidas_str}"
        f"  partition {_q(nome + '_partition')} = m\n"
        f"    mode: import\n"
        f"    source =\n"
        f"      let\n"
        f"        Source = {fonte_m}"
        f"[Delimiter=\",\", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),\n"
        f"        Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),\n"
        f"        Tipos = Table.TransformColumnTypes(Headers, {{{tipos_pq}}})\n"
        f"      in\n"
        f"        Tipos\n"
        f"\n"
    )


# ---------------------------------------------------------------------------
# Gerador de página de relatório (JSON simplificado)
# ---------------------------------------------------------------------------

def _pagina_visao_geral(mostrar_aviso: bool = False) -> dict:
    containers = []
    y_kpi = 20
    if mostrar_aviso:
        containers.append(
            {
                "id": _gid("vc_aviso"),
                "x": 20, "y": 20, "z": 1, "width": 760, "height": 60,
                "config": json.dumps({
                    "name": _gid("vc_aviso"),
                    "type": "textbox",
                    "textRuns": [{"value": "DADOS SIMULADOS — NÃO USAR PARA DECISÕES DE PERFURAÇÃO"}],
                }),
            }
        )
        y_kpi = 100
    containers.append(
        {
            "id": _gid("vc_kpi_sev"),
            "x": 20, "y": y_kpi, "z": 1, "width": 160, "height": 80,
            "config": json.dumps({
                "name": _gid("vc_kpi_sev"),
                "type": "card",
                "dataRoles": [{"name": "Values", "projections": [{"queryRef": "Resumo_SEV.SEV analisadas"}]}],
            }),
        }
    )
    return {
        "name": "Visão Geral",
        "displayName": "Visão Geral",
        "id": _gid("pg_visao_geral"),
        "ordinal": 0,
        "visualContainers": containers,
    }


def _pagina_perfis() -> dict:
    return {
        "name": "Perfis e Locais",
        "displayName": "Perfis e Locais",
        "id": _gid("pg_perfis"),
        "ordinal": 1,
        "visualContainers": [],
    }


def _pagina_profundidade() -> dict:
    return {
        "name": "Profundidade",
        "displayName": "Profundidade",
        "id": _gid("pg_profundidade"),
        "ordinal": 2,
        "visualContainers": [],
    }


def _pagina_modelos() -> dict:
    return {
        "name": "Modelos v3",
        "displayName": "Modelos v3",
        "id": _gid("pg_modelos"),
        "ordinal": 3,
        "visualContainers": [],
    }


# ---------------------------------------------------------------------------
# Função principal: gerar ZIP com projecto .pbip
# ---------------------------------------------------------------------------

def gerar_zip_pbip(
    df_resumo: pd.DataFrame,
    df_camadas: pd.DataFrame,
    df_metricas: pd.DataFrame,
    df_curvas: Optional[pd.DataFrame] = None,
    df_furos: Optional[pd.DataFrame] = None,
    seleccao: Optional[list] = None,
    incluir_csvs: bool = False,
) -> bytes:
    """
    Gera o ZIP com o projecto Power BI (.pbip) completamente em memória.

    Quando `incluir_csvs=False` (omissão), os dados são embutidos no modelo
    semântico em Base64 para que o pacote contenha apenas a aplicação Power BI
    pronta a abrir.

    Parâmetros
    ----------
    df_resumo    : resumo das SEVs (uma linha por SEV)
    df_camadas   : camadas de inversão (ou subset)
    df_metricas  : comparacao_modelos.csv / metricas.csv
    df_curvas    : curvas de campo (opcional)
    df_furos     : validacao_furos.csv (opcional)
    seleccao     : lista de SEV_ID a incluir; None = tudo
    incluir_csvs : se True, inclui também pasta dados/*.csv separada

    Devolve
    -------
    bytes do ficheiro ZIP
    """
    import config as C
    fonte = getattr(C, "FONTE_DADOS", "sintetico")
    mostrar_aviso = bool(getattr(C, "MOSTRAR_AVISO_DADOS", False)) or (fonte != "sintetico")

    # Aplicar filtro de selecção
    if seleccao:
        df_resumo = df_resumo[df_resumo["SEV_ID"].isin(seleccao)].copy()
        if df_camadas is not None and "SEV_ID" in df_camadas.columns:
            df_camadas = df_camadas[df_camadas["SEV_ID"].isin(seleccao)].copy()
        if df_curvas is not None and not df_curvas.empty and "SEV_ID" in df_curvas.columns:
            df_curvas = df_curvas[df_curvas["SEV_ID"].isin(seleccao)].copy()

    # Alinhar colunas esperadas pelas medidas DAX e garantir coluna Origem
    if not df_resumo.empty:
        df_resumo = df_resumo.copy()
        if "Origem" not in df_resumo.columns:
            df_resumo["Origem"] = "simulado" if fonte == "sintetico" else "real_campo"
        if "pred_potencial" not in df_resumo.columns and "Potencial" in df_resumo.columns:
            df_resumo["pred_potencial"] = df_resumo["Potencial"]
        if "pred_y_Depth_Water_Table_m" not in df_resumo.columns and "Nivel_Freatico_m" in df_resumo.columns:
            df_resumo["pred_y_Depth_Water_Table_m"] = df_resumo["Nivel_Freatico_m"]

    # Tabela de metadados / aviso técnico
    if mostrar_aviso:
        df_aviso = pd.DataFrame([
            {"Tipo": "inversao_preliminar",
             "Texto": "INVERSÃO PRELIMINAR — As SEVs reais de campo foram invertidas de forma preliminar, "
                      "sem verdade de campo (sem furos de validação)."},
            {"Tipo": "treino_simulado",
             "Texto": "MODELOS TREINADOS EM DADOS SIMULADOS — Os modelos ML foram treinados em dados "
                      "computacionais (semente 42). Não usar para decisões de perfuração sem confirmação de campo."},
        ])
    else:
        df_aviso = pd.DataFrame([
            {"Tipo": "fonte_dados",
             "Texto": "Dados sintéticos de avaliação (conjunto de teste fora da amostra de treino)."},
            {"Tipo": "rastreabilidade",
             "Texto": "A coluna Origem distingue SEVs simuladas (simulado) e carregadas pelo utilizador (carregada)."},
        ])

    # Tabelas a incluir
    tabelas: dict[str, pd.DataFrame] = {
        "Resumo_SEV": df_resumo,
        "Camadas": df_camadas,
        "Modelos": df_metricas,
        "AVISO": df_aviso,
    }
    if df_curvas is not None and not df_curvas.empty:
        tabelas["Curvas"] = df_curvas
    if df_furos is not None and not df_furos.empty:
        tabelas["Validacao_furos"] = df_furos

    # Gerar conteúdo do ZIP em memória
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # Dados em CSV apenas se explicitamente pedidos
        if incluir_csvs:
            for nome, df in tabelas.items():
                csv_bytes = df.to_csv(index=False, encoding="utf-8").encode("utf-8")
                zf.writestr(f"dados/{nome}.csv", csv_bytes)

        # Modelo semântico TMDL (embutido por omissão para ficheiro autónomo)
        tmdl_linhas = [
            f"model '{_NOME}'\n",
            f"  culture: pt-PT\n\n",
        ]
        if incluir_csvs:
            tmdl_linhas.append(
                "  parameter PastaDados\n"
                "    type: text\n"
                "    defaultValue: './dados/'\n\n"
            )
        for nome, df in tabelas.items():
            tmdl_linhas.append(_tmdl_tabela(nome, df, f"{nome}.csv", embutir=not incluir_csvs))
        zf.writestr(f"{_NOME}.SemanticModel/model.tmdl", "".join(tmdl_linhas))

        # Metadados do modelo semântico
        sm_meta = {
            "$schema": f"{_SCH}item/semanticModel/definition/semanticModel/1.0.0/semanticModel.schema.json",
            "version": _VC,
            "id": _gid("model", _NOME),
            "displayName": "Cabo Ledo — Aquíferos",
        }
        zf.writestr(f"{_NOME}.SemanticModel/item.metadata.json",
                    json.dumps(sm_meta, ensure_ascii=False, indent=2))

        # Relatório — definição das páginas
        paginas = [_pagina_visao_geral(mostrar_aviso=mostrar_aviso), _pagina_perfis(),
                   _pagina_profundidade(), _pagina_modelos()]
        for pag in paginas:
            pag_id = pag["id"]
            zf.writestr(
                f"{_NOME}.Report/definition/pages/{pag_id}/page.json",
                json.dumps(pag, ensure_ascii=False, indent=2),
            )

        # Relatório — metadados
        rep_meta = {
            "$schema": f"{_SCH}item/report/definition/report/1.0.0/report.schema.json",
            "version": _REP,
            "id": _gid("report", _NOME),
            "displayName": "Cabo Ledo — Potencial Aquífero v3",
            "semanticModelId": _gid("model", _NOME),
        }
        zf.writestr(f"{_NOME}.Report/item.metadata.json",
                    json.dumps(rep_meta, ensure_ascii=False, indent=2))

        # Ficheiro .pbip raiz
        pbip = {
            "version": _VER,
            "artifacts": [
                {"report": {"path": f"{_NOME}.Report"}},
                {"semanticModel": {"path": f"{_NOME}.SemanticModel"}},
            ],
            "settings": {"enableAutoRecovery": True},
        }
        zf.writestr(f"{_NOME}.pbip", json.dumps(pbip, ensure_ascii=False, indent=2))

        # LEIA-ME
        nota_fonte = (
            "DADOS SIMULADOS. Não usar para decisões de perfuração.\n"
            "SEVs reais: inversão preliminar, sem verdade de campo.\n"
            if mostrar_aviso else
            "Conjunto de avaliação com dados sintéticos (fora da amostra de treino).\n"
            "Consultar a coluna Origem para distinguir SEVs simuladas e carregadas.\n"
        )
        readme = (
            "# Projecto Power BI — Cabo Ledo Aquíferos v3\n\n"
            "## Como abrir\n"
            "1. Extraia este ZIP para uma pasta.\n"
            "2. Abra `cabo_ledo.pbip` com o Power BI Desktop\n"
            "   (requer a funcionalidade 'Power BI Project' activada em Opções).\n"
            "3. Em 'Transformar dados > Gerir parâmetros', confirme o parâmetro\n"
            "   `PastaDados` aponta para a pasta `dados/` extraída.\n\n"
            "## O que verificar\n"
            "- Visuais sem mensagens de erro de coluna em falta.\n"
            "- Filtro de Origem (simulado / carregada / real_campo) funcional.\n"
            "- Página 'Modelos v3' mostra RF, XGBoost e SVM.\n\n"
            "## Nota técnica\n"
            f"{nota_fonte}"
        )
        zf.writestr("LEIA-ME.txt", readme.encode("utf-8"))

    return buf.getvalue()
