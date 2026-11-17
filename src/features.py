# -*- coding: utf-8 -*-
"""features.py — Carregamento e preparação de features para treino.

Lê os datasets de treino já pré-processados (camadas e SEV) e devolve
DataFrames prontos para modelação. Valida a presença de todas as colunas
esperadas conforme definido em variaveis.json.
"""

import json
import logging
from pathlib import Path

import pandas as pd

# Importar configuração central do projecto
import config

logger = logging.getLogger(__name__)

# Semente global para reprodutibilidade
SEED = 42


# ── Funções auxiliares ──────────────────────────────────────────────────────


def get_feature_lists() -> dict:
    """Lê variaveis.json e devolve dicionário com as listas de variáveis.

    Chaves devolvidas:
        camadas_base, contexto, sev_base,
        classes_camada, alvos_camada, alvos_sev
    """
    caminho_json = config.VARIAVEIS_JSON
    with open(caminho_json, "r", encoding="utf-8") as f:
        dados = json.load(f)

    # Garantir que todas as chaves esperadas existem
    chaves_esperadas = {
        "camadas_base", "contexto", "sev_base",
        "classes_camada", "alvos_camada", "alvos_sev",
    }
    chaves_presentes = set(dados.keys())
    em_falta = chaves_esperadas - chaves_presentes
    if em_falta:
        raise KeyError(
            f"Chaves em falta no variaveis.json: {em_falta}"
        )

    logger.info("Listas de variáveis carregadas de %s", caminho_json)
    return dados


def _validar_colunas(df: pd.DataFrame, colunas_esperadas: list[str],
                     nome_dataset: str) -> None:
    """Verifica se todas as colunas esperadas estão presentes no DataFrame.

    Levanta ValueError se alguma coluna estiver em falta.
    """
    colunas_presentes = set(df.columns)
    em_falta = [c for c in colunas_esperadas if c not in colunas_presentes]
    if em_falta:
        raise ValueError(
            f"Colunas em falta no dataset '{nome_dataset}': {em_falta}"
        )
    logger.info(
        "Validação OK — todas as %d colunas esperadas presentes em '%s'.",
        len(colunas_esperadas), nome_dataset,
    )


# ── Função principal ────────────────────────────────────────────────────────


def construir_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega e valida os datasets de treino (camadas e SEV).

    Os CSVs já contêm todas as features pré-calculadas; esta função
    limita-se a lê-los e confirmar que as colunas esperadas existem.

    Retorna
    -------
    df_camadas : pd.DataFrame
        Dataset ao nível da camada (uma linha por camada por SEV).
    df_sev : pd.DataFrame
        Dataset ao nível da sondagem (uma linha por SEV).
    """
    # Carregar listas de variáveis
    variaveis = get_feature_lists()

    # ── Ler CSV de camadas ──
    logger.info("A ler %s …", config.TREINO_CAMADAS)
    df_camadas = pd.read_csv(config.TREINO_CAMADAS)
    logger.info(
        "Dataset camadas: %d linhas × %d colunas.",
        *df_camadas.shape,
    )

    # Colunas esperadas no dataset de camadas: base + contexto + alvos
    colunas_camadas = (
        variaveis["camadas_base"]
        + variaveis["contexto"]
        + variaveis["alvos_camada"]
    )
    _validar_colunas(df_camadas, colunas_camadas, "treino_camadas")

    # ── Ler CSV de SEV ──
    logger.info("A ler %s …", config.TREINO_SEV)
    df_sev = pd.read_csv(config.TREINO_SEV)
    logger.info(
        "Dataset SEV: %d linhas × %d colunas.",
        *df_sev.shape,
    )

    # Colunas esperadas no dataset SEV: base + contexto + alvos
    colunas_sev = (
        variaveis["sev_base"]
        + variaveis["contexto"]
        + variaveis["alvos_sev"]
    )
    _validar_colunas(df_sev, colunas_sev, "treino_sev")

    return df_camadas, df_sev


# ── Preparação de X, y, groups ──────────────────────────────────────────────


def preparar_X_y(
    df: pd.DataFrame,
    features: list[str],
    alvo: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepara matrizes de entrada para treino/avaliação.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame com features e coluna-alvo.
    features : list[str]
        Nomes das colunas a usar como preditores.
    alvo : str
        Nome da coluna-alvo (target).

    Retorna
    -------
    X : pd.DataFrame
        Matriz de features (sem NaN no alvo).
    y : pd.Series
        Valores do alvo correspondentes.
    groups : pd.Series
        Identificador de grupo (SEV_ID) para GroupKFold, etc.
    """
    # Remover linhas onde o alvo é NaN
    mascara = df[alvo].notna()
    n_removidas = (~mascara).sum()
    if n_removidas > 0:
        logger.info(
            "Removidas %d linhas com NaN na coluna-alvo '%s'.",
            n_removidas, alvo,
        )

    df_limpo = df.loc[mascara].copy()

    X = df_limpo[features]
    y = df_limpo[alvo]
    groups = df_limpo["SEV_ID"]

    logger.info(
        "X: %d × %d | y: %d valores | alvo: '%s'",
        *X.shape, len(y), alvo,
    )
    return X, y, groups


# ── Execução directa (para testes rápidos) ──────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df_cam, df_s = construir_features()
    print(f"Camadas: {df_cam.shape}  |  SEV: {df_s.shape}")
    variaveis = get_feature_lists()
    print(f"Chaves em variaveis.json: {list(variaveis.keys())}")
