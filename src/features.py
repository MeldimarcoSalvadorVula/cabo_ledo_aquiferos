# -*- coding: utf-8 -*-
"""features.py — Carregamento e preparação de features para treino e inferência real.

Lê os datasets de treino já pré-processados (camadas e SEV) v2 e calibrados (v3),
e fornece construir_features_reais() para passar SEVs reais (inversão de 5 camadas)
exactamente pelas mesmas fórmulas sem contexto geográfico (A4).
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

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


# ── Carregamento v2 e calibrado (A6) ────────────────────────────────────────


def _garantir_espessura_aquifero(df_sev: pd.DataFrame) -> pd.DataFrame:
    """Calcula coluna auxiliar _espessura_aquifero se topo e base existirem."""
    df = df_sev.copy()
    if "y_Depth_Aquifer_Base_m" in df.columns and "y_Depth_To_Aquifer_Top_m" in df.columns:
        m = df["y_Depth_Aquifer_Base_m"].notna() & df["y_Depth_To_Aquifer_Top_m"].notna()
        df.loc[m, "_espessura_aquifero"] = (
            df.loc[m, "y_Depth_Aquifer_Base_m"] - df.loc[m, "y_Depth_To_Aquifer_Top_m"]
        )
    return df


def _split_por_sev(df_sev: pd.DataFrame) -> tuple[set, set]:
    """Divisão determinística treino/teste ao nível de SEV_ID (semente 42)."""
    ids = df_sev["SEV_ID"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=config.SEED)
    tr_i, te_i = next(gss.split(ids, groups=ids))
    return set(ids[tr_i]), set(ids[te_i])


def carregar_dados_por_fonte() -> dict:
    """Carrega dados v2 e calibrados, garantindo Fonte_Simulacao e splits independentes.

    Em A6: divide por SEV_ID em cada fonte (semente 42), preenche Fonte_Simulacao='v2_guiada'
    nos dados v2, e mantém os conjuntos de teste separados.
    """
    variaveis = get_feature_lists()

    # Dados v2
    C_v2 = pd.read_csv(config.TREINO_CAMADAS)
    S_v2 = _garantir_espessura_aquifero(pd.read_csv(config.TREINO_SEV))
    if "Fonte_Simulacao" not in C_v2.columns:
        C_v2["Fonte_Simulacao"] = "v2_guiada"
    if "Fonte_Simulacao" not in S_v2.columns:
        S_v2["Fonte_Simulacao"] = "v2_guiada"

    _validar_colunas(C_v2, variaveis["camadas_base"] + variaveis["contexto"] + variaveis["alvos_camada"], "treino_camadas")
    _validar_colunas(S_v2, variaveis["sev_base"] + variaveis["contexto"] + variaveis["alvos_sev"], "treino_sev")

    tr_v2, te_v2 = _split_por_sev(S_v2)

    # Dados calibrados (A6)
    tem_calibrado = config.TREINO_CAMADAS_CALIBRADO.exists() and config.TREINO_SEV_CALIBRADO.exists()
    if tem_calibrado:
        C_cal = pd.read_csv(config.TREINO_CAMADAS_CALIBRADO)
        S_cal = _garantir_espessura_aquifero(pd.read_csv(config.TREINO_SEV_CALIBRADO))
        if "Fonte_Simulacao" not in C_cal.columns:
            C_cal["Fonte_Simulacao"] = "v3_calibrada_real"
        if "Fonte_Simulacao" not in S_cal.columns:
            S_cal["Fonte_Simulacao"] = "v3_calibrada_real"
        tr_cal, te_cal = _split_por_sev(S_cal)
    else:
        C_cal, S_cal = pd.DataFrame(), pd.DataFrame()
        tr_cal, te_cal = set(), set()

    return {
        "variaveis": variaveis,
        "C_v2": C_v2,
        "S_v2": S_v2,
        "C_v2_tr": C_v2[C_v2.SEV_ID.isin(tr_v2)].copy(),
        "C_v2_te": C_v2[C_v2.SEV_ID.isin(te_v2)].copy(),
        "S_v2_tr": S_v2[S_v2.SEV_ID.isin(tr_v2)].copy(),
        "S_v2_te": S_v2[S_v2.SEV_ID.isin(te_v2)].copy(),
        "tr_ids_v2": tr_v2,
        "te_ids_v2": te_v2,
        "tem_calibrado": tem_calibrado,
        "C_cal": C_cal,
        "S_cal": S_cal,
        "C_cal_tr": C_cal[C_cal.SEV_ID.isin(tr_cal)].copy() if tem_calibrado else pd.DataFrame(),
        "C_cal_te": C_cal[C_cal.SEV_ID.isin(te_cal)].copy() if tem_calibrado else pd.DataFrame(),
        "S_cal_tr": S_cal[S_cal.SEV_ID.isin(tr_cal)].copy() if tem_calibrado else pd.DataFrame(),
        "S_cal_te": S_cal[S_cal.SEV_ID.isin(te_cal)].copy() if tem_calibrado else pd.DataFrame(),
        "tr_ids_cal": tr_cal,
        "te_ids_cal": te_cal,
    }


# ── Função principal ────────────────────────────────────────────────────────


def construir_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega e valida os datasets de treino v2 (camadas e SEV).

    Mantém compatibilidade total com v2/v3 e testes de integridade D1.
    """
    variaveis = get_feature_lists()

    # ── Ler CSV de camadas ──
    logger.info("A ler %s …", config.TREINO_CAMADAS)
    df_camadas = pd.read_csv(config.TREINO_CAMADAS)
    logger.info("Dataset camadas: %d linhas × %d colunas.", *df_camadas.shape)

    colunas_camadas = (
        variaveis["camadas_base"]
        + variaveis["contexto"]
        + variaveis["alvos_camada"]
    )
    _validar_colunas(df_camadas, colunas_camadas, "treino_camadas")

    # ── Ler CSV de SEV ──
    logger.info("A ler %s …", config.TREINO_SEV)
    df_sev = pd.read_csv(config.TREINO_SEV)
    logger.info("Dataset SEV: %d linhas × %d colunas.", *df_sev.shape)

    colunas_sev = (
        variaveis["sev_base"]
        + variaveis["contexto"]
        + variaveis["alvos_sev"]
    )
    _validar_colunas(df_sev, colunas_sev, "treino_sev")

    return df_camadas, df_sev


# ── Features para SEVs reais (A4) — idênticas a gerar_dataset.py ────────────


def construir_features_reais(
    inv5_df: pd.DataFrame,
    curvas_df: pd.DataFrame | None = None,
    excluir_parciais: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Constrói exactamente as 15 features de camada e 28 de SEV para dados reais.

    Implementa as mesmas equações de `src/gerar_dataset.construir_features()`:
      - Usa `RMS_ajuste_pct` -> `Fit_RMS_Percent`
      - Sem contexto geográfico (`Dist_Costa_m` / `Dist_Lagoa_m` não entram)
      - Camada 5 (substrato): `Is_Substrate = 1`, `Layer_Thickness_m = NaN`,
        S e T das camadas 1..4 apenas (nunca usa espessura fictícia de 200 m).

    Retorna (df_camadas_reais, df_sev_reais).
    """
    if inv5_df is None or len(inv5_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    cam = inv5_df.copy()
    if excluir_parciais:
        cam = cam[~cam["SEV_ID"].astype(str).str.contains("parcial", case=False, na=False)].copy()
    if len(cam) == 0:
        return pd.DataFrame(), pd.DataFrame()

    # Filtrar apenas SEVs com exactamente 5 camadas
    counts = cam.groupby("SEV_ID").size()
    valid_sevs = counts[counts == 5].index.tolist()
    cam = cam[cam["SEV_ID"].isin(valid_sevs)].copy()
    if len(cam) == 0:
        return pd.DataFrame(), pd.DataFrame()

    cam = cam.sort_values(["SEV_ID", "Layer_Index"]).reset_index(drop=True)
    cam["True_Resistivity_Ohm_m"] = pd.to_numeric(cam["True_Resistivity_Ohm_m"], errors="coerce").clip(lower=0.1)
    cam["Layer_Top_Depth_m"] = pd.to_numeric(cam["Layer_Top_Depth_m"], errors="coerce")
    cam["Layer_Bottom_Depth_m"] = pd.to_numeric(cam["Layer_Bottom_Depth_m"], errors="coerce")

    if "Fit_RMS_Percent" not in cam.columns:
        if "RMS_ajuste_pct" in cam.columns:
            cam["Fit_RMS_Percent"] = pd.to_numeric(cam["RMS_ajuste_pct"], errors="coerce").fillna(10.0)
        else:
            cam["Fit_RMS_Percent"] = 10.0

    # Garantir que camada 5 (substrato) tem Layer_Bottom_Depth_m = NaN
    cam.loc[cam["Layer_Index"] == 5, "Layer_Bottom_Depth_m"] = np.nan

    g = cam.groupby("SEV_ID", sort=False)
    cam["log10_Resistivity"] = np.log10(cam["True_Resistivity_Ohm_m"])
    cam["Layer_Thickness_m"] = (cam["Layer_Bottom_Depth_m"] - cam["Layer_Top_Depth_m"]).clip(lower=0.05)
    cam.loc[cam["Layer_Bottom_Depth_m"].isna(), "Layer_Thickness_m"] = np.nan
    cam["Is_Substrate"] = cam["Layer_Bottom_Depth_m"].isna().astype(int)

    h_eff = cam["Layer_Thickness_m"].fillna(0.0)
    cam["Longitudinal_Conductance_S"] = h_eff / cam["True_Resistivity_Ohm_m"]
    cam["Transverse_Resistance_Ohm_m2"] = h_eff * cam["True_Resistivity_Ohm_m"]
    cam["Layer_Mid_Depth_m"] = cam["Layer_Top_Depth_m"] + h_eff / 2.0

    prev_lr, next_lr = g["log10_Resistivity"].shift(1), g["log10_Resistivity"].shift(-1)
    prev_rho, next_rho = g["True_Resistivity_Ohm_m"].shift(1), g["True_Resistivity_Ohm_m"].shift(-1)
    prev_z, next_z = g["Layer_Mid_Depth_m"].shift(1), g["Layer_Mid_Depth_m"].shift(-1)

    cam["Log_Contrast_Above"] = (cam["log10_Resistivity"] - prev_lr).fillna(0.0)
    cam["Log_Contrast_Below"] = (next_lr - cam["log10_Resistivity"]).fillna(0.0)
    dz_above = (cam["Layer_Mid_Depth_m"] - prev_z).replace(0, np.nan)
    dz_below = (next_z - cam["Layer_Mid_Depth_m"]).replace(0, np.nan)
    cam["Resistivity_Gradient_Above"] = ((cam["True_Resistivity_Ohm_m"] - prev_rho) / dz_above).fillna(0.0)
    cam["Resistivity_Gradient_Below"] = ((next_rho - cam["True_Resistivity_Ohm_m"]) / dz_below).fillna(0.0)

    cam["Rho_Rank_In_Profile"] = g["True_Resistivity_Ohm_m"].rank(method="first")
    cam["Rho_Rel_To_Profile_Median"] = cam["log10_Resistivity"] - g["log10_Resistivity"].transform("median")
    cam["Cumulative_S_Above"] = g["Longitudinal_Conductance_S"].cumsum() - cam["Longitudinal_Conductance_S"]

    # Features ao nível da SEV
    w = cam.pivot(
        index="SEV_ID",
        columns="Layer_Index",
        values=["True_Resistivity_Ohm_m", "Layer_Thickness_m", "Layer_Bottom_Depth_m"],
    )
    S = pd.DataFrame(index=w.index)
    for i in range(1, 6):
        S[f"log10_rho_{i}"] = np.log10(w[("True_Resistivity_Ohm_m", i)])
    for i in range(1, 5):
        S[f"h_{i}"] = w[("Layer_Thickness_m", i)]
    for i in range(1, 5):
        S[f"base_{i}"] = w[("Layer_Bottom_Depth_m", i)]

    rho = np.column_stack([w[("True_Resistivity_Ohm_m", i)].values for i in range(1, 6)])
    h = np.column_stack([w[("Layer_Thickness_m", i)].values for i in range(1, 5)])
    S["S_total_S"] = (h / rho[:, :4]).sum(axis=1)
    S["T_total_Ohm_m2"] = (h * rho[:, :4]).sum(axis=1)
    H = np.clip(h.sum(axis=1), 1e-6, None)
    S["log10_rho_L"] = np.log10(np.clip(H / np.clip(S["S_total_S"], 1e-9, None), 1e-4, None))
    S["log10_rho_T"] = np.log10(np.clip(S["T_total_Ohm_m2"] / H, 1e-4, None))
    S["Anisotropy_lambda"] = np.sqrt(
        np.clip((S["T_total_Ohm_m2"] / H) / np.clip(H / np.clip(S["S_total_S"], 1e-9, None), 1e-9, None), 1e-4, None)
    )
    S["Idx_Min_Rho"] = rho.argmin(axis=1) + 1
    S["Idx_Max_Rho"] = rho.argmax(axis=1) + 1
    S["log10_rho_min"] = np.log10(rho.min(axis=1))
    S["log10_rho_max"] = np.log10(rho.max(axis=1))

    sg = np.sign(np.diff(np.log10(rho), axis=1))
    S["Curve_Type_Code"] = [int("".join("1" if v > 0 else "0" for v in r), 2) for r in sg]

    # Atributos da curva aparente (QC = ok)
    cur_ok = pd.DataFrame()
    if curvas_df is not None and len(curvas_df) > 0:
        cur_ok = curvas_df.copy()
        if "QC" in cur_ok.columns:
            cur_ok = cur_ok[cur_ok["QC"] == "ok"]

    for sid in S.index:
        sub_c = cur_ok[cur_ok["SEV_ID"] == sid].sort_values("AB_2_m") if len(cur_ok) > 0 else pd.DataFrame()
        if len(sub_c) >= 2:
            # Agregar por mediana por AB/2 para consistência com curvas invertidas
            sub_med = (
                sub_c.groupby("AB_2_m")["Apparent_Resistivity_Ohm_m"]
                .median()
                .reset_index()
                .sort_values("AB_2_m")
            )
            rhoa = np.clip(sub_med["Apparent_Resistivity_Ohm_m"].values, 0.05, None)
            ab2 = np.clip(sub_med["AB_2_m"].values, 0.1, None)
            S.loc[sid, "log10_rhoa_min"] = float(np.log10(rhoa.min()))
            S.loc[sid, "log10_rhoa_max"] = float(np.log10(rhoa.max()))
            S.loc[sid, "log10_rhoa_last"] = float(np.log10(rhoa[-1]))
            k_tail = min(5, len(ab2))
            if k_tail >= 2 and ab2[-1] > ab2[-k_tail]:
                slope = float(np.polyfit(np.log10(ab2[-k_tail:]), np.log10(rhoa[-k_tail:]), 1)[0])
            else:
                slope = 0.0
            S.loc[sid, "Slope_Tail_rhoa"] = slope
            S.loc[sid, "AB2_max_m"] = float(ab2.max())
            S.loc[sid, "N_pontos"] = int(len(sub_c))
        else:
            r_row = rho[list(S.index).index(sid)]
            S.loc[sid, "log10_rhoa_min"] = float(np.log10(r_row.min()))
            S.loc[sid, "log10_rhoa_max"] = float(np.log10(r_row.max()))
            S.loc[sid, "log10_rhoa_last"] = float(np.log10(r_row[-1]))
            S.loc[sid, "Slope_Tail_rhoa"] = 0.0
            S.loc[sid, "AB2_max_m"] = np.nan
            S.loc[sid, "N_pontos"] = 0

    rms_map = cam.groupby("SEV_ID")["Fit_RMS_Percent"].first()
    S["Fit_RMS_Percent"] = S.index.map(rms_map).astype(float)
    S = S.reset_index()
    return cam, S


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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df_cam, df_s = construir_features()
    print(f"Camadas: {df_cam.shape}  |  SEV: {df_s.shape}")
    variaveis = get_feature_lists()
    print(f"Chaves em variaveis.json: {list(variaveis.keys())}")
