# -*- coding: utf-8 -*-
"""previsao.py — Classe Predictor para o dashboard.

Carrega modelos treinados e devolve previsões com confiança.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


class Predictor:
    """Carrega modelos e faz previsões para o dashboard."""

    def __init__(self):
        """Carrega modelos e metadados."""
        info_path = C.DIR_MODELOS / "modelo_info.json"
        if not info_path.exists():
            raise FileNotFoundError(
                f"Ficheiro de metadados não encontrado: {info_path}. "
                "Executa run_all.py primeiro."
            )
        with open(info_path, "r", encoding="utf-8") as f:
            self.info = json.load(f)

        self.modelos = {}
        for seccao in ("modelos", "modelos_v2cal"):
            for nome, meta in self.info.get(seccao, {}).items():
                path = C.DIR_MODELOS / meta["ficheiro"]
                if path.exists():
                    self.modelos[nome] = joblib.load(path)

        # LabelEncoders
        le_path = C.DIR_MODELOS / "label_encoders.joblib"
        if le_path.exists():
            self.label_encoders = joblib.load(le_path)
        else:
            self.label_encoders = {}

    def prever_camada(self, X: pd.DataFrame) -> dict:
        """Prevê a classe da camada (T1).

        Parâmetros
        ----------
        X : DataFrame com as colunas de features (camadas_base + contexto)

        Retorna
        -------
        dict com 'classe', 'confianca', 'incerto'
        """
        modelo = self.modelos.get("T1_rf_ctx0_cal") or self.modelos.get("T1_rf_ctx0") or self.modelos.get("T1_xgb_ctx1")
        if modelo is None:
            return {"classe": "indisponível", "confianca": 0.0, "incerto": True}

        le = self.label_encoders.get("camada")
        X_arr = X.values if hasattr(X, "values") else X
        probas = modelo.predict_proba(X_arr)
        idx = np.argmax(probas, axis=1)
        confianca = np.max(probas, axis=1)

        classes = le.inverse_transform(idx) if le else idx
        incerto = confianca < C.LIMIAR_CONFIANCA

        return {
            "classe": classes,
            "confianca": confianca,
            "incerto": incerto,
            "todas_probas": probas
        }

    def prever_potencial(self, X: pd.DataFrame) -> dict:
        """Prevê o potencial hidrogeológico (T2).

        Parâmetros
        ----------
        X : DataFrame com as colunas de features (sev_base + contexto)

        Retorna
        -------
        dict com 'classe', 'confianca', 'incerto'
        """
        modelo = self.modelos.get("T2_rf_ctx0_cal") or self.modelos.get("T2_rf_ctx0") or self.modelos.get("T2_xgb_ctx1")
        if modelo is None:
            return {"classe": "indisponível", "confianca": 0.0, "incerto": True}

        le = self.label_encoders.get("potencial")
        X_arr = X.values if hasattr(X, "values") else X
        probas = modelo.predict_proba(X_arr)
        idx = np.argmax(probas, axis=1)
        confianca = np.max(probas, axis=1)

        classes = le.inverse_transform(idx) if le else idx
        incerto = confianca < C.LIMIAR_CONFIANCA

        return {
            "classe": classes,
            "confianca": confianca,
            "incerto": incerto,
            "todas_probas": probas
        }

    def prever_profundidade(self, X: pd.DataFrame) -> dict:
        """Prevê a profundidade do topo do aquífero (T3).

        Retorna
        -------
        dict com 'profundidade_m', 'metodo'
        """
        modelo = self.modelos.get("T3_xgb")
        if modelo is None:
            return {"profundidade_m": None, "metodo": "indisponível"}

        X_arr = X.values if hasattr(X, "values") else X
        pred = modelo.predict(X_arr)
        return {
            "profundidade_m": pred,
            "metodo": "XGBoost directo"
        }

    def texto_resumo(self, resultado_potencial: dict, resultado_profundidade: dict) -> str:
        """Gera texto de resumo em português simples.

        Para uso no dashboard — linguagem acessível.
        """
        pot = resultado_potencial
        prof = resultado_profundidade

        classe = pot.get("classe", "?")
        if isinstance(classe, np.ndarray):
            classe = classe[0]
        conf = pot.get("confianca", 0)
        if isinstance(conf, np.ndarray):
            conf = conf[0]
        incerto = pot.get("incerto", True)
        if isinstance(incerto, np.ndarray):
            incerto = incerto[0]

        nome_pt = C.NOMES_CLASSES_PT.get(classe, classe)

        linhas = [f"**Potencial hidrogeológico:** {nome_pt}"]
        linhas.append(f"**Confiança do modelo:** {conf:.0%}")

        if incerto:
            linhas.append("⚠️ *Confiança baixa — resultado incerto.*")

        depth = prof.get("profundidade_m")
        if depth is not None:
            d = depth[0] if isinstance(depth, np.ndarray) else depth
            linhas.append(f"**Profundidade estimada do aquífero:** {d:.1f} m")

        if getattr(C, "MOSTRAR_AVISO_DADOS", False):
            linhas.append("")
            linhas.append("*Estes resultados baseiam-se no modelo treinado em dados simulados.*")
        return "\n".join(linhas)


def prever_sev_formulario(inversao_df: pd.DataFrame) -> dict:
    """Faz previsões para uma SEV a partir do DataFrame de inversão em 5 camadas."""
    from src.features import construir_features_reais, get_feature_lists

    try:
        pred = Predictor()
    except FileNotFoundError as exc:
        return {
            "potencial": "indisponível", "confianca": 0.0,
            "tipo_aquifero": "indisponível", "profundidade_m": None,
            "incerto": True, "aviso_dominio": None,
            "erro": str(exc),
        }

    try:
        inv = inversao_df.copy()
        if "SEV_ID" not in inv.columns:
            inv["SEV_ID"] = "FORM_SEV"
        _, df_sev = construir_features_reais(inv, curvas_df=None, excluir_parciais=False)
        fl = get_feature_lists()
        X_df = df_sev[fl["sev_base"]]
        rhos = inv["True_Resistivity_Ohm_m"].astype(float).tolist()
    except Exception as exc:
        return {
            "potencial": "indisponível", "confianca": 0.0,
            "tipo_aquifero": "indisponível", "profundidade_m": None,
            "incerto": True, "aviso_dominio": None,
            "erro": f"Erro ao construir features: {exc}",
        }

    # Previsão de potencial (T2 v2+calibrado prioritário, ctx0)
    m_t2 = (
        pred.modelos.get("T2_potencial_v2cal_cal")
        or pred.modelos.get("T2_potencial_v2cal")
        or pred.modelos.get("T2_rf_ctx0_cal")
        or pred.modelos.get("T2_rf_ctx0")
    )
    le_pot = pred.label_encoders.get("potencial")
    if m_t2 is not None:
        probas2 = m_t2.predict_proba(X_df.values)
        idx2 = int(np.argmax(probas2, axis=1)[0])
        classe = le_pot.inverse_transform([idx2])[0] if le_pot else idx2
        confianca = float(np.max(probas2, axis=1)[0])
        incerto = bool(confianca < C.LIMIAR_CONFIANCA)
        cls_list2 = list(le_pot.classes_) if le_pot is not None else []
        probs_dict = {
            c: float(probas2[0, cls_list2.index(c)])
            for c in ("baixo", "medio", "alto") if c in cls_list2
        }
    else:
        classe, confianca, incerto = "indisponível", 0.0, True
        probs_dict = {}

    # T5 Tipo aquífero
    tipo_aq = "indisponível"
    m_t5 = pred.modelos.get("T5_tipo_aquifero_v2cal") or pred.modelos.get("T5_xgb") or pred.modelos.get("T5_rf")
    le_t5 = pred.label_encoders.get("tipo_aquifero")
    if m_t5 is not None:
        p5 = m_t5.predict(X_df.values)
        tipo_aq = str(le_t5.inverse_transform(p5)[0]) if le_t5 else str(p5[0])

    # Profundidade (T3a ctx0: v2+calibrado prioritário, depois T3a_xgb/T3a_rf)
    profundidade = None
    m_t3 = (
        pred.modelos.get("T3a_v2cal")
        or pred.modelos.get("T3a_xgb_ctx0")
        or pred.modelos.get("T3a_xgb")
        or pred.modelos.get("T3a_rf")
    )
    if m_t3 is not None:
        profundidade = float(max(0.0, m_t3.predict(X_df.values)[0]))

    aviso_dominio = None
    rho_max = max(rhos, default=0)
    if rho_max > 2500 or rho_max < 1:
        aviso_dominio = (
            "⚠️ Resistividade fora do domínio de treino. "
            "As previsões podem não ser fiáveis."
        )

    return {
        "potencial": str(classe or "indisponível"),
        "confianca": confianca,
        "probabilidades": probs_dict,
        "tipo_aquifero": tipo_aq,
        "profundidade_m": profundidade,
        "incerto": incerto,
        "aviso_dominio": aviso_dominio,
        "erro": None,
    }
