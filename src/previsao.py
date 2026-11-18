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
        for nome, meta in self.info.get("modelos", {}).items():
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
        probas = modelo.predict_proba(X)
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
        probas = modelo.predict_proba(X)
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

        pred = modelo.predict(X)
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

        linhas.append("")
        linhas.append("🔬 *Estes resultados são baseados em dados SIMULADOS "
                       "e servem como demonstração do método.*")
        return "\n".join(linhas)
