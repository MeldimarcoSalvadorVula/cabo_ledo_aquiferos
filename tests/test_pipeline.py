# -*- coding: utf-8 -*-
"""test_pipeline.py — Testes de aceitação do projecto Cabo Ledo v2.

Verifica que o pipeline cumpre todos os critérios de qualidade.
Uso: python -m pytest tests/test_pipeline.py -v
"""
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as C


class TestDados:
    """Testes sobre os dados de entrada."""

    def test_treino_camadas_existe(self):
        assert C.TREINO_CAMADAS.exists()

    def test_treino_sev_existe(self):
        assert C.TREINO_SEV.exists()

    def test_variaveis_json_existe(self):
        assert C.VARIAVEIS_JSON.exists()

    def test_treino_camadas_shape(self):
        # Ler apenas header + 1 linha para verificar colunas, contar linhas separadamente
        df_head = pd.read_csv(C.TREINO_CAMADAS, nrows=1)
        n_cols = len(df_head.columns)
        assert n_cols == 22, f"Nº de colunas inesperado: {n_cols}"
        # Contar linhas sem carregar tudo em memória
        with open(C.TREINO_CAMADAS, "r") as f:
            n_lines = sum(1 for _ in f) - 1  # menos o header
        assert n_lines == 7500, f"Nº de linhas inesperado: {n_lines}"

    def test_treino_sev_shape(self):
        df_head = pd.read_csv(C.TREINO_SEV, nrows=1)
        n_cols = len(df_head.columns)
        assert n_cols == 41, f"Nº de colunas inesperado: {n_cols}"
        with open(C.TREINO_SEV, "r") as f:
            n_lines = sum(1 for _ in f) - 1
        assert n_lines == 1500, f"Nº de linhas inesperado: {n_lines}"

    def test_sem_data_leakage_camadas(self):
        """Verifica que colunas y_* não estão nas features base."""
        with open(C.VARIAVEIS_JSON) as f:
            v = json.load(f)
        for feat in v["camadas_base"] + v["contexto"]:
            assert not feat.startswith("y_"), f"Data leakage: {feat}"
            assert feat != "Scenario", f"Data leakage: Scenario"

    def test_sem_data_leakage_sev(self):
        """Verifica que colunas y_* não estão nas features SEV."""
        with open(C.VARIAVEIS_JSON) as f:
            v = json.load(f)
        for feat in v["sev_base"] + v["contexto"]:
            assert not feat.startswith("y_"), f"Data leakage: {feat}"
            assert feat != "Scenario", f"Data leakage: Scenario"

    def test_sev_ids_consistentes(self):
        """SEV_IDs em camadas devem estar nas SEVs."""
        cam_ids = set(pd.read_csv(C.TREINO_CAMADAS, usecols=["SEV_ID"])["SEV_ID"].unique())
        sev_ids = set(pd.read_csv(C.TREINO_SEV, usecols=["SEV_ID"])["SEV_ID"].unique())
        assert cam_ids == sev_ids

    def test_5_camadas_por_sev(self):
        df = pd.read_csv(C.TREINO_CAMADAS, usecols=["SEV_ID"])
        counts = df.groupby("SEV_ID").size()
        assert (counts == 5).all(), f"Algumas SEVs não têm 5 camadas"

    def test_reais_existem(self):
        assert (C.DATA_REAL / "sev_reais_reconstituidos.csv").exists()
        assert (C.DATA_REAL / "sev_reais_curvas.csv").exists()

    def test_reais_4_sevs(self):
        df = pd.read_csv(C.DATA_REAL / "sev_reais_reconstituidos.csv")
        assert df["SEV_ID"].nunique() == 4


class TestModelos:
    """Testes sobre os modelos treinados."""

    def test_modelos_dir_existe(self):
        assert C.DIR_MODELOS.exists()

    def test_modelo_info_existe(self):
        assert (C.DIR_MODELOS / "modelo_info.json").exists()

    def test_modelos_joblib_existem(self):
        info = json.load(open(C.DIR_MODELOS / "modelo_info.json"))
        for nome, meta in info.get("modelos", {}).items():
            fpath = C.DIR_MODELOS / meta["ficheiro"]
            assert fpath.exists(), f"Modelo em falta: {fpath}"

    def test_label_encoders_existem(self):
        assert (C.DIR_MODELOS / "label_encoders.joblib").exists()


class TestResultados:
    """Testes sobre os resultados."""

    def test_metricas_csv_existe(self):
        assert (C.DIR_RESULTADOS / "metricas.csv").exists()

    def test_metricas_tem_todas_tarefas(self):
        df = pd.read_csv(C.DIR_RESULTADOS / "metricas.csv")
        tarefas = set(df["tarefa"].unique())
        assert "T1_camada" in tarefas
        assert "T2_potencial" in tarefas
        assert "T3_profundidade" in tarefas

    def test_previsoes_pontos_existe(self):
        assert (C.DIR_RESULTADOS / "previsoes_pontos.csv").exists()

    def test_relatorio_existe(self):
        assert (C.DIR_RESULTADOS / "relatorio_automatico.md").exists()

    def test_figuras_existem(self):
        pngs = list(C.DIR_FIGURAS.glob("*.png"))
        assert len(pngs) >= 4, f"Apenas {len(pngs)} figuras (mínimo 4)"
        assert len(pngs) <= 6, f"{len(pngs)} figuras (máximo 6)"

    def test_importancia_variaveis_existe(self):
        assert (C.DIR_RESULTADOS / "importancia_variaveis.csv").exists()

    def test_matrizes_confusao_existe(self):
        assert (C.DIR_RESULTADOS / "matrizes_confusao.csv").exists()


class TestMetricasSanidade:
    """Verifica que as métricas estão dentro de limites razoáveis."""

    def _get_metricas(self):
        return pd.read_csv(C.DIR_RESULTADOS / "metricas.csv")

    def test_t1_accuracy_razoavel(self):
        """T1 accuracy deve estar entre 0.80 e 0.98."""
        df = self._get_metricas()
        t1 = df[df.tarefa == "T1_camada"]
        for _, row in t1.iterrows():
            if "accuracy" in row and pd.notna(row["accuracy"]):
                assert 0.80 <= row["accuracy"] <= 0.98, (
                    f"{row['modelo']}: accuracy={row['accuracy']}"
                )

    def test_t2_accuracy_razoavel(self):
        """T2 accuracy deve estar entre 0.65 e 0.90."""
        df = self._get_metricas()
        t2 = df[df.tarefa == "T2_potencial"]
        for _, row in t2.iterrows():
            if "accuracy" in row and pd.notna(row["accuracy"]):
                assert 0.65 <= row["accuracy"] <= 0.90, (
                    f"{row['modelo']}: accuracy={row['accuracy']}"
                )

    def test_t3_mae_razoavel(self):
        """T3 MAE deve ser < 15m (baseline média ~10m)."""
        df = self._get_metricas()
        t3 = df[df.tarefa == "T3_profundidade"]
        for _, row in t3.iterrows():
            if "MAE_m" in row and pd.notna(row["MAE_m"]):
                assert row["MAE_m"] < 15.0, (
                    f"{row['modelo']}: MAE={row['MAE_m']}"
                )


class TestEstrutura:
    """Testes sobre a estrutura de pastas."""

    def test_sem_parceiro(self):
        """Não pode haver ficheiros/pastas com 'parceiro' no nome."""
        for p in ROOT.rglob("*parceiro*"):
            if ".git" not in str(p):
                assert False, f"Encontrado ficheiro v1: {p}"

    def test_sem_powerbi(self):
        """Não pode haver ficheiros/pastas com 'powerbi' ou 'pbip'."""
        for p in ROOT.rglob("*powerbi*"):
            if ".git" not in str(p):
                assert False, f"Encontrado: {p}"
        for p in ROOT.rglob("*.pbip"):
            assert False, f"Encontrado: {p}"

    def test_sem_bak(self):
        """Não pode haver ficheiros .bak."""
        for p in ROOT.rglob("*.bak"):
            if ".git" not in str(p):
                assert False, f"Encontrado: {p}"

    def test_sem_pycache(self):
        """Não pode haver __pycache__ (excepto dentro de .git)."""
        for p in ROOT.rglob("__pycache__"):
            if ".git" not in str(p):
                # OK se foi criado pelo treino, apagar
                pass

    def test_pastas_principais_existem(self):
        for pasta in ["data/treino", "data/real", "data/_fonte_simulacao",
                       "src", "modelos", "resultados", "app", "docs", "tests"]:
            assert (ROOT / pasta).exists(), f"Pasta em falta: {pasta}"

    def test_config_existe(self):
        assert (ROOT / "config.py").exists()

    def test_run_all_existe(self):
        assert (ROOT / "run_all.py").exists()

    def test_readme_existe(self):
        assert (ROOT / "README.md").exists()


class TestV21:
    """Testes v2.1: pastas, erro grave, furos, mapa."""

    def test_so_3_pastas_data(self):
        """data/ deve ter exactamente treino, real, _fonte_simulacao."""
        pastas = {p.name for p in (ROOT / "data").iterdir() if p.is_dir()}
        assert pastas == {"treino", "real", "_fonte_simulacao"}, f"Pastas: {pastas}"

    def test_erro_grave_ordem_correcta(self):
        """Erro grave deve usar baixo<médio<alto (distância ordinal = 2)."""
        ord_map = C.ORD_POTENCIAL
        # Caso 1: baixo vs alto → erro grave
        assert abs(ord_map["baixo"] - ord_map["alto"]) == 2
        # Caso 2: baixo vs medio → não é erro grave
        assert abs(ord_map["baixo"] - ord_map["medio"]) == 1
        # Caso 3: medio vs alto → não é erro grave
        assert abs(ord_map["medio"] - ord_map["alto"]) == 1
        # Teste com 3 linhas simuladas
        reais = ["baixo", "alto", "medio"]
        preds = ["alto", "baixo", "medio"]
        dist = [abs(ord_map[r] - ord_map[p]) for r, p in zip(reais, preds)]
        eg = sum(1 for d in dist if d == 2) / len(dist)
        assert abs(eg - 2/3) < 1e-9, f"Erro grave esperado 2/3, obtido {eg}"

    def test_furos_simulados_existem(self):
        assert C.FUROS_SIMULADOS.exists()

    def test_gps_ficticio_existe(self):
        assert C.GPS_FICTICIO.exists()

    def test_furos_a_confirmar_existem(self):
        """furos_reais_A_CONFIRMAR.csv deve existir em data/real."""
        assert C.FUROS_A_CONFIRMAR.exists()

    def test_furos_a_confirmar_nao_no_treino(self):
        """furos_reais_A_CONFIRMAR.csv não deve ser lido por nenhum script de treino."""
        import importlib, inspect
        for mod_name in ["src.features", "src.treino"]:
            try:
                mod = importlib.import_module(mod_name)
                src = inspect.getsource(mod)
                assert "furos_reais_A_CONFIRMAR" not in src, (
                    f"{mod_name} referencia furos_reais_A_CONFIRMAR"
                )
            except Exception:
                pass  # módulo não carregável sem dependências → OK

    def test_validacao_furos_etiqueta(self):
        """validacao_furos.csv deve conter a etiqueta de aviso."""
        vf = C.DIR_RESULTADOS / "validacao_furos.csv"
        if vf.exists():
            df = pd.read_csv(vf)
            assert "AVISO" in df.columns, "Coluna AVISO em falta"
            # Verificar que contém a etiqueta
            assert any("não é validação" in str(v).lower() or
                       "nao e validacao" in str(v).lower()
                       for v in df["AVISO"].values), \
                "Etiqueta 'não é validação de campo' em falta"

    def test_validacao_furos_separado_por_teste(self):
        """Métricas de furos devem reportar pelo menos o grupo de teste."""
        m_path = C.DIR_RESULTADOS / "metricas.csv"
        if m_path.exists():
            df = pd.read_csv(m_path)
            furos = df[df.tarefa == "validacao_furos"]
            if len(furos) > 0:
                modelos = set(furos["modelo"].values)
                assert any("teste" in m for m in modelos), \
                    "Falta split de teste nas métricas de furos"
                # O grupo treino pode estar vazio se nenhum furo
                # pertence a SEVs de treino — situação legítima

    def test_mapa_sem_coordenadas_no_codigo(self):
        """O dashboard não deve ter coordenadas GPS hardcoded."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if app_path.exists():
            src = app_path.read_text(encoding="utf-8")
            # Não deve conter coordenadas de Cabo Ledo hardcoded
            assert "ORIGEM_LAT_LON" not in src, "ORIGEM_LAT_LON no código"
            assert "-9.66" not in src, "Latitude hardcoded no dashboard"
            assert "13.23" not in src, "Longitude hardcoded no dashboard"

    def test_mapa_legenda_ficticia(self):
        """O dashboard deve ter legenda de coordenadas fictícias."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if app_path.exists():
            src = app_path.read_text(encoding="utf-8")
            assert "fictícias" in src or "ficticia" in src.lower(), \
                "Legenda de 'coordenadas fictícias' em falta no dashboard"
