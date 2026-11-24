# -*- coding: utf-8 -*-
"""test_pipeline.py — Testes de aceitação do projecto Cabo Ledo v3.

Verifica que o pipeline cumpre todos os critérios de qualidade.
Uso: python -m pytest tests/test_pipeline.py -v
"""
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest
import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as C


# ════════════════════════════════════════════════════════════════════════════════
# D1 — Integridade dos dados
# ════════════════════════════════════════════════════════════════════════════════
class TestDados:
    """Testes sobre os dados de entrada."""

    def test_treino_camadas_existe(self):
        assert C.TREINO_CAMADAS.exists()

    def test_treino_sev_existe(self):
        assert C.TREINO_SEV.exists()

    def test_variaveis_json_existe(self):
        assert C.VARIAVEIS_JSON.exists()

    def test_treino_camadas_shape(self):
        df_head = pd.read_csv(C.TREINO_CAMADAS, nrows=1)
        n_cols = len(df_head.columns)
        assert n_cols == 22, f"Nº de colunas inesperado: {n_cols}"
        with open(C.TREINO_CAMADAS, "r") as f:
            n_lines = sum(1 for _ in f) - 1
        assert n_lines == 7500, f"Nº de linhas inesperado: {n_lines}"

    def test_treino_sev_shape(self):
        """treino_sev.csv tem 1500 linhas e 46 colunas (41 originais + 5 novos y_*)."""
        df_head = pd.read_csv(C.TREINO_SEV, nrows=1)
        n_cols = len(df_head.columns)
        assert n_cols == 46, f"Nº de colunas inesperado: {n_cols} (esperado 46)"
        with open(C.TREINO_SEV, "r") as f:
            n_lines = sum(1 for _ in f) - 1
        assert n_lines == 1500, f"Nº de linhas inesperado: {n_lines}"

    def test_novos_alvos_presentes(self):
        """As 5 novas colunas y_* devem existir em treino_sev.csv."""
        cols = pd.read_csv(C.TREINO_SEV, nrows=0).columns.tolist()
        for alvo in C.ALVOS_NOVOS_SEV:
            assert alvo in cols, f"Coluna {alvo} em falta no treino_sev.csv"

    def test_novos_alvos_nunca_em_X(self):
        """As 5 novas colunas y_* NUNCA devem entrar nas features (D1)."""
        with open(C.VARIAVEIS_JSON, encoding="utf-8") as f:
            v = json.load(f)
        for lista_name in ["camadas_base", "sev_base", "contexto"]:
            if lista_name in v:
                for alvo in C.ALVOS_NOVOS_SEV:
                    assert alvo not in v[lista_name], \
                        f"Data leakage: {alvo} encontrado em {lista_name}"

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
        assert (counts == 5).all(), "Algumas SEVs não têm 5 camadas"

    def test_hash_colunas_entrada_inalteradas(self):
        """As colunas de ENTRADA não mudaram (hash das 28 sev_base + 15 camadas_base)."""
        with open(C.VARIAVEIS_JSON) as f:
            v = json.load(f)
        # Verificar que as features base continuam as mesmas
        assert len(v["sev_base"]) == 28, f"sev_base: {len(v['sev_base'])} (esperado 28)"
        assert len(v["camadas_base"]) == 15, f"camadas_base: {len(v['camadas_base'])} (esperado 15)"
        assert v["sev_base"][0] == "log10_rho_1"
        assert v["sev_base"][-1] == "Fit_RMS_Percent"


# ════════════════════════════════════════════════════════════════════════════════
# D2 — Dados reais
# ════════════════════════════════════════════════════════════════════════════════
class TestDadosReais:
    """Testes sobre os dados reais de campo (D2)."""

    def test_stg_files_exist(self):
        """Os 4 ficheiros .stg devem existir em data/real/."""
        for nome in ["SEV01.stg", "SEV02.stg", "SEV04.stg", "SEV3.stg"]:
            assert (C.DATA_REAL / nome).exists(), f"{nome} em falta"

    def test_curvas_reais_exist(self):
        assert C.REAIS_CURVAS.exists(), "sev_reais_curvas.csv em falta"

    def test_inversao_preliminar_exist(self):
        assert C.REAIS_INVERSAO_PRELIM.exists()

    def test_inversao_5camadas_exist(self):
        assert C.REAIS_INVERSAO_5CAM.exists()

    def test_gps_template_exist(self):
        assert C.REAIS_GPS_TEMPLATE.exists()

    def test_curvas_qc_flag(self):
        """sev_reais_curvas.csv deve ter coluna QC."""
        df = pd.read_csv(C.REAIS_CURVAS)
        assert "QC" in df.columns or "qc" in [c.lower() for c in df.columns], \
            "Coluna QC em falta em sev_reais_curvas.csv"

    def test_inversao_5camadas_3_sevs(self):
        """Inversão a 5 camadas deve ter exactamente 3 SEVs (SEV01, SEV02, SEV04)."""
        df = pd.read_csv(C.REAIS_INVERSAO_5CAM)
        sevs = sorted(df["SEV_ID"].unique())
        assert len(sevs) == 3, f"Esperado 3 SEVs, obtido {len(sevs)}: {sevs}"

    def test_sev_reconstituidos_apagados(self):
        """sev_reais_reconstituidos.csv deve ter sido apagado (A1)."""
        assert not (C.DATA_REAL / "sev_reais_reconstituidos.csv").exists(), \
            "sev_reais_reconstituidos.csv deveria ter sido apagado"


# ════════════════════════════════════════════════════════════════════════════════
# D3 — Verificação de domínio
# ════════════════════════════════════════════════════════════════════════════════
class TestDominio:
    """Testes sobre a verificação de domínio (D3)."""

    def test_previsoes_reais_exist(self):
        assert C.PREVISOES_REAIS.exists(), "previsoes_sev_reais.csv em falta"

    def test_previsoes_reais_colunas(self):
        df = pd.read_csv(C.PREVISOES_REAIS)
        for col in ["SEV_ID", "Dentro_do_dominio", "distancia", "limiar"]:
            assert col in df.columns, f"Coluna {col} em falta em previsoes_sev_reais.csv"

    def test_previsoes_reais_etiqueta(self):
        """Todas as previsões reais devem ter a etiqueta de inversão preliminar (D7)."""
        df = pd.read_csv(C.PREVISOES_REAIS)
        assert "Nota" in df.columns, "Coluna Nota em falta"
        for _, row in df.iterrows():
            nota = str(row.get("Nota", ""))
            assert "preliminar" in nota.lower(), \
                f"{row['SEV_ID']}: falta 'preliminar' na Nota"

    def test_previsoes_reais_3_sevs(self):
        df = pd.read_csv(C.PREVISOES_REAIS)
        assert len(df) == 3, f"Esperado 3 SEVs reais, obtido {len(df)}"


# ════════════════════════════════════════════════════════════════════════════════
# D4 — Novas tarefas (T5, T3b-e)
# ════════════════════════════════════════════════════════════════════════════════
class TestNovasTarefas:
    """Testes sobre T5 e T3b-e (D4)."""

    def _get_metricas(self):
        return pd.read_csv(C.DIR_RESULTADOS / "metricas.csv")

    def test_t5_accuracy_acima_baseline(self):
        """T5 accuracy deve ser superior ao baseline."""
        df = self._get_metricas()
        t5 = df[df.tarefa == "T5_tipo_aquifero"]
        if len(t5) == 0:
            pytest.skip("T5 não treinado")
        bl = t5[t5.modelo == "T5_baseline"]
        best = t5[t5.modelo != "T5_baseline"]
        if len(bl) > 0 and len(best) > 0:
            assert best["accuracy"].max() > bl["accuracy"].max(), \
                "T5 accuracy não supera baseline"

    def test_t5_confusion_matrix_exists(self):
        for modelo in ["rf", "xgb", "svm"]:
            cm = C.DIR_RESULTADOS / f"cm_T5_{modelo}.csv"
            assert cm.exists(), f"Matriz de confusão T5_{modelo} em falta"

    def test_t3b_mae_abaixo_baseline(self):
        df = self._get_metricas()
        t3b = df[df.tarefa.str.startswith("T3b")]
        if len(t3b) == 0:
            pytest.skip("T3b não treinado")
        bl = t3b[t3b.modelo.str.contains("baseline")]
        best = t3b[~t3b.modelo.str.contains("baseline")]
        if len(bl) > 0 and len(best) > 0:
            assert best["MAE_m"].min() < bl["MAE_m"].min(), \
                "T3b MAE não supera baseline"

    def test_t3c_exists(self):
        df = self._get_metricas()
        t3c = df[df.tarefa.str.startswith("T3c")]
        assert len(t3c) > 0, "T3c não encontrado nas métricas"

    def test_t3d_exists(self):
        df = self._get_metricas()
        t3d = df[df.tarefa.str.startswith("T3d")]
        assert len(t3d) > 0, "T3d não encontrado nas métricas"

    def test_t3e_exists(self):
        df = self._get_metricas()
        t3e = df[df.tarefa.str.startswith("T3e")]
        assert len(t3e) > 0, "T3e não encontrado nas métricas"

    def test_svm_models_trained(self):
        """SVM deve ter sido treinado para todas as tarefas de classificação."""
        df = self._get_metricas()
        for tarefa in ["T1_camada", "T2_potencial", "T5_tipo_aquifero"]:
            sub = df[df.tarefa == tarefa]
            svm = sub[sub.modelo.str.contains("svm")]
            assert len(svm) > 0, f"SVM não treinado para {tarefa}"


# ════════════════════════════════════════════════════════════════════════════════
# D5 — AHP
# ════════════════════════════════════════════════════════════════════════════════
class TestAHP:
    """Testes sobre o AHP multicritério (D5)."""

    def test_ahp_template_exists(self):
        assert C.AHP_MATRIZ_TEMPLATE.exists(), "ahp_matriz_TEMPLATE.csv em falta"

    def test_ahp_template_7_criterios(self):
        """A matriz template deve ter 7 critérios (linhas)."""
        df = pd.read_csv(C.AHP_MATRIZ_TEMPLATE)
        assert len(df) == 7, f"N.º de critérios: {len(df)} (esperado 7)"

    def test_ahp_template_is_template(self):
        """O template AHP é para o autor preencher — pode estar vazio (NaN)."""
        df = pd.read_csv(C.AHP_MATRIZ_TEMPLATE)
        # Deve ter pelo menos uma coluna com nomes de critérios
        assert len(df.columns) >= 7, f"Poucas colunas: {len(df.columns)}"


# ════════════════════════════════════════════════════════════════════════════════
# D6 — resumo_sev.csv
# ════════════════════════════════════════════════════════════════════════════════
class TestResumoSEV:
    """Testes sobre resumo_sev.csv (D6)."""

    def test_resumo_sev_exists(self):
        assert C.RESUMO_SEV.exists(), "resumo_sev.csv em falta"

    def test_resumo_sev_rows(self):
        """Deve ter 1500 simuladas + N reais."""
        df = pd.read_csv(C.RESUMO_SEV)
        n_sim = (df["Origem"] == "simulada").sum()
        assert n_sim == 1500, f"Simuladas: {n_sim} (esperado 1500)"
        n_real = (df["Origem"] != "simulada").sum()
        assert n_real >= 3, f"Reais: {n_real} (esperado >= 3)"

    def test_resumo_sev_colunas(self):
        df = pd.read_csv(C.RESUMO_SEV, nrows=1)
        for col in ["SEV_ID", "Origem", "Potencial", "Tipo_Aquifero",
                     "Dentro_do_dominio"]:
            assert col in df.columns, f"Coluna {col} em falta em resumo_sev.csv"


# ════════════════════════════════════════════════════════════════════════════════
# D7 — Etiquetas (dados reais sempre marcados)
# ════════════════════════════════════════════════════════════════════════════════
class TestEtiquetas:
    """Testes sobre a rotulagem correcta de dados reais (D7)."""

    def test_previsoes_reais_todas_com_nota(self):
        if not C.PREVISOES_REAIS.exists():
            pytest.skip("previsoes_sev_reais.csv não existe")
        df = pd.read_csv(C.PREVISOES_REAIS)
        assert df["Nota"].notna().all(), "Algumas SEVs reais sem Nota"

    def test_etiqueta_real_config(self):
        """C.ETIQUETA_REAL deve conter 'preliminar' e 'validação'."""
        assert "preliminar" in C.ETIQUETA_REAL.lower()
        assert "validação" in C.ETIQUETA_REAL.lower() or "validacao" in C.ETIQUETA_REAL.lower()


# ════════════════════════════════════════════════════════════════════════════════
# D8 — Estrutura de pastas
# ════════════════════════════════════════════════════════════════════════════════
class TestEstrutura:
    """Testes sobre a estrutura de pastas (D8)."""

    def test_sem_parceiro(self):
        for p in ROOT.rglob("*parceiro*"):
            if ".git" not in str(p):
                assert False, f"Encontrado ficheiro v1: {p}"

    def test_sem_powerbi(self):
        """v3.2: gerador exportar_powerbi.py permitido, mas sem binários .pbix ou pastas .pbip pré-geradas."""
        for p in ROOT.rglob("*.pbix"):
            if ".git" not in str(p):
                assert False, f"Encontrado ficheiro binário pbix: {p}"
        for p in ROOT.rglob("*.pbip"):
            if ".git" not in str(p):
                assert False, f"Encontrado ficheiro estático pbip: {p}"

    def test_sem_bak(self):
        for p in ROOT.rglob("*.bak"):
            if ".git" not in str(p):
                assert False, f"Encontrado: {p}"

    def test_pastas_principais_existem(self):
        for pasta in ["data/treino", "data/real", "data/_fonte_simulacao",
                       "src", "modelos", "resultados", "app", "docs", "tests"]:
            assert (ROOT / pasta).exists(), f"Pasta em falta: {pasta}"

    def test_so_3_pastas_data(self):
        """data/ deve ter exactamente treino, real, _fonte_simulacao."""
        pastas = {p.name for p in (ROOT / "data").iterdir() if p.is_dir()}
        assert pastas == {"treino", "real", "_fonte_simulacao"}, f"Pastas: {pastas}"

    def test_config_existe(self):
        assert (ROOT / "config.py").exists()

    def test_run_all_existe(self):
        assert (ROOT / "run_all.py").exists()

    def test_readme_existe(self):
        assert (ROOT / "README.md").exists()

    def test_area_geologica_existe(self):
        assert (ROOT / "docs" / "AREA_GEOLOGICA.md").exists()


# ════════════════════════════════════════════════════════════════════════════════
# Modelos
# ════════════════════════════════════════════════════════════════════════════════
class TestModelos:
    """Testes sobre os modelos treinados."""

    def test_modelos_dir_existe(self):
        assert C.DIR_MODELOS.exists()

    def test_label_encoders_existem(self):
        le_path = C.DIR_MODELOS / "label_encoders.joblib"
        assert le_path.exists()
        le = joblib.load(le_path)
        assert "camada" in le
        assert "potencial" in le
        assert "tipo_aquifero" in le

    def test_modelos_essenciais(self):
        """Modelos essenciais devem existir como .joblib."""
        essenciais = [
            "T1_rf_ctx0", "T2_rf_ctx0", "T3_xgb",
            "T4_rf", "T5_xgb",
        ]
        for nome in essenciais:
            p = C.DIR_MODELOS / f"{nome}.joblib"
            assert p.exists(), f"Modelo em falta: {nome}"


# ════════════════════════════════════════════════════════════════════════════════
# Resultados e métricas
# ════════════════════════════════════════════════════════════════════════════════
class TestResultados:
    """Testes sobre os resultados."""

    def test_metricas_csv_existe(self):
        assert (C.DIR_RESULTADOS / "metricas.csv").exists()

    def test_metricas_tem_todas_tarefas_v3(self):
        """Deve ter T1, T2, T5, T3a-e, T4."""
        df = pd.read_csv(C.DIR_RESULTADOS / "metricas.csv")
        tarefas = set(df["tarefa"].unique())
        assert "T1_camada" in tarefas
        assert "T2_potencial" in tarefas
        assert "T5_tipo_aquifero" in tarefas
        assert "T4_salinidade" in tarefas
        # T3a
        assert any("T3a" in t for t in tarefas), "T3a em falta"

    def test_previsoes_pontos_existe(self):
        assert (C.DIR_RESULTADOS / "previsoes_pontos.csv").exists()

    def test_comparacao_modelos_existe(self):
        assert (C.DIR_RESULTADOS / "comparacao_modelos.csv").exists()

    def test_importancia_permutacao(self):
        """Importância por permutação deve existir para T1 e T2 (C3)."""
        imp = pd.read_csv(C.DIR_RESULTADOS / "importancia_variaveis.csv")
        for tarefa in ["T1", "T2"]:
            sub = imp[imp.tarefa == tarefa]
            perm = sub[sub.modelo.str.contains("perm", case=False)]
            assert len(perm) >= 5, \
                f"Importância por permutação insuficiente para {tarefa}: {len(perm)} vars"

    def test_figuras_existem(self):
        pngs = list(C.DIR_FIGURAS.glob("*.png"))
        assert len(pngs) >= 4, f"Apenas {len(pngs)} figuras (mínimo 4)"

    def test_importancia_variaveis_existe(self):
        assert (C.DIR_RESULTADOS / "importancia_variaveis.csv").exists()


# ════════════════════════════════════════════════════════════════════════════════
# Métricas de sanidade
# ════════════════════════════════════════════════════════════════════════════════
class TestMetricasSanidade:
    """Verifica que as métricas estão dentro de limites razoáveis."""

    def _get_metricas(self):
        return pd.read_csv(C.DIR_RESULTADOS / "metricas.csv")

    def test_t1_accuracy_razoavel(self):
        df = self._get_metricas()
        t1 = df[df.tarefa == "T1_camada"]
        for _, row in t1.iterrows():
            if "accuracy" in row and pd.notna(row["accuracy"]):
                assert 0.80 <= row["accuracy"] <= 0.98, \
                    f"{row['modelo']}: accuracy={row['accuracy']}"

    def test_t2_accuracy_razoavel(self):
        df = self._get_metricas()
        t2 = df[df.tarefa == "T2_potencial"]
        for _, row in t2.iterrows():
            if "accuracy" in row and pd.notna(row["accuracy"]):
                assert 0.65 <= row["accuracy"] <= 0.90, \
                    f"{row['modelo']}: accuracy={row['accuracy']}"

    def test_t5_accuracy_razoavel(self):
        df = self._get_metricas()
        t5 = df[(df.tarefa == "T5_tipo_aquifero") & (df.modelo != "T5_baseline")]
        for _, row in t5.iterrows():
            if pd.notna(row.get("accuracy")):
                assert 0.60 <= row["accuracy"] <= 0.95, \
                    f"{row['modelo']}: accuracy={row['accuracy']}"


# ════════════════════════════════════════════════════════════════════════════════
# Dashboard v3
# ════════════════════════════════════════════════════════════════════════════════
class TestDashboard:
    """Testes sobre o dashboard v3."""

    def test_dashboard_version_v3(self):
        app_path = ROOT / "app" / "app_streamlit.py"
        if not app_path.exists():
            pytest.skip("app_streamlit.py não encontrado")
        src = app_path.read_text(encoding="utf-8")
        assert "v3" in src, "Dashboard não tem referência a v3"
        assert "v2.2" not in src, "Dashboard ainda referencia v2.2"

    def test_dashboard_sem_cenario_publico(self):
        """O dashboard não deve mostrar 'Cenário' como texto visível no modo público (C4)."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if not app_path.exists():
            pytest.skip()
        src = app_path.read_text(encoding="utf-8")
        lines = src.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # Ignorar comentários Python
            if stripped.startswith("#"):
                continue
            # Só verificar strings visíveis ao utilizador (HTML/markdown)
            if '"Cenário"' in stripped or "'Cenário'" in stripped:
                # Ignorar se é um comentário inline
                code_before = stripped.split("#")[0] if "#" in stripped else stripped
                if '"Cenário"' not in code_before and "'Cenário'" not in code_before:
                    continue
                # Permitir em blocos técnicos (variáveis, condições)
                if "modo_tecnico" in stripped or "tab_modelos" in stripped:
                    continue
                # Permitir em nomes de variáveis ou atribuições
                if "=" in code_before.split("Cenário")[0][-20:]:
                    continue
                # Verificar se aparece em hover text visível
                if "hover" in stripped.lower() and "f'" in stripped or 'f"' in stripped:
                    assert False, f"Linha {i}: 'Cenário' em hover público"

    def test_dashboard_permutacao(self):
        """Dashboard deve preferir importância por permutação (C3)."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if not app_path.exists():
            pytest.skip()
        src = app_path.read_text(encoding="utf-8")
        assert "perm" in src.lower(), "Dashboard não referencia permutação"

    def test_dashboard_tipo_aquifero(self):
        """Dashboard deve mostrar tipo de aquífero (N3)."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if not app_path.exists():
            pytest.skip()
        src = app_path.read_text(encoding="utf-8")
        assert "tipo_aquifero" in src.lower() or "tipo aquífero" in src.lower()

    def test_dashboard_coordenadas_ficticias(self):
        """O dashboard deve ter legenda de coordenadas fictícias."""
        app_path = ROOT / "app" / "app_streamlit.py"
        if not app_path.exists():
            pytest.skip()
        src = app_path.read_text(encoding="utf-8")
        assert "fictícias" in src or "ficticia" in src.lower()

    def test_formulario_exemplo(self):
        """O formulário com valores de exemplo deve produzir previsão válida."""
        modelo_path = C.DIR_MODELOS / "T2_rf_ctx0.joblib"
        le_path = C.DIR_MODELOS / "label_encoders.joblib"
        if not modelo_path.exists() or not le_path.exists():
            pytest.skip("Modelos não treinados")

        modelo = joblib.load(modelo_path)
        le_dict = joblib.load(le_path)
        le_pot = le_dict["potencial"]

        rhos = [120.0, 45.0, 8.5, 350.0, 15.0]
        hs = [3.0, 12.0, 25.0, 40.0]

        log10_rhos = [np.log10(r) for r in rhos]
        bases = []
        b = 0
        for h_val in hs:
            b += h_val
            bases.append(b)

        S_total = sum(h / r for h, r in zip(hs, rhos[:4]))
        T_total = sum(h * r for h, r in zip(hs, rhos[:4]))
        rho_L = sum(hs) / S_total if S_total > 0 else rhos[0]
        rho_T = T_total / sum(hs) if sum(hs) > 0 else rhos[0]
        aniso = np.sqrt(rho_T / rho_L) if rho_L > 0 else 1.0

        idx_min = int(np.argmin(rhos)) + 1
        idx_max = int(np.argmax(rhos)) + 1

        feature_values = {
            "log10_rho_1": log10_rhos[0], "log10_rho_2": log10_rhos[1],
            "log10_rho_3": log10_rhos[2], "log10_rho_4": log10_rhos[3],
            "log10_rho_5": log10_rhos[4],
            "h_1": hs[0], "h_2": hs[1], "h_3": hs[2], "h_4": hs[3],
            "base_1": bases[0], "base_2": bases[1],
            "base_3": bases[2], "base_4": bases[3],
            "S_total_S": S_total, "T_total_Ohm_m2": T_total,
            "log10_rho_L": np.log10(rho_L), "log10_rho_T": np.log10(rho_T),
            "Anisotropy_lambda": aniso,
            "Idx_Min_Rho": idx_min, "Idx_Max_Rho": idx_max,
            "log10_rho_min": min(log10_rhos), "log10_rho_max": max(log10_rhos),
            "Curve_Type_Code": sum(
                (1 << (3 - i)) for i in range(4)
                if log10_rhos[i + 1] > log10_rhos[i]
            ),
            "log10_rhoa_min": min(log10_rhos),
            "log10_rhoa_max": max(log10_rhos),
            "log10_rhoa_last": log10_rhos[4],
            "Slope_Tail_rhoa": (log10_rhos[4] - log10_rhos[3]) / (hs[3] if hs[3] > 0 else 1),
            "Fit_RMS_Percent": 3.0,
        }

        with open(C.VARIAVEIS_JSON, encoding="utf-8") as f:
            var_lists = json.load(f)
        feats_ctx0 = var_lists["sev_base"]

        X_new = pd.DataFrame([feature_values])[feats_ctx0]
        pred_code = modelo.predict(X_new.values)[0]
        pred_name = le_pot.inverse_transform([pred_code])[0]
        probas = modelo.predict_proba(X_new.values)[0]
        conf = float(np.max(probas))

        assert pred_name in C.CLASSES_POTENCIAL, f"Previsão inválida: {pred_name}"
        assert 0.0 < conf <= 1.0, f"Confiança fora do intervalo: {conf}"
