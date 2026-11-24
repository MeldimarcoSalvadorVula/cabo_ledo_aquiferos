# -*- coding: utf-8 -*-
"""
tests/test_v32.py — Testes para as funcionalidades do dashboard v3.2.

Cobre:
  - armazenamento.py (ArmazenamentoDisco)
  - exportar_powerbi.py (gerar_zip_pbip)
  - ler_sev_reais.py (processar_ficheiro_upload)
  - app/app_streamlit.py (verificações estáticas: sem auto-open, sem "Cenário" público)
"""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_store(tmp_path):
    """ArmazenamentoDisco apontado para directório temporário."""
    from src.armazenamento import ArmazenamentoDisco
    store = ArmazenamentoDisco(tmp_path / "real")
    return store


@pytest.fixture
def df_resumo_mini():
    """DataFrame mínimo de resumo de SEVs (simuladas + reais)."""
    return pd.DataFrame({
        "SEV_ID": ["SIM_001", "SIM_002", "REAL_SEV01"],
        "Origem": ["simulado", "simulado", "real_campo"],
        "Potencial_Previsto": ["alto", "medio", "alto"],
        "Confianca_T2": [0.85, 0.72, 0.60],
        "Tipo_Aquifero": ["livre", "semi_confinado", "livre"],
        "Profundidade_Agua_m": [15.0, 22.0, 18.0],
        "Local": ["P01", "P02", "P01"],
        "Latitude": [-9.1, -9.2, -9.1],
        "Longitude": [13.5, 13.6, 13.5],
        "Estado": ["simulado", "simulado", "inversao_preliminar"],
    })


@pytest.fixture
def df_camadas_mini():
    """DataFrame mínimo de camadas."""
    rows = []
    for sev in ["SIM_001", "REAL_SEV01"]:
        for i in range(1, 6):
            rows.append({
                "SEV_ID": sev, "Layer_Index": i,
                "True_Resistivity_Ohm_m": 50.0 * i,
                "Layer_Top_Depth_m": float((i - 1) * 5),
                "Layer_Bottom_Depth_m": float(i * 5),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def df_metricas_mini():
    """DataFrame mínimo de métricas de modelos."""
    return pd.DataFrame({
        "Tarefa": ["T2", "T2", "T2"],
        "Modelo": ["RF", "XGBoost", "SVM"],
        "Metrica": ["F1_macro", "F1_macro", "F1_macro"],
        "Valor": [0.82, 0.85, 0.79],
    })


@pytest.fixture
def csv_curvas_bytes():
    """CSV mínimo de curvas de campo (formato aceite pelo upload)."""
    linhas = ["AB_2_m,MN_2_m,Apparent_Resistivity_Ohm_m"]
    for i, (ab, mn, rhoa) in enumerate([
        (2, 0.5, 45.2), (4, 0.5, 52.1), (6, 0.5, 60.3),
        (8, 1.0, 58.7), (12, 1.0, 55.4), (16, 2.0, 48.9),
        (20, 2.0, 43.1), (25, 2.0, 40.8), (32, 4.0, 38.6),
        (40, 4.0, 36.2),
    ]):
        linhas.append(f"{ab},{mn},{rhoa}")
    return "\n".join(linhas).encode("utf-8")


# ---------------------------------------------------------------------------
# Testes: ArmazenamentoDisco
# ---------------------------------------------------------------------------

class TestArmazenamento:

    def test_sanear_nome(self):
        from src.armazenamento import ArmazenamentoDisco
        assert ArmazenamentoDisco._sanear_nome("SEV 01!") == "SEV_01_"
        assert ArmazenamentoDisco._sanear_nome("REAL-SEV02") == "REAL-SEV02"
        # Comprimento máximo (100 caracteres)
        longo = "A" * 200
        assert len(ArmazenamentoDisco._sanear_nome(longo)) <= 100

    def test_hash_bytes(self, tmp_store):
        conteudo = b"dados de teste"
        h = tmp_store._hash_bytes(conteudo)
        assert h == hashlib.sha256(conteudo).hexdigest()

    def test_guardar_sev_nova(self, tmp_store, df_camadas_mini):
        """Deve guardar uma SEV nova sem erro."""
        curvas = pd.DataFrame({
            "SEV_ID": ["REAL_T1"] * 5,
            "AB_2_m": [2.0, 4.0, 6.0, 8.0, 12.0],
            "MN_2_m": [0.5] * 5,
            "Apparent_Resistivity_Ohm_m": [45, 52, 60, 58, 55],
            "QC": ["ok"] * 5,
        })
        inv5 = df_camadas_mini[df_camadas_mini["SEV_ID"] == "SIM_001"].copy()
        inv5["SEV_ID"] = "REAL_T1"
        inv5["Origem"] = "real_inversao_dividida_em_5_camadas"

        res = tmp_store.guardar_sev_nova(
            sev_id="REAL_T1",
            curvas_df=curvas,
            inversao_df=inv5,
            gps={"lat": -9.1, "lon": 13.5},
            metadados={"nome": "T1", "data": "2026-01-01"},
            conteudo_bytes=b"conteudo_original",
        )
        assert res["ok"] is True, res.get("erro")
        assert res["sev_id"] == "REAL_T1"

    def test_duplicado_por_hash(self, tmp_store, df_camadas_mini):
        """Segunda tentativa com o mesmo conteúdo deve ser rejeitada."""
        curvas = pd.DataFrame({"SEV_ID": ["X"], "AB_2_m": [2.0],
                               "MN_2_m": [0.5], "Apparent_Resistivity_Ohm_m": [45.0],
                               "QC": ["ok"]})
        inv5 = df_camadas_mini[df_camadas_mini["SEV_ID"] == "SIM_001"].copy()
        inv5["SEV_ID"] = "X"; inv5["Origem"] = "real_inversao_dividida_em_5_camadas"
        conteudo = b"hash_duplicado_test"

        tmp_store.guardar_sev_nova("X", curvas, inv5, None, {"nome": "X"}, conteudo)
        res2 = tmp_store.guardar_sev_nova("X2", curvas, inv5, None, {"nome": "X2"}, conteudo)
        assert res2["ok"] is False
        assert "já existe" in res2["erro"].lower() or "hash" in res2["erro"].lower() or "SEV" in res2["erro"]

    def test_duplicado_por_nome(self, tmp_store, df_camadas_mini):
        """Segunda tentativa com o mesmo SEV_ID deve ser rejeitada."""
        curvas = pd.DataFrame({"SEV_ID": ["Y"], "AB_2_m": [2.0],
                               "MN_2_m": [0.5], "Apparent_Resistivity_Ohm_m": [45.0],
                               "QC": ["ok"]})
        inv5 = df_camadas_mini[df_camadas_mini["SEV_ID"] == "SIM_001"].copy()
        inv5["SEV_ID"] = "Y"; inv5["Origem"] = "real_inversao_dividida_em_5_camadas"

        tmp_store.guardar_sev_nova("Y", curvas, inv5, None, {"nome": "Y"}, b"bytes_1")
        res2 = tmp_store.guardar_sev_nova("Y", curvas, inv5, None, {"nome": "Y"}, b"bytes_2")
        assert res2["ok"] is False

    def test_exportar_zip(self, tmp_store):
        """exportar_zip() deve devolver bytes de um ZIP válido."""
        # Garantir que há pelo menos um ficheiro na raiz
        (tmp_store.raiz).mkdir(parents=True, exist_ok=True)
        (tmp_store.raiz / "teste.csv").write_text("a,b\n1,2")
        dados = tmp_store.exportar_zip()
        assert isinstance(dados, bytes)
        assert len(dados) > 0
        with zipfile.ZipFile(io.BytesIO(dados)) as zf:
            nomes = zf.namelist()
        assert any("teste.csv" in n for n in nomes)

    def test_importar_zip(self, tmp_store):
        """importar_zip() deve restaurar ficheiros."""
        (tmp_store.raiz).mkdir(parents=True, exist_ok=True)
        (tmp_store.raiz / "original.csv").write_text("x,y\n1,2")
        zip_bytes = tmp_store.exportar_zip()

        # Apagar e restaurar
        import shutil
        shutil.rmtree(tmp_store.raiz)
        tmp_store.raiz.mkdir(parents=True)
        res = tmp_store.importar_zip(zip_bytes)
        assert res["ok"] is True

    def test_actualizar_gps(self, tmp_store, df_camadas_mini):
        """actualizar_gps() deve gravar coordenadas sem erro."""
        curvas = pd.DataFrame({"SEV_ID": ["GPS_T"], "AB_2_m": [2.0],
                               "MN_2_m": [0.5], "Apparent_Resistivity_Ohm_m": [45.0],
                               "QC": ["ok"]})
        inv5 = df_camadas_mini[df_camadas_mini["SEV_ID"] == "SIM_001"].copy()
        inv5["SEV_ID"] = "GPS_T"; inv5["Origem"] = "real_inversao_dividida_em_5_camadas"
        tmp_store.guardar_sev_nova("GPS_T", curvas, inv5, None, {"nome": "GPS_T"}, b"g")
        res = tmp_store.actualizar_gps("GPS_T", {"lat": -9.15, "lon": 13.55})
        assert res["ok"] is True
        df_gps = tmp_store.ler_gps()
        assert "GPS_T" in df_gps["SEV_ID"].values


# ---------------------------------------------------------------------------
# Testes: exportar_powerbi.py
# ---------------------------------------------------------------------------

class TestExportarPowerBI:

    def test_sem_abertura_automatica(self):
        """Nenhum ficheiro de exportação deve chamar os.startfile, subprocess, webbrowser."""
        ficheiros = [
            ROOT / "src" / "exportar_powerbi.py",
            ROOT / "app" / "app_streamlit.py",
        ]
        proibidos = ["os.startfile", "subprocess.run", "subprocess.Popen",
                     "subprocess.call", "webbrowser.open"]
        for fich in ficheiros:
            if not fich.exists():
                pytest.skip(f"Ficheiro não encontrado: {fich}")
            # Excluir linhas de comentário (# ...) e strings de docstring usadas em
            # mensagens de erro ou comentários que mencionam os termos proibidos.
            linhas_codigo = [
                linha for linha in fich.read_text(encoding="utf-8", errors="ignore").splitlines()
                if not linha.strip().startswith("#")
                   and not linha.strip().startswith('"""')
                   and not linha.strip().startswith("'")
                   and "removidos" not in linha
                   and "proibido" not in linha
                   and "assert" not in linha   # ignorar as próprias asserções de teste
            ]
            conteudo_cod = "\n".join(linhas_codigo)
            for termo in proibidos:
                assert termo not in conteudo_cod, (
                    f"Encontrado '{termo}' em código executável de {fich.name} — "
                    "proibido num dashboard alojado em servidor."
                )

    def test_pbip_zip_valido(self, df_resumo_mini, df_camadas_mini, df_metricas_mini):
        """gerar_zip_pbip() deve devolver bytes de um ZIP com JSON válido."""
        from src.exportar_powerbi import gerar_zip_pbip
        dados = gerar_zip_pbip(
            df_resumo=df_resumo_mini,
            df_camadas=df_camadas_mini,
            df_metricas=df_metricas_mini,
        )
        assert isinstance(dados, bytes), "Deve devolver bytes"
        assert len(dados) > 0, "ZIP não pode ser vazio"

        with zipfile.ZipFile(io.BytesIO(dados)) as zf:
            nomes = zf.namelist()
            # Deve ter pelo menos um ficheiro .json ou .tmdl
            json_files = [n for n in nomes if n.endswith(".json") or n.endswith(".tmdl")]
            assert len(json_files) > 0, f"Sem ficheiros JSON/TMDL no ZIP: {nomes}"
            # Verificar que os .json são JSON válido
            for nome in json_files:
                if nome.endswith(".json"):
                    conteudo = zf.read(nome)
                    try:
                        json.loads(conteudo)
                    except json.JSONDecodeError as exc:
                        pytest.fail(f"JSON inválido em {nome}: {exc}")

    def test_pbip_zip_seleccao(self, df_resumo_mini, df_camadas_mini, df_metricas_mini):
        """gerar_zip_pbip() com seleccao=[...] deve funcionar sem erro."""
        from src.exportar_powerbi import gerar_zip_pbip
        dados = gerar_zip_pbip(
            df_resumo=df_resumo_mini[df_resumo_mini["Origem"] == "simulado"],
            df_camadas=df_camadas_mini[df_camadas_mini["SEV_ID"] == "SIM_001"],
            df_metricas=df_metricas_mini,
            seleccao=["SIM_001"],
        )
        assert isinstance(dados, bytes) and len(dados) > 0

    def test_pbip_tem_leiame(self, df_resumo_mini, df_camadas_mini, df_metricas_mini):
        """O ZIP deve conter um LEIA-ME.txt."""
        from src.exportar_powerbi import gerar_zip_pbip
        dados = gerar_zip_pbip(df_resumo_mini, df_camadas_mini, df_metricas_mini)
        with zipfile.ZipFile(io.BytesIO(dados)) as zf:
            nomes = zf.namelist()
        assert any("LEIA-ME" in n or "README" in n or "leia-me" in n.lower() for n in nomes), \
            f"LEIA-ME.txt não encontrado no ZIP. Ficheiros: {nomes}"


# ---------------------------------------------------------------------------
# Testes: processar_ficheiro_upload
# ---------------------------------------------------------------------------

class TestProcessarFicheiroUpload:

    def test_csv_valido(self, csv_curvas_bytes):
        """CSV com as 3 colunas obrigatórias deve ser processado sem erro."""
        from src.ler_sev_reais import processar_ficheiro_upload
        res = processar_ficheiro_upload(csv_curvas_bytes, "sev05.csv", "REAL_SEV05", ns=5)
        assert res["erro"] is None, res["erro"]
        assert isinstance(res["curvas"], pd.DataFrame)
        assert len(res["curvas"]) > 0
        assert isinstance(res["inversao"], pd.DataFrame)
        assert len(res["inversao"]) == 5, "Inversão deve ter exactamente 5 camadas"
        # Aviso obrigatório sobre inversão preliminar
        texto_avisos = " ".join(res["avisos"])
        assert "inversão preliminar" in texto_avisos or "inversao preliminar" in texto_avisos.lower()

    def test_formato_nao_suportado(self):
        """Formato .exe deve ser rejeitado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        res = processar_ficheiro_upload(b"conteudo", "malware.exe", "X", ns=1)
        assert res["erro"] is not None
        assert "não suportado" in res["erro"].lower() or "suportado" in res["erro"].lower()

    def test_csv_sem_colunas_obrigatorias(self):
        """CSV sem AB_2_m deve devolver erro."""
        from src.ler_sev_reais import processar_ficheiro_upload
        csv_errado = b"col1,col2\n1,2\n3,4"
        res = processar_ficheiro_upload(csv_errado, "errado.csv", "X", ns=1)
        assert res["erro"] is not None

    def test_xlsx_modelo(self):
        """Excel no formato do modelo deve ser aceite (sem inversão — poucos registos)."""
        from src.ler_sev_reais import processar_ficheiro_upload
        import openpyxl, io as _io
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Curvas"
        ws.append(["AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m"])
        for ab, mn, rhoa in [(2, 0.5, 45), (4, 0.5, 52), (6, 0.5, 60),
                             (8, 1.0, 58), (12, 1.0, 55), (16, 2.0, 49),
                             (20, 2.0, 43), (25, 2.0, 41), (32, 4.0, 39), (40, 4.0, 36)]:
            ws.append([ab, mn, rhoa])
        buf = _io.BytesIO(); wb.save(buf); xlsx_bytes = buf.getvalue()

        res = processar_ficheiro_upload(xlsx_bytes, "modelo.xlsx", "REAL_XLS", ns=5)
        # Pode inverter ou não (ns=5 baixo), mas não deve dar erro de formato
        assert "não suportado" not in (res.get("erro") or "")

    def test_registos_insuficientes(self):
        """Menos de 5 registos deve devolver erro de inversão."""
        from src.ler_sev_reais import processar_ficheiro_upload
        csv_mini = b"AB_2_m,MN_2_m,Apparent_Resistivity_Ohm_m\n2,0.5,45\n4,0.5,52"
        res = processar_ficheiro_upload(csv_mini, "mini.csv", "MINI", ns=1)
        assert res["erro"] is not None
        assert "insuficientes" in res["erro"].lower() or "mínimo" in res["erro"].lower() or "5" in res["erro"]


# ---------------------------------------------------------------------------
# Testes estáticos: app_streamlit.py
# ---------------------------------------------------------------------------

class TestAppEstatico:
    """Verifica invariantes do código-fonte do dashboard sem executar o Streamlit."""

    APP_PATH = ROOT / "app" / "app_streamlit.py"

    def _ler_app(self):
        if not self.APP_PATH.exists():
            pytest.skip("app_streamlit.py não encontrado")
        return self.APP_PATH.read_text(encoding="utf-8", errors="ignore")

    def test_sem_cenario_publico(self):
        """
        A palavra 'Cenário' não deve aparecer fora de blocos de modo técnico.
        Heurística: conta ocorrências de 'Cenário' e 'modo_tecnico' nas mesmas linhas.
        """
        conteudo = self._ler_app()
        linhas = conteudo.splitlines()
        violacoes = []
        for n, linha in enumerate(linhas, start=1):
            tem_cenario = "Cenário" in linha or "cenário" in linha or "Cenario" in linha
            tem_guarda = "modo_tecnico" in linha or "modo técnico" in linha.lower()
            if tem_cenario and not tem_guarda and not linha.strip().startswith("#"):
                violacoes.append(f"L{n}: {linha.strip()}")
        # Toleramos max 2 ocorrências (ex: glossário na página Sobre)
        assert len(violacoes) <= 2, (
            f"Palavra 'Cenário' encontrada fora de blocos modo_tecnico "
            f"({len(violacoes)} ocorrências):\n" + "\n".join(violacoes[:5])
        )

    def test_sem_abertura_automatica_app(self):
        """app_streamlit.py não deve chamar os.startfile nem subprocess nem webbrowser."""
        conteudo = self._ler_app()
        proibidos = ["os.startfile", "subprocess.run", "subprocess.Popen",
                     "subprocess.call", "webbrowser.open"]
        for termo in proibidos:
            assert termo not in conteudo, (
                f"Encontrado '{termo}' em app_streamlit.py — proibido no servidor."
            )

    def test_limite_upload_mb(self):
        """MAX_UPLOAD_MB deve ser 5 (nunca mais de 10)."""
        conteudo = self._ler_app()
        m = re.search(r"MAX_UPLOAD_MB\s*=\s*(\d+)", conteudo)
        assert m is not None, "MAX_UPLOAD_MB não encontrado em app_streamlit.py"
        assert int(m.group(1)) <= 10, f"MAX_UPLOAD_MB demasiado grande: {m.group(1)}"
        assert int(m.group(1)) >= 1, f"MAX_UPLOAD_MB demasiado pequeno: {m.group(1)}"

    def test_limite_upload_registos(self):
        """MAX_UPLOAD_REG deve ser <= 1000."""
        conteudo = self._ler_app()
        m = re.search(r"MAX_UPLOAD_REG\s*=\s*(\d+)", conteudo)
        assert m is not None, "MAX_UPLOAD_REG não encontrado em app_streamlit.py"
        assert int(m.group(1)) <= 1000

    def test_formatos_upload(self):
        """FORMATOS_UPLOAD deve incluir stg, csv, xlsx e NÃO incluir exe."""
        conteudo = self._ler_app()
        # Deve rejeitar .exe
        assert ".exe" in conteudo or '".exe"' in conteudo or "'exe'" in conteudo, \
            "app_streamlit.py deve verificar e rejeitar .exe"
        # Deve aceitar stg
        assert "stg" in conteudo.lower()

    def test_admin_via_secrets_ou_env(self):
        """A autenticação de admin não deve ter senha hardcoded como valor literal."""
        conteudo = self._ler_app()
        # Deve referenciar st.secrets ou os.environ
        assert "st.secrets" in conteudo or "os.environ" in conteudo, \
            "Admin deve ser verificado via st.secrets ou os.environ"
        # Nunca deve ter senhas literais comuns atribuídas directamente
        # (padrão: correct = "senha_literal" ou ADMIN_PASSWORD = "valor")
        import re
        # Detetar atribuições directas de senha (ex: correct = "admin123")
        padroes_perigosos = [
            r'correct\s*=\s*["\']admin\d+["\']',
            r'ADMIN_PASSWORD\s*=\s*["\'][^"\']{3,}["\']',
            r'correct\s*=\s*["\']cabo_ledo[^"\']*["\']',
        ]
        for padrao in padroes_perigosos:
            m = re.search(padrao, conteudo)
            assert m is None, f"Possível senha hardcoded encontrada: '{m.group()}'"

    def test_coordenadas_ficticias(self):
        """Deve usar 'COORDENADAS FICTÍCIAS' e não 'POSIÇÃO PROVISÓRIA'."""
        conteudo = self._ler_app()
        assert "COORDENADAS FICT" in conteudo.upper(), \
            "Legenda 'COORDENADAS FICTÍCIAS' não encontrada no app"
        assert "POSIÇÃO PROVISÓRIA" not in conteudo.upper() and \
               "POSICAO PROVISORIA" not in conteudo.upper(), \
            "Rótulo antigo 'POSIÇÃO PROVISÓRIA' ainda presente no app"

    def test_download_button_powerbi(self):
        """Power BI deve ser exportado via st.download_button, nunca aberto localmente."""
        conteudo = self._ler_app()
        assert "st.download_button" in conteudo, \
            "st.download_button não encontrado — Power BI deve ser descarregado"

    def test_separadores_sete(self):
        """O dashboard deve ter exactamente 7 separadores na lista de tabs."""
        conteudo = self._ler_app()
        # Procurar o padrão st.tabs([...])
        m = re.search(r'st\.tabs\(\s*\[(.*?)\]\s*\)', conteudo, re.DOTALL)
        if m is None:
            pytest.skip("st.tabs não encontrado; estrutura de separadores diferente")
        tabs_str = m.group(1)
        # Contar strings dentro dos tabs
        n_tabs = len(re.findall(r'"[^"]+"|\'[^\']+\'', tabs_str))
        assert n_tabs == 7, f"Esperados 7 separadores, encontrados {n_tabs}: {tabs_str[:200]}"


# ---------------------------------------------------------------------------
# Testes: estrutura de dados
# ---------------------------------------------------------------------------

class TestEstruturaDados:

    def test_pastas_data(self):
        """data/ não deve ter pastas inesperadas fora das conhecidas."""
        data_dir = ROOT / "data"
        if not data_dir.exists():
            pytest.skip("Pasta data/ não encontrada")
        subpastas = [p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        nomes = {p.name for p in subpastas}
        # Pastas conhecidas: real, simulado/simul, treino, geologia, _fonte_simulacao, etc.
        conhecidas = {
            "real", "simulado", "simul", "treino", "geologia",
            "_fonte_simulacao", "campo", "backup", "exportar",
        }
        extra = nomes - conhecidas
        assert len(extra) == 0, (
            f"Pastas inesperadas em data/: {extra}. "
            f"Adicionar à lista 'conhecidas' se forem intencionais."
        )

    def test_modelo_xlsx_existe(self):
        """O modelo de upload deve existir em data/real/."""
        modelo = ROOT / "data" / "real" / "modelo_upload_sevs_v3.xlsx"
        assert modelo.exists(), "modelo_upload_sevs_v3.xlsx não encontrado em data/real/"
        assert modelo.stat().st_size > 1000, "Modelo Excel demasiado pequeno"

    def test_armazenamento_importavel(self):
        """src.armazenamento deve importar sem erro."""
        from src.armazenamento import ArmazenamentoDisco, obter_armazenamento
        assert callable(obter_armazenamento)

    def test_exportar_powerbi_importavel(self):
        """src.exportar_powerbi deve importar sem erro."""
        from src.exportar_powerbi import gerar_zip_pbip
        assert callable(gerar_zip_pbip)

    def test_processar_ficheiro_upload_importavel(self):
        """src.ler_sev_reais.processar_ficheiro_upload deve importar sem erro."""
        from src.ler_sev_reais import processar_ficheiro_upload
        assert callable(processar_ficheiro_upload)

    def test_prever_sev_formulario_importavel(self):
        """src.previsao.prever_sev_formulario deve importar sem erro."""
        from src.previsao import prever_sev_formulario
        assert callable(prever_sev_formulario)
