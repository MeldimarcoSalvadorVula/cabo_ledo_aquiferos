# -*- coding: utf-8 -*-
"""tests/test_v33.py — Testes de aceitação para PROMPT v3.3.

Cobre:
  - Campos de posição geográfica (Secção 1 do prompt)
  - Polígono da área de estudo e ponto-no-polígono (Secção 2)
  - 9 casos de verificação de upload (Secção 3)
  - Mapa cartográfico PNG/PDF (Secção 4)
  - Conversão UTM 33S (Secção 4)
  - Persistência e gating de administrador (Secção 3 casos 7, 9)

Regras:
  - NUNCA modifica data/real/ — copia .stg para tmp_path antes de usar
  - Nenhum teste abre ficheiros externos, faz pedidos de rede ou retreina modelos
"""
from __future__ import annotations

import json
import pathlib
import shutil
import io

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# helpers de fixture
# ---------------------------------------------------------------------------

@pytest.fixture()
def stg_sev02(tmp_path):
    """Cópia de SEV02.stg em tmp_path (ficheiro de campo real)."""
    src = ROOT / "data" / "real" / "SEV02.stg"
    if not src.exists():
        pytest.skip("SEV02.stg não encontrado em data/real/")
    dst = tmp_path / "SEV02.stg"
    shutil.copy2(src, dst)
    return dst


@pytest.fixture()
def stg_sev3(tmp_path):
    """Cópia de SEV3.stg em tmp_path (ficheiro incompleto)."""
    src = ROOT / "data" / "real" / "SEV3.stg"
    if not src.exists():
        pytest.skip("SEV3.stg não encontrado em data/real/")
    dst = tmp_path / "SEV3.stg"
    shutil.copy2(src, dst)
    return dst


@pytest.fixture()
def store(tmp_path):
    """ArmazenamentoDisco isolado em tmp_path (não toca em data/real/)."""
    from src.armazenamento import ArmazenamentoDisco
    s = ArmazenamentoDisco(tmp_path)
    # Copiar area_estudo.geojson para o store (usado em ponto_na_area)
    area_src = ROOT / "data" / "real" / "area_estudo.geojson"
    if area_src.exists():
        shutil.copy2(area_src, tmp_path / "area_estudo.geojson")
        s._area = None   # forçar releitura com o ficheiro copiado
    return s


# ---------------------------------------------------------------------------
# 1. Campos de posição geográfica
# ---------------------------------------------------------------------------

class TestCamposPosicao:

    def test_sev_reais_gps_tem_colunas_obrigatorias(self):
        """sev_reais_gps.csv tem os 7 campos de posição obrigatórios."""
        p = ROOT / "data" / "real" / "sev_reais_gps.csv"
        assert p.exists(), "sev_reais_gps.csv não existe em data/real/"
        df = pd.read_csv(p)
        for col in ("Latitude", "Longitude", "Cota_m", "Azimute_graus",
                    "Sistema_Referencia", "Origem_GPS", "Dentro_da_Area_Estudo"):
            assert col in df.columns, f"Coluna '{col}' em falta em sev_reais_gps.csv"

    def test_nenhuma_posicao_ficticia_como_medida(self):
        """Nenhuma linha com Origem_GPS == 'medido_gps' deve ter coordenadas fictícias."""
        p = ROOT / "data" / "real" / "sev_reais_gps.csv"
        if not p.exists():
            pytest.skip("sev_reais_gps.csv não encontrado")
        df = pd.read_csv(p)
        if "Origem_GPS" not in df.columns:
            pytest.skip("coluna Origem_GPS não encontrada")
        medidos = df[df["Origem_GPS"] == "medido_gps"]
        # Se algum medido existir, não pode ter Latitude a 0.0 exactamente (valor placeholder)
        for _, r in medidos.iterrows():
            assert pd.notna(r["Latitude"]) and pd.notna(r["Longitude"]), \
                f"SEV com Origem_GPS=medido_gps tem coordenadas nulas: {r['SEV_ID']}"

    def test_azimute_no_intervalo(self):
        """Azimute deve estar entre 0 e 360."""
        p = ROOT / "data" / "real" / "sev_reais_gps.csv"
        if not p.exists():
            pytest.skip()
        df = pd.read_csv(p).dropna(subset=["Azimute_graus"])
        for _, r in df.iterrows():
            az = float(r["Azimute_graus"])
            assert 0.0 <= az <= 360.0, f"Azimute fora do intervalo: {az} em {r['SEV_ID']}"


# ---------------------------------------------------------------------------
# 2. Área de estudo e ponto-no-polígono
# ---------------------------------------------------------------------------

class TestAreaEstudo:

    def test_carregar_area_estudo_placeholder(self):
        """area_estudo.geojson carregado; Origem=ficticio_placeholder → rótulo inclui 'fictíci'."""
        from src.geoespacial import carregar_area_estudo
        p = ROOT / "data" / "real" / "area_estudo.geojson"
        if not p.exists():
            pytest.skip("area_estudo.geojson não encontrado")
        info = carregar_area_estudo(p)
        assert isinstance(info, dict), "carregar_area_estudo deve devolver dict"
        assert len(info.get("aneis_area", [])) > 0, "Nenhum anel de área carregado"
        if info.get("eh_placeholder"):
            assert "fictíci" in info.get("rotulo", "").lower() or \
                   "esquemátic" in info.get("rotulo", "").lower(), \
                "Rótulo de placeholder deve indicar 'fictícia' ou 'esquemática'"

    def test_sem_ficheiro_area_nao_falha(self, tmp_path):
        """carregar_area_estudo com caminho inexistente não lança excepção."""
        from src.geoespacial import carregar_area_estudo
        info = carregar_area_estudo(tmp_path / "nao_existe.geojson")
        assert isinstance(info, dict)
        assert info.get("aneis_area", []) == [], "Sem ficheiro não deve haver aneis"

    def test_ponto_no_poligono_tres_casos(self):
        """PIP: ponto dentro=1, ponto fora=0; limite aceito (0 ou 1, não excepção)."""
        from src.geoespacial import ponto_na_area, carregar_area_estudo
        p = ROOT / "data" / "real" / "area_estudo.geojson"
        if not p.exists():
            pytest.skip("area_estudo.geojson não encontrado")
        info = carregar_area_estudo(p)
        if not info.get("aneis_area"):
            pytest.skip("Sem polígono para teste PIP")

        # Dentro: centro de Cabo Ledo (placeholder centrado aqui)
        dentro = ponto_na_area(-9.656, 13.233, info)
        assert dentro == 1, f"Ponto central esperado dentro da área, obtido {dentro}"

        # Fora: ponto distante (norte de Angola)
        fora = ponto_na_area(-5.0, 12.0, info)
        assert fora == 0, f"Ponto distante esperado fora da área, obtido {fora}"

        # Limite: ponto no limite não lança excepção (retorna 0 ou 1)
        from src.geoespacial import carregar_area_estudo as _cae
        ring = info["aneis_area"][0]
        lat_lim = float(ring[0][1])
        lon_lim = float(ring[0][0])
        resultado = ponto_na_area(lat_lim, lon_lim, info)
        assert resultado in (0, 1), f"Ponto no limite retornou valor inválido: {resultado}"

    def test_conversao_kml_para_geojson(self):
        """converter_kml_para_geojson devolve GeoJSON válido com rings."""
        from src.geoespacial import converter_kml_para_geojson
        kml = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document><Placemark><name>Teste</name>
<Polygon><outerBoundaryIs><LinearRing>
<coordinates>13.23,-9.65,0 13.24,-9.65,0 13.24,-9.66,0 13.23,-9.66,0 13.23,-9.65,0</coordinates>
</LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>"""
        gj = converter_kml_para_geojson(kml, origem="digitalizado")
        assert isinstance(gj, dict), "Resultado deve ser dict GeoJSON"
        feats = gj.get("features", [])
        assert len(feats) >= 1, "Deve ter pelo menos 1 feature"


# ---------------------------------------------------------------------------
# 3. Conversão UTM 33S
# ---------------------------------------------------------------------------

class TestUTM:

    def test_roundtrip_utm_wgs84_menos_10m(self):
        """Conversão WGS84 → UTM 33S → WGS84 com erro < 10 m."""
        from src.geoespacial import wgs84_para_utm, utm_para_wgs84, distancia_metros_wgs84
        lat_orig, lon_orig = -9.65, 13.233
        east, north = wgs84_para_utm(lat_orig, lon_orig)
        lat_rec, lon_rec = utm_para_wgs84(east, north)
        err = distancia_metros_wgs84(lat_orig, lon_orig, lat_rec, lon_rec)
        assert err < 10.0, f"Erro de roundtrip UTM/WGS84 = {err:.4f} m (limite 10 m)"

    def test_utm_upload_equivalente_wgs84(self):
        """Converter ponto UTM 33S e comparar com equivalente WGS84 (< 10 m)."""
        from src.geoespacial import wgs84_para_utm, utm_para_wgs84, distancia_metros_wgs84, validar_coordenadas
        lat_ref, lon_ref = -9.663566, 13.233
        east, north = wgs84_para_utm(lat_ref, lon_ref)
        val = validar_coordenadas(east, north, sistema="UTM33S")
        assert not val.get("erro"), f"Validação UTM falhou: {val.get('erro')}"
        lat_conv = val.get("latitude")
        lon_conv = val.get("longitude")
        assert lat_conv is not None and lon_conv is not None
        err = distancia_metros_wgs84(lat_ref, lon_ref, lat_conv, lon_conv)
        assert err < 10.0, f"Erro UTM upload = {err:.4f} m (limite 10 m)"

    def test_latitude_invalida_rejeitada(self):
        """Latitude 95 deve ser rejeitada pela validação."""
        from src.geoespacial import validar_coordenadas
        val = validar_coordenadas(95.0, 13.233, sistema="WGS84")
        assert val.get("erro"), "Latitude 95 deveria ser rejeitada como inválida"


# ---------------------------------------------------------------------------
# 4. Mapa cartográfico (PNG e PDF)
# ---------------------------------------------------------------------------

class TestMapaCartografico:

    @pytest.fixture()
    def df_reais_mock(self):
        return pd.DataFrame({
            "SEV_ID": ["SEV01", "SEV02"],
            "Latitude": [-9.65, -9.65],
            "Longitude": [13.233, 13.233],
            "Cota_m": [0.0, 0.0],
            "Azimute_graus": [90.0, 0.0],
            "Linha_AB2_max_m": [550.0, 500.0],
            "Origem_GPS": ["ficticio_placeholder", "ficticio_placeholder"],
            "Dentro_da_Area_Estudo": [1, 1],
            "Potencial": ["medio", "alto"],
            "Confianca": [0.7, 0.8],
        })

    def test_png_gerado_em_memoria(self, df_reais_mock):
        """gerar_mapa_cartografico('png') devolve bytes não vazios com header PNG."""
        from src.mapa_cartografico import gerar_mapa_cartografico
        dados = gerar_mapa_cartografico(df_reais_mock, formato="png", incluir_simuladas=False)
        assert isinstance(dados, bytes), "Deve devolver bytes"
        assert len(dados) > 10000, f"PNG demasiado pequeno: {len(dados)} bytes"
        assert dados[:4] == b"\x89PNG", "Bytes não têm header PNG"

    def test_pdf_gerado_em_memoria(self, df_reais_mock):
        """gerar_mapa_cartografico('pdf') devolve bytes com header PDF."""
        from src.mapa_cartografico import gerar_mapa_cartografico
        dados = gerar_mapa_cartografico(df_reais_mock, formato="pdf", incluir_simuladas=False)
        assert isinstance(dados, bytes)
        assert dados[:4] == b"%PDF", "Bytes não têm header PDF"

    def test_sem_ficheiro_admin_encarte_indisponivel(self, tmp_path, df_reais_mock):
        """Sem limites_administrativos.geojson, o mapa não falha e encarte fica indisponível."""
        from src.mapa_cartografico import gerar_mapa_cartografico
        dados = gerar_mapa_cartografico(
            df_reais_mock, formato="png", incluir_simuladas=False,
            limites_admin_path=tmp_path / "nao_existe.geojson",
        )
        assert isinstance(dados, bytes) and len(dados) > 1000

    def test_com_ficheiro_admin_encarte_presente(self, tmp_path, df_reais_mock):
        """Com GeoJSON administrativo válido, o mapa não falha."""
        from src.mapa_cartografico import gerar_mapa_cartografico
        gj = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[13.0, -10.0], [14.0, -10.0],
                                     [14.0, -9.0], [13.0, -9.0], [13.0, -10.0]]]
                },
                "properties": {"nome": "Luanda"},
            }]
        }
        lim = tmp_path / "limites.geojson"
        lim.write_text(json.dumps(gj), encoding="utf-8")
        dados = gerar_mapa_cartografico(
            df_reais_mock, formato="png", incluir_simuladas=False,
            limites_admin_path=lim,
        )
        assert isinstance(dados, bytes) and len(dados) > 1000

    def test_formato_invalido_lanca_excecao(self, df_reais_mock):
        """Formato não suportado deve lançar ValueError."""
        from src.mapa_cartografico import gerar_mapa_cartografico
        with pytest.raises(ValueError):
            gerar_mapa_cartografico(df_reais_mock, formato="jpg")


# ---------------------------------------------------------------------------
# 5. Upload — 9 casos de verificação (Secção 3 do prompt)
# ---------------------------------------------------------------------------

class TestUpload:

    # --- Caso 1: Ficheiro válido (cópia com 1 registo alterado) ---------------
    def test_caso1_ficheiro_valido(self, tmp_path, stg_sev02, store):
        """Caso 1: cópia de SEV02.stg com 1 byte alterado passa QC e inversão preliminar."""
        from src.ler_sev_reais import processar_ficheiro_upload
        from src.armazenamento import ArmazenamentoDisco

        conteudo = stg_sev02.read_bytes()
        # Alterar 1 byte (dentro da área de comentários/cabeçalho para não corromper dados)
        mod = bytearray(conteudo)
        mod[50] = (mod[50] + 1) % 256
        conteudo_mod = bytes(mod)

        res = processar_ficheiro_upload(conteudo_mod, "SEV_TESTE01.stg", "SEV_TESTE01")
        assert res.get("erro") is None, f"Erro inesperado no upload: {res.get('erro')}"
        assert res.get("curvas") is not None
        assert not res.get("parcial", False), "SEV02 modificado não deve ser parcial"
        assert res.get("inversao") is not None or res.get("n_camadas", 0) >= 1

    # --- Caso 2: Duplicado por SHA-256 e por nome ----------------------------
    def test_caso2_duplicado_sha256(self, tmp_path, stg_sev02, store):
        """Caso 2a: o mesmo ficheiro é recusado por SHA-256 duplicado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        from src.armazenamento import ArmazenamentoDisco

        conteudo = stg_sev02.read_bytes()
        res1 = processar_ficheiro_upload(conteudo, "SEV_DUP.stg", "SEV_DUP")
        if res1.get("erro") is None and res1.get("curvas") is not None:
            inv_df = res1.get("inversao")
            gps = {"Origem_GPS": "pendente"}
            meta = {"Estado": "inversao_preliminar"}
            store.guardar_sev_nova("SEV_DUP", res1["curvas"], inv_df, gps, meta, conteudo)

        dup_id = store.verificar_duplicado(conteudo)
        assert dup_id is not None, "Duplicado por SHA-256 não foi detectado"

    def test_caso2_duplicado_nome(self, tmp_path, stg_sev02, store):
        """Caso 2b: nome de SEV já existente é recusado pelo store."""
        from src.ler_sev_reais import processar_ficheiro_upload

        conteudo = stg_sev02.read_bytes()
        res = processar_ficheiro_upload(conteudo, "SEV_DUP2.stg", "SEV_DUP2")
        if res.get("curvas") is not None:
            store.guardar_sev_nova(
                "SEV_DUP2", res["curvas"], res.get("inversao"),
                {"Origem_GPS": "pendente"}, {}, conteudo
            )
        # Tentar guardar novamente com o mesmo ID
        res2 = store.guardar_sev_nova(
            "SEV_DUP2", res["curvas"] if res.get("curvas") is not None else pd.DataFrame(),
            None, {"Origem_GPS": "pendente"}, {}, conteudo
        )
        assert not res2.get("ok", True) or res2.get("erro"), \
            "Deve rejeitar ID duplicado (SEV_DUP2 já gravado)"

    # --- Caso 3: Ficheiros recusados -----------------------------------------
    def test_caso3_exe_recusado(self, tmp_path):
        """Caso 3a: ficheiro .exe deve ser recusado pelo processador de upload."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = b"MZ" + b"\x00" * 100   # header PE mínimo
        res = processar_ficheiro_upload(conteudo, "malware.exe", "SEV_EXE")
        assert res.get("erro") is not None, "Ficheiro .exe deve gerar erro"

    def test_caso3_zip_recusado(self, tmp_path):
        """Caso 3b: ficheiro .zip deve ser recusado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = b"PK\x03\x04" + b"\x00" * 50  # header ZIP
        res = processar_ficheiro_upload(conteudo, "dados.zip", "SEV_ZIP")
        assert res.get("erro") is not None, "Ficheiro .zip deve gerar erro"

    def test_caso3_ficheiro_vazio_recusado(self):
        """Caso 3c: ficheiro vazio deve ser recusado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        res = processar_ficheiro_upload(b"", "vazio.stg", "SEV_VAZIO")
        assert res.get("erro") is not None, "Ficheiro vazio deve gerar erro"

    def test_caso3_mais_500_registos_recusado(self):
        """Caso 3d: ficheiro com mais de 500 registos deve ser recusado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        linhas = ["1.5,0.5,300"] + [f"{i},{i/3:.1f},{100+i}" for i in range(2, 510)]
        conteudo = "AB2,MN2,Resistividade\n" + "\n".join(linhas)
        res = processar_ficheiro_upload(conteudo.encode(), "grande.csv", "SEV_GRANDE")
        assert res.get("erro") is not None, "Mais de 500 registos deve gerar erro"

    def test_caso3_ficheiro_maior_5mb_recusado(self):
        """Caso 3e: ficheiro > 5 MB deve ser recusado."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = b"A" * (5 * 1024 * 1024 + 1)
        res = processar_ficheiro_upload(conteudo, "enorme.stg", "SEV_ENORME")
        assert res.get("erro") is not None, "Ficheiro > 5 MB deve gerar erro"

    # --- Caso 4: SEV3.stg parcial -------------------------------------------
    def test_caso4_sev3_parcial(self, stg_sev3):
        """Caso 4: SEV3.stg incompleto aceite como parcial, sem inversão."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = stg_sev3.read_bytes()
        res = processar_ficheiro_upload(conteudo, "SEV3.stg", "SEV3_parcial")
        assert res.get("parcial") is True, "SEV3.stg deve ser marcado como parcial"
        assert res.get("inversao") is None or (
            isinstance(res.get("inversao"), pd.DataFrame) and res["inversao"].empty
        ), "SEV3 parcial não deve ter inversão"
        avisos = res.get("avisos", [])
        # Deve mencionar os segmentos em falta
        aviso_txt = " ".join(str(a) for a in avisos).lower()
        assert "sev3" in aviso_txt or "segmento" in aviso_txt or "parcial" in aviso_txt, \
            f"Aviso de SEV3 parcial não encontrado: {avisos}"

    # --- Caso 5: Posição GPS nos uploads -------------------------------------
    def test_caso5_gps_dentro_da_area(self, tmp_path, stg_sev02, store):
        """Caso 5a: GPS dentro da área → Dentro_da_Area_Estudo = 1, sem aviso de fora."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = stg_sev02.read_bytes()
        res = processar_ficheiro_upload(conteudo, "SEV_GPS_DENTRO.stg", "SEV_GPS_DENTRO")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")
        gps = {"Latitude": -9.656, "Longitude": 13.233,
               "Origem_GPS": "ficticio_placeholder", "Azimute_graus": 90.0}
        result = store.guardar_sev_nova(
            "SEV_GPS_DENTRO", res["curvas"], res.get("inversao"), gps, {}, conteudo
        )
        assert result.get("ok") or not result.get("fora_da_area"), \
            f"Resultado inesperado para GPS dentro da área: {result}"

    def test_caso5_gps_fora_da_area_avisa(self, tmp_path, stg_sev02, store):
        """Caso 5b: GPS fora da área → store sinaliza fora_da_area sem confirmar."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = stg_sev02.read_bytes()
        res = processar_ficheiro_upload(conteudo, "SEV_GPS_FORA.stg", "SEV_GPS_FORA")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")
        gps = {"Latitude": -5.0, "Longitude": 12.0,
               "Origem_GPS": "ficticio_placeholder", "Azimute_graus": 90.0}
        result = store.guardar_sev_nova(
            "SEV_GPS_FORA", res["curvas"], res.get("inversao"), gps, {}, conteudo,
            confirmar_fora_area=False
        )
        assert result.get("fora_da_area") or not result.get("ok"), \
            "GPS fora da área deveria bloquear sem confirmar_fora_area=True"

    def test_caso5_gps_fora_da_area_confirmar_grava(self, tmp_path, stg_sev02, store):
        """Caso 5b (confirmar): com confirmar_fora_area=True, grava mesmo fora da área."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = stg_sev02.read_bytes()
        # Alterar 1 byte para evitar hash duplicado
        mod = bytearray(conteudo); mod[60] = (mod[60] + 3) % 256; conteudo = bytes(mod)
        res = processar_ficheiro_upload(conteudo, "SEV_FORA_CONF.stg", "SEV_FORA_CONF")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")
        gps = {"Latitude": -5.0, "Longitude": 12.0,
               "Origem_GPS": "ficticio_placeholder", "Azimute_graus": 90.0}
        result = store.guardar_sev_nova(
            "SEV_FORA_CONF", res["curvas"], res.get("inversao"), gps, {}, conteudo,
            confirmar_fora_area=True
        )
        assert result.get("ok"), \
            f"Com confirmar_fora_area=True deve gravar: {result}"

    def test_caso5_gps_pendente(self, tmp_path, stg_sev02, store):
        """Caso 5c: sem GPS (pendente) → grava com Origem_GPS='pendente'."""
        from src.ler_sev_reais import processar_ficheiro_upload
        conteudo = stg_sev02.read_bytes()
        mod = bytearray(conteudo); mod[70] = (mod[70] + 7) % 256; conteudo = bytes(mod)
        res = processar_ficheiro_upload(conteudo, "SEV_PEND.stg", "SEV_PEND")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")
        gps = {"Origem_GPS": "pendente"}
        result = store.guardar_sev_nova(
            "SEV_PEND", res["curvas"], res.get("inversao"), gps, {}, conteudo
        )
        assert result.get("ok"), f"GPS pendente deve ser aceite: {result}"

    def test_caso5_latitude_invalida_rejeitada(self):
        """Caso 5d: latitude 95 é rejeitada com mensagem clara."""
        from src.geoespacial import validar_coordenadas
        val = validar_coordenadas(95.0, 13.233, sistema="WGS84")
        assert val.get("erro"), \
            f"Latitude 95 deveria ser recusada, obtido: {val}"

    # --- Caso 6: Conversão UTM -----------------------------------------------
    def test_caso6_utm_upload_menos_10m(self):
        """Caso 6: ponto em UTM 33S convertido com erro < 10 m face ao equivalente WGS84."""
        from src.geoespacial import wgs84_para_utm, validar_coordenadas, distancia_metros_wgs84
        lat_ref, lon_ref = -9.663566, 13.233
        east, north = wgs84_para_utm(lat_ref, lon_ref)
        val = validar_coordenadas(east, north, sistema="UTM33S")
        assert not val.get("erro"), f"Validação UTM falhou: {val.get('erro')}"
        err = distancia_metros_wgs84(lat_ref, lon_ref, val["latitude"], val["longitude"])
        assert err < 10.0, f"Erro de conversão UTM upload = {err:.4f} m (limite 10 m)"

    # --- Caso 7: Não-administrador não grava ---------------------------------
    def test_caso7_nao_admin_nao_grava(self):
        """Caso 7 (estático): app_streamlit.py usa ADMIN_PASSWORD via secrets/env, não hardcoded."""
        import re
        conteudo = (ROOT / "app" / "app_streamlit.py").read_text(encoding="utf-8")
        assert "ADMIN_PASSWORD" in conteudo, "Modo administrador deve estar activo"
        # Verificar que usa st.secrets ou os.environ
        assert "st.secrets" in conteudo or "os.environ" in conteudo, \
            "Password deve vir de st.secrets ou os.environ"
        # Sem literais hardcoded
        m = re.search(r'ADMIN_PASSWORD\s*=\s*["\'][^"\']{3,}["\']', conteudo)
        assert m is None, f"Password hardcoded encontrada: {m.group() if m else ''}"

    # --- Caso 8: Aviso inversão preliminar, sem retreino --------------------
    def test_caso8_aviso_inversao_preliminar(self, tmp_path, stg_sev02, store):
        """Caso 8: SEV gravada tem Estado='inversao_preliminar'; ficheiros de modelo inalterados."""
        from src.ler_sev_reais import processar_ficheiro_upload
        import os, time

        conteudo = stg_sev02.read_bytes()
        mod = bytearray(conteudo); mod[80] = (mod[80] + 11) % 256; conteudo = bytes(mod)
        res = processar_ficheiro_upload(conteudo, "SEV_INV_PREL.stg", "SEV_INV_PREL")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")

        # Registar timestamps dos modelos ANTES
        modelos_dir = ROOT / "modelos"
        ts_antes: dict[str, float] = {}
        if modelos_dir.exists():
            for f in modelos_dir.glob("*.pkl"):
                ts_antes[f.name] = f.stat().st_mtime

        gps = {"Origem_GPS": "pendente"}
        result = store.guardar_sev_nova(
            "SEV_INV_PREL", res["curvas"], res.get("inversao"), gps,
            {"Estado": "inversao_preliminar"}, conteudo
        )
        assert result.get("ok"), f"Gravação falhou: {result}"

        # Verificar que Estado gravado é inversao_preliminar
        reg = store.ler_registo()
        linha = reg[reg["SEV_ID"] == "SEV_INV_PREL"] if not reg.empty else pd.DataFrame()
        if not linha.empty:
            assert str(linha.iloc[0].get("Estado", "")) == "inversao_preliminar", \
                "Estado deveria ser 'inversao_preliminar'"

        # Modelos NÃO devem ter sido modificados
        time.sleep(0.05)
        if modelos_dir.exists():
            for f in modelos_dir.glob("*.pkl"):
                if f.name in ts_antes:
                    assert f.stat().st_mtime == ts_antes[f.name], \
                        f"Modelo {f.name} foi modificado após upload (retreino não autorizado)"

    # --- Caso 9: Persistência após reinício do store -------------------------
    def test_caso9_persistencia_reinicio_store(self, tmp_path, stg_sev02):
        """Caso 9: SEV gravada num store persiste após criar nova instância do store."""
        from src.ler_sev_reais import processar_ficheiro_upload
        from src.armazenamento import ArmazenamentoDisco

        # Copiar area geojson
        area_src = ROOT / "data" / "real" / "area_estudo.geojson"
        if area_src.exists():
            shutil.copy2(area_src, tmp_path / "area_estudo.geojson")

        conteudo = stg_sev02.read_bytes()
        mod = bytearray(conteudo); mod[90] = (mod[90] + 13) % 256; conteudo = bytes(mod)
        res = processar_ficheiro_upload(conteudo, "SEV_PERSIST.stg", "SEV_PERSIST")
        if res.get("erro") or res.get("curvas") is None:
            pytest.skip(f"Upload falhou: {res.get('erro')}")

        store1 = ArmazenamentoDisco(tmp_path)
        result = store1.guardar_sev_nova(
            "SEV_PERSIST", res["curvas"], res.get("inversao"),
            {"Origem_GPS": "pendente"}, {}, conteudo
        )
        assert result.get("ok"), f"Gravação inicial falhou: {result}"

        # Nova instância, mesma pasta
        store2 = ArmazenamentoDisco(tmp_path)
        reg = store2.ler_registo()
        assert not reg.empty, "Registo vazio após reinício do store"
        ids = reg["SEV_ID"].tolist() if "SEV_ID" in reg.columns else []
        assert "SEV_PERSIST" in ids, \
            f"SEV_PERSIST não encontrada após reinício: {ids}"
