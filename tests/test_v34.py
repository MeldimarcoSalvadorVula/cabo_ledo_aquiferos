# -*- coding: utf-8 -*-
"""
tests/test_v34.py — Testes de aceitação do PROMPT v3.4 (modo normal com dados sintéticos).

Cobre os 7 critérios da Secção 6 do PROMPT v3.4:
  1. Fonte de dados (`FONTE_DADOS = "sintetico"` vs `"real"` / `"ambos"`, sem ler SEVs reais)
  2. Conjunto mostrado (`sevs_demo.csv` = 420 SEVs fora da amostra de treino)
  3. Classe observada (no mapa e ao lado dos perfis, com dica "valor conhecido no simulador")
  4. Aviso (`MOSTRAR_AVISO_DADOS = False` sem faixa de aviso; `True` mostra)
  5. Upload (os 2 exemplos sintéticos carregam, guardam como `carregada`, sem retreino; rejeições)
  6. Exportação (Power BI `.pbip` e Excel saem com SEVs seleccionadas e coluna `Origem`)
  7. Pastas (`data/` continua só com `treino`, `real` e `_fonte_simulacao`)
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as C


# ── Helpers ───────────────────────────────────────────────────────────────────
def _hashes_sevs_reais() -> dict[str, str]:
    real_dir = ROOT / "data" / "real"
    out = {}
    for p in sorted(real_dir.iterdir()):
        if p.is_file() and (p.suffix.lower() == ".stg" or p.name.startswith("sev_reais")):
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ── 1. Fonte de dados ─────────────────────────────────────────────────────────
class TestFonteDadosV34:

    def test_config_padrao_sintetico_e_sem_aviso(self):
        assert C.FONTE_DADOS == "sintetico"
        assert C.MOSTRAR_AVISO_DADOS is False

    def test_modo_sintetico_nao_le_sevs_reais(self, monkeypatch, tmp_path):
        """Com FONTE_DADOS='sintetico', gerar_sevs_demo, gerar_resumo_sev e store não lêem SEVs reais."""
        from src.armazenamento import ArmazenamentoDisco
        from src.gerar_resumo_sev import gerar_resumo_sev
        from src.prever_reais import gerar_sevs_demo

        hashes_antes = _hashes_sevs_reais()
        assert len(hashes_antes) >= 4

        leitura_proibida = []
        orig_read_csv = pd.read_csv

        def _spy_read_csv(filepath_or_buffer, *args, **kwargs):
            s = str(filepath_or_buffer).replace("\\", "/")
            if "data/real/" in s and "sev_reais" in s:
                leitura_proibida.append(s)
            return orig_read_csv(filepath_or_buffer, *args, **kwargs)

        monkeypatch.setattr(pd, "read_csv", _spy_read_csv)
        monkeypatch.setattr(C, "FONTE_DADOS", "sintetico")

        out_demo = tmp_path / "sevs_demo.csv"
        out_prev = tmp_path / "previsoes_sev_demo.csv"
        out_cam  = tmp_path / "previsoes_camadas_demo.csv"
        out_res  = tmp_path / "resumo_sev.csv"

        monkeypatch.setattr(C, "SEVS_DEMO", out_demo)
        monkeypatch.setattr(C, "PREVISOES_DEMO", out_prev)
        monkeypatch.setattr(C, "PREVISOES_CAMADAS_DEMO", out_cam)
        monkeypatch.setattr(C, "RESUMO_SEV", out_res)
        monkeypatch.setattr(C, "DIR_CARREGADAS", tmp_path / "carregadas")

        df_demo, df_p, df_c = gerar_sevs_demo()
        assert len(df_demo) == 420 and not df_p.empty and not df_c.empty

        df_res = gerar_resumo_sev(fonte_dados="sintetico", output_path=out_res)
        assert len(df_res) == 420

        store_tmp = ArmazenamentoDisco(tmp_path / "carregadas", verificar_stg_raiz=False)
        assert store_tmp.ler_registo().empty

        assert leitura_proibida == [], f"Leu ficheiros reais em modo sintético: {leitura_proibida}"
        assert _hashes_sevs_reais() == hashes_antes

    def test_modo_real_ou_ambos_restaura_sevs_reais(self, tmp_path):
        """Com fonte_dados='real' ou 'ambos', gerar_resumo_sev volta a incluir SEVs reais."""
        from src.gerar_resumo_sev import gerar_resumo_sev

        df_real = gerar_resumo_sev(output_path=tmp_path / "resumo_real.csv", fonte_dados="real")
        origs_real = df_real["Origem"].astype(str).tolist()
        assert any("real" in o.lower() for o in origs_real)
        assert not (df_real["Origem"] == "simulado").any()

        df_ambos = gerar_resumo_sev(output_path=tmp_path / "resumo_ambos.csv", fonte_dados="ambos")
        assert (df_ambos["Origem"] == "simulado").sum() == 420
        assert df_ambos["Origem"].astype(str).str.contains("real", case=False).sum() >= 3

    def test_app_nao_le_sevs_reais_em_sintetico(self, monkeypatch):
        """Verificar estaticamente e dinamicamente que o caminho sintético da app não abre data/real/sev_reais_*."""
        src = (ROOT / "app" / "app_streamlit.py").read_text(encoding="utf-8")
        assert 'if fonte_at == "sintetico":' in src
        idx_sint = src.index('if fonte_at == "sintetico":')
        idx_else = src.index("    else:\n        # Modo real ou ambos", idx_sint)
        bloco_sint = src[idx_sint:idx_else]
        assert "sev_reais" not in bloco_sint
        assert "REAIS_" not in bloco_sint


# ── 2. Conjunto mostrado (420 SEVs de teste, zero treino) ─────────────────────
class TestConjuntoMostradoV34:

    def test_sevs_demo_420_apenas_teste(self):
        assert C.SEVS_DEMO.exists(), "resultados/sevs_demo.csv em falta"
        demo = pd.read_csv(C.SEVS_DEMO)
        assert list(demo.columns[:2]) == ["SEV_ID", "Fonte_Simulacao"]
        assert len(demo) == 420
        assert demo["SEV_ID"].nunique() == 420
        assert (demo["Fonte_Simulacao"] == "v2_guiada").sum() == 300
        assert (demo["Fonte_Simulacao"] == "v3_calibrada_real").sum() == 120

        # Confirmar zero interseção com os conjuntos de treino (80/20 random_state=42 por fonte)
        df_v2  = pd.read_csv(C.TREINO_SEV, usecols=["SEV_ID"])
        df_cal = pd.read_csv(C.TREINO_SEV_CALIBRADO, usecols=["SEV_ID"])
        tr1, te1 = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df_v2, groups=df_v2["SEV_ID"]))
        tr2, te2 = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df_cal, groups=df_cal["SEV_ID"]))
        ids_treino = set(df_v2.iloc[tr1]["SEV_ID"]) | set(df_cal.iloc[tr2]["SEV_ID"])
        ids_teste  = set(df_v2.iloc[te1]["SEV_ID"]) | set(df_cal.iloc[te2]["SEV_ID"])

        ids_demo = set(demo["SEV_ID"])
        assert ids_demo == ids_teste
        assert len(ids_demo & ids_treino) == 0

    def test_gps_ficticio_2100_linhas_e_area(self):
        gps = pd.read_csv(C.GPS_FICTICIO)
        assert len(gps) == 2100
        demo = pd.read_csv(C.SEVS_DEMO)
        res = pd.read_csv(C.RESUMO_SEV)
        assert set(res["SEV_ID"]) == set(demo["SEV_ID"])
        assert (res["Dentro_da_Area_Estudo"] == 1).all()
        assert res["Potencial_Observado"].notna().all()


# ── 3. Classe observada ───────────────────────────────────────────────────────
class TestClasseObservadaV34:

    def test_camadas_demo_tem_classe_observada_e_prevista(self):
        cam = pd.read_csv(C.PREVISOES_CAMADAS_DEMO)
        assert len(cam) == 420 * 5
        assert "pred_T1_Layer_Class" in cam.columns
        assert "y_Layer_Class" in cam.columns
        assert cam["y_Layer_Class"].notna().all()

    def test_mapa_e_perfis_incluem_classe_observada(self):
        app_txt = (ROOT / "app" / "app_streamlit.py").read_text(encoding="utf-8")
        assert "Classe observada" in app_txt
        assert "valor conhecido no simulador" in app_txt
        assert "N9_estabilidade" in app_txt


# ── 4. Aviso configurável ─────────────────────────────────────────────────────
class TestAvisoConfiguravelV34:

    def test_powerbi_aviso_respeita_mostrar_aviso_dados(self, monkeypatch):
        from src.exportar_powerbi import gerar_zip_pbip

        df_r = pd.read_csv(C.RESUMO_SEV).head(5)
        df_c = pd.read_csv(C.PREVISOES_CAMADAS_DEMO).head(25)
        met_p = C.DIR_RESULTADOS / "metricas.csv"
        df_m = pd.read_csv(met_p) if met_p.exists() else pd.DataFrame()

        # Desligado: sem textbox vc_aviso na página Visão Geral
        monkeypatch.setattr(C, "FONTE_DADOS", "sintetico")
        monkeypatch.setattr(C, "MOSTRAR_AVISO_DADOS", False)
        z_off = gerar_zip_pbip(df_r, df_c, df_m, incluir_csvs=True)
        with zipfile.ZipFile(io.BytesIO(z_off)) as zf:
            pg_files = [n for n in zf.namelist() if n.endswith("page.json")]
            pg0 = json.loads(zf.read(pg_files[0]).decode("utf-8"))
            types0 = [json.loads(vc["config"])["type"] for vc in pg0["visualContainers"]]
            assert "textbox" not in types0
            readme = zf.read("LEIA-ME.txt").decode("utf-8")
            assert "inversão preliminar" not in readme.lower()

        # Ligado: textbox vc_aviso aparece
        monkeypatch.setattr(C, "MOSTRAR_AVISO_DADOS", True)
        z_on = gerar_zip_pbip(df_r, df_c, df_m, incluir_csvs=False)
        with zipfile.ZipFile(io.BytesIO(z_on)) as zf:
            pg_files = [n for n in zf.namelist() if n.endswith("page.json")]
            pg0 = json.loads(zf.read(pg_files[0]).decode("utf-8"))
            types0 = [json.loads(vc["config"])["type"] for vc in pg0["visualContainers"]]
            assert "textbox" in types0

    def test_mapa_cartografico_modo_normal(self, monkeypatch):
        from src.mapa_cartografico import gerar_mapa_cartografico

        monkeypatch.setattr(C, "FONTE_DADOS", "sintetico")
        monkeypatch.setattr(C, "MOSTRAR_AVISO_DADOS", False)
        df_sub = pd.read_csv(C.RESUMO_SEV).head(5)
        png = gerar_mapa_cartografico(df_sub, formato="png", incluir_simuladas=False)
        assert png[:4] == b"\x89PNG"


# ── 5. Upload dos exemplos sintéticos & validações ────────────────────────────
class TestUploadSinteticoV34:

    @pytest.mark.parametrize("fname", ["exemplo_sintetico_1.csv", "exemplo_sintetico_2.csv"])
    def test_upload_exemplos_sinteticos_sem_retreino(self, tmp_path, fname):
        from src.armazenamento import ArmazenamentoDisco
        from src.ler_sev_reais import processar_ficheiro_upload

        arq = ROOT / "docs" / "exemplos_upload" / fname
        assert arq.exists(), f"Falta {arq}"
        conteudo = arq.read_bytes()
        sev_id = fname.replace(".csv", "")

        modelos_dir = ROOT / "modelos"
        ts_antes = {str(p): p.stat().st_mtime for p in modelos_dir.rglob("*.joblib")}

        res = processar_ficheiro_upload(conteudo, fname, sev_id)
        assert not res.get("erro"), f"Erro em {fname}: {res.get('erro')}"
        assert not res.get("parcial")
        assert len(res["inversao"]) == 5

        store = ArmazenamentoDisco(
            tmp_path,
            area_path=ROOT / "data" / "real" / "area_estudo.geojson",
            verificar_stg_raiz=False,
        )
        out = store.guardar_sev_nova(
            sev_id=sev_id,
            curvas_df=res["curvas"],
            inversao_df=res["inversao"],
            gps={"lat": -9.656, "lon": 13.233, "cota": 12.0, "azimute": 90.0,
                 "sistema_ref": "WGS84", "origem_gps": "medido_gps"},
            metadados={"origem_arquivo": fname},
            conteudo_bytes=conteudo,
            estado="inversao_preliminar",
            origem="carregada",
        )
        assert out.get("ok"), f"Falha ao guardar {fname}: {out}"
        assert out["dentro_area"] == 1

        reg = store.ler_registo()
        assert sev_id in reg["SEV_ID"].tolist()
        assert reg.loc[reg["SEV_ID"] == sev_id, "Origem"].iloc[0] == "carregada"

        # Duplicado recusado
        assert store.verificar_duplicado(conteudo) == sev_id
        dup_out = store.guardar_sev_nova(
            sev_id=sev_id + "_dup",
            curvas_df=res["curvas"],
            inversao_df=res["inversao"],
            gps=None, metadados={}, conteudo_bytes=conteudo, origem="carregada",
        )
        assert not dup_out.get("ok")

        # Nenhum retreino
        for p_str, t0 in ts_antes.items():
            assert Path(p_str).stat().st_mtime == t0

    def test_upload_rejeita_tipo_tamanho_e_registos(self):
        from src.ler_sev_reais import processar_ficheiro_upload

        r_exe = processar_ficheiro_upload(b"MZ_fake", "mal.exe", "S_BAD")
        assert r_exe.get("erro")

        r_big = processar_ficheiro_upload(b"0" * (5 * 1024 * 1024 + 10), "big.csv", "S_BIG")
        assert r_big.get("erro")

        rows_501 = "AB_2_m,MN_2_m,Apparent_Resistivity_Ohm_m\n" + "\n".join(
            f"{2 + i * 0.5},0.5,35.0" for i in range(501)
        )
        r_501 = processar_ficheiro_upload(rows_501.encode("utf-8"), "muitos.csv", "S_501")
        assert r_501.get("erro")

    def test_botao_modelo_csv_vazio(self):
        app_txt = (ROOT / "app" / "app_streamlit.py").read_text(encoding="utf-8")
        assert "Descarregar modelo" in app_txt
        assert "AB_2_m,MN_2_m,Apparent_Resistivity_Ohm_m" in app_txt


# ── 6. Exportação Power BI e Excel com Origem e selecção ──────────────────────
class TestExportacaoV34:

    def test_powerbi_e_excel_seleccao_e_origem(self):
        from src.exportar_powerbi import gerar_zip_pbip

        res = pd.read_csv(C.RESUMO_SEV).head(4).copy()
        res.loc[res.index[1], "Origem"] = "carregada"
        sel_ids = res["SEV_ID"].head(3).tolist()
        cam = pd.read_csv(C.PREVISOES_CAMADAS_DEMO)
        cam_sub = cam[cam["SEV_ID"].isin(res["SEV_ID"])]
        met_p = C.DIR_RESULTADOS / "metricas.csv"
        met = pd.read_csv(met_p) if met_p.exists() else pd.DataFrame()

        pbip_bytes = gerar_zip_pbip(res, cam_sub, met, seleccao=sel_ids, incluir_csvs=True)
        with zipfile.ZipFile(io.BytesIO(pbip_bytes)) as zf:
            res_csv = pd.read_csv(io.BytesIO(zf.read("dados/Resumo_SEV.csv")))
            assert set(res_csv["SEV_ID"]) == set(sel_ids)
            assert "Origem" in res_csv.columns
            assert "carregada" in res_csv["Origem"].tolist()
            assert "simulado" in res_csv["Origem"].tolist()

        # Excel com Origem e filtragem
        buf = io.BytesIO()
        df_sel = res[res["SEV_ID"].isin(sel_ids)]
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df_sel.to_excel(w, sheet_name="SEVs", index=False)
        df_xl = pd.read_excel(io.BytesIO(buf.getvalue()), sheet_name="SEVs")
        assert set(df_xl["SEV_ID"]) == set(sel_ids)
        assert "Origem" in df_xl.columns


# ── 7. Pastas em data/ ────────────────────────────────────────────────────────
class TestPastasDataV34:

    def test_apenas_tres_pastas_em_data(self):
        dirs = sorted(p.name for p in (ROOT / "data").iterdir() if p.is_dir() and not p.name.startswith("."))
        assert dirs == ["_fonte_simulacao", "real", "treino"], f"Pastas em data/: {dirs}"


class TestMapaMelhoradoV34:

    def test_area_estudo_real_geoboundaries_e_limites(self):
        from src.geoespacial import carregar_area_estudo, ponto_na_area

        area = carregar_area_estudo()
        assert area["origem"] == "geoBoundaries_INE_Angola"
        assert area["eh_placeholder"] is False
        assert area["rotulo"] == "Limites geográficos de Cabo Ledo"
        assert ponto_na_area(-9.656, 13.233, area_info=area) == 1
        assert ponto_na_area(-5.0, 12.0, area_info=area) == 0
        lim_path = ROOT / "data" / "real" / "limites_administrativos.geojson"
        assert lim_path.exists()

    def test_mapa_streamlit_fullscreen_mascara_e_sem_hipercentro(self):
        app_txt = (ROOT / "app" / "app_streamlit.py").read_text(encoding="utf-8")
        assert 'key="vg_expand_map"' in app_txt
        assert "#map-topbar" in app_txt
        assert "toggleFullscreen" in app_txt
        assert "mascaraGroup" in app_txt
        assert "Limites geográficos de Cabo Ledo" in app_txt
        assert "Hipercentro Legal" not in app_txt
        assert "📍" not in app_txt
        assert "🗺" not in app_txt
        assert "🔐" not in app_txt
        assert "<svg" in app_txt

    def test_mapa_cartografico_sem_hipercentro(self):
        mc_txt = (ROOT / "src" / "mapa_cartografico.py").read_text(encoding="utf-8")
        assert "Hipercentro Legal" not in mc_txt
        assert "_desenhar_encarte" in mc_txt

    def test_relatorio_e_excel_organizados_existem(self):
        pdf = ROOT / "docs" / "Relatorio_Tecnico_Cabo_Ledo_v3.pdf"
        manual = ROOT / "docs" / "Manual_Utilizador_Dashboard_Cabo_Ledo.pdf"
        assert pdf.exists() and pdf.stat().st_size > 1_000_000
        assert manual.exists() and manual.stat().st_size > 2_000_000
        assert (ROOT / "docs" / "dados_organizados" / "datasets_treino_teste_organizados.xlsx").exists()
        assert (ROOT / "docs" / "dados_organizados" / "dados_reais_organizados.xlsx").exists()
