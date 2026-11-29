# -*- coding: utf-8 -*-
"""
src/armazenamento.py — Backend de persistência para o dashboard alojado (v3.3).

Interface que abstrai o armazenamento de dados de campo (SEVs reais, GPS, histórico).
Por defeito usa disco local em data/real/.

Garantias:
  - Escrita atómica: ficheiro temporário + os.replace; nunca deixa ficheiros truncados.
  - Bloqueio de ficheiro (filelock) com fallback gracioso.
  - Nunca sobrescreve por hash duplicado (SHA-256) nem por SEV_ID duplicado.
  - Suporta posições completas (WGS84 / UTM 33S -> WGS84), Origem_GPS e Dentro_da_Area_Estudo.
  - Suporta edição administrativa (editar_informacoes_sev) com auditoria em sev_historico.csv.
  - Suporta SEVs parciais (SEV3_parcial) sem inversão.
"""
import hashlib
import io
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.geoespacial import carregar_area_estudo, ponto_na_area, validar_coordenadas

logger = logging.getLogger(__name__)

try:
    from filelock import FileLock
    _HAS_FILELOCK = True
except ImportError:
    _HAS_FILELOCK = False
    logger.warning("filelock não instalado; escrita sem bloqueio de ficheiro.")


def _lock(path: Path):
    if _HAS_FILELOCK:
        return FileLock(str(path) + ".lock", timeout=15)
    import contextlib
    return contextlib.nullcontext()


class ArmazenamentoDisco:
    """Backend de disco local (por defeito data/real/ ou resultados/sevs_carregadas/)."""

    def __init__(self, raiz: Path, area_path: Optional[Path] = None, verificar_stg_raiz: bool = True):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)
        self._curvas = self.raiz / "sev_reais_curvas.csv"
        self._inversao = self.raiz / "sev_reais_inversao_5camadas.csv"
        self._gps = self.raiz / "sev_reais_gps.csv"
        self._area = Path(area_path) if area_path is not None else (self.raiz / "area_estudo.geojson")
        self._registo = self.raiz / "sev_registo.csv"
        self._historico = self.raiz / "sev_historico.csv"
        self._hashes = self.raiz / "_sev_hashes.json"
        self._verificar_stg_raiz = verificar_stg_raiz

    @staticmethod
    def _sanear_nome(nome: str) -> str:
        return re.sub(r"[^A-Za-z0-9_\-]", "_", nome)[:64]

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _carregar_hashes(self) -> dict:
        hashes = {}
        if self._hashes.exists():
            try:
                hashes = json.loads(self._hashes.read_text(encoding="utf-8"))
            except Exception:
                hashes = {}
        return hashes

    def _hashes_ficheiros_base(self) -> dict[str, str]:
        """Calcula SHA-256 dos ficheiros .stg já presentes na raiz (apenas quando activo)."""
        out = {}
        if not getattr(self, "_verificar_stg_raiz", True):
            return out
        for stg in self.raiz.glob("*.stg"):
            try:
                h = self._hash_bytes(stg.read_bytes())
                out[h] = stg.stem
            except Exception:
                pass
        return out

    def _gravar_hashes(self, hashes: dict) -> None:
        self._escrever_atomico(self._hashes, json.dumps(hashes, indent=2, ensure_ascii=False).encode("utf-8"))

    @staticmethod
    def _escrever_atomico(caminho: Path, conteudo: bytes | str) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        sufixo = caminho.suffix or ".tmp"
        fd, tmp = tempfile.mkstemp(dir=caminho.parent, suffix=sufixo)
        try:
            with os.fdopen(fd, "wb") as f:
                if isinstance(conteudo, str):
                    conteudo = conteudo.encode("utf-8")
                f.write(conteudo)
            os.replace(tmp, caminho)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _df_para_bytes(df: pd.DataFrame) -> bytes:
        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8")
        return buf.getvalue()

    @staticmethod
    def _ler_csv(caminho: Path) -> pd.DataFrame:
        if caminho.exists():
            try:
                return pd.read_csv(caminho)
            except Exception as e:
                logger.error("Erro ao ler %s: %s", caminho, e)
        return pd.DataFrame()

    def _area_info(self) -> dict:
        p = self._area if self._area is not None else (self.raiz / "area_estudo.geojson")
        return carregar_area_estudo(p)

    def disco_efemero(self) -> bool:
        try:
            raiz_str = str(self.raiz.resolve())
            return raiz_str.startswith("/tmp") or "TMPDIR" in raiz_str
        except Exception:
            return False

    def verificar_duplicado(self, conteudo_bytes: bytes) -> Optional[str]:
        """Verifica duplicado por SHA-256 nos uploads e nos .stg de raiz."""
        h = self._hash_bytes(conteudo_bytes)
        hashes = self._carregar_hashes()
        if h in hashes:
            return hashes[h]
        base_hashes = self._hashes_ficheiros_base()
        return base_hashes.get(h)

    def _ids_existentes(self) -> set[str]:
        ids = set()
        for df in (self._ler_csv(self._registo), self._ler_csv(self._curvas), self._ler_csv(self._gps)):
            if not df.empty and "SEV_ID" in df.columns:
                ids.update(df["SEV_ID"].dropna().astype(str).tolist())
        return ids

    def guardar_sev_nova(
        self,
        sev_id: str,
        curvas_df: pd.DataFrame,
        inversao_df: pd.DataFrame,
        gps: Optional[dict],
        metadados: dict,
        conteudo_bytes: bytes,
        estado: str = "inversao_preliminar",
        confirmar_fora_area: bool = False,
        origem: Optional[str] = None,
    ) -> dict:
        """Grava uma nova SEV real (completa ou parcial) de forma atómica."""
        sev_id = self._sanear_nome(sev_id)
        if not sev_id:
            return {"ok": False, "sev_id": "", "erro": "Nome da SEV inválido."}
        h = self._hash_bytes(conteudo_bytes)

        # Validação de posição antes de abrir lock
        area_info = self._area_info()
        cota_m = metadados.get("cota_m")
        azimute_g = metadados.get("azimute_graus")

        gps_orig_raw = (
            str(gps.get("origem_gps") or gps.get("Origem_GPS") or "").strip()
            if gps is not None else ""
        )
        eh_pendente = (gps is None) or (gps_orig_raw.lower() == "pendente")

        if not eh_pendente and gps is not None:
            sist = gps.get("sistema_ref") or gps.get("Sistema_Referencia") or "WGS84"
            ca = gps.get("easting") if ("UTM" in str(sist).upper() or "327" in str(sist) or "326" in str(sist)) else (gps.get("lat") if gps.get("lat") is not None else gps.get("Latitude"))
            cb = gps.get("northing") if ("UTM" in str(sist).upper() or "327" in str(sist) or "326" in str(sist)) else (gps.get("lon") if gps.get("lon") is not None else gps.get("Longitude"))
            val = validar_coordenadas(
                ca, cb, sistema=sist,
                cota_m=gps.get("cota", gps.get("Cota_m", cota_m)),
                azimute_graus=gps.get("azimute", gps.get("Azimute_graus", azimute_g)),
                pendente=False,
            )
            if not val["ok"]:
                return {"ok": False, "sev_id": sev_id, "erro": val["erro"]}
            lat_v, lon_v = val["lat"], val["lon"]
            dentro_area = ponto_na_area(lat_v, lon_v, area_info)
            if bool(area_info.get("aneis_area")):
                if dentro_area == 0 and not confirmar_fora_area:
                    return {
                        "ok": False,
                        "fora_area": True,
                        "fora_da_area": True,
                        "sev_id": sev_id,
                        "erro": "Fora da área de estudo: resultado fora do domínio geográfico do projecto (requer confirmação do administrador).",
                    }
            orig_gps = gps_orig_raw or "medido_gps"
            sist_ref = val["sistema_referencia"]
            x_orig, y_orig = val["x_original"], val["y_original"]
            cota_final, az_final = val["cota_m"], val["azimute_graus"]
        else:
            val = validar_coordenadas(
                None, None,
                cota_m=(gps.get("cota", gps.get("Cota_m", cota_m)) if gps else cota_m),
                azimute_graus=(gps.get("azimute", gps.get("Azimute_graus", azimute_g)) if gps else azimute_g),
                pendente=True,
            )
            if not val["ok"]:
                return {"ok": False, "sev_id": sev_id, "erro": val["erro"]}
            lat_v, lon_v = np.nan, np.nan
            dentro_area = 0
            orig_gps = "pendente"
            sist_ref = "WGS84"
            x_orig, y_orig = np.nan, np.nan
            cota_final, az_final = val["cota_m"], val["azimute_graus"]

        with _lock(self.raiz / "_write.lock"):
            hashes = self._carregar_hashes()
            base_hashes = self._hashes_ficheiros_base()
            dup_hash = hashes.get(h) or base_hashes.get(h)
            if dup_hash:
                return {"ok": False, "sev_id": dup_hash,
                        "erro": f"Ficheiro já existe na base (SHA-256 duplicado: {dup_hash})"}

            existentes_lower = {s.lower() for s in self._ids_existentes()}
            if sev_id.lower() in existentes_lower:
                return {"ok": False, "sev_id": sev_id,
                        "erro": f"SEV '{sev_id}' já existe na base de dados."}

            origem_reg = str(origem if origem is not None else metadados.get("origem", "carregada"))

            # Curvas
            cur_existente = self._ler_csv(self._curvas)
            cur_copy = curvas_df.copy()
            if not cur_copy.empty:
                cur_copy["SEV_ID"] = sev_id
                cur_copy["Origem"] = origem_reg
            df_cur = pd.concat([cur_existente, cur_copy], ignore_index=True)
            self._escrever_atomico(self._curvas, self._df_para_bytes(df_cur))

            # Inversão (apenas se não parcial e não vazia)
            if estado != "parcial" and inversao_df is not None and not inversao_df.empty:
                inv_existente = self._ler_csv(self._inversao)
                inv_copy = inversao_df.copy()
                inv_copy["SEV_ID"] = sev_id
                df_inv = pd.concat([inv_existente, inv_copy], ignore_index=True)
                self._escrever_atomico(self._inversao, self._df_para_bytes(df_inv))

            # GPS (sempre registado com todos os campos de posição v3.3)
            ab2_max = np.nan
            if not cur_copy.empty and "AB_2_m" in cur_copy.columns:
                ok_c = cur_copy[cur_copy.get("QC", pd.Series("ok", index=cur_copy.index)) == "ok"]
                if not ok_c.empty:
                    ab2_max = float(ok_c["AB_2_m"].max())

            gps_existente = self._ler_csv(self._gps)
            linha_gps = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Latitude": lat_v,
                "Longitude": lon_v,
                "Cota_m": cota_final,
                "Azimute_graus": az_final,
                "Azimute_origem": "utilizador" if az_final is not None else "",
                "Sistema_Referencia": sist_ref,
                "Origem_GPS": orig_gps,
                "Ponto_do_relatorio": metadados.get("ponto_relatorio", ""),
                "Linha_AB2_max_m": ab2_max,
                "Dentro_da_Area_Estudo": int(dentro_area),
                "Coordenada_X_original": x_orig,
                "Coordenada_Y_original": y_orig,
                "Observacoes": metadados.get("notas", ""),
            }])
            df_gps = pd.concat([gps_existente, linha_gps], ignore_index=True)
            self._escrever_atomico(self._gps, self._df_para_bytes(df_gps))

            # Registo
            reg_existente = self._ler_csv(self._registo)
            meta_clean = {k: v for k, v in metadados.items() if k != "origem"}
            linha_reg = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Estado": estado,
                "Origem": origem_reg,
                "Data_Carregamento": pd.Timestamp.now().isoformat(),
                **meta_clean,
            }])
            df_reg = pd.concat([reg_existente, linha_reg], ignore_index=True)
            self._escrever_atomico(self._registo, self._df_para_bytes(df_reg))

            # Histórico
            hist_existente = self._ler_csv(self._historico)
            linha_hist = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Accao": f"carregamento ({estado})",
                "Timestamp": pd.Timestamp.now().isoformat(),
                "Detalhe": f"SHA-256: {h[:12]}...; GPS={orig_gps}; Area={dentro_area}",
            }])
            df_hist = pd.concat([hist_existente, linha_hist], ignore_index=True)
            self._escrever_atomico(self._historico, self._df_para_bytes(df_hist))

            hashes[h] = sev_id
            self._gravar_hashes(hashes)

        return {"ok": True, "sev_id": sev_id, "erro": None, "dentro_area": dentro_area}

    def actualizar_gps(self, sev_id: str, gps: dict) -> dict:
        """Actualiza coordenadas GPS de uma SEV real (valida e converte UTM se necessário)."""
        return self.editar_informacoes_sev(sev_id, {
            "lat": gps.get("lat"),
            "lon": gps.get("lon"),
            "easting": gps.get("easting"),
            "northing": gps.get("northing"),
            "cota_m": gps.get("cota"),
            "azimute_graus": gps.get("azimute"),
            "sistema_ref": gps.get("sistema_ref", "WGS84"),
            "origem_gps": gps.get("origem_gps", "medido_gps"),
        })

    def editar_informacoes_sev(self, sev_id: str, dados: dict) -> dict:
        """Painel administrador: edita GPS, cota, azimute, sistema e metadados com registo em sev_historico.csv."""
        sist = dados.get("sistema_ref", "WGS84")
        eh_utm = "UTM" in str(sist).upper() or "327" in str(sist) or "326" in str(sist)
        ca = dados.get("easting") if eh_utm else dados.get("lat")
        cb = dados.get("northing") if eh_utm else dados.get("lon")
        pendente = bool(dados.get("pendente", False))

        val = validar_coordenadas(
            ca, cb, sistema=sist,
            cota_m=dados.get("cota_m"),
            azimute_graus=dados.get("azimute_graus"),
            pendente=pendente,
        )
        if not val["ok"]:
            return {"ok": False, "erro": val["erro"]}

        area_info = self._area_info()
        orig_gps = dados.get("origem_gps")
        if not orig_gps:
            orig_gps = "pendente" if (pd.isna(val["lat"]) or pd.isna(val["lon"])) else "medido_gps"

        dentro = 0 if (orig_gps == "pendente" or pd.isna(val["lat"])) else ponto_na_area(val["lat"], val["lon"], area_info)

        with _lock(self.raiz / "_write.lock"):
            df = self._ler_csv(self._gps)
            campos_upd = {
                "Latitude": val["lat"],
                "Longitude": val["lon"],
                "Sistema_Referencia": val["sistema_referencia"],
                "Origem_GPS": orig_gps,
                "Dentro_da_Area_Estudo": int(dentro),
                "Coordenada_X_original": val["x_original"],
                "Coordenada_Y_original": val["y_original"],
            }
            if val["cota_m"] is not None:
                campos_upd["Cota_m"] = val["cota_m"]
            if val["azimute_graus"] is not None:
                campos_upd["Azimute_graus"] = val["azimute_graus"]
                campos_upd["Azimute_origem"] = "administrador"
            if dados.get("notas") is not None:
                campos_upd["Observacoes"] = dados["notas"]

            if not df.empty and "SEV_ID" in df.columns and sev_id in df["SEV_ID"].values:
                for k, v in campos_upd.items():
                    if k not in df.columns:
                        df[k] = np.nan if isinstance(v, float) else ""
                    df.loc[df["SEV_ID"] == sev_id, k] = v
            else:
                linha = {"SEV_ID": sev_id, **campos_upd}
                df = pd.concat([df, pd.DataFrame([linha])], ignore_index=True)

            self._escrever_atomico(self._gps, self._df_para_bytes(df))

            # Actualizar registo se houver notas/data/nome_descritivo
            reg = self._ler_csv(self._registo)
            if not reg.empty and "SEV_ID" in reg.columns and sev_id in reg["SEV_ID"].values:
                for src_k, dst_k in [("nome", "nome"), ("data", "data"), ("notas", "notas")]:
                    if dados.get(src_k) is not None and dst_k in reg.columns:
                        reg.loc[reg["SEV_ID"] == sev_id, dst_k] = dados[src_k]
                self._escrever_atomico(self._registo, self._df_para_bytes(reg))

            # Histórico
            hist = self._ler_csv(self._historico)
            linha_h = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Accao": "editar_informacoes",
                "Timestamp": pd.Timestamp.now().isoformat(),
                "Detalhe": (
                    f"lat={val['lat']}, lon={val['lon']}, sist={val['sistema_referencia']}, "
                    f"origem={orig_gps}, cota={val['cota_m']}, az={val['azimute_graus']}, area={dentro}"
                ),
            }])
            df_hist = pd.concat([hist, linha_h], ignore_index=True)
            self._escrever_atomico(self._historico, self._df_para_bytes(df_hist))

        return {"ok": True, "lat": val["lat"], "lon": val["lon"], "dentro_area": dentro, "origem_gps": orig_gps}

    def apagar_sev(self, sev_id: str) -> dict:
        """Remove uma SEV adicionada (apenas administrador)."""
        with _lock(self.raiz / "_write.lock"):
            removido = False
            for path in (self._curvas, self._inversao, self._gps, self._registo):
                df = self._ler_csv(path)
                if not df.empty and "SEV_ID" in df.columns and sev_id in df["SEV_ID"].values:
                    df = df[df["SEV_ID"] != sev_id]
                    self._escrever_atomico(path, self._df_para_bytes(df))
                    removido = True

            hashes = self._carregar_hashes()
            hashes_f = {k: v for k, v in hashes.items() if v != sev_id}
            if len(hashes_f) != len(hashes):
                self._gravar_hashes(hashes_f)

            hist = self._ler_csv(self._historico)
            linha_h = pd.DataFrame([{
                "SEV_ID": sev_id, "Accao": "apagar_sev",
                "Timestamp": pd.Timestamp.now().isoformat(),
                "Detalhe": f"Removido={removido}",
            }])
            self._escrever_atomico(self._historico, self._df_para_bytes(pd.concat([hist, linha_h], ignore_index=True)))
        return {"ok": removido, "erro": None if removido else f"SEV '{sev_id}' não encontrada."}

    # ------------------------------------------------------------------
    # Leituras
    # ------------------------------------------------------------------
    def ler_curvas(self) -> pd.DataFrame:
        return self._ler_csv(self._curvas)

    def ler_inversao(self) -> pd.DataFrame:
        return self._ler_csv(self._inversao)

    def ler_gps(self) -> pd.DataFrame:
        return self._ler_csv(self._gps)

    def ler_registo(self) -> pd.DataFrame:
        return self._ler_csv(self._registo)

    def ler_historico(self) -> pd.DataFrame:
        return self._ler_csv(self._historico)

    # ------------------------------------------------------------------
    # Backup e restauro (disco efémero)
    # ------------------------------------------------------------------
    def exportar_zip(self) -> bytes:
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in self.raiz.rglob("*"):
                if f.is_file() and not f.name.endswith(".lock"):
                    zf.write(f, f.relative_to(self.raiz.parent))
        return buf.getvalue()

    def importar_zip(self, dados_zip: bytes) -> dict:
        import zipfile
        with _lock(self.raiz / "_write.lock"):
            try:
                with zipfile.ZipFile(io.BytesIO(dados_zip)) as zf:
                    for name in zf.namelist():
                        dest = self.raiz.parent / name
                        if not str(dest.resolve()).startswith(str(self.raiz.parent.resolve())):
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(name) as src, open(dest, "wb") as dst:
                            dst.write(src.read())
                return {"ok": True}
            except Exception as e:
                return {"ok": False, "erro": str(e)}


def obter_armazenamento(raiz: Optional[Path] = None) -> ArmazenamentoDisco:
    base_proj = Path(__file__).resolve().parent.parent
    if raiz is None:
        env_raiz = os.environ.get("DATA_REAL_DIR")
        if env_raiz:
            return ArmazenamentoDisco(Path(env_raiz))
        try:
            import config as C
            if getattr(C, "FONTE_DADOS", "sintetico") == "sintetico":
                return ArmazenamentoDisco(
                    getattr(C, "DIR_CARREGADAS", base_proj / "resultados" / "sevs_carregadas"),
                    area_path=getattr(C, "AREA_ESTUDO_GEOJSON", base_proj / "data" / "real" / "area_estudo.geojson"),
                    verificar_stg_raiz=False,
                )
        except Exception:
            pass
        raiz = base_proj / "data" / "real"
    return ArmazenamentoDisco(raiz)
