# -*- coding: utf-8 -*-
"""
src/armazenamento.py — Backend de persistência para o dashboard alojado.

Interface que abstrai o armazenamento de dados de campo (SEVs reais, GPS, histórico).
Por defeito usa disco local em data/real/. A interface pode ser trocada por outro
backend (base de dados, S3, etc.) sem mexer no resto do código.

Garantias:
  - Escrita atómica: ficheiro temporário + rename; nunca deixa um ficheiro a meio.
  - Bloqueio de ficheiro: previne corrupção em ambiente multi-utilizador.
  - Nunca sobrescreve por hash duplicado (SHA-256).
  - Nomes saneados: só alnum + underscore + hífen.
"""
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Importar filelock (opcional; degrada graciosamente se não instalado)
# ---------------------------------------------------------------------------
try:
    from filelock import FileLock, Timeout as FileLockTimeout  # type: ignore
    _HAS_FILELOCK = True
except ImportError:
    _HAS_FILELOCK = False
    logger.warning("filelock não instalado; escrita sem bloqueio de ficheiro. "
                   "Instalar:  pip install filelock")


def _lock(path: Path):
    """Devolve um gestor de contexto de bloqueio para o caminho dado."""
    if _HAS_FILELOCK:
        return FileLock(str(path) + ".lock", timeout=15)
    # Fallback: gestor vazio (sem bloqueio)
    import contextlib
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Backend: Disco Local
# ---------------------------------------------------------------------------

class ArmazenamentoDisco:
    """
    Backend de disco local.

    Parâmetros
    ----------
    raiz : Path
        Pasta raiz (por defeito: data/real/).
    """

    def __init__(self, raiz: Path):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)
        # Ficheiros principais
        self._curvas = self.raiz / "sev_reais_curvas.csv"
        self._inversao = self.raiz / "sev_reais_inversao_5camadas.csv"
        self._gps = self.raiz / "sev_reais_gps.csv"
        self._registo = self.raiz / "sev_registo.csv"
        self._historico = self.raiz / "sev_historico.csv"
        self._hashes = self.raiz / "_sev_hashes.json"

    # ------------------------------------------------------------------
    # Utilitários internos
    # ------------------------------------------------------------------

    @staticmethod
    def _sanear_nome(nome: str) -> str:
        """Remove caracteres perigosos de um nome de ficheiro/SEV."""
        return re.sub(r"[^A-Za-z0-9_\-]", "_", nome)[:64]

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _carregar_hashes(self) -> dict:
        if self._hashes.exists():
            try:
                return json.loads(self._hashes.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _gravar_hashes(self, hashes: dict) -> None:
        self._escrever_atomico(self._hashes,
                               json.dumps(hashes, indent=2, ensure_ascii=False).encode())

    @staticmethod
    def _escrever_atomico(caminho: Path, conteudo: bytes | str) -> None:
        """Escreve atomicamente: ficheiro temporário → rename."""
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

    def _df_para_bytes(self, df: pd.DataFrame) -> bytes:
        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8")
        return buf.getvalue()

    def _ler_csv(self, caminho: Path) -> pd.DataFrame:
        if caminho.exists():
            try:
                return pd.read_csv(caminho)
            except Exception as e:
                logger.error("Erro ao ler %s: %s", caminho, e)
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Verificação de disco efémero
    # ------------------------------------------------------------------

    def disco_efemero(self) -> bool:
        """Heurística: verifica se a pasta está em /tmp ou TMPDIR (Streamlit Cloud)."""
        try:
            raiz_str = str(self.raiz.resolve())
            return raiz_str.startswith("/tmp") or "TMPDIR" in raiz_str
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Upload e validação de novo SEV
    # ------------------------------------------------------------------

    def verificar_duplicado(self, conteudo_bytes: bytes) -> Optional[str]:
        """
        Verifica se o conteúdo já foi carregado antes (por SHA-256).
        Devolve o SEV_ID existente se duplicado, ou None.
        """
        h = self._hash_bytes(conteudo_bytes)
        hashes = self._carregar_hashes()
        return hashes.get(h)

    def guardar_sev_nova(
        self,
        sev_id: str,
        curvas_df: pd.DataFrame,
        inversao_df: pd.DataFrame,
        gps: Optional[dict],
        metadados: dict,
        conteudo_bytes: bytes,
    ) -> dict:
        """
        Grava uma nova SEV real na base de dados.

        Parâmetros
        ----------
        sev_id : str
            Identificador único, ex: "REAL_SEV_NOME".
        curvas_df : DataFrame
            Pontos da curva de campo (curvas.csv).
        inversao_df : DataFrame
            Modelo de 5 camadas (inversao_5camadas.csv).
        gps : dict ou None
            {lat, lon, cota, azimute, sistema_ref} ou None se pendente.
        metadados : dict
            {nome, data, operador, notas, origem_arquivo, ...}.
        conteudo_bytes : bytes
            Conteúdo original do ficheiro (para hash de duplicados).

        Devolve
        -------
        dict com {"ok": True/False, "sev_id": ..., "erro": ...}
        """
        sev_id = self._sanear_nome(sev_id)
        h = self._hash_bytes(conteudo_bytes)

        with _lock(self.raiz / "_write.lock"):
            # 1. Verificar duplicado por hash
            hashes = self._carregar_hashes()
            if h in hashes:
                return {"ok": False, "sev_id": hashes[h],
                        "erro": f"Ficheiro já existe na base (SEV: {hashes[h]})"}

            # 2. Verificar duplicado por nome
            reg = self._ler_csv(self._registo)
            if not reg.empty and sev_id in reg.get("SEV_ID", pd.Series([], dtype=str)).values:
                return {"ok": False, "sev_id": sev_id,
                        "erro": f"SEV '{sev_id}' já existe na base de dados"}

            # 3. Acrescentar curvas
            cur_existente = self._ler_csv(self._curvas)
            df_cur = pd.concat([cur_existente, curvas_df], ignore_index=True)
            self._escrever_atomico(self._curvas, self._df_para_bytes(df_cur))

            # 4. Acrescentar inversão
            inv_existente = self._ler_csv(self._inversao)
            df_inv = pd.concat([inv_existente, inversao_df], ignore_index=True)
            self._escrever_atomico(self._inversao, self._df_para_bytes(df_inv))

            # 5. GPS
            if gps:
                gps_existente = self._ler_csv(self._gps)
                linha_gps = pd.DataFrame([{
                    "SEV_ID": sev_id,
                    "Latitude": gps.get("lat"),
                    "Longitude": gps.get("lon"),
                    "Cota_m": gps.get("cota"),
                    "Azimute_graus": gps.get("azimute"),
                    "Sistema_Ref": gps.get("sistema_ref", "WGS84"),
                    "Origem_GPS": "utilizador",
                }])
                df_gps = pd.concat([gps_existente, linha_gps], ignore_index=True)
                self._escrever_atomico(self._gps, self._df_para_bytes(df_gps))

            # 6. Registo
            reg_existente = self._ler_csv(self._registo)
            linha_reg = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Estado": "inversao_preliminar",
                "Origem": "real_campo",
                "Data_Carregamento": pd.Timestamp.now().isoformat(),
                **metadados,
            }])
            df_reg = pd.concat([reg_existente, linha_reg], ignore_index=True)
            self._escrever_atomico(self._registo, self._df_para_bytes(df_reg))

            # 7. Histórico
            hist_existente = self._ler_csv(self._historico)
            linha_hist = pd.DataFrame([{
                "SEV_ID": sev_id,
                "Accao": "carregamento",
                "Timestamp": pd.Timestamp.now().isoformat(),
                "Detalhe": f"Ficheiro original SHA-256: {h[:12]}...",
            }])
            df_hist = pd.concat([hist_existente, linha_hist], ignore_index=True)
            self._escrever_atomico(self._historico, self._df_para_bytes(df_hist))

            # 8. Registar hash
            hashes[h] = sev_id
            self._gravar_hashes(hashes)

        return {"ok": True, "sev_id": sev_id, "erro": None}

    def actualizar_gps(self, sev_id: str, gps: dict) -> dict:
        """Actualiza ou acrescenta coordenadas GPS de uma SEV real."""
        with _lock(self.raiz / "_write.lock"):
            df = self._ler_csv(self._gps)
            linha = {
                "SEV_ID": sev_id,
                "Latitude": gps.get("lat"),
                "Longitude": gps.get("lon"),
                "Cota_m": gps.get("cota"),
                "Azimute_graus": gps.get("azimute"),
                "Sistema_Ref": gps.get("sistema_ref", "WGS84"),
                "Origem_GPS": "utilizador_editado",
            }
            if not df.empty and sev_id in df["SEV_ID"].values:
                for k, v in linha.items():
                    df.loc[df["SEV_ID"] == sev_id, k] = v
            else:
                df = pd.concat([df, pd.DataFrame([linha])], ignore_index=True)
            self._escrever_atomico(self._gps, self._df_para_bytes(df))

            # Histórico
            hist = self._ler_csv(self._historico)
            linha_h = pd.DataFrame([{
                "SEV_ID": sev_id, "Accao": "actualizar_gps",
                "Timestamp": pd.Timestamp.now().isoformat(),
                "Detalhe": f"lat={gps.get('lat')}, lon={gps.get('lon')}",
            }])
            df_hist = pd.concat([hist, linha_h], ignore_index=True)
            self._escrever_atomico(self._historico, self._df_para_bytes(df_hist))

        return {"ok": True}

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
        """Empacota toda a pasta data/real/ num ZIP em memória."""
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in self.raiz.rglob("*"):
                if f.is_file() and not f.name.endswith(".lock"):
                    zf.write(f, f.relative_to(self.raiz.parent))
        return buf.getvalue()

    def importar_zip(self, dados_zip: bytes) -> dict:
        """Restaura data/real/ a partir de um ZIP (substitui conteúdo)."""
        import zipfile
        with _lock(self.raiz / "_write.lock"):
            try:
                with zipfile.ZipFile(io.BytesIO(dados_zip)) as zf:
                    for name in zf.namelist():
                        dest = self.raiz.parent / name
                        if not str(dest.resolve()).startswith(str(self.raiz.parent.resolve())):
                            continue  # zip-slip protection
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(name) as src, open(dest, "wb") as dst:
                            dst.write(src.read())
                return {"ok": True}
            except Exception as e:
                return {"ok": False, "erro": str(e)}


# ---------------------------------------------------------------------------
# Fábrica: obtém a instância de armazenamento configurada
# ---------------------------------------------------------------------------

def obter_armazenamento(raiz: Optional[Path] = None) -> ArmazenamentoDisco:
    """
    Fábrica de backend. Lê a variável de ambiente DATA_REAL_DIR para a raiz,
    ou usa o valor fornecido, ou o padrão do projecto (data/real/).
    """
    if raiz is None:
        env_raiz = os.environ.get("DATA_REAL_DIR")
        if env_raiz:
            raiz = Path(env_raiz)
        else:
            # Caminho padrão: data/real/ relativo à raiz do projecto
            raiz = Path(__file__).resolve().parent.parent / "data" / "real"
    return ArmazenamentoDisco(raiz)
