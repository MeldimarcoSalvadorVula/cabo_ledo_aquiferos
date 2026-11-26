#!/usr/bin/env python3
"""
ler_sev_reais.py — leitura, controlo de qualidade e inversão 1D PRELIMINAR de SEVs reais (AGI SuperSting .stg)
Uso:  python src/ler_sev_reais.py <pasta_com_.stg> <pasta_saida> [--fig]
Saídas: sev_reais_curvas.csv (todos os registos, com sinalizador QC); sev_reais_inversao_preliminar.csv (n.º de camadas por BIC, para interpretar);
        sev_reais_inversao_5camadas.csv (o mesmo modelo dividido em 5 camadas, formato que os modelos esperam; NAO é uma inversão nova).
        Os modelos treinados exigem exactamente 5 camadas; as SEVs reais resolvem só 3–4. Uma inversão forçada a 5 camadas criou camadas finas sem sentido físico, por isso foi rejeitada.

Formato STG (por linha, separado por vírgulas): n.º, operador, data, hora, V/I (Ω), col6, col7, ρa (Ω·m), etiqueta,
   C1(x,y,z), C2(x,y,z), P1(x,y,z), P2(x,y,z), parâmetros.   col6 ≈ desvio da medição, col7 ≈ corrente (mA) — INTERPRETAÇÃO A CONFIRMAR.
Verificação feita: ρa = K · V/I, com K = π (L² − a²) / (2a), L = AB/2, a = MN/2 (erro nulo em todos os registos).
QC: (1) V/I <= 0 -> excluído; (2) col6 > 100 -> excluído; (3) outlier: |log10 ρa − mediana dos 4 AB/2 vizinhos (mediana por AB/2)| > 0.45, removendo o pior de cada vez.
Etiquetas "SEV3.x" dentro de SEV01.stg pertencem à SEV3 (não à SEV01). SEV3 está INCOMPLETA nos ficheiros recebidos e não é invertida.
A inversão é automática, multi-início, com MN finito exacto, desvios estáticos por MN/2 (prior 12 %) e escolha de n.º de camadas (3–5) por BIC.
É apenas orientativa: confirmar em IPI2Win/pyGIMLi e com dados de furos. Resultados com equivalência (não unicidade).
"""
import sys, os, re, glob, tempfile
from typing import Optional
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
import numpy as np, pandas as pd, empymod
from scipy.optimize import least_squares

_f = empymod.filters.Hankel().key_201_2009; _B, _J0 = _f.base, _f.j0

def _T(lam, rho, h):
    T = np.full(lam.shape, float(rho[-1]))
    for i in range(len(rho) - 2, -1, -1):
        th = np.tanh(lam * h[i]); T = (T + rho[i] * th) / (1 + T * th / rho[i])
    return T
def _phi(r, rho, h):
    r = np.atleast_1d(r)[:, None]; lam = _B[None, :] / r
    return (_T(lam, rho, h) * _J0[None, :]).sum(1) / r[:, 0]
def rhoa_schlumberger(L, a, rho, h):
    """Schlumberger com MN finito (exacto). L = AB/2, a = MN/2."""
    return (L**2 - a**2) / (2 * a) * (_phi(L - a, rho, h) - _phi(L + a, rho, h))

def ler_stg(path):
    rows = []
    for ln in open(path, encoding="latin-1").read().replace("\r", "").split("\n")[3:]:
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 21 and re.fullmatch(r"\d+", p[0]):
            try:
                rows.append(dict(idx=int(p[0]), date=p[2], time=p[3], R=float(p[4]), c6=float(p[5]), c7=float(p[6]), rhoa=float(p[7]), label=p[8],
                                 xA=float(p[9]), xB=float(p[12]), xM=float(p[15]), xN=float(p[18])))
            except ValueError: pass
    d = pd.DataFrame(rows); d["AB2"] = (d.xB - d.xA) / 2; d["MN2"] = (d.xN - d.xM) / 2
    return d

def _dev(ok, i):
    a = ok.at[i, "AB2"]; per = ok.groupby("AB2").rhoa.apply(lambda s: np.median(np.log10(s))); others = per.drop(a, errors="ignore")
    if len(others) < 3: return 0.0
    near = others.iloc[np.argsort(np.abs(np.log(others.index.values / a)))[:4]]
    return abs(np.log10(ok.at[i, "rhoa"]) - np.median(near.values))

def controlo_qualidade(D):
    D["flag"] = np.where(D.R <= 0, "negativa", np.where(D.c6 > 100, "desvio_alto", "ok"))
    for sev in D.SEV.unique():
        if sev == "SEV3_parcial": continue                      # só 19 registos: sem QC por vizinhança
        for _ in range(100):
            ok = D[(D.SEV == sev) & (D.flag == "ok")]
            dv = pd.Series({i: _dev(ok, i) for i in ok.index})
            if dv.max() <= 0.45: break
            D.loc[dv.idxmax(), "flag"] = "outlier"
    return D

def inverter(G, seed=7, sevs=("SEV01", "SEV02", "SEV04"), ns_camadas=(3, 4, 5)):
    rng = np.random.default_rng(seed); res = {}
    for sev in sevs:
        g = G[G.SEV == sev].reset_index(drop=True); L = g.AB2.values; a = g.MN2.values; y = np.log(g.rhoa.values); N = len(y)
        lv = sorted(np.unique(a)); ns = len(lv) - 1; idx = np.searchsorted(lv, a); out = {}
        for n in ns_camadas:
            sols = []
            for _ in range(80):
                p0 = np.concatenate([rng.uniform(np.log(2), np.log(300), n), rng.uniform(np.log(1), np.log(150), n - 1), np.zeros(ns)])
                lo = np.concatenate([np.full(n, np.log(0.5)), np.full(n - 1, np.log(0.5)), np.full(ns, -0.5)])
                hi = np.concatenate([np.full(n, np.log(3000)), np.full(n - 1, np.log(600)), np.full(ns, 0.5)])
                def fun(p, full=False):
                    rho = np.exp(p[:n]); h = np.exp(p[n:2 * n - 1]); sh = np.concatenate([[0], p[2 * n - 1:]])[idx]
                    r = np.log(rhoa_schlumberger(L, a, rho, h)) + sh - y
                    return r if full else np.concatenate([r / 0.08, p[2 * n - 1:] / 0.12])
                try: r = least_squares(fun, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0, max_nfev=300)
                except Exception: continue
                sols.append((np.sqrt(np.mean(fun(r.x, True) ** 2)) * 100, r.x))
            sols.sort(key=lambda t: t[0]); out[n] = sols[:3]
        bic = {n: N * np.log((out[n][0][0] / 100) ** 2) + (2 * n - 1) * np.log(N) for n in out}
        nb = min(bic, key=bic.get); x = out[nb][0][1]
        res[sev] = dict(n=nb, rms=round(float(out[nb][0][0]), 1), N=N, rho=np.exp(x[:nb]), h=np.exp(x[nb:2 * nb - 1]),
                        shifts={float(lv[i + 1]): float(np.exp(x[2 * nb - 1 + i])) for i in range(ns)})
    return res

def principal(pasta_stg, saida, fig=False):
    os.makedirs(saida, exist_ok=True); partes = []
    for f in sorted(glob.glob(os.path.join(pasta_stg, "SEV*.stg"))):
        d = ler_stg(f); nome = os.path.splitext(os.path.basename(f))[0]; d["Ficheiro"] = os.path.basename(f)
        d["SEV"] = np.where(d.label.str.startswith("SEV3"), "SEV3_parcial", nome if nome != "SEV3" else "SEV3_parcial")
        partes.append(d)
    D = pd.concat(partes, ignore_index=True)
    # SEV3.stg duplica os últimos registos de SEV01.stg: manter uma só cópia
    D = D.drop_duplicates(subset=["date", "time", "R", "xA", "xM"]).reset_index(drop=True)
    D = D.sort_values(["SEV", "AB2", "MN2", "idx"]).reset_index(drop=True)
    D = controlo_qualidade(D)
    curv = pd.DataFrame({"SEV_ID": D.SEV, "Origem": "real_campo", "Ficheiro": D.Ficheiro, "Data": D.date, "Hora": D.time, "Registo": D.idx, "AB_2_m": D.AB2, "MN_2_m": D.MN2,
                         "Resistance_V_I_Ohm": D.R, "Apparent_Resistivity_Ohm_m": D.rhoa, "Estimated_Depth_m": (0.4 * D.AB2).round(1),
                         "Col6_desvio_provavel": D.c6, "Col7_corrente_mA_provavel": D.c7,
                         "QC": D.flag.map({"ok": "ok", "negativa": "excluido_negativa", "desvio_alto": "excluido_desvio_alto", "outlier": "excluido_outlier"})})
    curv.to_csv(os.path.join(saida, "sev_reais_curvas.csv"), index=False)
    ok = D[D.flag == "ok"]; G = ok.groupby(["SEV", "AB2", "MN2"]).agg(rhoa=("rhoa", "median"), n=("rhoa", "size")).reset_index()
    res = inverter(G)
    def tabela(r, sev, rho, h, origem, notas):
        top = np.concatenate([[0], np.cumsum(h)]); bot = np.concatenate([np.cumsum(h), [np.nan]])
        return [dict(SEV_ID=sev, Origem=origem, Layer_Index=i + 1, True_Resistivity_Ohm_m=round(float(rho[i]), 1), Layer_Top_Depth_m=round(float(top[i]), 1),
                     Layer_Bottom_Depth_m=(round(float(bot[i]), 1) if np.isfinite(bot[i]) else np.nan), RMS_ajuste_pct=r["rms"], N_pontos=r["N"], Nota=notas[i]) for i in range(len(rho))]
    prelim, cinco = [], []
    for sev, r in res.items():
        rho, h = list(r["rho"]), list(r["h"])
        nt = ["3000 = limite superior imposto; resistividade e topo NAO resolvidos" if (i == len(rho) - 1 and rho[i] > 2500) else "" for i in range(len(rho))]
        prelim += tabela(r, sev, rho, h, "real_inversao_preliminar", nt)
        rho5, h5, nt5 = list(rho), list(h), list(nt)
        while len(rho5) < 5:                                     # dividir a camada finita mais espessa em duas metades (mesma resistividade)
            k = int(np.argmax(h5)); h5[k] = h5[k] / 2; h5.insert(k + 1, h5[k]); rho5.insert(k + 1, rho5[k]); nt5[k] = (nt5[k] + " camada dividida em duas (mesma rho)").strip(); nt5.insert(k + 1, "camada dividida em duas (mesma rho)")
        if rho5[-1] > 2500:                                      # substrato não resolvido: limitar a 20 ohm.m (compatível com o fim da curva) para não enganar os modelos
            rho5[-1] = 20.0; nt5[-1] = "substrato nao resolvido; limitado a 20 ohm.m (limite inferior compativel com o fim da curva)"
        cinco += tabela(r, sev, rho5, h5, "real_inversao_dividida_em_5_camadas", nt5)
    pd.DataFrame(prelim).to_csv(os.path.join(saida, "sev_reais_inversao_preliminar.csv"), index=False)
    pd.DataFrame(cinco).to_csv(os.path.join(saida, "sev_reais_inversao_5camadas.csv"), index=False)
    print(curv.groupby(["SEV_ID", "QC"]).size().unstack(fill_value=0))
    return D, G, res

# ---------------------------------------------------------------------------
# API para o dashboard: processar um ficheiro de upload em memória
# ---------------------------------------------------------------------------

def _inversao_para_5camadas(res_sev: dict) -> list:
    """Converte resultado de inversão para exactamente 5 camadas (mesmo esquema que principal())."""
    rho, h = list(res_sev["rho"]), list(res_sev["h"])
    nt = [""] * len(rho)
    while len(rho) < 5:
        k = int(np.argmax(h)); h[k] = h[k] / 2; h.insert(k + 1, h[k])
        rho.insert(k + 1, rho[k]); nt.insert(k + 1, "camada dividida em duas (mesma rho)")
        nt[k] = (nt[k] + " camada dividida em duas (mesma rho)").strip()
    if rho[-1] > 2500:
        rho[-1] = 20.0; nt[-1] = "substrato nao resolvido; limitado a 20 ohm.m"
    top = np.concatenate([[0], np.cumsum(h)])
    bot = np.concatenate([np.cumsum(h), [np.nan]])
    rows = []
    for i in range(5):
        rows.append({
            "Layer_Index": i + 1,
            "True_Resistivity_Ohm_m": round(float(rho[i]), 1),
            "Layer_Top_Depth_m": round(float(top[i]), 1),
            "Layer_Bottom_Depth_m": round(float(bot[i]), 1) if np.isfinite(bot[i]) else np.nan,
            "RMS_ajuste_pct": res_sev["rms"],
            "Nota": nt[i],
        })
    return rows


def _normalizar_tabela_curvas(df: pd.DataFrame, sev_id: str) -> pd.DataFrame:
    """Normaliza colunas de curvas em CSV/XLSX (inclui cabeçalhos em português do modelo v3)."""
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if "ab" in low and "2" in low:
            rename_map[col] = "AB_2_m"
        elif "mn" in low and "2" in low:
            rename_map[col] = "MN_2_m"
        elif "v/i" in low or "v_i" in low or "resistencia" in low or "resistência" in low or "resistance" in low:
            rename_map[col] = "Resistance_V_I_Ohm"
        elif any(tok in low for tok in ("apparent", "rhoa", "rho_a", "resistivity", "resistividade")):
            rename_map[col] = "Apparent_Resistivity_Ohm_m"
    df = df.rename(columns=rename_map)
    for c in ("AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m"):
        if c not in df.columns:
            raise ValueError(
                f"Coluna obrigatória não encontrada: {c}. "
                "Precisa de AB_2_m, MN_2_m e Apparent_Resistivity_Ohm_m."
            )
    for c in ("AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m"]).copy()
    df = df[(df["AB_2_m"] > 0) & (df["MN_2_m"] > 0) & (df["Apparent_Resistivity_Ohm_m"] > 0)].copy()

    df["SEV_ID"] = sev_id
    df["Origem"] = "real_campo"
    df["QC"] = "ok"
    cols_keep = ["SEV_ID", "Origem", "AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m", "QC"]
    if "Resistance_V_I_Ohm" in df.columns:
        df["Resistance_V_I_Ohm"] = pd.to_numeric(df["Resistance_V_I_Ohm"], errors="coerce")
        cols_keep.append("Resistance_V_I_Ohm")
    return df[cols_keep]


def _tentar_ler_modelo_camadas(df: pd.DataFrame, sev_id: str) -> Optional[pd.DataFrame]:
    """Suporta Excel/CSV que já traga modelo de camadas (formato v1 compatível)."""
    cols_low = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    col_rho = next((v for k, v in cols_low.items() if "rho" in k or "resistiv" in k), None)
    col_idx = next((v for k, v in cols_low.items() if "layer_index" in k or k in ("camada", "layer")), None)
    col_h = next((v for k, v in cols_low.items() if "thickness" in k or "espessura" in k), None)
    col_top = next((v for k, v in cols_low.items() if "top" in k or "topo" in k), None)
    col_bot = next((v for k, v in cols_low.items() if "bottom" in k or "base" in k), None)
    if col_rho is None or (col_h is None and (col_top is None or col_bot is None)):
        return None
    sub = df.dropna(subset=[col_rho]).copy()
    if len(sub) < 3 or len(sub) > 5:
        return None
    if col_idx:
        sub = sub.sort_values(col_idx)
    rhos = pd.to_numeric(sub[col_rho], errors="coerce").dropna().values
    if len(rhos) < 3:
        return None
    if col_h is not None:
        hs_raw = pd.to_numeric(sub[col_h], errors="coerce").values[:len(rhos) - 1]
    else:
        tops = pd.to_numeric(sub[col_top], errors="coerce").values
        bots = pd.to_numeric(sub[col_bot], errors="coerce").values
        hs_raw = np.maximum(bots[:-1] - tops[:-1], 0.5)
    hs = [max(float(x), 0.5) if np.isfinite(x) else 10.0 for x in hs_raw]
    rows5 = _inversao_para_5camadas({"rho": rhos, "h": hs, "rms": 0.0, "N": len(rhos)})
    inv5 = pd.DataFrame(rows5)
    inv5.insert(0, "SEV_ID", sev_id)
    inv5.insert(1, "Origem", "real_inversao_dividida_em_5_camadas")
    return inv5


def _ler_csv_curvas(conteudo_bytes: bytes, sev_id: str) -> pd.DataFrame:
    """Lê CSV de curvas (suporta separador ',' ou ';')."""
    import io as _io
    texto = conteudo_bytes.decode("utf-8-sig", errors="replace")
    if not texto.strip():
        raise ValueError("Ficheiro CSV vazio.")
    df = pd.read_csv(_io.StringIO(texto))
    if len(df.columns) == 1 and ";" in df.columns[0]:
        df = pd.read_csv(_io.StringIO(texto), sep=";")
    return _normalizar_tabela_curvas(df, sev_id)


def _ler_xlsx_modelo(conteudo_bytes: bytes, sev_id: str) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Lê Excel (.xlsx) no formato de curvas v3 ou modelo de camadas v1."""
    import io as _io
    xls = pd.ExcelFile(_io.BytesIO(conteudo_bytes))
    if "Curvas" in xls.sheet_names:
        df = xls.parse("Curvas")
        inv_cam = _tentar_ler_modelo_camadas(df, sev_id)
        if inv_cam is not None:
            return pd.DataFrame(), inv_cam
        return _normalizar_tabela_curvas(df, sev_id), None
    folha = "Camadas" if "Camadas" in xls.sheet_names else xls.sheet_names[0]
    df = xls.parse(folha)
    inv_cam = _tentar_ler_modelo_camadas(df, sev_id)
    if inv_cam is not None:
        return pd.DataFrame(), inv_cam
    return _normalizar_tabela_curvas(df, sev_id), None


def processar_ficheiro_upload(
    conteudo_bytes: bytes,
    filename: str,
    sev_id: str,
    ns: int = 30,
) -> dict:
    """
    Processa um ficheiro de upload (.stg, .csv ou .xlsx) e devolve curvas,
    inversão preliminar e inversão em 5 camadas (ou marca como parcial para SEV3).
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    avisos = []

    if not conteudo_bytes or not conteudo_bytes.strip():
        return {"curvas": pd.DataFrame(), "inversao": pd.DataFrame(),
                "parcial": False, "erro": "Ficheiro vazio.", "avisos": avisos}

    try:
        inv_direta = None
        # 1. Ler curvas
        if ext == "stg":
            import tempfile, os as _os
            with tempfile.NamedTemporaryFile(suffix=".stg", delete=False) as tmp:
                tmp.write(conteudo_bytes); tmp_path = tmp.name
            try:
                raw = ler_stg(tmp_path)
            finally:
                _os.unlink(tmp_path)
            if len(raw) == 0:
                return {"curvas": pd.DataFrame(), "inversao": pd.DataFrame(),
                        "parcial": False, "erro": "Ficheiro .stg sem registos válidos.", "avisos": avisos}
            if len(raw) > 500:
                return {"curvas": pd.DataFrame(), "inversao": pd.DataFrame(),
                        "parcial": False, "erro": f"Demasiados registos no ficheiro ({len(raw)} > 500).", "avisos": avisos}

            # Detectar SEV3 incompleta (etiquetas SEV3.* sem SEV3.1/SEV3.2)
            labels_u = {str(lbl).strip().upper() for lbl in raw["label"].dropna().unique()}
            eh_sev3_parcial = (
                any(lbl.startswith("SEV3") for lbl in labels_u)
                and not ("SEV3.1" in labels_u and "SEV3.2" in labels_u)
                and (len(raw) <= 25 or float(raw["AB2"].min()) >= 500.0)
            )
            sev_use = "SEV3_parcial" if eh_sev3_parcial else sev_id
            raw["SEV"] = sev_use
            raw["Ficheiro"] = filename
            raw = controlo_qualidade(raw)
            curvas = pd.DataFrame({
                "SEV_ID": raw["SEV"],
                "Origem": "real_campo",
                "Ficheiro": raw["Ficheiro"],
                "AB_2_m": raw["AB2"],
                "MN_2_m": raw["MN2"],
                "Apparent_Resistivity_Ohm_m": raw["rhoa"],
                "Resistance_V_I_Ohm": raw["R"],
                "QC": raw["flag"].map({
                    "ok": "ok",
                    "negativa": "excluido_negativa",
                    "desvio_alto": "excluido_desvio_alto",
                    "outlier": "excluido_outlier",
                }),
            })
            excluidos = int((curvas["QC"] != "ok").sum())
            if excluidos:
                avisos.append(f"{excluidos} registos excluídos no QC (R≤0, desvio alto ou outlier).")

            if eh_sev3_parcial:
                avisos.append(
                    "⚠️ SEV3 incompleta (apenas segmento final): faltam os segmentos SEV3.1 e SEV3.2. "
                    "Aceite apenas como parcial, sem inversão nem previsão."
                )
                return {
                    "curvas": curvas,
                    "inversao": pd.DataFrame(),
                    "parcial": True,
                    "rms": None,
                    "n_camadas": 0,
                    "n_registos": int((curvas["QC"] == "ok").sum()),
                    "erro": None,
                    "avisos": avisos,
                }
        elif ext == "csv":
            curvas = _ler_csv_curvas(conteudo_bytes, sev_id)
        elif ext == "xlsx":
            curvas, inv_direta = _ler_xlsx_modelo(conteudo_bytes, sev_id)
        else:
            return {"curvas": pd.DataFrame(), "inversao": pd.DataFrame(),
                    "parcial": False,
                    "erro": f"Formato não suportado: .{ext}. Use .stg, .csv ou .xlsx.",
                    "avisos": avisos}

        # Se veio já invertido em camadas (formato modelo_upload_sevs.xlsx v1)
        if inv_direta is not None:
            avisos.append(
                "⚠️ SEV carregada com modelo de camadas pré-definido (sem inversão de curva), sem verdade de campo. "
                "**Não retreina os modelos**."
            )
            return {
                "curvas": curvas, "inversao": inv_direta, "parcial": False,
                "rms": 0.0, "n_camadas": len(inv_direta), "n_registos": 0,
                "erro": None, "avisos": avisos,
            }

        # Verificação opcional ρa = K · V/I quando V/I estiver presente em CSV/XLSX
        if ext in ("csv", "xlsx") and "Resistance_V_I_Ohm" in curvas.columns:
            vi = curvas["Resistance_V_I_Ohm"].dropna()
            if len(vi) > 0:
                sub_vi = curvas.loc[vi.index]
                L_arr = sub_vi["AB_2_m"].values
                a_arr = sub_vi["MN_2_m"].values
                valid_geom = L_arr > a_arr
                if valid_geom.any():
                    K_arr = np.pi * (L_arr[valid_geom] ** 2 - a_arr[valid_geom] ** 2) / (2.0 * a_arr[valid_geom])
                    rho_calc = K_arr * sub_vi["Resistance_V_I_Ohm"].values[valid_geom]
                    rel_diff = np.median(np.abs(rho_calc - sub_vi["Apparent_Resistivity_Ohm_m"].values[valid_geom])
                                         / np.maximum(sub_vi["Apparent_Resistivity_Ohm_m"].values[valid_geom], 1e-6))
                    if rel_diff > 0.05:
                        avisos.append(f"Divergência mediana de {rel_diff:.1%} entre ρa informado e K·V/I.")

        # 2. Validar número de registos (total e após QC)
        if len(curvas) > 500:
            return {"curvas": curvas, "inversao": pd.DataFrame(), "parcial": False,
                    "erro": f"Demasiados registos ({len(curvas)} > 500).", "avisos": avisos}
        ok = curvas[curvas["QC"] == "ok"]
        if len(ok) > 500:
            return {"curvas": curvas, "inversao": pd.DataFrame(), "parcial": False,
                    "erro": f"Demasiados registos após QC ({len(ok)} > 500).", "avisos": avisos}
        if len(ok) < 5:
            return {"curvas": curvas, "inversao": pd.DataFrame(), "parcial": False,
                    "erro": f"Registos insuficientes após QC ({len(ok)} < 5; não é possível inverter).",
                    "avisos": avisos}

        # 3. Inversão 1D
        G = ok.copy()
        G["SEV"] = sev_id
        G = G.rename(columns={
            "AB_2_m": "AB2", "MN_2_m": "MN2",
            "Apparent_Resistivity_Ohm_m": "rhoa",
        })
        G = G.groupby(["SEV", "AB2", "MN2"]).agg(
            rhoa=("rhoa", "median"), n=("rhoa", "size")
        ).reset_index()

        rng = np.random.default_rng(42)
        L = G["AB2"].values; a = G["MN2"].values; y = np.log(G["rhoa"].values); N = len(y)
        lv = sorted(np.unique(a)); n_lv = len(lv) - 1
        idx_lv = np.searchsorted(lv, a)
        best_bic, best_x, best_n, best_rms = np.inf, None, 3, 100.0

        for n_cam in (3, 4, 5):
            sols = []
            for _ in range(ns):
                p0 = np.concatenate([
                    rng.uniform(np.log(2), np.log(300), n_cam),
                    rng.uniform(np.log(1), np.log(150), n_cam - 1),
                    np.zeros(n_lv),
                ])
                lo = np.concatenate([np.full(n_cam, np.log(0.5)), np.full(n_cam - 1, np.log(0.5)), np.full(n_lv, -0.5)])
                hi = np.concatenate([np.full(n_cam, np.log(3000)), np.full(n_cam - 1, np.log(600)), np.full(n_lv, 0.5)])
                def _fun(p, full=False, _n=n_cam, _nlv=n_lv, _idx=idx_lv):
                    rho_v = np.exp(p[:_n]); h_v = np.exp(p[_n:2*_n-1])
                    sh = np.concatenate([[0], p[2*_n-1:2*_n-1+_nlv]])[_idx]
                    r = np.log(rhoa_schlumberger(L, a, rho_v, h_v)) + sh - y
                    return r if full else np.concatenate([r / 0.08, p[2*_n-1:] / 0.12])
                try:
                    r = least_squares(_fun, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0, max_nfev=300)
                    rms_v = float(np.sqrt(np.mean(_fun(r.x, True)**2)) * 100)
                    sols.append((rms_v, r.x))
                except Exception:
                    continue
            if not sols:
                continue
            sols.sort(key=lambda t: t[0])
            rms_best, x_best = sols[0]
            bic = N * np.log((rms_best / 100)**2) + (2 * n_cam - 1) * np.log(N)
            if bic < best_bic:
                best_bic, best_x, best_n, best_rms = bic, x_best, n_cam, rms_best

        if best_x is None:
            return {"curvas": curvas, "inversao": pd.DataFrame(), "parcial": False,
                    "erro": "Inversão não convergiu. Verifica os dados de campo.",
                    "avisos": avisos}

        rho_inv = np.exp(best_x[:best_n])
        h_inv = np.exp(best_x[best_n:2*best_n-1])
        res_dict = {"rho": rho_inv, "h": h_inv, "rms": round(best_rms, 1), "N": N}

        # 4. Converter para 5 camadas
        rows5 = _inversao_para_5camadas(res_dict)
        inv5 = pd.DataFrame(rows5)
        inv5.insert(0, "SEV_ID", sev_id)
        inv5.insert(1, "Origem", "real_inversao_dividida_em_5_camadas")

        avisos.append(
            "⚠️ SEV carregada com inversão preliminar, sem verdade de campo. "
            "Aumenta a base de dados e permite prever, mas **não retreina os modelos** "
            "(sem rótulos de furos não há aprendizagem supervisionada)."
        )

        return {
            "curvas": curvas,
            "inversao": inv5,
            "parcial": False,
            "rms": best_rms,
            "n_camadas": best_n,
            "n_registos": len(ok),
            "erro": None,
            "avisos": avisos,
        }

    except Exception as exc:
        return {
            "curvas": pd.DataFrame(), "inversao": pd.DataFrame(), "parcial": False,
            "erro": str(exc), "avisos": avisos,
        }


if __name__ == "__main__":
    principal(sys.argv[1], sys.argv[2], "--fig" in sys.argv)
