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
import sys, os, re, glob
import numpy as np, pandas as pd, empymod
from scipy.optimize import least_squares

_f = empymod.filters.key_201_2009(); _B, _J0 = _f.base, _f.j0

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

if __name__ == "__main__":
    principal(sys.argv[1], sys.argv[2], "--fig" in sys.argv)
