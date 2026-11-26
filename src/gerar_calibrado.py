#!/usr/bin/env python3
"""
gerar_calibrado.py — dados SIMULADOS CALIBRADOS com as SEVs reais de campo (v3)
Uso: python src/gerar_calibrado.py <raiz_do_projecto> [N_SEV=600]
Lê:  data/real/sev_reais_curvas.csv (registos com QC = ok)  +  data/_fonte_simulacao/parametros_simulacao.json (via gerar_dataset.py)
Cria: data/_fonte_simulacao/calibrado_curvas.csv, calibrado_auditoria.csv ; data/treino/treino_camadas_calibrado.csv, treino_sev_calibrado.csv

O que é "calibrado com o real" (e o que NÃO é):
  * GEOMETRIA: cada SEV simulada usa a geometria de abertura (AB/2, MN/2) de uma das 3 SEVs reais completas (com ~8 % de pontos perdidos).
  * RUÍDO: ruído gaussiano de 5 %, desvios estáticos por MN/2 (σ = 8 %; 25 % em MN/2 = 75 m, como nas reais), heterogeneidade lateral suave (12 %, imita efeitos 3D; as SEVs reais ajustam com RMS de 8–14 %), 5 % de pontos anómalos (×/÷ 2,5–5) tratados com o MESMO QC das SEVs reais.
  * INVERSÃO: LIVRE (sem usar a verdade): 3 ou 4 camadas por BIC, depois dividida em 5 como nas SEVs reais. Os rótulos da verdade são transferidos
    para as camadas invertidas por sobreposição de profundidades.
  * CENÁRIOS: a par dos 9 originais, 3 cenários "tipo real" (topo resistivo de 1–2,5 m, corpo de 35–85 m com 5–16 Ω·m, base de 2–4 Ω·m), com a
    ambiguidade argila / areia salobra / areia salgada deixada em aberto (sorteada), porque as 3 SEVs reais não a resolvem sem furos.
  * NÃO são dados reais, NÃO há rótulos de campo: as 3 SEVs reais continuam sem verdade e só servem de verificação de domínio.
"""
import sys, os, json, time
import numpy as np, pandas as pd
from scipy.optimize import least_squares
RAIZ = sys.argv[1] if len(sys.argv) > 1 else "."
NSEV = int(sys.argv[2]) if len(sys.argv) > 2 else 600
_argv = sys.argv; sys.argv = ["x", "10", "/tmp"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gerar_dataset as G
from ler_sev_reais import rhoa_schlumberger, controlo_qualidade
sys.argv = _argv
SEED = 42 + 3
G.rng = np.random.default_rng(SEED); rng = G.rng

# ---------------- geometrias reais
cr = pd.read_csv(f"{RAIZ}/data/real/sev_reais_curvas.csv"); cr = cr[(cr.QC == "ok") & cr.SEV_ID.isin(["SEV01", "SEV02", "SEV04"])]
GEOM = {s: g[["AB_2_m", "MN_2_m"]].drop_duplicates().sort_values(["AB_2_m", "MN_2_m"]).reset_index(drop=True) for s, g in cr.groupby("SEV_ID")}

# ---------------- cenários "tipo real"
def montar_real_like(nome, k):
    L = [("areia_seca", G.U(0.8, 2.5), {})]
    if nome == "tipo_real_arenoso_salobro":
        L += [("areia_agua_salobra", G.LU(35, 85), {}), (("argila" if rng.random() < 0.6 else "areia_agua_salgada"), G.LU(60, 270), {}), ("folhelho_gipsifero", G.LU(30, 150), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "tipo_real_argiloso":
        L += [("argila", G.LU(35, 85), {}), (("argila" if rng.random() < 0.5 else "areia_agua_salgada"), G.LU(60, 270), {}), ("folhelho_gipsifero", G.LU(30, 150), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "tipo_real_lente_fina":
        L = [("areia_seca", G.U(0.8, 1.6), {}), (("areia_agua_doce" if rng.random() < 0.6 else "areia_agua_salobra"), G.LU(1.5, 4), {}), ("areia_agua_salobra", G.LU(40, 85), {}),
             (("argila" if rng.random() < 0.5 else "areia_agua_salgada"), G.LU(60, 250), {}), ("folhelho_gipsifero", np.nan, {})]
    out = []
    for tipo, h, kw in L:
        d = G.camada(tipo, k, **kw); d["h"] = h; out.append(d)
    return out
REAL_LIKE = ["tipo_real_arenoso_salobro", "tipo_real_argiloso", "tipo_real_lente_fina"]
TIPO_REAL_LIKE = {"tipo_real_arenoso_salobro": "livre", "tipo_real_lente_fina": "livre"}

# ---------------- inversão livre
def inv_livre(L, a, y):
    lv = sorted(np.unique(a)); ns = len(lv) - 1; idx = np.searchsorted(lv, a); N = len(y); melhor = None
    for n in (3, 4):
        dmax = L.max() * 0.4 / 1.6
        edges = np.geomspace(1.0, dmax, n - 1)                          # topos das camadas 2..n (m)
        topos = np.concatenate([[0.0], edges]); bots = np.concatenate([edges, [dmax * 2]])
        mids = np.sqrt(np.maximum(topos, 0.5) * bots)
        o = np.argsort(L); rho_i = np.exp(np.interp(np.log(2.5 * mids), np.log(L[o]), y[o]))
        h_i = np.maximum(bots[:n - 1] - topos[:n - 1], 0.6)
        for s in range(6):
            jit = 0.0 if s == 0 else 0.35
            p0 = np.concatenate([np.log(rho_i) + rng.normal(0, jit, n), np.log(h_i) + rng.normal(0, jit, n - 1), np.zeros(ns)])
            lo = np.concatenate([np.full(n, np.log(0.5)), np.full(n - 1, np.log(0.5)), np.full(ns, -0.5)]); hi = np.concatenate([np.full(n, np.log(3000)), np.full(n - 1, np.log(600)), np.full(ns, 0.5)])
            def fun(p, full=False):
                rho = np.exp(p[:n]); h = np.exp(p[n:2 * n - 1]); sh = np.concatenate([[0], p[2 * n - 1:]])[idx]
                r = np.log(rhoa_schlumberger(L, a, rho, h)) + sh - y
                return r if full else np.concatenate([r / 0.08, p[2 * n - 1:] / 0.12])
            try: r = least_squares(fun, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), loss="soft_l1", f_scale=2.0, max_nfev=150)
            except Exception: continue
            rms = float(np.sqrt(np.mean(fun(r.x, True) ** 2)) * 100); bic = N * np.log((rms / 100) ** 2) + (2 * n - 1) * np.log(N)
            if melhor is None or bic < melhor[0]: melhor = (bic, rms, np.exp(r.x[:n]), np.exp(r.x[n:2 * n - 1]))
    return melhor[1], melhor[2], melhor[3]

def para_5(rho, h):
    rho, h = list(rho), list(h)
    while len(rho) < 5:
        k = int(np.argmax(h)); h[k] = h[k] / 2; h.insert(k + 1, h[k]); rho.insert(k + 1, rho[k])
    if rho[-1] > 2500: rho[-1] = 20.0
    return np.array(rho), np.array(h)

def transferir(cam_true, tops_t, tops_i, bots_i, best_k):
    """Para cada camada invertida, classe/SDT da camada verdadeira com maior sobreposição; candidata se sobrepõe >=50 % à melhor camada."""
    bots_t = np.concatenate([tops_t[1:], [tops_t[-1] + 400]]); out = []
    for ti, bi in zip(tops_i, bots_i):
        bi = bi if np.isfinite(bi) else ti + 60
        ov = np.array([max(0.0, min(bi, bt) - max(ti, tt)) for tt, bt in zip(tops_t, bots_t)]); k = int(np.argmax(ov))
        cand = int(best_k is not None and ov[best_k] >= 0.5 * (bi - ti))
        out.append((cam_true[k], cand))
    return out

def simular(args):
    global rng
    ids, seed = args; G.rng = np.random.default_rng(seed); rng = G.rng
    t0 = time.time(); cv_rows, cam_rows, res_rows, aud_rows = [], [], [], []
    ZW = {"lagoa": 0.40, "costa": 0.35, "interior": 0.25}; Z = G.P["zonas"]; cx, cy = Z["centro_lagoa_xy_m"]; R = Z["raio_lagoa_m"]
    for n in ids:
        sid = f"CAL{n:04d}"
        x = G.LU(*Z["x_costa_m"]); y_ = G.U(*Z["y_m"]); d_lagoa = max(0.0, float(np.hypot(x - cx, y_ - cy) - R)); d_costa = float(x)
        zona = "lagoa" if d_lagoa < 400 else ("costa" if d_costa < 700 else "interior")
        k = G.U(*G.P["agua"]["k_sdt_por_ec"])
        if rng.random() < 0.45: cen = REAL_LIKE[rng.integers(0, 3)]; cam = montar_real_like(cen, k)
        else:
            w = np.array([G.P["cenarios"][s][G.ZONAS.index(zona)] for s in G.SCEN]); cen = G.SCEN[rng.choice(len(G.SCEN), p=w / w.sum())]; cam = G.montar_cenario(cen, k)
        rho_t = np.array([c["rho"] for c in cam]); h_t = np.array([c["h"] for c in cam[:-1]]); tops_t = np.concatenate([[0.0], np.cumsum(h_t)])
        gs = list(GEOM)[rng.integers(0, len(GEOM))]; ge = GEOM[gs]; ge = ge[rng.random(len(ge)) > 0.08].reset_index(drop=True)
        L = ge.AB_2_m.values; a = ge.MN_2_m.values
        ra = rhoa_schlumberger(L, a, rho_t, h_t) * np.exp(rng.normal(0, 0.05, len(L)))
        for m in np.unique(a): ra[a == m] *= np.exp(rng.normal(0, 0.25 if m >= 75 else 0.08))
        lg = np.log10(L); ra *= np.exp(0.12 * sum(rng.normal() * np.sin(2 * np.pi * f * lg + rng.uniform(0, 6.28)) for f in (0.7, 1.3)))   # heterogeneidade lateral (efeitos 3D) correlacionada em AB/2
        out = rng.random(len(L)) < 0.05; ra[out] *= np.exp(rng.choice([-1, 1], out.sum()) * rng.uniform(np.log(2.5), np.log(5), out.sum()))
        Dq = pd.DataFrame({"SEV": "x", "AB2": L, "MN2": a, "rhoa": ra, "R": 1.0, "c6": 0.0}); qc = controlo_qualidade(Dq).flag.values       # mesmo QC das SEVs reais
        mk = qc == "ok"
        rms, rho_i, h_i = inv_livre(L[mk], a[mk], np.log(ra[mk])); rho5, h5 = para_5(rho_i, h_i)
        tops_i = np.concatenate([[0.0], np.cumsum(h5)]); bots_i = np.concatenate([np.cumsum(h5), [np.nan]])
        lab = G.rotular_sev(cam); kb = int(lab["best"]) - 1 if lab["has"] else None
        tr = transferir(cam, tops_t, tops_i, bots_i, kb)
        for i, (c, cand) in enumerate(tr):
            cam_rows.append(dict(SEV_ID=sid, Origem="simulado", Layer_Index=i + 1, True_Resistivity_Ohm_m=rho5[i], Layer_Top_Depth_m=tops_i[i], Layer_Bottom_Depth_m=bots_i[i],
                                 y_Layer_Class=c["classe"], y_Water_Class=(G.classe_agua(c["sdt"]) if np.isfinite(c["sdt"]) else "nao_aplicavel"), y_SDT_mg_L=c["sdt"], y_Is_Candidate=cand))
        for aa, mm, rr, q in zip(L, a, ra, qc): cv_rows.append((sid, "simulado", aa, mm, rr, 0.4 * aa, q))
        sat = ("areia_agua_doce", "areia_agua_salobra", "areia_agua_salgada", "calcario_saturado"); cls = [c["classe"] for c in cam]
        first = lambda cond: next((float(tops_t[j]) for j, c in enumerate(cls) if cond(c)), np.nan)
        tipo = (G.P["tipos_aquifero"]["mapa_cenario_para_tipo"].get(cen) or TIPO_REAL_LIKE.get(cen)) if lab["has"] else ("salino_costeiro" if "areia_agua_salgada" in cls else "sem_aquifero")
        if cen in ("cunha_salina", "sem_aquifero"): tipo = G.P["tipos_aquifero"]["mapa_cenario_para_tipo"][cen]
        if not lab["has"] and cen in ("tipo_real_argiloso",): tipo = "salino_costeiro" if "areia_agua_salgada" in cls else "sem_aquifero"
        base = float(tops_t[kb] + h_t[kb]) if (kb is not None and kb <= 3) else np.nan
        res_rows.append(dict(SEV_ID=sid, Origem="simulado", Zona=zona, x_rel_m=x, y_rel_m=y_, Dist_Costa_m=d_costa, Dist_Lagoa_m=d_lagoa, AB2_max_m=float(L.max()), Fit_RMS_Percent=rms,
                             y_Potencial=lab["pot"], y_Has_Aquifer=int(lab["has"]), y_Best_Layer_Index=lab["best"], y_Depth_To_Aquifer_Top_m=lab["top"], y_Water_Quality_Best=lab["qual"],
                             y_Aquifer_Type=tipo, y_Depth_Water_Table_m=first(lambda c: c in sat), y_Depth_Aquifer_Base_m=base, y_Depth_Clay_Top_m=first(lambda c: c == "argila"),
                             y_Depth_Substrate_Top_m=first(lambda c: c == "folhelho_gipsifero"), Fonte_Simulacao="v3_calibrada_real"))
        aud_rows.append(dict(SEV_ID=sid, Scenario=cen, Geometria_real=gs, k_SDT_EC=k, **{f"truth_rho_{i+1}": rho_t[i] for i in range(5)}, **{f"truth_h_{i+1}": h_t[i] for i in range(4)}))
    return cv_rows, cam_rows, res_rows, aud_rows

def main():
    """Modos: (sem argumento extra) tudo de seguida; 'parte k K' gera os ids k, k+K, ... e guarda em /tmp; 'final' junta as partes."""
    import pickle, glob
    t0 = time.time(); modo = sys.argv[3] if len(sys.argv) > 3 else "tudo"
    if modo == "parte":
        k, K = int(sys.argv[4]), int(sys.argv[5]); r = simular((list(range(k + 1, NSEV + 1, K)), SEED + 100 * k))
        pickle.dump(r, open(f"/tmp/cal_parte_{k}.pkl", "wb")); print("parte", k, "ok", f"{time.time()-t0:.0f}s"); return
    if modo == "final": partes = [pickle.load(open(f, "rb")) for f in sorted(glob.glob("/tmp/cal_parte_*.pkl"))]
    else: partes = [simular((list(range(1, NSEV + 1)), SEED))]
    cv_rows, cam_rows, res_rows, aud_rows = [sum((p[i] for p in partes), []) for i in range(4)]
    cv = pd.DataFrame(cv_rows, columns=["SEV_ID", "Origem", "AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m", "Estimated_Depth_m", "QC"]); cam = pd.DataFrame(cam_rows); res = pd.DataFrame(res_rows); aud = pd.DataFrame(aud_rows)
    d = f"{RAIZ}/data/_fonte_simulacao"; t = f"{RAIZ}/data/treino"; os.makedirs(d, exist_ok=True); os.makedirs(t, exist_ok=True)
    cv.round(4).to_csv(f"{d}/calibrado_curvas.csv", index=False); aud.round(4).to_csv(f"{d}/calibrado_auditoria.csv", index=False)
    tc, ts, fl = G.construir_features(cam, res.drop(columns=["Fonte_Simulacao"]), cv[cv.QC == "ok"].drop(columns=["QC"]))
    keep = ["SEV_ID", "Layer_Index"] + fl["camadas_base"] + fl["contexto"] + [c for c in tc.columns if c.startswith("y_")]
    tcs = tc[list(dict.fromkeys(keep))].copy(); tcs["Fonte_Simulacao"] = "v3_calibrada_real"; tcs.round(5).to_csv(f"{t}/treino_camadas_calibrado.csv", index=False)
    ts["Fonte_Simulacao"] = "v3_calibrada_real"; ts.round(5).to_csv(f"{t}/treino_sev_calibrado.csv", index=False)
    print("OK", len(cv), len(cam), len(res), f"{time.time()-t0:.0f}s")
if __name__ == "__main__": main()
