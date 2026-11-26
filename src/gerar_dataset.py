#!/usr/bin/env python3
"""
gerar_dataset.py  —  Gerador de dados SIMULADOS de SEV (Schlumberger) para Cabo Ledo, v2
==========================================================================================
O que faz (ver DICIONARIO_DADOS.md):
  1. Sorteia, para cada sondagem virtual, um cenário hidrogeológico de 5 camadas (parametros_simulacao.json).
  2. Calcula a resistividade de cada camada a partir da física (Lei de Archie + condução de argila),
     partindo de SDT (sólidos dissolvidos totais) -> condutividade da água -> resistividade da rocha.
  3. Modelação directa Schlumberger (Pekeris/Stefanescu + filtro de Hankel de Key 2009) -> curva de rho_a.
  4. Adiciona ruído de campo (3 %, saltos de MN, outliers).
  5. INVERTE a curva ruidosa (mínimos quadrados) -> modelo pós-inversão (True_Resistivity, Top, Bottom).
     É este modelo invertido (com os seus erros e equivalências) que o ML vê — NÃO a verdade.
  6. Os rótulos (y_*) vêm da VERDADE da simulação (litologia, SDT, espessura), nunca de limiares sobre as features.
Todos os dados produzidos são SIMULADOS (coluna Origem = 'simulado'). Semente fixa = 42.
"""
import json, sys, time
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import empymod

SEED = 42
MODO_EXTRAS = len(sys.argv) > 1 and sys.argv[1] == "extras"     # python gerar_dataset.py extras .  -> só GPS fictício e furos simulados
N_SEV = 1500 if MODO_EXTRAS else (int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
OUT = sys.argv[2] if len(sys.argv) > 2 else "."

# ------------------------------------------------------------------ parâmetros (editáveis) ----
P = {
 "versao": "2.0",
 "semente": SEED, "n_sev": N_SEV, "n_camadas": 5,
 "agua": {"k_sdt_por_ec": [0.55, 0.75],
          "classes_sdt_mg_L": {"doce": [0, 1000], "salobra": [1000, 10000], "salgada": [10000, 40000]},
          "nota": "rho_agua[ohm.m] = 10000 / EC[uS/cm];  EC = SDT / k ; k sorteado em [0.55, 0.75] (incerteza real)"},
 "archie": {"areia": {"phi": [0.25, 0.40], "m": [1.5, 2.0], "a": [0.6, 1.0], "frac_argila": [0.0, 0.20], "sigma_superficie_S_m_por_frac": 0.15},
            "calcario": {"phi": [0.12, 0.30], "m": [1.7, 2.3], "a": [1.0, 1.0]},
            "argila": {"sigma_argila_S_m": [0.04, 0.40], "phi": [0.35, 0.50], "m": 2.0, "sdt_poros_mg_L": [500, 30000]}},
 "secos_e_rocha": {"areia_seca_L1": {"mediana": 130, "sigma_ln": 0.7, "min": 20, "max": 1500},
                   "areia_seca_vadosa": {"mediana": 90, "sigma_ln": 0.6, "min": 15, "max": 800},
                   "folhelho_gipsifero": {"mediana": 14, "sigma_ln": 0.5, "min": 4, "max": 80}},
 "ruido": {"gauss_rel": 0.03, "salto_MN_rel": 0.02, "prob_outlier": 0.01, "outlier_rel": 0.15},
 "inversao": {"perturb_log_rho": 0.40, "perturb_log_h": 0.30, "sigma_dados": 0.03, "sigma_prior_log": 0.5, "nota": "modelo inicial = verdade perturbada; inversão MAP com prior log-normal (equivale a inversão guiada por informação geológica prévia / furos)"},
 "ab2": {"min_m": 1.5, "max_m_opcoes": [500, 750, 875], "pontos_por_decada": 9},
 "profundidade_estimada": "Estimated_Depth_m = 0.4 * AB/2  (regra AB/5)",
 "potencial": {"alto": "SDT<1000 e h>=15 m e topo<150 m", "medio": "(SDT<1000 e 6<=h<15) ou (1000<=SDT<3000 e h>=10) ou (SDT<1000 e h>=15 e topo>=150)",
               "baixo": "restante (inclui sem aquífero e SDT>=3000)",
               "camada_candidata": "areia_agua_doce | areia_agua_salobra | calcario_saturado com SDT<10000",
               "camada_melhor": "maximiza peso_qualidade*espessura; peso: SDT<1000 ->1.0 ; 1000-3000 ->0.5 ; 3000-10000 ->0.2"},
 "tipos_aquifero": {"aviso": "DEFINICAO DE TRABALHO a rever por hidrogeologo; deriva do cenario simulado (o modelo so reproduz esta logica)",
                    "mapa_cenario_para_tipo": {"lente_agua_doce": "livre", "aquifero_salobro": "livre", "aquifero_superficial": "livre",
                                               "sanduiche_doce_argila_salgada": "livre", "argila_superficial": "semiconfinado",
                                               "aquifero_confinado_profundo": "confinado", "calcario_aquifero": "calcario",
                                               "cunha_salina": "salino_costeiro", "sem_aquifero": "sem_aquifero"}},
 "profundidades_derivadas": {"nivel_freatico": "topo da zona saturada (1.a camada com agua). Igual ao nivel freatico em aquiferos livres; em confinados NAO e o nivel piezometrico, que o simulador nao modela. Nos dados simulados coincide com o topo do aquifero sempre que ha aquifero",
                             "base_aquifero": "topo + espessura da melhor camada produtiva (vazio se nao ha aquifero)",
                             "topo_argila": "topo da 1.a camada de argila (vazio se nao existe)",
                             "topo_substrato": "topo do folhelho gipsifero (vazio se nao existe)"},
 "gps_ficticio": {"aviso": "COORDENADAS FICTICIAS (aproximadas a Cabo Ledo). Nao usar para navegacao nem como localizacao real.",
                  "origem_lat_lon_x0_y0": [-9.6600, 13.2300], "x_para_leste_y_para_norte": True,
                  "P01_xy_m": [900, 500], "P02_xy_m": [900, -1000]},
 "zonas": {"regras": "dist_lagoa<400 -> lagoa ; senão dist_costa<700 -> costa ; senão interior",
           "centro_lagoa_xy_m": [900, 0], "raio_lagoa_m": 500,
           "x_costa_m": [50, 4000], "y_m": [-2800, 800]},
 "cenarios": {
   #                       lagoa  costa  interior
   "lente_agua_doce":       [0.08, 0.10, 0.26],
   "aquifero_salobro":      [0.16, 0.15, 0.10],
   "cunha_salina":          [0.24, 0.22, 0.03],
   "argila_superficial":    [0.12, 0.08, 0.12],
   "calcario_aquifero":     [0.05, 0.10, 0.16],
   "sem_aquifero":          [0.08, 0.08, 0.08],
   "sanduiche_doce_argila_salgada": [0.08, 0.08, 0.05],
   "aquifero_superficial":  [0.12, 0.12, 0.10],
   "aquifero_confinado_profundo": [0.07, 0.07, 0.10]},
}
SCEN = list(P["cenarios"].keys())
ZONAS = ["lagoa", "costa", "interior"]
CLASSES_CAMADA = ["areia_seca", "areia_agua_doce", "areia_agua_salobra", "areia_agua_salgada",
                  "calcario_saturado", "argila", "folhelho_gipsifero"]

rng = np.random.default_rng(SEED)
U = lambda a, b: rng.uniform(a, b)
LU = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
def LN(med, s, lo, hi): return float(np.clip(rng.lognormal(np.log(med), s), lo, hi))

# ------------------------------------------------------------------ física das rochas ----
def classe_agua(sdt):
    return "doce" if sdt < 1000 else ("salobra" if sdt < 10000 else "salgada")
def sigma_agua(sdt, k):  # S/m
    ec_uS = sdt / k
    return ec_uS * 1e-4            # 1 uS/cm = 1e-4 S/m
def rho_areia_sat(sdt, k):
    a_ = P["archie"]["areia"]
    phi, m, a, fc = U(*a_["phi"]), U(*a_["m"]), U(*a_["a"]), U(*a_["frac_argila"])
    sig = phi**m * sigma_agua(sdt, k) / a + a_["sigma_superficie_S_m_por_frac"] * fc
    return 1.0 / sig
def rho_calcario_sat(sdt, k):
    c = P["archie"]["calcario"]
    phi, m, a = U(*c["phi"]), U(*c["m"]), U(*c["a"])
    return a * (phi**-m) / sigma_agua(sdt, k)
def rho_argila(k):
    c = P["archie"]["argila"]
    sig = LU(*c["sigma_argila_S_m"]) + U(*c["phi"])**c["m"] * sigma_agua(LU(*c["sdt_poros_mg_L"]), k)
    return 1.0 / sig

def sdt_da_classe(cl):
    return {"doce": LU(150, 1000), "salobra": LU(1000, 9500), "salgada": LU(10000, 38000)}[cl]

def camada(tipo, k, sdt=None, vadosa=False):
    """devolve dict(classe, rho, sdt)"""
    if tipo == "areia_seca":
        c = P["secos_e_rocha"]["areia_seca_vadosa" if vadosa else "areia_seca_L1"]
        return dict(classe="areia_seca", rho=LN(c["mediana"], c["sigma_ln"], c["min"], c["max"]), sdt=np.nan)
    if tipo == "folhelho_gipsifero":
        c = P["secos_e_rocha"]["folhelho_gipsifero"]
        return dict(classe=tipo, rho=LN(c["mediana"], c["sigma_ln"], c["min"], c["max"]), sdt=np.nan)
    if tipo == "argila":
        return dict(classe="argila", rho=float(np.clip(rho_argila(k), 1.0, 60.0)), sdt=np.nan)
    if tipo.startswith("areia_agua_"):
        cl = tipo.split("_")[-1] if sdt is None else classe_agua(sdt)
        sdt = sdt_da_classe(cl) if sdt is None else sdt
        return dict(classe=f"areia_agua_{classe_agua(sdt)}", rho=float(np.clip(rho_areia_sat(sdt, k), 0.5, 600)), sdt=sdt)
    if tipo == "calcario_saturado":
        cl = classe_agua(sdt) if sdt is not None else None
        sdt = sdt if sdt is not None else sdt_da_classe(cl)
        return dict(classe="calcario_saturado", rho=float(np.clip(rho_calcario_sat(sdt, k), 3, 2500)), sdt=sdt)
    raise ValueError(tipo)

def escolher(opcoes, probs):
    return opcoes[rng.choice(len(opcoes), p=np.array(probs) / np.sum(probs))]

def montar_cenario(nome, k):
    """5 camadas: (tipo, h, kwargs). Última camada h=nan (semi-espaço)."""
    h1 = U(1, 5)
    L = [("areia_seca", h1, {})]
    if nome == "lente_agua_doce":
        L += [("areia_seca", LU(2, 25), {"vadosa": True}), ("areia_agua_doce", LU(8, 60), {}), ("argila", LU(40, 160), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "aquifero_salobro":
        L += [("areia_seca", LU(2, 25), {"vadosa": True}), ("areia_agua_salobra", LU(8, 60), {}), ("argila", LU(40, 160), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "cunha_salina":
        L += [("areia_seca", LU(2, 25), {"vadosa": True}), ("areia_agua_salgada", LU(8, 50), {})]
        if rng.random() < 0.6: L += [("argila", LU(40, 160), {}), ("folhelho_gipsifero", np.nan, {})]
        else:                  L += [("areia_agua_salgada", LU(30, 120), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "argila_superficial":
        cl = escolher(["doce", "salobra", "salgada"], [0.35, 0.45, 0.20])
        L += [("argila", LU(4, 35), {}), (f"areia_agua_{cl}", LU(6, 40), {}), ("argila", LU(40, 150), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "calcario_aquifero":
        cl = escolher(["doce", "salobra", "salgada"], [0.40, 0.50, 0.10])
        L += [("areia_seca", LU(2, 25), {"vadosa": True}), ("calcario_saturado", LU(8, 45), {"sdt": sdt_da_classe(cl)})]
        L += [("argila", LU(30, 140), {}), ("folhelho_gipsifero", np.nan, {})] if rng.random() < 0.5 else [("folhelho_gipsifero", LU(40, 140), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "sem_aquifero":
        L += [("areia_seca", LU(15, 70), {"vadosa": True}), ("argila", LU(10, 60), {}),
              ("argila" if rng.random() < 0.5 else "folhelho_gipsifero", LU(30, 120), {}), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "aquifero_superficial":
        L = [("areia_seca", U(1, 4), {}), (f"areia_agua_{escolher(['doce','salobra'], [0.5, 0.5])}", LU(5, 40), {}), ("argila", LU(10, 80), {})]
        L += [("folhelho_gipsifero", LU(30, 120), {})] if rng.random() < 0.5 else [("areia_agua_salgada", LU(20, 80), {})]
        L += [("folhelho_gipsifero", np.nan, {})]
    elif nome == "aquifero_confinado_profundo":
        t4 = escolher(["areia_agua_doce", "areia_agua_salobra", "calcario_saturado"], [0.45, 0.35, 0.20])
        kw4 = {"sdt": sdt_da_classe(escolher(["doce", "salobra"], [0.6, 0.4]))} if t4 == "calcario_saturado" else {}
        L += [("areia_seca", LU(5, 40), {"vadosa": True}), ("argila", LU(10, 50), {}), (t4, LU(10, 60), kw4), ("folhelho_gipsifero", np.nan, {})]
    elif nome == "sanduiche_doce_argila_salgada":
        L += [("areia_seca", LU(2, 25), {"vadosa": True}), ("areia_agua_doce", LU(8, 55), {}), ("argila", LU(10, 50), {}), ("areia_agua_salgada", np.nan, {})]
    out = []
    for tipo, h, kw in L:
        d = camada(tipo, k, **kw); d["h"] = h; out.append(d)
    return out

# ------------------------------------------------------------------ rótulos a partir da verdade ----
def qualidade_peso(sdt): return 1.0 if sdt < 1000 else (0.5 if sdt < 3000 else 0.2)
def rotular_sev(cam):
    tops = np.concatenate([[0.0], np.cumsum([c["h"] for c in cam[:-1]])])
    cand = [(i, c) for i, c in enumerate(cam) if c["classe"] in ("areia_agua_doce", "areia_agua_salobra", "calcario_saturado") and c["sdt"] < 10000]
    if not cand:
        return dict(has=False, best=np.nan, top=np.nan, pot="baixo", qual="sem_aquifero")
    # camada semi-infinita não tem h: usa 50 m nominais (nunca é candidata nos cenários actuais)
    sc = [(qualidade_peso(c["sdt"]) * (c["h"] if np.isfinite(c["h"]) else 50.0), i) for i, c in cand]
    _, ib = max(sc); c = cam[ib]; h, sdt, top = c["h"], c["sdt"], tops[ib]
    if sdt < 1000 and h >= 15 and top < 150: pot = "alto"
    elif (sdt < 1000 and 6 <= h < 15) or (1000 <= sdt < 3000 and h >= 10) or (sdt < 1000 and h >= 15 and top >= 150): pot = "medio"
    else: pot = "baixo"
    return dict(has=True, best=ib + 1, top=float(top), pot=pot, qual=classe_agua(sdt))

# ------------------------------------------------------------------ modelação directa e inversão ----
_f = empymod.filters.key_201_2009(); _b, _j1 = _f.base, _f.j1
def rho_a(s, rho, h):
    s = np.atleast_1d(s)[:, None]; lam = _b[None, :] / s
    T = np.full(lam.shape, float(rho[-1]))
    for i in range(len(rho) - 2, -1, -1):
        th = np.tanh(lam * h[i]); T = (T + rho[i] * th) / (1 + T * th / rho[i])
    return (T * _b[None, :] * _j1[None, :]).sum(1)

def mn2_de(s):
    return np.select([s < 10, s < 40, s < 100, s < 300], [0.5, 2.0, 5.0, 15.0], 50.0)

def invert(s, rho_obs, rho0, h0):
    """Inversão MAP: ajuste dos dados (sigma 3 %) + prior log-normal à volta do modelo inicial (informação geológica prévia)."""
    n = len(rho0); sd, sp = P["inversao"]["sigma_dados"], P["inversao"]["sigma_prior_log"]
    p0 = np.concatenate([np.log(rho0), np.log(h0)])
    def res(p):
        d = (np.log(rho_a(s, np.exp(p[:n]), np.exp(p[n:]))) - np.log(rho_obs)) / sd
        return np.concatenate([d, (p - p0) / sp])
    lo = np.concatenate([np.full(n, np.log(0.5)), np.full(n - 1, np.log(0.5))])
    hi = np.concatenate([np.full(n, np.log(6000.)), np.full(n - 1, np.log(500.))])
    r = least_squares(res, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), loss="soft_l1", f_scale=3.0, max_nfev=150)
    rms = float(np.sqrt(np.mean((r.fun[:len(s)] * sd) ** 2)) * 100)
    return np.exp(r.x[:n]), np.exp(r.x[n:]), rms

# ------------------------------------------------------------------ geração ----
def gerar():
    Z = P["zonas"]; cx, cy = Z["centro_lagoa_xy_m"]; R = Z["raio_lagoa_m"]
    curvas, camadas, resumo, audit = [], [], [], []
    t0 = time.time()
    for n in range(1, N_SEV + 1):
        sid = f"SIM{n:04d}"
        x = LU(*Z["x_costa_m"]); y = U(*Z["y_m"])
        d_lagoa = max(0.0, float(np.hypot(x - cx, y - cy) - R)); d_costa = float(x)
        zona = "lagoa" if d_lagoa < 400 else ("costa" if d_costa < 700 else "interior")
        w = np.array([P["cenarios"][s][ZONAS.index(zona)] for s in SCEN]); cen = SCEN[rng.choice(len(SCEN), p=w / w.sum())]
        k = U(*P["agua"]["k_sdt_por_ec"])
        cam = montar_cenario(cen, k)
        rho_t = np.array([c["rho"] for c in cam]); h_t = np.array([c["h"] for c in cam[:-1]])
        # curva
        smax = rng.choice(P["ab2"]["max_m_opcoes"]); npts = int(round(P["ab2"]["pontos_por_decada"] * np.log10(smax / 1.5))) + 1
        s = np.geomspace(1.5, smax, npts); mn2 = mn2_de(s)
        ra = rho_a(s, rho_t, h_t)
        N_ = P["ruido"]
        ra = ra * np.exp(rng.normal(0, N_["gauss_rel"], npts))
        for v in np.unique(mn2): ra[mn2 == v] *= 1 + rng.normal(0, N_["salto_MN_rel"])
        out = rng.random(npts) < N_["prob_outlier"]; ra[out] *= 1 + rng.choice([-1, 1], out.sum()) * N_["outlier_rel"]
        # inversão guiada
        rho0 = rho_t * np.exp(rng.normal(0, P["inversao"]["perturb_log_rho"], 5))
        h0 = h_t * np.exp(rng.normal(0, P["inversao"]["perturb_log_h"], 4))
        rho_i, h_i, rms = invert(s, ra, rho0, h0)
        tops = np.concatenate([[0.0], np.cumsum(h_i)]); bots = np.concatenate([np.cumsum(h_i), [np.nan]])
        lab = rotular_sev(cam)
        for a, m_, r_ in zip(s, mn2, ra):
            curvas.append((sid, "simulado", a, m_, r_, 0.4 * a))
        for i, c in enumerate(cam):
            camadas.append(dict(SEV_ID=sid, Origem="simulado", Layer_Index=i + 1, True_Resistivity_Ohm_m=rho_i[i],
                                Layer_Top_Depth_m=tops[i], Layer_Bottom_Depth_m=bots[i],
                                y_Layer_Class=c["classe"], y_Water_Class=(classe_agua(c["sdt"]) if np.isfinite(c["sdt"]) else "nao_aplicavel"),
                                y_SDT_mg_L=c["sdt"], y_Is_Candidate=int(lab["has"] and (i + 1) == lab["best"])))
        resumo.append(dict(SEV_ID=sid, Origem="simulado", Zona=zona, x_rel_m=x, y_rel_m=y, Dist_Costa_m=d_costa, Dist_Lagoa_m=d_lagoa,
                           AB2_max_m=float(smax), Fit_RMS_Percent=rms, y_Potencial=lab["pot"], y_Has_Aquifer=int(lab["has"]),
                           y_Best_Layer_Index=lab["best"], y_Depth_To_Aquifer_Top_m=lab["top"], y_Water_Quality_Best=lab["qual"]))
        audit.append(dict(SEV_ID=sid, Scenario=cen, k_SDT_EC=k, **{f"truth_rho_{i+1}": rho_t[i] for i in range(5)},
                          **{f"truth_h_{i+1}": h_t[i] for i in range(4)}))
        if n % 250 == 0: print(f"  {n}/{N_SEV}  ({time.time()-t0:.0f}s)", flush=True)
    cv = pd.DataFrame(curvas, columns=["SEV_ID", "Origem", "AB_2_m", "MN_2_m", "Apparent_Resistivity_Ohm_m", "Estimated_Depth_m"])
    return cv, pd.DataFrame(camadas), pd.DataFrame(resumo), pd.DataFrame(audit)

# ------------------------------------------------------------------ engenharia de atributos ----
def construir_features(cam, res, cv):
    """Devolve (treino_camadas, treino_sev, listas de variáveis)."""
    cam = cam.sort_values(["SEV_ID", "Layer_Index"]).reset_index(drop=True)
    g = cam.groupby("SEV_ID", sort=False)
    cam["log10_Resistivity"] = np.log10(cam["True_Resistivity_Ohm_m"])
    cam["Layer_Thickness_m"] = cam["Layer_Bottom_Depth_m"] - cam["Layer_Top_Depth_m"]
    cam["Is_Substrate"] = cam["Layer_Bottom_Depth_m"].isna().astype(int)
    h_eff = cam["Layer_Thickness_m"].fillna(0.0)
    cam["Longitudinal_Conductance_S"] = h_eff / cam["True_Resistivity_Ohm_m"]
    cam["Transverse_Resistance_Ohm_m2"] = h_eff * cam["True_Resistivity_Ohm_m"]
    cam["Layer_Mid_Depth_m"] = cam["Layer_Top_Depth_m"] + h_eff / 2
    prev_lr, next_lr = g["log10_Resistivity"].shift(1), g["log10_Resistivity"].shift(-1)
    prev_rho, next_rho = g["True_Resistivity_Ohm_m"].shift(1), g["True_Resistivity_Ohm_m"].shift(-1)
    prev_z, next_z = g["Layer_Mid_Depth_m"].shift(1), g["Layer_Mid_Depth_m"].shift(-1)
    cam["Log_Contrast_Above"] = (cam["log10_Resistivity"] - prev_lr).fillna(0.0)
    cam["Log_Contrast_Below"] = (next_lr - cam["log10_Resistivity"]).fillna(0.0)
    cam["Resistivity_Gradient_Above"] = ((cam["True_Resistivity_Ohm_m"] - prev_rho) / (cam["Layer_Mid_Depth_m"] - prev_z)).fillna(0.0)
    zn = (next_z - cam["Layer_Mid_Depth_m"])
    cam["Resistivity_Gradient_Below"] = ((next_rho - cam["True_Resistivity_Ohm_m"]) / zn).fillna(0.0)
    cam["Rho_Rank_In_Profile"] = g["True_Resistivity_Ohm_m"].rank(method="first")
    cam["Rho_Rel_To_Profile_Median"] = cam["log10_Resistivity"] - g["log10_Resistivity"].transform("median")
    cam["Cumulative_S_Above"] = g["Longitudinal_Conductance_S"].cumsum() - cam["Longitudinal_Conductance_S"]
    cam = cam.merge(res[["SEV_ID", "Dist_Costa_m", "Dist_Lagoa_m", "Fit_RMS_Percent"]], on="SEV_ID", how="left")
    f_cam_base = ["Layer_Index", "log10_Resistivity", "Layer_Top_Depth_m", "Layer_Thickness_m", "Is_Substrate",
                  "Longitudinal_Conductance_S", "Transverse_Resistance_Ohm_m2", "Resistivity_Gradient_Above", "Resistivity_Gradient_Below",
                  "Log_Contrast_Above", "Log_Contrast_Below", "Rho_Rank_In_Profile", "Rho_Rel_To_Profile_Median", "Cumulative_S_Above", "Fit_RMS_Percent"]
    f_ctx = ["Dist_Costa_m", "Dist_Lagoa_m"]
    # nível SEV
    w = cam.pivot(index="SEV_ID", columns="Layer_Index", values=["True_Resistivity_Ohm_m", "Layer_Thickness_m", "Layer_Bottom_Depth_m"])
    S = pd.DataFrame(index=w.index)
    for i in range(1, 6): S[f"log10_rho_{i}"] = np.log10(w[("True_Resistivity_Ohm_m", i)])
    for i in range(1, 5): S[f"h_{i}"] = w[("Layer_Thickness_m", i)]
    for i in range(1, 5): S[f"base_{i}"] = w[("Layer_Bottom_Depth_m", i)]
    rho = np.column_stack([w[("True_Resistivity_Ohm_m", i)] for i in range(1, 6)]); h = np.column_stack([w[("Layer_Thickness_m", i)] for i in range(1, 5)])
    S["S_total_S"] = (h / rho[:, :4]).sum(1); S["T_total_Ohm_m2"] = (h * rho[:, :4]).sum(1); H = h.sum(1)
    S["log10_rho_L"] = np.log10(H / S["S_total_S"]); S["log10_rho_T"] = np.log10(S["T_total_Ohm_m2"] / H)
    S["Anisotropy_lambda"] = np.sqrt((S["T_total_Ohm_m2"] / H) / (H / S["S_total_S"]))
    S["Idx_Min_Rho"] = rho.argmin(1) + 1; S["Idx_Max_Rho"] = rho.argmax(1) + 1
    S["log10_rho_min"] = np.log10(rho.min(1)); S["log10_rho_max"] = np.log10(rho.max(1))
    sg = np.sign(np.diff(np.log10(rho), axis=1))
    S["Curve_Type_Code"] = [int("".join("1" if v > 0 else "0" for v in r), 2) for r in sg]  # 4 transições -> 0..15
    # atributos da curva bruta
    cc = cv.sort_values(["SEV_ID", "AB_2_m"]).groupby("SEV_ID", sort=False)
    S["log10_rhoa_min"] = cc["Apparent_Resistivity_Ohm_m"].apply(lambda v: np.log10(v.min()))
    S["log10_rhoa_max"] = cc["Apparent_Resistivity_Ohm_m"].apply(lambda v: np.log10(v.max()))
    S["log10_rhoa_last"] = cc["Apparent_Resistivity_Ohm_m"].apply(lambda v: np.log10(v.iloc[-1]))
    S["Slope_Tail_rhoa"] = cc.apply(lambda d: np.polyfit(np.log10(d["AB_2_m"].iloc[-5:]), np.log10(d["Apparent_Resistivity_Ohm_m"].iloc[-5:]), 1)[0])
    S = S.reset_index().merge(res, on="SEV_ID", how="left")
    f_sev_base = [c for c in S.columns if c not in res.columns and c != "SEV_ID"] + ["Fit_RMS_Percent"]
    return cam, S, dict(camadas_base=f_cam_base, contexto=f_ctx, sev_base=f_sev_base)

# ------------------------------------------------------------------ extras: GPS fictício e furos simulados ----
def _lat_lon(x, y):
    lat0, lon0 = P["gps_ficticio"]["origem_lat_lon_x0_y0"]
    return lat0 + np.asarray(y) / 110574.0, lon0 + np.asarray(x) / (111320.0 * np.cos(np.radians(lat0)))

def gerar_extras(out):
    """Gera (sem tocar nos dados de treino): gps_ficticio.csv e furos_simulados.csv. Semente própria (SEED+1)."""
    r = np.random.default_rng(SEED + 1)
    d = f"{out}/data/_fonte_simulacao"
    res = pd.read_csv(f"{d}/sev_resumo.csv"); cam = pd.read_csv(f"{d}/sev_camadas.csv"); aud = pd.read_csv(f"{d}/sev_auditoria_simulacao.csv")
    # --- GPS fictício: das coordenadas relativas (x = distância à costa para leste, y = norte) + 4 SEVs reais em P01/P02
    lat, lon = _lat_lon(res.x_rel_m, res.y_rel_m)
    gps = pd.DataFrame({"SEV_ID": res.SEV_ID, "Latitude": lat.round(6), "Longitude": lon.round(6), "Origem_GPS": "ficticio_aleatorio"})
    g = P["gps_ficticio"]; reais = []
    for sid, ponto in [("REAL_SEV1", "P01_xy_m"), ("REAL_SEV2", "P01_xy_m"), ("REAL_SEV3", "P02_xy_m"), ("REAL_SEV4", "P02_xy_m")]:
        la, lo = _lat_lon(g[ponto][0], g[ponto][1]); reais.append((sid, round(float(la), 6), round(float(lo), 6), "ficticio_placeholder_substituir_por_GPS_real"))
    gps = pd.concat([gps, pd.DataFrame(reais, columns=gps.columns)], ignore_index=True)
    gps.to_csv(f"{d}/gps_ficticio.csv", index=False)
    # --- Furos simulados (40): perto de SEVs simuladas, com variação lateral e erro de medição independentes da inversão
    ncls = {"alto": 12, "medio": 12, "baixo": 16}
    escolhidas = pd.concat([res[res.y_Potencial == c].sample(n, random_state=SEED + 1) for c, n in ncls.items()]).sample(frac=1, random_state=SEED + 1)
    linhas = []
    for i, (_, s) in enumerate(escolhidas.iterrows(), 1):
        sid = s.SEV_ID; c = cam[cam.SEV_ID == sid].sort_values("Layer_Index"); a = aud[aud.SEV_ID == sid].iloc[0]
        h_t = np.array([a[f"truth_h_{k}"] for k in range(1, 5)]); tops = np.concatenate([[0.0], np.cumsum(h_t)]); cls = c.y_Layer_Class.tolist()
        sat = [k for k, v in enumerate(cls) if v in ("areia_agua_doce", "areia_agua_salobra", "areia_agua_salgada", "calcario_saturado")]
        best = c.index[c.y_Is_Candidate == 1].tolist()
        kb = int(c.loc[best[0], "Layer_Index"]) - 1 if best else None
        kw = kb if kb is not None else (sat[0] if sat else None)            # camada de onde vem a água amostrada
        fl = float(np.exp(r.normal(0, 0.12))); err = r.normal(0, 0.7)
        ne = float(max(0.3, tops[sat[0]] * fl + err)) if sat else np.nan
        if kb is not None:
            topo = float(max(1.0, tops[kb] * fl + err)); esp = float(max(1.0, h_t[kb] * np.exp(r.normal(0, 0.15)))); pt = topo + esp * r.uniform(0.6, 1.0) + r.uniform(2, 8)
            q = {"alto": (8, 0.5, 3, 25), "medio": (2.5, 0.5, 0.8, 6), "baixo": (0.6, 0.6, 0.1, 2)}[s.y_Potencial]
            caudal = float(np.clip(np.exp(r.normal(np.log(q[0]), q[1])), q[2], q[3]))
        else:
            topo = esp = np.nan; pt = float(r.uniform(30, 80)); caudal = 0.0 if kw is None else float(np.clip(np.exp(r.normal(np.log(0.3), 0.6)), 0.05, 1.0))
        sdt = float(c.loc[c.Layer_Index == kw + 1, "y_SDT_mg_L"].iloc[0] * np.exp(r.normal(0, 0.12))) if kw is not None else np.nan
        ce = sdt / r.uniform(*P["agua"]["k_sdt_por_ec"]) if np.isfinite(sdt) else np.nan
        log = []
        for k in range(5):
            if tops[k] >= pt: break
            base = min(pt, tops[k + 1]) if k < 4 else pt
            log.append(f"{tops[k]:.0f}-{base:.0f} m {cls[k]}")
        dist = float(r.uniform(20, 300)); ang = float(r.uniform(0, 2 * np.pi))
        la, lo = _lat_lon(s.x_rel_m + dist * np.cos(ang), s.y_rel_m + dist * np.sin(ang))
        linhas.append(dict(Furo_ID=f"FS{i:02d}", Latitude=round(float(la), 6), Longitude=round(float(lo), 6), Data_Perfuracao="",
                           Profundidade_Total_m=round(pt, 1), Nivel_Estatico_m=round(ne, 1) if np.isfinite(ne) else "",
                           Profundidade_Topo_Aquifero_m=round(topo, 1) if np.isfinite(topo) else "", Espessura_Aquifero_m=round(esp, 1) if np.isfinite(esp) else "",
                           Caudal_m3_h=round(caudal, 2), SDT_mg_L=round(sdt) if np.isfinite(sdt) else "", Condutividade_uS_cm=round(ce) if np.isfinite(ce) else "",
                           Litologia_do_log="; ".join(log), SEV_mais_proximo=sid, Distancia_ao_SEV_m=round(dist),
                           Observacoes="SIMULADO: nao e um furo real; serve so para testar o pipeline de validacao", Origem="simulado"))
    pd.DataFrame(linhas).to_csv(f"{d}/furos_simulados.csv", index=False)
    pj = f"{d}/parametros_simulacao.json"; J = json.load(open(pj)); J["gps_ficticio"] = P["gps_ficticio"]; json.dump(J, open(pj, "w"), ensure_ascii=False, indent=2)
    print("extras OK:", len(gps), "pontos GPS;", len(linhas), "furos simulados")

def acrescentar_alvos(out):
    """Acrescenta alvos (y_*) a sev_resumo.csv e treino_sev.csv: tipo de aquifero e profundidades geologica/hidrogeologica. Nao altera variaveis de entrada."""
    d = f"{out}/data/_fonte_simulacao"; t = f"{out}/data/treino"
    res = pd.read_csv(f"{d}/sev_resumo.csv"); cam = pd.read_csv(f"{d}/sev_camadas.csv"); aud = pd.read_csv(f"{d}/sev_auditoria_simulacao.csv")
    novos = [c for c in res.columns if c in ("y_Aquifer_Type", "y_Depth_Water_Table_m", "y_Depth_Aquifer_Base_m", "y_Depth_Clay_Top_m", "y_Depth_Substrate_Top_m")]
    res = res.drop(columns=novos)
    mapa = P["tipos_aquifero"]["mapa_cenario_para_tipo"]; sat = ("areia_agua_doce", "areia_agua_salobra", "areia_agua_salgada", "calcario_saturado")
    cls_por_sev = {k: g.sort_values("Layer_Index").y_Layer_Class.tolist() for k, g in cam.groupby("SEV_ID")}
    linhas = []
    for _, a in aud.iterrows():
        sid = a.SEV_ID; cls = cls_por_sev[sid]; h = np.array([a[f"truth_h_{k}"] for k in range(1, 5)]); tops = np.concatenate([[0.0], np.cumsum(h)])
        first = lambda cond: next((float(tops[k]) for k, c in enumerate(cls) if cond(c)), np.nan)
        kb = res.loc[res.SEV_ID == sid, "y_Best_Layer_Index"].iloc[0]
        base = float(tops[int(kb) - 1] + h[int(kb) - 1]) if np.isfinite(kb) and int(kb) <= 4 else np.nan
        linhas.append(dict(SEV_ID=sid, y_Aquifer_Type=mapa[a.Scenario], y_Depth_Water_Table_m=first(lambda c: c in sat), y_Depth_Aquifer_Base_m=base,
                           y_Depth_Clay_Top_m=first(lambda c: c == "argila"), y_Depth_Substrate_Top_m=first(lambda c: c == "folhelho_gipsifero")))
    A = pd.DataFrame(linhas).round(3)
    res = res.merge(A, on="SEV_ID", how="left"); res.round(4).to_csv(f"{d}/sev_resumo.csv", index=False)
    ts = pd.read_csv(f"{t}/treino_sev.csv").drop(columns=[c for c in A.columns if c != "SEV_ID" and c in pd.read_csv(f"{t}/treino_sev.csv").columns])
    ts = ts.merge(A, on="SEV_ID", how="left"); ts.round(5).to_csv(f"{t}/treino_sev.csv", index=False)
    vj = f"{t}/variaveis.json"; V = json.load(open(vj))
    V["alvos_sev"] = list(dict.fromkeys(V["alvos_sev"] + ["y_Aquifer_Type", "y_Depth_Water_Table_m", "y_Depth_Aquifer_Base_m", "y_Depth_Clay_Top_m", "y_Depth_Substrate_Top_m"]))
    json.dump(V, open(vj, "w"), ensure_ascii=False, indent=2)
    pj = f"{d}/parametros_simulacao.json"; J = json.load(open(pj)); J["tipos_aquifero"] = P["tipos_aquifero"]; J["profundidades_derivadas"] = P["profundidades_derivadas"]; json.dump(J, open(pj, "w"), ensure_ascii=False, indent=2)
    print("alvos extra OK:", A.y_Aquifer_Type.value_counts().to_dict())

if __name__ == "__main__":
    import os
    if MODO_EXTRAS:
        gerar_extras(OUT); acrescentar_alvos(OUT); sys.exit(0)
    os.makedirs(f"{OUT}/data/_fonte_simulacao", exist_ok=True); os.makedirs(f"{OUT}/data/treino", exist_ok=True)
    cv, cam, res, aud = gerar()
    cv.round(4).to_csv(f"{OUT}/data/_fonte_simulacao/sev_curvas.csv", index=False)
    cam.round(4).to_csv(f"{OUT}/data/_fonte_simulacao/sev_camadas.csv", index=False)
    res.round(4).to_csv(f"{OUT}/data/_fonte_simulacao/sev_resumo.csv", index=False)
    aud.round(4).to_csv(f"{OUT}/data/_fonte_simulacao/sev_auditoria_simulacao.csv", index=False)
    json.dump(P, open(f"{OUT}/data/_fonte_simulacao/parametros_simulacao.json", "w"), ensure_ascii=False, indent=2)
    tc, ts, fl = construir_features(cam, res, cv)
    keep_c = ["SEV_ID", "Layer_Index"] + fl["camadas_base"] + fl["contexto"] + [c for c in tc.columns if c.startswith("y_")]
    tc[list(dict.fromkeys(keep_c))].round(5).to_csv(f"{OUT}/data/treino/treino_camadas.csv", index=False)
    ts.round(5).to_csv(f"{OUT}/data/treino/treino_sev.csv", index=False)
    fl["classes_camada"] = CLASSES_CAMADA
    fl["alvos_camada"] = ["y_Layer_Class", "y_Water_Class", "y_SDT_mg_L", "y_Is_Candidate"]
    fl["alvos_sev"] = ["y_Potencial", "y_Has_Aquifer", "y_Best_Layer_Index", "y_Depth_To_Aquifer_Top_m", "y_Water_Quality_Best"]
    json.dump(fl, open(f"{OUT}/data/treino/variaveis.json", "w"), ensure_ascii=False, indent=2)
    print("OK", len(cv), len(cam), len(res))
    gerar_extras(OUT); acrescentar_alvos(OUT)
