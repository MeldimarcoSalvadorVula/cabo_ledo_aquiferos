"""Baseline de referência (planeamento). O agente deve reproduzir/melhorar isto em src/ com os mesmos protocolos."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
fl = json.load(open("data/treino/variaveis.json"))
C = pd.read_csv("data/treino/treino_camadas.csv"); S = pd.read_csv("data/treino/treino_sev.csv")
A = pd.read_csv("data/_fonte_simulacao/sev_auditoria_simulacao.csv")[["SEV_ID","Scenario"]]
ids = S.SEV_ID.values
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_i, te_i = next(gss.split(ids, groups=ids)); tr_ids, te_ids = set(ids[tr_i]), set(ids[te_i])
out = {}
ORD = pd.Series({"baixo": 0, "medio": 1, "alto": 2})  # ordem real das classes (LabelEncoder ordena alfabeticamente!)
def models(kind):
    if kind == "rf": return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1, class_weight="balanced")
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)
# ---------------- Tarefa 1: classe da camada
for ctx in [False, True]:
    feats = fl["camadas_base"] + (fl["contexto"] if ctx else [])
    le = LabelEncoder().fit(C.y_Layer_Class)
    tr, te = C[C.SEV_ID.isin(tr_ids)], C[C.SEV_ID.isin(te_ids)]
    for kind in ["rf", "xgb"]:
        m = models(kind).fit(tr[feats], le.transform(tr.y_Layer_Class)); p = m.predict(te[feats]); y = le.transform(te.y_Layer_Class)
        cm = pd.DataFrame(confusion_matrix(y, p), index=le.classes_, columns=le.classes_)
        out[f"T1_{kind}_ctx{int(ctx)}"] = dict(acc=accuracy_score(y, p), f1m=f1_score(y, p, average="macro"), kappa=cohen_kappa_score(y, p))
        if kind == "xgb":
            ia, isl = list(le.classes_).index("argila"), list(le.classes_).index("areia_agua_salgada")
            r_arg = cm.iloc[ia].sum(); r_sal = cm.iloc[isl].sum()
            out[f"T1_xgb_ctx{int(ctx)}"].update(argila_recall=cm.iloc[ia, ia]/r_arg, salgada_recall=cm.iloc[isl, isl]/r_sal,
                argila_como_salgada=cm.iloc[ia, isl]/r_arg, salgada_como_argila=cm.iloc[isl, ia]/r_sal)
            if ctx: print(cm)
# ---------------- Tarefa 2: Potencial (SEV)
fs = fl["sev_base"]
for ctx in [False, True]:
    feats = fs + (fl["contexto"] if ctx else [])
    le = LabelEncoder().fit(S.y_Potencial); tr, te = S[S.SEV_ID.isin(tr_ids)], S[S.SEV_ID.isin(te_ids)]
    for kind in ["rf", "xgb"]:
        m = models(kind).fit(tr[feats], le.transform(tr.y_Potencial)); p = m.predict(te[feats]); y = le.transform(te.y_Potencial)
        out[f"T2_{kind}_ctx{int(ctx)}"] = dict(acc=accuracy_score(y, p), f1m=f1_score(y, p, average="macro"), kappa=cohen_kappa_score(y, p),
                                              erro_grave_baixo_alto=float(np.mean(np.abs(ORD[le.inverse_transform(y)].values - ORD[le.inverse_transform(p)].values) == 2)))
        if kind == "xgb" and ctx: print(pd.DataFrame(confusion_matrix(y, p), index=le.classes_, columns=le.classes_))
# leave-one-scenario-out (potencial, XGB, com contexto)
SA = S.merge(A, on="SEV_ID"); feats = fs + fl["contexto"]; le = LabelEncoder().fit(SA.y_Potencial); loso = {}
for sc in SA.Scenario.unique():
    tr, te = SA[SA.Scenario != sc], SA[SA.Scenario == sc]
    m = models("xgb").fit(tr[feats], le.transform(tr.y_Potencial)); loso[sc] = float(accuracy_score(le.transform(te.y_Potencial), m.predict(te[feats])))
out["T2_LOSO_acc"] = loso
# ---------------- Tarefa 3: profundidade do topo do aquífero
D = S[S.y_Has_Aquifer == 1].copy(); tr, te = D[D.SEV_ID.isin(tr_ids)], D[D.SEV_ID.isin(te_ids)]
feats = fs + fl["contexto"]
reg = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.9, random_state=42, n_jobs=-1).fit(tr[feats], tr.y_Depth_To_Aquifer_Top_m)
p = reg.predict(te[feats]); y = te.y_Depth_To_Aquifer_Top_m
out["T3_direto_xgb"] = dict(mae=mean_absolute_error(y, p), r2=r2_score(y, p), within3m=float(np.mean(np.abs(y-p) <= 3)))
# duas etapas: classificador de "camada candidata" ao nível da camada -> soma das espessuras invertidas
fc = fl["camadas_base"] + fl["contexto"]; Ct = C[C.SEV_ID.isin(tr_ids)]; Ce = C[C.SEV_ID.isin(te_ids) & C.SEV_ID.isin(te.SEV_ID)].copy()
cl = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=-1).fit(Ct[fc], Ct.y_Is_Candidate)
Ce["pc"] = cl.predict_proba(Ce[fc])[:, 1]; bi = Ce.loc[Ce.groupby("SEV_ID").pc.idxmax()]
pred = bi.set_index("SEV_ID").Layer_Top_Depth_m.reindex(te.SEV_ID).values
out["T3_duas_etapas"] = dict(mae=mean_absolute_error(y, pred), r2=r2_score(y, pred), within3m=float(np.mean(np.abs(y.values-pred) <= 3)),
                             camada_certa=float(np.mean(bi.set_index("SEV_ID").Layer_Index.reindex(te.SEV_ID).values == te.y_Best_Layer_Index.values)))
out["T3_media_simples"] = dict(mae=mean_absolute_error(y, np.full(len(y), tr.y_Depth_To_Aquifer_Top_m.mean())))
print(json.dumps(out, indent=1, default=float))
import os; os.makedirs("docs", exist_ok=True); json.dump(out, open("docs/baseline_referencia.json", "w"), indent=1, default=float)
