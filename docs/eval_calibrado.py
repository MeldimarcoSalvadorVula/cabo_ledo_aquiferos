import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
_a=sys.argv; sys.argv=["x","10","/tmp"]; sys.path.insert(0,"src"); import gerar_dataset as G; sys.argv=_a
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
fl=json.load(open("data/treino/variaveis.json")); fc=fl["camadas_base"]; fs=fl["sev_base"]
C2=pd.read_csv("data/treino/treino_camadas.csv"); S2=pd.read_csv("data/treino/treino_sev.csv")
C3=pd.read_csv("data/treino/treino_camadas_calibrado.csv"); S3=pd.read_csv("data/treino/treino_sev_calibrado.csv")
def split(S):
    i=S.SEV_ID.values; a,b=next(GroupShuffleSplit(1,test_size=0.2,random_state=42).split(i,groups=i)); return set(i[a]),set(i[b])
tr2,te2=split(S2); tr3,te3=split(S3)
def rf(): return RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1,class_weight="balanced")
def ev(tab, feats, target, trainsets, testsets, names):
    X=lambda T,ids: T[T.SEV_ID.isin(ids)]
    tr=pd.concat([X(T,ids) for T,ids in trainsets]); m=rf().fit(tr[feats],tr[target]); out={}
    for n,(T,ids) in zip(names,testsets):
        te=X(T,ids); p=m.predict(te[feats]); out[n]=(round(accuracy_score(te[target],p),3),round(f1_score(te[target],p,average="macro"),3),len(te))
    return out
print("=== T1 (tipo de camada, RF sem contexto): exactidão, F1-macro, n  em cada conjunto de teste")
for nome,tsets in {"treino v2":[(C2,tr2)],"treino calibrado":[(C3,tr3)],"treino v2+calibrado":[(C2,tr2),(C3,tr3)]}.items():
    print(f"{nome:22s}",ev(None,fc,"y_Layer_Class",tsets,[(C2,te2),(C3,te3)],["teste v2","teste calibrado"]))
print("=== T2 (potencial do ponto, RF sem contexto)")
for nome,tsets in {"treino v2":[(S2,tr2)],"treino calibrado":[(S3,tr3)],"treino v2+calibrado":[(S2,tr2),(S3,tr3)]}.items():
    print(f"{nome:22s}",ev(None,fs,"y_Potencial",tsets,[(S2,te2),(S3,te3)],["teste v2","teste calibrado"]))
print("distribuição y_Potencial  v2:",S2.y_Potencial.value_counts(normalize=True).round(2).to_dict()," calibrado:",S3.y_Potencial.value_counts(normalize=True).round(2).to_dict())
# distância de domínio das SEVs reais
cv2=pd.read_csv("data/_fonte_simulacao/sev_curvas.csv"); cv3=pd.read_csv("data/_fonte_simulacao/calibrado_curvas.csv"); cv3=cv3[cv3.QC=="ok"]
cr=pd.read_csv("data/real/sev_reais_curvas.csv"); cr=cr[cr.QC=="ok"]
pts=[5,20,100,300]
def ft(g,L="AB_2_m",R="Apparent_Resistivity_Ohm_m"):
    g=g.groupby(L)[R].median().reset_index().sort_values(L)
    return np.array([np.interp(np.log(p),np.log(g[L]),np.log10(g[R])) for p in pts]) if g[L].max()>=300 else None
def tab(cv):
    return pd.DataFrame([(s,*f) for s,g in cv.groupby("SEV_ID") if (f:=ft(g)) is not None],columns=["SEV_ID"]+[f"p{p}" for p in pts])
T2=tab(cv2); T3=tab(cv3)
print("=== domínio: distância (log10 ρa em AB/2=5,20,100,300) da SEV real ao vizinho mais próximo")
for s in ["SEV01","SEV02","SEV04"]:
    f=ft(cr[cr.SEV_ID==s]); d2=np.sqrt(((T2[[f"p{p}" for p in pts]].values-f)**2).sum(1)); d3=np.sqrt(((T3[[f"p{p}" for p in pts]].values-f)**2).sum(1))
    print(s,"v2: mín",d2.min().round(3),"| nº simuladas a <0,25:",int((d2<0.25).sum()),"/",len(d2),"   calibrado: mín",d3.min().round(3),"| nº a <0,25:",int((d3<0.25).sum()),"/",len(d3))
