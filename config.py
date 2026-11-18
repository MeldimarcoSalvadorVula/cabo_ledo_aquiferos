# -*- coding: utf-8 -*-
"""config.py — Configuração central do projecto Cabo Ledo v2.

Todos os caminhos, sementes, limiares e nomes de classes num único ficheiro.
"""
from pathlib import Path

# ── Raiz do projecto ──
ROOT = Path(__file__).resolve().parent

# ── Semente global (reprodutibilidade) ──
SEED = 42

# ── Caminhos (relativos à raiz) ──
DATA_TREINO = ROOT / "data" / "treino"
DATA_REAL = ROOT / "data" / "real"
DATA_FONTE = ROOT / "data" / "_fonte_simulacao"
DIR_MODELOS = ROOT / "modelos"
DIR_RESULTADOS = ROOT / "resultados"
DIR_FIGURAS = ROOT / "resultados" / "figuras"
DIR_APP = ROOT / "app"
DIR_DOCS = ROOT / "docs"

# ── Ficheiros de dados ──
TREINO_CAMADAS = DATA_TREINO / "treino_camadas.csv"
TREINO_SEV = DATA_TREINO / "treino_sev.csv"
VARIAVEIS_JSON = DATA_TREINO / "variaveis.json"
AUDITORIA = DATA_FONTE / "sev_auditoria_simulacao.csv"
GPS_FICTICIO = DATA_FONTE / "gps_ficticio.csv"
FUROS_SIMULADOS = DATA_FONTE / "furos_simulados.csv"
REAIS_CAMADAS = DATA_REAL / "sev_reais_reconstituidos.csv"
REAIS_CURVAS = DATA_REAL / "sev_reais_curvas.csv"
FUROS_A_CONFIRMAR = DATA_REAL / "furos_reais_A_CONFIRMAR.csv"

# ── Divisão treino/teste ──
TEST_SIZE = 0.20
CV_FOLDS = 5

# ── Classes ──
CLASSES_CAMADA = [
    "areia_seca", "areia_agua_doce", "areia_agua_salobra",
    "areia_agua_salgada", "calcario_saturado", "argila", "folhelho_gipsifero"
]
CLASSES_POTENCIAL = ["baixo", "medio", "alto"]
CLASSES_AGUA = ["doce", "salobra", "salgada", "nao_aplicavel"]

# ── Nomes legíveis (português, para dashboard) ──
NOMES_CLASSES_PT = {
    "areia_seca": "Areia Seca",
    "areia_agua_doce": "Areia c/ Água Doce",
    "areia_agua_salobra": "Areia c/ Água Salobra",
    "areia_agua_salgada": "Areia c/ Água Salgada",
    "calcario_saturado": "Calcário Saturado",
    "argila": "Argila",
    "folhelho_gipsifero": "Folhelho Gipsífero",
    "baixo": "Baixo",
    "medio": "Médio",
    "alto": "Alto",
}

# ── Limiar de confiança ──
LIMIAR_CONFIANCA = 0.55  # abaixo disto → "incerto"

# ── Limiares de caudal para potencial a partir de furos (pressupostos — rever com orientador) ──
LIMIAR_CAUDAL_ALTO = 3.0    # m³/h: caudal >= este → alto
LIMIAR_CAUDAL_MEDIO = 0.8   # m³/h: caudal >= este e < alto → médio; abaixo → baixo

# ── Ordem ordinal do potencial (para erro grave e kappa ponderado) ──
ORD_POTENCIAL = {"baixo": 0, "medio": 1, "alto": 2}

# ── Modelos a treinar ──
MODELOS_CLASSIFICACAO = ["rf", "xgb"]  # SVM adicionado opcionalmente
MODELO_REGRESSAO = ["xgb", "duas_etapas"]
