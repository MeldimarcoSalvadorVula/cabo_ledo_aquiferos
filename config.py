# -*- coding: utf-8 -*-
"""config.py — Configuração central do projecto Cabo Ledo v3.

Todos os caminhos, sementes, limiares e nomes de classes num único ficheiro.
"""
from pathlib import Path

# ── Raiz do projecto ──
ROOT = Path(__file__).resolve().parent

# ── Semente global (reprodutibilidade) ──
SEED = 42
SEED_AHP = 44  # semente para AHP (SEED + 2)

# ── Caminhos (relativos à raiz) ──
DATA_TREINO = ROOT / "data" / "treino"
DATA_REAL = ROOT / "data" / "real"
DATA_FONTE = ROOT / "data" / "_fonte_simulacao"
DIR_MODELOS = ROOT / "modelos"
DIR_RESULTADOS = ROOT / "resultados"
DIR_FIGURAS = ROOT / "resultados" / "figuras"
DIR_APP = ROOT / "app"
DIR_DOCS = ROOT / "docs"

# ── Ficheiros de dados (treino / simulação) ──
TREINO_CAMADAS = DATA_TREINO / "treino_camadas.csv"
TREINO_SEV = DATA_TREINO / "treino_sev.csv"
VARIAVEIS_JSON = DATA_TREINO / "variaveis.json"
AUDITORIA = DATA_FONTE / "sev_auditoria_simulacao.csv"
GPS_FICTICIO = DATA_FONTE / "gps_ficticio.csv"
FUROS_SIMULADOS = DATA_FONTE / "furos_simulados.csv"
PARAMETROS_SIMULACAO = DATA_FONTE / "parametros_simulacao.json"
SEV_RESUMO = DATA_FONTE / "sev_resumo.csv"
CALIBRADO_CURVAS = DATA_FONTE / "calibrado_curvas.csv"
CALIBRADO_AUDITORIA = DATA_FONTE / "calibrado_auditoria.csv"

# ── Ficheiros de treino calibrado (A6) ──
TREINO_CAMADAS_CALIBRADO = DATA_TREINO / "treino_camadas_calibrado.csv"
TREINO_SEV_CALIBRADO = DATA_TREINO / "treino_sev_calibrado.csv"

# ── Ficheiros de dados reais ──
REAIS_CURVAS = DATA_REAL / "sev_reais_curvas.csv"
REAIS_INVERSAO_PRELIM = DATA_REAL / "sev_reais_inversao_preliminar.csv"
REAIS_INVERSAO_5CAM = DATA_REAL / "sev_reais_inversao_5camadas.csv"
REAIS_GPS = DATA_REAL / "sev_reais_gps.csv"
REAIS_GPS_TEMPLATE = DATA_REAL / "sev_reais_gps_TEMPLATE.csv"
FUROS_REAIS_TEMPLATE = DATA_REAL / "furos_reais_TEMPLATE.csv"
FUROS_A_CONFIRMAR = DATA_REAL / "furos_reais_A_CONFIRMAR.csv"

# ── Área de estudo e camadas geográficas (v3.3) ──
AREA_ESTUDO_GEOJSON = DATA_REAL / "area_estudo.geojson"
LIMITES_ADMIN_GEOJSON = DATA_REAL / "limites_administrativos.geojson"
UTM_DEFAULT_EPSG = "EPSG:32733"
ORIGENS_GPS_VALIDAS = ("medido_gps", "digitalizado", "ficticio_placeholder", "pendente")
COSTA_GEOJSON = DATA_REAL / "costa.geojson"
LAGOA_GEOJSON = DATA_REAL / "lagoa.geojson"
GEOLOGIA_GEOJSON = DATA_REAL / "geologia.geojson"

# ── Previsões sobre SEVs reais ──
PREVISOES_REAIS = DIR_RESULTADOS / "previsoes_sev_reais.csv"
RESUMO_SEV = DIR_RESULTADOS / "resumo_sev.csv"
COMPARACAO_MODELOS = DIR_RESULTADOS / "comparacao_modelos.csv"

# ── AHP multicritério (N8) ──
AHP_MATRIZ_TEMPLATE = DATA_REAL / "ahp_matriz_TEMPLATE.csv"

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
CLASSES_TIPO_AQUIFERO = [
    "livre", "semiconfinado", "confinado",
    "calcario", "salino_costeiro", "sem_aquifero"
]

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
    # Tipos de aquífero (N3)
    "livre": "Livre",
    "semiconfinado": "Semiconfinado",
    "confinado": "Confinado",
    "calcario": "Calcário",
    "salino_costeiro": "Salino Costeiro",
    "sem_aquifero": "Sem Aquífero",
}

# ── Descrições simples dos tipos de aquífero (dashboard público) ──
DESC_TIPO_AQUIFERO_PT = {
    "livre": "Livre: água perto da superfície, ligada ao nível do solo",
    "semiconfinado": "Semiconfinado: aquífero parcialmente coberto por argila",
    "confinado": "Confinado: aquífero profundo, entre camadas impermeáveis",
    "calcario": "Calcário: aquífero em rocha calcária (porosidade secundária)",
    "salino_costeiro": "Salino costeiro: zona de intrusão salina junto à costa",
    "sem_aquifero": "Sem aquífero: perfil sem camada produtiva identificada",
}

# ── Limiares SDT para classe de água (mg/L) ──
LIMIAR_SDT_DOCE = 1000     # SDT < 1000 → doce
LIMIAR_SDT_SALOBRA = 10000 # 1000 ≤ SDT < 10000 → salobra; ≥ 10000 → salgada

# ── Limiar de confiança ──
LIMIAR_CONFIANCA = 0.55  # abaixo disto → "incerto"

# ── Verificação de domínio (A5) ──
DOMINIO_AB2_INTERP = [5, 20, 100, 300]  # AB/2 para interpolação log10(ρa)
DOMINIO_PERCENTIL_LIMIAR = 95  # percentil da distância LOO para limiar

# ── Ordem ordinal do potencial (para erro grave e kappa ponderado) ──
ORD_POTENCIAL = {"baixo": 0, "medio": 1, "alto": 2}

# ── Alvos novos v3 ──
ALVOS_NOVOS_SEV = [
    "y_Aquifer_Type",
    "y_Depth_Water_Table_m",
    "y_Depth_Aquifer_Base_m",
    "y_Depth_Clay_Top_m",
    "y_Depth_Substrate_Top_m",
]

# Tarefas de regressão de profundidade (N4)
TAREFAS_PROFUNDIDADE = {
    "T3a": {"alvo": "y_Depth_To_Aquifer_Top_m", "nome": "Topo do aquífero", "filtro": "has_aquifer"},
    "T3b": {"alvo": "y_Depth_Water_Table_m", "nome": "Nível freático", "filtro": "notna"},
    "T3c": {"alvo": "_espessura_aquifero", "nome": "Espessura do aquífero", "filtro": "has_aquifer"},
    "T3d": {"alvo": "y_Depth_Clay_Top_m", "nome": "Topo da argila", "filtro": "notna"},
    "T3e": {"alvo": "y_Depth_Substrate_Top_m", "nome": "Topo do substrato", "filtro": "notna"},
}

# ── Modelos a treinar ──
MODELOS_CLASSIFICACAO = ["rf", "xgb", "svm"]
MODELOS_REGRESSAO = ["rf", "xgb"]

# ── Etiqueta para dados reais ──
ETIQUETA_REAL = "Inversão preliminar, sem verdade de campo — NÃO é validação"

# ── Fonte dos dados no dashboard e pipeline (v3.4) ──
# Valores aceites: "sintetico", "real", "ambos"
FONTE_DADOS = "sintetico"
# Se True, mostra a faixa amarela de aviso da v1 no topo; por defeito desligada (False)
MOSTRAR_AVISO_DADOS = False

# ── Ficheiros do conjunto de demonstração sintético (SEVs de teste fora do treino) ──
SEVS_DEMO = DIR_RESULTADOS / "sevs_demo.csv"
PREVISOES_DEMO = DIR_RESULTADOS / "previsoes_sev_demo.csv"
PREVISOES_CAMADAS_DEMO = DIR_RESULTADOS / "previsoes_camadas_demo.csv"
DIR_CARREGADAS = DIR_RESULTADOS / "sevs_carregadas"

