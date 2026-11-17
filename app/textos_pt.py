# -*- coding: utf-8 -*-
"""textos_pt.py — Todos os textos visíveis ao público, num só sítio.

Linguagem: Português (Angola), simples e acessível.
"""

TITULO_APP = "🌊 Sistema de Avaliação do Potencial de Aquíferos — Cabo Ledo"
SUBTITULO = "Modelação preditiva para apoio à prospecção de água subterrânea"

# ── Banner obrigatório ──
BANNER_SIMULADO = (
    "⚠️ **AVISO IMPORTANTE:** Todos os dados utilizados neste sistema são "
    "**SIMULADOS** (gerados computacionalmente). Não são medições de campo. "
    "Os resultados servem para demonstrar e validar a metodologia, não para "
    "tomar decisões sobre perfuração sem dados reais."
)

# ── Nomes dos separadores ──
TAB_RESUMO = "📊 Resumo"
TAB_MAPA = "🗺️ Mapa"
TAB_CONSULTAR = "🔍 Consultar SEV"
TAB_COMO_FUNCIONA = "📖 Como Funciona"

# ── Separador Resumo ──
RESUMO_INTRO = (
    "Este painel apresenta os resultados da classificação de Sondagens "
    "Eléctricas Verticais (SEVs) simuladas para a região de Cabo Ledo, Angola. "
    "O objectivo é avaliar o potencial hidrogeológico de cada ponto de sondagem."
)

RESUMO_METRICAS_TITULO = "Desempenho dos Modelos"
RESUMO_METRICAS_TEXTO = (
    "As métricas abaixo mostram como os modelos de machine learning "
    "classificam correctamente os dados de teste (20% das SEVs, "
    "nunca vistas durante o treino)."
)

# ── Separador Mapa ──
MAPA_TITULO = "Distribuição Espacial das SEVs"
MAPA_TEXTO = (
    "As coordenadas apresentadas são relativas (esquemáticas), não representam "
    "posições GPS reais. As cores indicam a classe de potencial prevista."
)

# ── Separador Consultar ──
CONSULTAR_TITULO = "Consulta Individual de SEV"
CONSULTAR_TEXTO = (
    "Seleccione uma SEV para ver o perfil de camadas, a classificação "
    "de cada camada e o potencial global previsto."
)

CONSULTAR_CAMADA_HEADER = "Perfil de Camadas"
CONSULTAR_POTENCIAL_HEADER = "Potencial Hidrogeológico"

# ── Separador Como Funciona ──
COMO_FUNCIONA_TITULO = "Como Funciona o Sistema"
COMO_FUNCIONA_TEXTO = """
### O que é uma SEV?

Uma **Sondagem Eléctrica Vertical (SEV)** é uma técnica geofísica que mede a 
resistividade eléctrica do subsolo em função da profundidade. Injectam-se correntes 
no solo e medem-se as diferenças de potencial para construir um perfil de camadas.

### O que fazem os modelos?

O sistema usa **machine learning** para:

1. **Classificar camadas** (T1): Identifica o tipo de cada camada 
   (areia seca, areia com água doce/salobra/salgada, calcário, argila, folhelho)
   
2. **Avaliar potencial** (T2): Classifica cada SEV como tendo potencial 
   baixo, médio ou alto para captação de água subterrânea
   
3. **Estimar profundidade** (T3): Prevê a que profundidade se encontra 
   o topo do melhor aquífero

### Limitações

- Os dados de treino são **simulados** (não são medições de campo)
- Os modelos reflectem a física simplificada da simulação
- Para aplicação real, é necessário:
  - Dados de SEVs reais com GPS
  - Dados de furos de prospecção para validação
  - Revisão por geofísico/hidrogeólogo qualificado
"""

# ── Modo técnico ──
MODO_TECNICO_LABEL = "🔧 Modo Técnico"
MODO_TECNICO_HELP = (
    "Activar para ver métricas detalhadas, matrizes de confusão, "
    "importância das variáveis e informação sobre os modelos."
)

# ── Legenda de cores ──
CORES_POTENCIAL = {
    "alto": "#2ecc71",   # verde
    "medio": "#f39c12",  # laranja
    "baixo": "#e74c3c",  # vermelho
}

CORES_CAMADA = {
    "areia_seca": "#f5deb3",
    "areia_agua_doce": "#3498db",
    "areia_agua_salobra": "#1abc9c",
    "areia_agua_salgada": "#e74c3c",
    "calcario_saturado": "#95a5a6",
    "argila": "#8b4513",
    "folhelho_gipsifero": "#9b59b6",
}

# ── Nomes legíveis (português) ──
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

# ── Rodapé ──
RODAPE = (
    "Projecto académico — Universidade · 2026 · "
    "Todos os dados são simulados para fins de demonstração."
)
