# Relatório Didáctico — Sistema de Modelagem Hidrogeológica de Aquíferos em Cabo Ledo (v3)

**Projecto Académico · 2026**
**Área: Geofísica Aplicada · Hidrogeologia · Aprendizagem Automática**

> **Aviso Importante.** Todos os dados de treino e teste deste sistema são simulados computacionalmente (semente 42), abrangendo 1 500 Sondagens Eléctricas Verticais (SEV) sintéticas e 40 furos de pesquisa simulados. A versão 3 integra, pela primeira vez, os dados brutos de campo de 4 sondagens reais SuperSting R8-IP (`SEV01`, `SEV02`, `SEV04` e `SEV3`). Os resultados obtidos nas SEVs reais constituem uma **inversão preliminar, sem verdade de campo — NÃO é validação**. Dados reais e simulados nunca se misturam nem se confundem em nenhuma análise.

---

## Índice

1. [Objectivo do Projecto](#1-objectivo-do-projecto)
2. [Enquadramento Teórico](#2-enquadramento-teórico)
3. [O Que é uma SEV](#3-o-que-é-uma-sev)
4. [Descrição dos Dados (Simulados e Reais)](#4-descrição-dos-dados-simulados-e-reais)
5. [Variáveis (Features) e a Sua Importância](#5-variáveis-features-e-a-sua-importância)
6. [Pipeline de Aprendizagem Automática](#6-pipeline-de-aprendizagem-automática)
7. [Modelos Utilizados (RF, XGBoost e SVM)](#7-modelos-utilizados-rf-xgboost-e-svm)
8. [Treino dos Modelos e Novas Tarefas v3](#8-treino-dos-modelos-e-novas-tarefas-v3)
9. [Avaliação Pós-Treino e Validações](#9-avaliação-pós-treino-e-validações)
10. [Resultados e Comparação de Modelos](#10-resultados-e-comparação-de-modelos)
11. [Avaliação Multicritério AHP (Potencial por Camada)](#11-avaliação-multicritério-ahp-potencial-por-camada)
12. [Resultados e Previsões nas SEVs Reais](#12-resultados-e-previsões-nas-sevs-reais)
13. [O Dashboard v3 — Guia Completo](#13-o-dashboard-v3--guia-completo)
14. [Figuras e Visualizações](#14-figuras-e-visualizações)
15. [Limitações do Sistema](#15-limitações-do-sistema)
16. [Referências](#16-referências)

---

## 1. Objectivo do Projecto

O projecto visa desenvolver e validar um **sistema metodológico assistido por aprendizagem automática (*machine learning*)** para avaliação do potencial aquífero na região de **Cabo Ledo, Província de Luanda / Icolo e Bengo, Angola**, a partir de **Sondagens Eléctricas Verticais (SEV)**.

### Problema Central
A prospecção hidrogeológica em terrenos sedimentares costeiros em Angola depende da interpretação manual de curvas e perfis de resistividade eléctrica 1D. Trata-se de um processo lento, com elevada subjectividade na escolha de modelos de inversão e na correlação litológica. O nosso sistema propõe estruturar este fluxo em tarefas automatizadas e reprodutíveis:

1. **T1 — Classificação litológica por camada:** prever a classe geológica (7 classes) de cada camada do modelo invertido.
2. **T2 — Potencial aquífero global da sondagem:** classificar o potencial global em `baixo`, `médio` ou `alto`.
3. **T3 — Profundidades e espessuras:**
   - **T3a:** Topo do melhor aquífero (m);
   - **T3b:** Nível freático / topo da zona saturada (m);
   - **T3c:** Espessura útil do aquífero (m);
   - **T3d:** Topo da camada de argila (m);
   - **T3e:** Topo do substrato impermeável/resistente (m).
4. **T4 — Qualidade da água:** prever o teor de Sólidos Dissolvidos Totais (SDT, mg/L) e classe hidroquímica (`doce`, `salobra`, `salgada`).
5. **T5 — Tipo de aquífero provável:** identificar a tipologia estrutural (`livre`, `semiconfinado`, `confinado`, `calcario`, `salino_costeiro`, `sem_aquifero`).
6. **AHP — Índice de potencial aquífero por camada:** ponderação multicritério da favorabilidade de cada horizonte geológico.
7. **Verificação de Domínio:** teste de proximidade entre curvas de campo e o espaço amostral simulado para garantir fiabilidade diagnóstica.

---

## 2. Enquadramento Teórico

### 2.1. Hidrogeologia de Cabo Ledo
Cabo Ledo localiza-se na faixa litoral da Bacia Sedimentar do Kwanza. A estratigrafia regional caracteriza-se por alternâncias de areias e arenitos quaternários/terciários, intercalações margosas e argilosas impermeabilizantes, bancadas de calcários porosos ou cársicos, e folhelhos basais com teores de gesso. A presença do Oceano Atlântico a oeste e de lagoas costeiras a este impõe uma forte componente hidroquímica ligada à intrusão marinha e cunhas salinas.

### 2.2. Resistividade Eléctrica e Físico-Química dos Aquíferos
A **resistividade eléctrica aparente** ($\rho_a$, em $\Omega\cdot\text{m}$) reflecte a resistividade intrínseca dos minerais e, fundamentalmente, a resistividade da água intersticial e a porosidade eficaz (Lei de Archie). A tabela seguinte resume a relação entre os intervalos teóricos e os valores simulados gerados no projecto:

| Material Geológico | $\rho$ de Referência ($\Omega\cdot\text{m}$) | $\rho$ Simulada: Mediana (p5–p95) | Significado Hidrogeológico |
|:-------------------|:--------------------------------------------|:----------------------------------|:---------------------------|
| Areia seca | 100 – 5 000 | 109 (36 – 356) | Zona vadosa; sem água útil |
| Areia c/ água doce | 30 – 200 | 37 (18 – 117) | **Aquífero produtivo principal** |
| Areia c/ água salobra | 5 – 30 | 9,8 (3,2 – 30) | Aquífero com restrições de uso |
| Areia c/ água salgada | 0,5 – 5 | 1,8 (0,8 – 4,6) | Água inaproveitável; cunha salina |
| Argila | 1 – 20 | 3,4 (1,1 – 12) | Aquicludo / barreira impermeável |
| Calcário saturado | 50 – 500 | 104 (8 – 1 166) | Aquífero fissurado / cársico |
| Folhelho gipsífero | 5 – 100 | 14 (5,9 – 36) | Substrato impermeável de base |

*Nota Geofísica:* Existe clara sobreposição entre argila (mediana 3,4 $\Omega\cdot\text{m}$) e areia saturada com água salgada (mediana 1,8 $\Omega\cdot\text{m}$), constituindo a principal fonte de ambiguidade resolvida pelos modelos supervisionados através de contrastes de resistividade e variáveis de contexto estratigráfico.

---

## 3. O Que é uma SEV

### 3.1. Princípio Físico e Dispositivo Schlumberger
Uma Sondagem Eléctrica Vertical (SEV) consiste em injectar uma corrente contínua (ou de baixa frequência) $I$ no terreno através de dois eléctrodos externos $A$ e $B$, medindo-se a diferença de potencial elétrico $\Delta V$ gerada entre dois eléctrodos centrais $M$ e $N$. A resistividade aparente é deduzida por:

$$\rho_a = K \cdot \frac{\Delta V}{I}, \quad \text{onde} \quad K = \frac{\pi (L^2 - a^2)}{2a}$$

sendo $L = AB/2$ a semi-distância de corrente e $a = MN/2$ a semi-distância de potencial. À medida que $AB/2$ aumenta progressivamente (de 1,5 m até 500–875 m), as linhas de fluxo de corrente penetram a profundidades crescentes no subsolo (profundidade de investigação aproximada $z \approx 0,2 \text{ a } 0,4 \times AB/2$).

### 3.2. Da Inversão 1D ao Perfil Estratigráfico
A curva experimental $(\rho_a \text{ vs } AB/2)$ é invertida numericamente para obter um modelo 1D unidimensional (degraus de espessura $h_i$ e resistividade verdadeira $\rho_i$). 

Para garantir a compatibilidade estrutural dos modelos estatísticos de aprendizagem automática, o pipeline foi concebido com uma parametrização de **5 camadas** (4 camadas superiores com topo e base definidos + substrato semi-infinito de base).

---

## 4. Descrição dos Dados (Simulados e Reais)

O projecto segue uma política estrita de segregação de dados. Existem exactamente três directórios em `data/`:

| Directório | Descrição e Ficheiros | Papel no Pipeline |
|:-----------|:----------------------|:------------------|
| `data/treino/` | `treino_sev.csv` (1 500 linhas $\times$ 46 colunas), `treino_camadas.csv` (7 500 linhas $\times$ 22 colunas), `variaveis.json` | Treino, validação cruzada e teste de todos os modelos ML |
| `data/real/` | 4 ficheiros brutos SuperSting (`SEV01.stg`, `SEV02.stg`, `SEV04.stg`, `SEV3.stg`), `sev_reais_curvas.csv`, `sev_reais_inversao_preliminar.csv`, `sev_reais_inversao_5camadas.csv`, templates GPS e furos | Aplicação piloto e verificação de domínio (previsões independentes) |
| `data/_fonte_simulacao/` | `sev_auditoria_simulacao.csv`, `sev_curvas_simuladas.csv`, `furos_simulados.csv`, `parametros_simulacao.json`, `gps_ficticio.csv` | Auditoria, reprodutibilidade e teste do pipeline |

### 4.1. Cenários Geológicos Simulados (1 500 SEVs)
Os dados sintéticos foram gerados computacionalmente com 9 cenários hidrogeológicos fundamentados (semente 42), reflectindo o espectro geológico de Cabo Ledo (`data/_fonte_simulacao/sev_auditoria_simulacao.csv`):

| Cenário Geológico | N.º SEVs | Arquitectura e Hidrogeologia |
|:------------------|:--------:|:-----------------------------|
| `lente_agua_doce` | 234 | Areia seca, transição vadosa, areia saturada c/ água doce (SDT 150–1 000 mg/L), argila e folhelho. |
| `cunha_salina` | 233 | Areia saturada com água marinha/salgada, argila ou substrato folhelhoso. Sem potencial. |
| `aquifero_salobro` | 211 | Perfil análogo à lente doce, mas com água salobra (SDT 1 000–10 000 mg/L). |
| `aquifero_superficial` | 179 | Aquífero livre pouco profundo (1–4 m de profundidade) abaixo de areia eólica/aluvionar fina. |
| `calcario_aquifero` | 154 | Bancada de calcário saturado (doce 40%, salobro 50%, salgado 10%) sobre argilas basais. |
| `argila_superficial` | 143 | Argila espessa à superfície (4–35 m) capeando areias saturadas confinadas. |
| `aquifero_confinado_profundo`| 125 | Areia seca, argila impermeabilizante e aquífero profundo (topo a 19–83 m). |
| `sanduiche_doce_argila_salgada`| 111 | Areia doce protegida por argila, sobrejacente a aquífero ou substrato salgado inferior. |
| `sem_aquifero` | 110 | Areias secas de grande espessura repousando directamente em argilas e folhelhos secos. |

### 4.2. Dados Reais de Campo (SuperSting R8-IP)
Foram disponibilizados 4 registos de campo adquiridos com equipamento **SuperSting R8-IP**:

1. **Verificação dos Registos:** Confirmou-se analiticamente que $\rho_a = K \cdot \Delta V / I$ sem discrepâncias numéricas em todos os ficheiros.
2. **Caso SEV3 (Incompleta):** O ficheiro `SEV3.stg` contém apenas 19 leituras ($AB/2$ de 600 a 850 m, $MN/2 = 75\text{ m}$), as quais correspondem a uma cópia exata do segmento final de `SEV01.stg` (etiqueta original "SEV3.3"). Faltam os segmentos iniciais SEV3.1 e SEV3.2. A SEV3 é classificada como `SEV3_parcial`: **não foi invertida nem sujeita a previsão pelos modelos**.
3. **Discrepância com o Relatório:** Nos ficheiros brutos `.stg`, $AB/2$ máximo atinge 550 m (SEV01), 500 m (SEV02) e 700 m (SEV04). No relatório preliminar do autor, são referidos $AB$ máximos de 1 000 m, 1 750 m e 1 500 m. Esta divergência encontra-se registada como pendente de confirmação pelo autor.
4. **Controlo de Qualidade (QC):**
   - **SEV01:** 17 de 80 registos excluídos por QC (21,25%).
   - **SEV02:** 5 de 45 registos excluídos por QC (11,11%) — inclui ponto anómalo em $AB/2 = 350\text{ m}$ (resistividade aparente de 66–76 $\text{k}\Omega\cdot\text{m}$ com corrente de apenas 16 mA).
   - **SEV04:** 8 de 73 registos excluídos por QC (10,96%).
   - **SEV3:** 4 de 19 registos excluídos por QC.
5. **Inversão Preliminar 1D:**
   - Realizada com selecção do número óptimo de camadas por critério de informação BIC:
     - `SEV01`: 4 camadas, ajuste RMS = 8,3% (39 pontos válidos).
     - `SEV02`: 3 camadas, ajuste RMS = 12,1% (36 pontos válidos).
     - `SEV04`: 4 camadas, ajuste RMS = 14,4% (42 pontos válidos) — a camada de base (3 000 $\Omega\cdot\text{m}$) é um limite imposto e não está resolvida.
   - **Ajuste a 5 Camadas:** Para permitir inferência no pipeline treinado (que exige vectores de 5 camadas), a camada mais espessa foi subdividida mantendo a resistividade, e na SEV04 o substrato foi fixado em 20 $\Omega\cdot\text{m}$ (compatível com a tendência assimptótica condutora da curva).

---

## 5. Variáveis (Features) e a Sua Importância

O vector de características por SEV (`sev_base`, 28 variáveis) inclui:
- Resistividades de cada uma das 5 camadas ($\rho_1 \dots \rho_5$) e respectivos logaritmos;
- Espessuras e profundidades acumuladas dos topos ($h_1 \dots h_4$, $z_2 \dots z_5$);
- Contrastes relativos de resistividade entre camadas consecutivas ($\rho_{i+1}/\rho_i$);
- Parâmetros Dar-Zarrouk globais: Resistência Transversal Total ($T = \sum h_i \rho_i$) e Condutância Longitudinal Total ($S = \sum h_i / \rho_i$);
- RMS do ajuste da inversão (`Fit_RMS_Percent`).

### Importância por Permutação (vs. Ganho de Gini)
Conforme demonstrado nos testes de sensibilidade, a importância clássica por impureza de Gini tende a sobrestimar variáveis contínuas com ruído. O sistema prioriza a **importância por permutação** no conjunto de teste independente:
- Em **T1 (Camadas):** `log10_Resistivity` lidera com 0,092 de perda de exactidão média sob permutação, seguida pela posição estratigráfica `Layer_Index` (0,074) e pela resistência transversal (0,022).
- Em **T2 (Potencial):** As variáveis determinantes são a resistividade da camada 3 (`rho_3`), a condutância longitudinal total ($S$) e o contraste $\rho_3/\rho_2$.
- Em **T5 (Tipo de Aquífero):** A resistividade da camada superficial ($\rho_1$), a condutância total e a profundidade da primeira transição condutora são as variáveis mais decisivas.

---

## 6. Pipeline de Aprendizagem Automática

### 6.1. Partição Estrita sem Fuga de Dados
- A partição foi realizada com `GroupShuffleSplit` ao nível da **sondagem** (`SEV_ID`), reservando 80% para treino (1 200 SEVs = 6 000 camadas) e 20% para teste cego (300 SEVs = 1 500 camadas).
- **Garantia anti-vazamento:** Nenhuma camada da mesma SEV esteve simultaneamente em treino e teste. Todas as variáveis-alvo (`y_*`), identificadores de cenário e metadados de simulação foram estritamente isolados da matriz de entrada $X$.

### 6.2. Estratégia de Contexto Geográfico (Ablação ctx0 vs ctx1)
Testou-se a inclusão de distâncias cartográficas (`Dist_Costa_m`, `Dist_Lagoa_m`). Em todas as tarefas, os modelos sem contexto geográfico (`ctx0`) apresentaram desempenho igual ou superior aos modelos `ctx1`. Uma vez que as SEVs reais ainda não possuem coordenadas GPS definitivas (`Origem_GPS = pendente`), adoptou-se **`ctx0` como padrão de engenharia do projecto**, garantindo que as previsões dependem exclusivamente da física dos perfis geofísicos.

---

## 7. Modelos Utilizados (RF, XGBoost e SVM)

O benchmark v3 integra três famílias distintas de algoritmos supervisionados mais linhas de base:
1. **Random Forest (RF):** 200 estimadores, divisão equilibrada (`class_weight="balanced"`), amostragem com reposição. Excelente robustez a outliers.
2. **XGBoost (XGB):** 300 árvores com gradiente estocástico, taxa de aprendizagem $\eta \in [0,05, 0,06]$, profundidade máxima 5.
3. **Support Vector Machines (SVM):** Modelos com núcleo RBF, hiperparâmetros regularizados ($C=1,0$), precedidos obrigatoriamente por imputação de medianas (`SimpleImputer`) e normalização padrão (`StandardScaler`).
4. **Linhas de Base (Baseline):** Previsão da classe maioritária (classificação) ou da média empírica do treino (regressão).

---

## 8. Treino dos Modelos e Novas Tarefas v3

### T5 — Tipo de Aquífero Provável (Classificação Multiclasse)
O alvo `y_Aquifer_Type` distribui-se em 6 classes no conjunto completo de 1 500 SEVs:
- `livre`: 735 SEVs (49,0%)
- `salino_costeiro`: 233 SEVs (15,5%)
- `calcario`: 154 SEVs (10,3%)
- `semiconfinado`: 143 SEVs (9,5%)
- `confinado`: 125 SEVs (8,3%)
- `sem_aquifero`: 110 SEVs (7,3%)

> **Aviso Epistemológico:** Esta classificação representa uma definição de trabalho derivada dos cenários geológicos simulados. O modelo estatístico aprende a reproduzir estas regras e **não constitui prova conclusiva** do regime hidrodinâmico in situ sem ensaios de bombeamento e piezometria.

### T3b a T3e — Novas Regressões de Profundidades e Estrutura Geológica
- **T3b — Nível Freático (`y_Depth_Water_Table_m`):** Topo da zona saturada. *(Nota honesta: Nos dados simulados coincide com o topo do aquífero sempre que este existe, não captando o nível piezométrico de aquíferos artesianos. O nível estático real só pode ser medido em furos).*
- **T3c — Espessura Útil (`y_Depth_Aquifer_Base_m - y_Depth_To_Aquifer_Top_m`):** Espessura do reservatório saturado.
- **T3d — Topo da Argila (`y_Depth_Clay_Top_m`):** Identificação do topo da primeira camada argilosa relevante.
- **T3e — Topo do Substrato (`y_Depth_Substrate_Top_m`):** Profundidade de transição para o embasamento ou formação de base.

---

## 9. Avaliação Pós-Treino e Validações

### 9.1. Validação Cruzada dos Furos Simulados (Fix C1: Predição T4)
No pipeline anterior (v2), a qualidade da água dos furos era comparada contra o rótulo perfeito da simulação (`y_Water_Quality_Best`), produzindo uma taxa de concordância de 100% que mascarava a incerteza do modelo preditivo.
Na v3, a validação de furos foi integralmente corrigida: **o SDT medido no furo é comparado contra a previsão efectiva do modelo `T4_rf` aplicado às camadas da SEV vizinha**.

**Resultados honestos de validação de furos:**
- **Conjunto de Teste ($n=6$ furos, SEVs nunca vistas no treino):**
  - MAE da profundidade do aquífero: **2,19 m**;
  - Percentagem a $\pm 3\text{ m}$: **75,0%**;
  - Exactidão da classe de água predita pelo T4: **50,0%** ($n=4$ furos com aquífero);
  - Erros graves de potencial: **0**.
- **Conjunto de Treino ($n=34$ furos, verificação de consistência):**
  - MAE da profundidade: **1,52 m**;
  - Percentagem a $\pm 3\text{ m}$: **88,0%**;
  - Exactidão da classe de água predita pelo T4: **68,0%** ($n=25$).

### 9.2. Verificação de Domínio (A5)
Para assegurar que perfis reais não sofrem extrapolações enganosas, foi desenvolvido o módulo `src/dominio.py`:
- Espaço métrico: Distância euclidiana em $\log_{10}(\rho_a)$ interpolada em 4 espaçamentos estratégicos ($AB/2 = 5, 20, 100 \text{ e } 300\text{ m}$), considerando apenas SEVs com extensão suficiente ($AB/2 \ge 300\text{ m}$).
- **Limiar de Fiabilidade:** Estabelecido no percentil 95 ($P_{95}$) da distribuição de distâncias do vizinho mais próximo em validação leave-one-out entre as próprias SEVs simuladas: **Limiar = 0,226**.
- **Resultados nas SEVs Reais:**
  - `SEV01`: Distância = **0,184** $\le 0,226$ $\rightarrow$ `Dentro_do_dominio = 1` (Válido);
  - `SEV02`: Distância = **0,126** $\le 0,226$ $\rightarrow$ `Dentro_do_dominio = 1` (Válido);
  - `SEV04`: Distância = **0,169** $\le 0,226$ $\rightarrow$ `Dentro_do_dominio = 1` (Válido).

Todas as 3 SEVs reais encontram-se **dentro do domínio de treino**, conferindo suporte matemático às predições do sistema. Os seus 30 vizinhos simulados mais próximos concentram-se esmagadoramente nos cenários `argila_superficial`, `aquifero_superficial` e `aquifero_salobro`.

---

## 10. Resultados e Comparação de Modelos

A tabela seguinte consolida o benchmark completo de todos os modelos avaliados no conjunto de teste cego (300 SEVs / 1 500 camadas), extraído rigorosamente de `resultados/comparacao_modelos.csv` e `resultados/metricas.csv`:

### 10.1. Painel de Classificação

| Tarefa | Modelo | Exactidão (Accuracy) | F1-macro | Cohen's Kappa | Erro Grave (baixo $\leftrightarrow$ alto) |
|:-------|:-------|:--------------------:|:--------:|:-------------:|:-----------------------------------------:|
| **T1 — Camada** (7 classes) | **Random Forest (ctx0)** | **0,9033** | **0,8095** | **0,8754** | — |
| | XGBoost (ctx0) | 0,8933 | 0,7795 | 0,8618 | — |
| | SVM (ctx0) | 0,8693 | 0,7580 | 0,8331 | — |
| **T2 — Potencial** (3 classes) | **Random Forest (ctx0)** | **0,7700** | **0,7383** | **0,6241** | **6,33%** |
| | XGBoost (ctx0) | 0,7433 | 0,7098 | 0,5791 | 7,00% |
| | SVM (ctx0) | 0,6933 | 0,6570 | 0,5126 | 5,33% |
| **T5 — Tipo Aquífero** (6 classes)| **XGBoost** | **0,8133** | **0,7717** | **0,7313** | — |
| | Random Forest | 0,7567 | 0,7239 | 0,6731 | — |
| | SVM | 0,7400 | 0,7085 | 0,6361 | — |
| | Baseline (Maioritária) | 0,4967 | 0,1106 | 0,0000 | — |

#### Matriz de Confusão de T5 (XGBoost, Teste $n=300$)
Extraída directamente de `resultados/cm_T5_xgb.csv`:

| Real \ Previsto | Calcário | Confinado | Livre | Salino Costeiro | Sem Aquífero | Semiconfinado |
|:----------------|:--------:|:---------:|:-----:|:---------------:|:------------:|:-------------:|
| **Calcário** ($n=17$) | **9** | 0 | 8 | 0 | 0 | 0 |
| **Confinado** ($n=32$) | 1 | **26** | 4 | 0 | 1 | 0 |
| **Livre** ($n=149$) | 3 | 2 | **123** | 12 | 7 | 2 |
| **Salino Costeiro** ($n=53$) | 0 | 0 | 6 | **46** | 0 | 1 |
| **Sem Aquífero** ($n=17$) | 1 | 1 | 2 | 0 | **13** | 0 |
| **Semiconfinado** ($n=32$)| 1 | 0 | 4 | 0 | 0 | **27** |

*Análise:* As tipologias `confinado` (81,3% recall), `livre` (82,6% recall), `salino_costeiro` (86,8% recall) e `semiconfinado` (84,4% recall) apresentam elevada separabilidade. A principal dispersão ocorre em `calcario`, onde 8 dos 17 casos de teste foram associados a aquíferos livres de alta permeabilidade.

---

### 10.2. Painel de Regressão

| Tarefa | Modelo | MAE | $R^2$ | $\%$ a $\pm 3\text{ m}$ | $\%$ a $\pm 20\%$ |
|:-------|:-------|:---:|:-----:|:-----------------------:|:------------------:|
| **T3a — Topo Aquífero** | **Duas Etapas** | **3,239 m** | 0,4912 | **83,04%** | — |
| | Directo (XGBoost) | 4,187 m | **0,7402** | 59,82% | 54,46% |
| | SVM | 4,568 m | 0,6955 | 57,14% | — |
| | Baseline (Média) | 9,835 m | — | — | — |
| **T3b — Nível Freático** | **XGBoost** | **3,790 m** | **0,7247** | **66,08%** | **62,19%** |
| | Random Forest | 4,328 m | 0,6198 | 61,84% | 61,48% |
| | SVM | 4,404 m | 0,6514 | 61,48% | 57,95% |
| | Baseline (Média) | 8,838 m | — | — | — |
| **T3c — Espessura Aquífero** | **XGBoost** | **4,576 m** | **0,7530** | **50,00%** | **56,25%** |
| | Random Forest | 4,602 m | 0,7489 | 50,45% | 59,38% |
| | SVM | 5,378 m | 0,6470 | 43,75% | 55,36% |
| | Baseline (Média) | 10,322 m | — | — | — |
| **T3d — Topo da Argila** | **Random Forest** | **4,934 m** | **0,7832** | **52,24%** | **64,93%** |
| | XGBoost | 5,182 m | 0,7843 | 48,13% | 60,82% |
| | SVM | 6,491 m | 0,7088 | 38,81% | 55,97% |
| | Baseline (Média) | 13,555 m | — | — | — |
| **T3e — Topo Substrato** | **Random Forest** | **14,855 m** | **0,7102** | 13,31% | **72,66%** |
| | XGBoost | 14,994 m | 0,7165 | 12,95% | 70,14% |
| | SVM | 15,695 m | 0,6855 | 14,03% | 70,86% |
| | Baseline (Média) | 30,677 m | — | — | — |
| **T4 — Salinidade (SDT)** | **Random Forest** | **2 721 mg/L** | **0,8463** | — | — |
| | XGBoost | 2 814 mg/L | 0,8316 | — | — |
| | SVM | 7 505 mg/L | -0,1885 | — | — |

*Comportamento do SVM:* O SVM apresentou desempenho sistematicamente inferior ao RF e XGBoost em todas as tarefas, colapsando na regressão de salinidade ($R^2 = -0,1885$). Este resultado comprova a inadequação de hiperplanos lineares/RBF globais na modelagem de propriedades geofísicas altamente multimodais sem afinação exaustiva de regularização.

---

## 11. Avaliação Multicritério AHP (Potencial por Camada)

O sistema v3 implementa o método **Analytic Hierarchy Process (AHP)** (Saaty, 1980) para classificar o potencial relativo de cada camada geológica de 1 a 5, combinando 7 critérios fundamentais:
1. `Resistividade` (resistividade calibrada para água doce);
2. `Espessura` (maior espessura $=$ maior volume disponível);
3. `Profundidade` (profundidades moderadas minimizam custos e riscos);
4. `Contraste_Topo` (isolamento em relação a camadas salgadas ou secas);
5. `Contraste_Base` (presença de barreira impermeável inferior);
6. `Qualidade_Agua_Provavel` (favorabilidade hidroquímica estimada);
7. `Posicao_Estratigrafica` (posição no pacote sedimentar).

> **Modo PROVISÓRIO Obrigatório:** O ficheiro `data/real/ahp_matriz_TEMPLATE.csv` é um template disponibilizado ao autor. Na ausência de uma matriz empírica preenchida por hidrogeólogo, o código opera automaticamente em **modo PROVISÓRIO com pesos iguais** ($w_i = 1/7 \approx 0,1429$). Todas as saídas de AHP são explicitamente assinaladas com esta menção.

---

## 12. Resultados e Previsões nas SEVs Reais

As 3 sondagens de campo invertidas foram processadas pelos modelos calibrados finais (`T1_rf_ctx0_cal`, `T2_rf_ctx0_cal`, `T5_xgb`, `T3_direto_xgb`, `T4_rf`). Todos os resultados provêm de `resultados/previsoes_sev_reais.csv`:

### Ficha SEV01
- **Localização:** Cabo Ledo (Coordenadas $x$ relativas; GPS pendente).
- **Dados:** 39 pontos válidos ($AB/2$ máx = 550 m; 17 excluídos por QC). RMS da inversão preliminar = 8,3%.
- **Verificação de Domínio:** Distância = **0,184** (Limiar = 0,226 $\rightarrow$ **Dentro do domínio de treino**).
- **Predição de Potencial:** `baixo` (Confiança: 57,6%).
- **Tipo de Aquífero:** `livre` (Confiança: 53,1%).
- **Qualidade da Água Provável:** `salgada` (SDT elevado condicionado pela baixa resistividade de base: 1,8 $\Omega\cdot\text{m}$).
- **Profundidades Estimadas:**
  - Nível freático / topo aquífero: **5,8 m**;
  - Espessura prevista: **36,8 m**;
  - Topo da argila: **29,1 m**;
  - Topo do substrato: **89,7 m**.
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

### Ficha SEV02
- **Localização:** Cabo Ledo (GPS pendente).
- **Dados:** 36 pontos válidos ($AB/2$ máx = 500 m; 5 excluídos por QC). RMS da inversão preliminar = 12,1%.
- **Verificação de Domínio:** Distância = **0,126** (Limiar = 0,226 $\rightarrow$ **Dentro do domínio de treino**).
- **Predição de Potencial:** `medio` (Confiança: 56,4%).
- **Tipo de Aquífero:** `livre` (Confiança: 47,8% — *Resultado incerto*).
- **Qualidade da Água Provável:** `salgada` ($\rho$ da 3ª camada = 3,8 $\Omega\cdot\text{m}$).
- **Profundidades Estimadas:**
  - Nível freático / topo aquífero: **8,3 m**;
  - Espessura prevista: **13,9 m**;
  - Topo da argila: **15,8 m**;
  - Topo do substrato: **56,2 m**.
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

### Ficha SEV04
- **Localização:** Cabo Ledo (GPS pendente).
- **Dados:** 42 pontos válidos ($AB/2$ máx = 700 m; 8 excluídos por QC). RMS da inversão preliminar = 14,4%.
- **Verificação de Domínio:** Distância = **0,169** (Limiar = 0,226 $\rightarrow$ **Dentro do domínio de treino**).
- **Predição de Potencial:** `baixo` (Confiança: 65,2%).
- **Tipo de Aquífero:** `semiconfinado` (Confiança: 37,3% — *Resultado incerto*).
- **Qualidade da Água Provável:** `salgada` ($\rho$ da 3ª camada = 4,0 $\Omega\cdot\text{m}$).
- **Profundidades Estimadas:**
  - Nível freático / topo aquífero: **20,5 m**;
  - Espessura prevista: **29,3 m**;
  - Topo da argila: **26,0 m**;
  - Topo do substrato: **153,6 m**.
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

---

## 13. O Dashboard v3 — Guia Completo

O dashboard (`app/app_streamlit.py`) foi reformulado para dar resposta aos requisitos v3:

### Modo Público
- **Resumo:** KPIs globais acessíveis, taxa de sucesso na identificação do tipo de aquífero (81,3%) e panorama das sondagens reais.
- **Mapa Interactivo:** Camadas comutáveis independentemente (Costa, Lagoa, Geologia, SEVs Simuladas).
  - Resolução C2: Para SEVs simuladas, o hover apresenta a profundidade exata sem intervalo fictício ($\pm 8\text{ m}$ removido).
  - Resolução C4: A designação "Cenário" foi totalmente suprimida no modo público.
  - As SEVs reais aparecem em bloco autónomo intitulado **"Posição a confirmar"**, impedindo confusão geográfica antes da recepção do GPS de campo.
- **Consultar um Ponto:** Suporta selecção de SEVs simuladas, inspecção de SEVs reais com banner de advertência, e formulário livre de 5 camadas que infere em tempo real Potencial (T2), Tipo de Aquífero (T5), Profundidades (T3a–e) e Salinidade (T4).

### Modo Técnico
- **Comparação Global de Modelos:** Apresenta tabelas com exactidão, F1-macro, Kappa, erros graves e métricas de regressão lado a lado para RF, XGBoost e SVM.
- **Importância de Variáveis por Permutação:** Resolução C3 — o gráfico de barras evidencia os factores físicos primários sobre o conjunto de teste.
- **Dados Exportáveis:** Acesso directo a `resumo_sev.csv` (1 503 linhas, integrando 1 500 simulações e 3 reais) e descarregamento de previsões.

---

## 14. Figuras e Visualizações

O directório `resultados/figuras/` mantém as 6 figuras canónicas do projecto:
1. `01_histograma_resistividade.png`: Sobreposição de densidades de probabilidade de $\log_{10}(\rho)$ por litologia.
2. `02_confusao_T1.png`: Desempenho do Random Forest nas 7 classes geológicas de camada.
3. `03_confusao_T2.png`: Matriz de confusão ordinal do potencial aquífero.
4. `04_profundidade_scatter.png`: Dispersão de profundidade prevista vs. real com envolvente de $\pm 3\text{ m}$.
5. `05_importancia_T1.png`: Importância por permutação das 15 características mais determinantes.
6. `06_loso_cenarios.png`: Robustez do modelo perante cenários geológicos completamente novos em Leave-One-Scenario-Out.

---

## 15. Limitações do Sistema

Em estrito respeito pelos critérios de rigor científico e transparência hidrogeológica, destacam-se as seguintes limitações estruturais:

1. **Preponderância Estratigráfica da Camada 3 (C5):**
   Na parametrização do simulador sintético, 72,7% dos aquíferos úteis (810 de 1 114 SEVs com aquífero) localizam-se na **Camada 3**. Esta forte regularidade estratigráfica pode induzir um viés posicional nos modelos supervisionados. Em terrenos reais com aquíferos empoleirados na camada 2 ou aquíferos cársicos profundos na camada 4/5, a predição deve ser validada cautelosamente.
2. **Equivalência Simulada entre T3b e T3a:**
   O simulador não modela a piezometria sob pressão de horizontes artesianos. Portanto, o nível freático predito pelo modelo aproxima o topo geométrico saturado e não o nível estático que estabilizaria num furo entubado.
3. **Inversões Reais Preliminares:**
   As SEVs reais foram invertidas com modelos simples de 3 a 4 camadas e posteriormente adaptadas a 5 camadas para inferência. A camada resistiva inferior da SEV04 (3 000 $\Omega\cdot\text{m}$) é um limite numérico imposto e não está resolvida pelos dados actuais.
4. **Dependência de Dados de Furo:**
   Nenhum modelo de resistividade eléctrica substitui perfurações mecânicas, amostragem físico-química e ensaios de caudal em ambiente real.

---

## 16. Referências

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785–794.
- Fetter, C. W. (2001). *Applied Hydrogeology* (4ª ed.). Prentice Hall.
- Gómez-Escalonilla, V., Martínez-Santos, P. e Martín-Loeches, M. (2022). Preprocessing approaches in machine-learning-based groundwater potential mapping. *Hydrology and Earth System Sciences*, 26(2).
- Maillet, R. (1947). The fundamental equations of electrical prospecting. *Geophysics*, 12(4), 529–556.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill, New York.
- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied Geophysics* (2ª ed.). Cambridge University Press.
- Zohdy, A. A. R. (1989). A new method for the automatic interpretation of Schlumberger sounding curves. *Geophysics*, 54(2), 245–253.

---
*Relatório técnico actualizado em 2026 para a versão v3.*
*Todos os valores numéricos reportados foram extraídos de `resultados/metricas.csv`, `resultados/comparacao_modelos.csv`, `resultados/previsoes_sev_reais.csv`, `resultados/validacao_furos.csv`, `resultados/cm_T5_xgb.csv` e `resultados/resumo_sev.csv`.*
