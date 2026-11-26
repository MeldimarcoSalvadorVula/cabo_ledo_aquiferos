# Relatório Didáctico — Sistema de Modelagem Hidrogeológica de Aquíferos em Cabo Ledo (v3)

**Projecto Académico · 2026**
**Área: Geofísica Aplicada · Hidrogeologia · Aprendizagem Automática**

> **Aviso Importante.** Todos os dados de treino e teste deste sistema são simulados computacionalmente (semente `42` no conjunto `v2` de 1 500 SEVs; conjunto calibrado `A6` de 600 SEVs; 40 furos de pesquisa simulados). A versão 3 integra os dados brutos de campo de 4 sondagens reais SuperSting R8-IP (`SEV01`, `SEV02`, `SEV04` e `SEV3`). Os resultados obtidos nas SEVs reais constituem uma **inversão preliminar, sem verdade de campo — NÃO é validação**. Dados reais e simulados nunca se misturam nem se confundem em nenhuma análise.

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
13. [O Dashboard v3.6 — Guia Completo](#13-o-dashboard-v36--guia-completo)
14. [Figuras e Visualizações](#14-figuras-e-visualizações)
15. [Limitações do Sistema](#15-limitações-do-sistema)
16. [Referências](#16-referências)

---

## 1. Objectivo do Projecto

O projecto visa desenvolver e validar um **sistema metodológico assistido por aprendizagem automática (*machine learning*)** para avaliação do potencial aquífero na região de **Cabo Ledo, Província de Luanda / Icolo e Bengo, Angola**, a partir de **Sondagens Eléctricas Verticais (SEV)**.

### Problema Central
A prospecção hidrogeológica em terrenos sedimentares costeiros em Angola depende da interpretação manual de curvas e perfis de resistividade eléctrica 1D. Trata-se de um processo lento, com subjectividade na escolha de modelos de inversão e na correlação litológica. O sistema estrutura este fluxo em tarefas automatizadas e reprodutíveis:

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
6. **T6 / AHP — Potencial aquífero por camada:** classificação directa e avaliação multicritério híbrida AHP (actualmente em modo PROVISÓRIO).
7. **Verificação de Domínio:** teste de proximidade entre curvas de campo e o espaço amostral simulado (`v2` e `v2+calibrado`) para assinalar eventuais extrapolações.

---

## 2. Enquadramento Teórico

### 2.1. Hidrogeologia de Cabo Ledo
Cabo Ledo localiza-se na faixa litoral da Bacia Sedimentar do Kwanza. A estratigrafia regional caracteriza-se por alternâncias de areias e arenitos quaternários/terciários, intercalações margosas e argilosas impermeabilizantes, bancadas de calcários porosos ou cársicos, e folhelhos basais com teores de gesso. A presença do Oceano Atlântico a oeste e de lagoas costeiras a este impõe uma forte componente hidroquímica ligada à intrusão marinha e cunhas salinas.

### 2.2. Resistividade Eléctrica e Físico-Química dos Aquíferos
A **resistividade eléctrica aparente** ($\rho_a$, em $\Omega\cdot\text{m}$) reflecte a resistividade intrínseca dos minerais e, fundamentalmente, a resistividade da água intersticial e a porosidade eficaz (Lei de Archie). A tabela seguinte resume os valores simulados obtidos em `data/treino/treino_camadas.csv`:

| Material Geológico | $\rho$ de Referência ($\Omega\cdot\text{m}$) | $\rho$ Simulada: Mediana (p5–p95) | Significado Hidrogeológico |
|:-------------------|:--------------------------------------------|:----------------------------------|:---------------------------|
| Areia seca | 100 – 5 000 | 109 (36 – 356) | Zona vadosa; sem água útil |
| Areia c/ água doce | 30 – 200 | 37 (18 – 117) | **Aquífero produtivo principal** |
| Areia c/ água salobra | 5 – 30 | 9,8 (3,2 – 30) | Aquífero com restrições de uso |
| Areia c/ água salgada | 0,5 – 5 | 1,8 (0,8 – 4,6) | Água inaproveitável; cunha salina |
| Argila | 1 – 20 | 3,4 (1,1 – 12) | Aquicludo / barreira impermeável |
| Calcário saturado | 50 – 500 | 103 (8,0 – 1 166) | Aquífero fissurado / cársico |
| Folhelho gipsífero | 5 – 100 | 14 (5,9 – 36) | Substrato impermeável de base |

*Nota Geofísica:* Existe sobreposição entre argila (mediana 3,4 $\Omega\cdot\text{m}$) e areia saturada com água salgada (mediana 1,8 $\Omega\cdot\text{m}$), constituindo a principal ambiguidade resolvida pelos modelos através de contrastes verticais e posição estratigráfica.

---

## 3. O Que é uma SEV

### 3.1. Princípio Físico e Dispositivo Schlumberger
Uma Sondagem Eléctrica Vertical (SEV) injecta corrente $I$ através dos eléctrodos externos $A$ e $B$ e mede a diferença de potencial $\Delta V$ entre os eléctrodos centrais $M$ e $N$. A resistividade aparente é dada por:

$$\rho_a = K \cdot \frac{\Delta V}{I}, \quad \text{onde} \quad K = \frac{\pi (L^2 - a^2)}{2a}$$

sendo $L = AB/2$ e $a = MN/2$. O aumento progressivo de $AB/2$ amplia a profundidade de investigação.

### 3.2. Da Inversão 1D ao Perfil Estratigráfico
A curva $(\rho_a \text{ vs } AB/2)$ é invertida em modelo 1D de degraus $(\rho_i, h_i)$. Como os modelos ML exigem exactamente **5 camadas** (4 camadas superiores + substrato semi-infinito), as inversões reais de 3–4 camadas seleccionadas por BIC são subdivididas em 5 linhas apenas para alimentação do pipeline (`sev_reais_inversao_5camadas.csv`).

---

## 4. Descrição dos Dados (Simulados e Reais)

O projecto segue uma política estrita de segregação de dados em três directórios de `data/`:

| Directório | Ficheiros Principais | Papel no Pipeline |
|:-----------|:---------------------|:------------------|
| `data/treino/` | `treino_sev.csv` (1 500 × 46 col.), `treino_camadas.csv` (7 500 × 23 col.), `treino_sev_calibrado.csv` (600 SEVs), `treino_camadas_calibrado.csv` (3 000 camadas), `variaveis.json` | Treino, validação cruzada e teste de todos os modelos ML |
| `data/real/` | 4 ficheiros brutos SuperSting (`SEV01.stg`, `SEV02.stg`, `SEV04.stg`, `SEV3.stg`), `sev_reais_curvas.csv`, `sev_reais_inversao_preliminar.csv`, `sev_reais_inversao_5camadas.csv`, templates GPS, furos e AHP | Verificação de domínio e inferência operacional |
| `data/_fonte_simulacao/` | `sev_auditoria_simulacao.csv`, `sev_curvas.csv`, `calibrado_curvas.csv`, `calibrado_auditoria.csv`, `furos_simulados.csv`, `parametros_simulacao.json`, `gps_ficticio.csv` | Auditoria, reprodutibilidade e testes do pipeline |

### 4.1. Cenários Geológicos Simulados (`v2`, 1 500 SEVs)
Distribuição em `data/_fonte_simulacao/sev_auditoria_simulacao.csv`:

| Cenário Geológico | N.º SEVs | Arquitectura e Hidrogeologia |
|:------------------|:--------:|:-----------------------------|
| `lente_agua_doce` | 234 | Areia seca, transição vadosa, areia saturada c/ água doce (SDT 150–1 000 mg/L), argila e folhelho. |
| `cunha_salina` | 233 | Areia saturada com água marinha/salgada, argila ou substrato folhelhoso. Sem potencial. |
| `aquifero_salobro` | 211 | Perfil análogo à lente doce, mas com água salobra (SDT 1 000–10 000 mg/L). |
| `aquifero_superficial` | 179 | Aquífero livre pouco profundo abaixo de areia eólica/aluvionar fina. |
| `calcario_aquifero` | 154 | Bancada de calcário saturado sobre argilas basais. |
| `argila_superficial` | 143 | Argila espessa à superfície capeando areias saturadas confinadas. |
| `aquifero_confinado_profundo` | 125 | Areia seca, argila impermeabilizante e aquífero profundo. |
| `sanduiche_doce_argila_salgada` | 111 | Areia doce protegida por argila sobre horizonte salgado inferior. |
| `sem_aquifero` | 110 | Areias secas de grande espessura sobre argilas e folhelhos sem aquífero útil. |

Além do conjunto `v2`, o módulo `src/gerar_calibrado.py` gera **600 SEVs calibradas (`A6`)** utilizando as aberturas $(AB/2, MN/2)$ reais, ruído gaussiano realista, desvios estáticos por $MN$ e inversão 1D livre por BIC com transferência de rótulos por sobreposição.

### 4.2. Dados Reais de Campo (SuperSting R8-IP)
Foram disponibilizados 4 ficheiros brutos adquiridos com equipamento **SuperSting R8-IP**:

1. **Verificação dos Registos:** Confirmou-se que $\rho_a = K \cdot \Delta V / I$ com erro nulo em todos os registos.
2. **Caso SEV3 (Incompleta):** O ficheiro `SEV3.stg` contém apenas 19 leituras ($AB/2$ de 600 a 850 m, $MN/2 = 75\text{ m}$), cópia exacta do segmento final de `SEV01.stg` (etiqueta `"SEV3.3"`). Faltam `SEV3.1` e `SEV3.2`. É tratada como `SEV3_parcial`: **não é invertida nem sujeita a previsão**.
3. **Correspondência com o Relatório (Pendente):** Nos ficheiros `.stg`, $AB/2_{\max}$ após QC atinge **550 m** (`SEV01`), **500 m** (`SEV02`) e **700 m** (`SEV04`). No relatório preliminar de campo eram referidos $AB$ máximos de 1 000, 1 000, 1 750 e 1 500 m.
4. **Controlo de Qualidade (QC em `sev_reais_curvas.csv`):**
   - **SEV01:** 80 registos totais, **17 excluídos** por QC, 63 válidos (39 pontos $AB/2$ únicos na inversão).
   - **SEV02:** 45 registos totais, **5 excluídos** por QC, 40 válidos (36 pontos $AB/2$ únicos) — pior caso em $AB/2 = 350\text{ m}$ (66–76 $\text{k}\Omega\cdot\text{m}$ com 16 mA).
   - **SEV04:** 73 registos totais, **8 excluídos** por QC, 65 válidos (42 pontos $AB/2$ únicos).
   - **SEV3 (`SEV3_parcial`):** 19 registos totais, **4 excluídos** por QC, 15 válidos (não invertida).
5. **Inversão Preliminar 1D (`sev_reais_inversao_preliminar.csv` e `sev_reais_inversao_5camadas.csv`):**
   - `SEV01`: 4 camadas por BIC, ajuste RMS = **8,3%** (39 pontos únicos); subdividida para 5 camadas na camada 3 ($\rho = 10,2\text{ }\Omega\cdot\text{m}$).
   - `SEV02`: 3 camadas por BIC, ajuste RMS = **12,1%** (36 pontos únicos); camada 2 ($\rho = 12,9\text{ }\Omega\cdot\text{m}$) subdividida em três horizontes equivalentes.
   - `SEV04`: 4 camadas por BIC, ajuste RMS = **14,4%** (42 pontos únicos) — substrato original imposto no limite de **3 000 $\Omega\cdot\text{m}$** não resolvido; limitado a **20 $\Omega\cdot\text{m}$** na versão de 5 camadas.

---

## 5. Variáveis (Features) e a Sua Importância

O vector de características por SEV (`sev_base`, **28 variáveis**) inclui $\log_{10}(\rho_1\dots\rho_5)$, espessuras $h_1\dots h_4$, bases $z_1\dots z_4$, parâmetros Dar-Zarrouk ($S_{\text{total}}, T_{\text{total}}, \log_{10}\rho_L, \log_{10}\rho_T, \lambda$), índices extremos (`Idx_Min_Rho`, `Idx_Max_Rho`), extremos de $\rho$ e $\rho_a$, código de curva (`Curve_Type_Code`), inclinação terminal (`Slope_Tail_rhoa`) e `Fit_RMS_Percent`. As features de camada (`camadas_base`, **15 variáveis**) representam propriedades locais, gradientes, contrastes logarítmicos e condutância acumulada.

### Importância por Permutação (`resultados/importancia_variaveis.csv`)
O sistema calcula importância por permutação no conjunto de teste (`n_repeats = 10`, SEED 42):
- **T1 (Camadas, RF `ctx0`):** `log10_Resistivity` (**0,0915** ±0,0059), `Layer_Index` (**0,0740** ±0,0041), `Transverse_Resistance_Ohm_m2` (**0,0216** ±0,0053), `Resistivity_Gradient_Below` (**0,0181** ±0,0033) e `Log_Contrast_Below` (**0,0173** ±0,0037).
- **T2 (Potencial, RF `ctx0`):** `log10_rho_3` (**0,2307** ±0,0170), `h_3` (**0,0440** ±0,0136), `base_3` (**0,0207** ±0,0153), `log10_rho_2` (**0,0190** ±0,0087) e `log10_rho_4` (**0,0170** ±0,0046).
- **T5 (Tipo de Aquífero, ganho XGBoost `T5_xgb`):** `Idx_Min_Rho` (0,255), `Idx_Max_Rho` (0,113), `log10_rho_2` (0,085), `log10_rho_3` (0,076) e `log10_rho_4` (0,048).

---

## 6. Pipeline de Aprendizagem Automática

### 6.1. Partição Estrita sem Fuga de Dados
- `GroupShuffleSplit` por `SEV_ID` com 80% treino (1 200 SEVs / 6 000 camadas no conjunto `v2`; 480 SEVs / 2 400 camadas no `calibrado`) e 20% teste cego (300 SEVs / 1 500 camadas no `v2`; 120 SEVs / 600 camadas no `calibrado`).
- Nenhuma coluna `y_*`, `Scenario` ou `Fonte_Simulacao` entra na matriz de atributos $X$.

### 6.2. Contexto Geográfico (`ctx0` vs `ctx1`) e Inferência Final (`v2+calibrado`)
Como as SEVs reais ainda não possuem GPS definitivo, os modelos operacionais são obrigatoriamente `ctx0` (sem `Dist_Costa_m` nem `Dist_Lagoa_m`). O benchmark `resultados/metricas.csv` compara algoritmos sobre `v2`, enquanto os modelos aplicados às SEVs reais (`modelos/v2cal/`) são treinados em `v2+calibrado` (sem contexto geográfico) para reforçar a generalização perante ruído e inversão real.

---

## 7. Modelos Utilizados (RF, XGBoost e SVM)

1. **Random Forest (RF):** 200 árvores, `min_samples_leaf=2`, `class_weight="balanced"` (classificação).
2. **XGBoost (XGB):** 300 estimadores, `max_depth=5`, `learning_rate=0.06` (clf) / `0.05` (reg).
3. **SVM / SVR:** `Pipeline(SimpleImputer(median) → StandardScaler → SVC/SVR(kernel="rbf", C=10))`.
4. **Linhas de Base:** classe maioritária ou média do treino.

---

## 8. Treino dos Modelos e Novas Tarefas v3

### T5 — Tipo de Aquífero Provável (`y_Aquifer_Type`)
Distribuição no conjunto `v2` (1 500 SEVs):
- `livre`: 735 SEVs (49,0%)
- `salino_costeiro`: 233 SEVs (15,5%)
- `calcario`: 154 SEVs (10,3%)
- `semiconfinado`: 143 SEVs (9,5%)
- `confinado`: 125 SEVs (8,3%)
- `sem_aquifero`: 110 SEVs (7,3%)

### T3b a T3e — Regressões Adicionais de Profundidade e Espessura
- **T3b — Nível Freático (`y_Depth_Water_Table_m`):** topo da zona saturada. *(Nos dados simulados coincide com `y_Depth_To_Aquifer_Top_m`, diferença máxima 0,0006 m; não representa o nível piezométrico em aquíferos confinados).*
- **T3c — Espessura do Aquífero (`_espessura_aquifero`).**
- **T3d — Topo da Argila (`y_Depth_Clay_Top_m`).**
- **T3e — Topo do Substrato (`y_Depth_Substrate_Top_m`).**

---

## 9. Avaliação Pós-Treino e Validações

### 9.1. Validação com Furos Simulados (`resultados/validacao_furos.csv`, Fix C1)
O SDT medido nos 40 furos simulados é comparado contra a **previsão efectiva do modelo `T4_rf`** aplicado às camadas da SEV vizinha:
- **Conjunto de Teste ($n=6$ furos em SEVs não vistas):** MAE profundidade = **2,19 m**; dentro de $\pm 3\text{ m}$ = **75,0%**; exactidão classe água T4 = **50,0%** ($n=4$ com aquífero); Spearman caudal vs previsão = `0,655` ($p = 0,158$).
- **Conjunto de Treino ($n=34$ furos, verificação de consistência):** MAE profundidade = **1,52 m**; dentro de $\pm 3\text{ m}$ = **88,0%**; exactidão T4 = **68,0%** ($n=25$); Spearman = `0,913`.

### 9.2. Verificação de Domínio (`resultados/dominio_calibrado.csv`, `resultados/previsoes_sev_reais.csv`)
Distância euclidiana em $\log_{10}(\rho_a)$ interpolada em $AB/2 = 5, 20, 100 \text{ e } 300\text{ m}$.
- **Limiar P95 LOO (`v2`):** **0,2260**; **Limiar P95 LOO (`v2+calibrado`):** **0,2178**.
- **SEV01:** distância `v2` = **0,1775** → `v2+calibrado` = **0,1315** $\le 0,2178$ (`Dentro_do_dominio = 1`); vizinhos próximos $<0,25$ sobem de 1/1500 para 14/599 no calibrado; 30 vizinhos mais próximos: `tipo_real_lente_fina` (11), `tipo_real_arenoso_salobro` (10), `tipo_real_argiloso` (6), `argila_superficial` (3).
- **SEV02:** distância `v2` = **0,1281** → `v2+calibrado` = **0,0923** $\le 0,2178$ (`Dentro_do_dominio = 1`); 30 vizinhos: `tipo_real_lente_fina` (15), `tipo_real_arenoso_salobro` (6), `argila_superficial` (5), `tipo_real_argiloso` (3), `aquifero_salobro` (1).
- **SEV04:** distância `v2` = **0,1218** (calibrado isolado **0,1428**, combinado **0,1218** $\le 0,2178$, `Dentro_do_dominio = 1`); 30 vizinhos: `argila_superficial` (12), `aquifero_superficial` (6), `tipo_real_lente_fina` (5), `tipo_real_arenoso_salobro` (3), `tipo_real_argiloso` (2), `calcario_aquifero` (1), `aquifero_salobro` (1).

---

## 10. Resultados e Comparação de Modelos

Valores extraídos directamente de `resultados/metricas.csv`, `resultados/cm_T5_xgb.csv`, `resultados/comparacao_calibrado.csv` e `resultados/loso_resultados.csv`:

### 10.1. Painel de Classificação (Teste `v2`, 300 SEVs / 1 500 camadas)

| Tarefa | Modelo | Exactidão (IC 95%) | F1-macro (IC 95%) | Cohen's Kappa | Erro Grave |
|:-------|:-------|:------------------:|:-----------------:|:-------------:|:----------:|
| **T1 — Camada** | **Random Forest (ctx0)** | **0,9033** [0,887–0,919] | **0,8095** [0,772–0,841] | **0,8754** | — |
| | XGBoost (ctx0, CV ✓) | 0,8933 [0,877–0,908] | 0,7831 [0,742–0,816] | 0,8617 | — |
| | SVM (ctx0) | 0,8693 [0,850–0,887] | 0,7580 [0,719–0,791] | 0,8331 | — |
| | Baseline | 0,3513 | 0,0743 | 0,0000 | — |
| **T2 — Potencial** | **Random Forest (ctx0)** | **0,7700** [0,723–0,820] | **0,7383** [0,684–0,788] | **0,6241** | **6,33%** |
| | XGBoost (ctx0, CV ✓) | 0,7467 [0,697–0,797] | 0,7105 [0,653–0,764] | 0,5846 | 6,33% |
| | SVM (ctx0) | 0,6933 [0,640–0,743] | 0,6570 [0,599–0,711] | 0,5126 | **5,33%** |
| | Baseline | 0,5000 | 0,2222 | 0,0000 | 25,67% |
| **T5 — Tipo Aquífero** | **XGBoost (CV ✓)** | **0,8100** [0,760–0,850] | **0,7698** [0,701–0,821] | **0,7269** | — |
| | Random Forest | 0,7567 [0,710–0,800] | 0,7239 [0,656–0,771] | 0,6731 | — |
| | SVM | 0,7400 [0,683–0,790] | 0,7085 [0,641–0,766] | 0,6361 | — |
| | Baseline | 0,4967 | 0,1106 | 0,0000 | — |
| **T6 — Potencial Camada** | **Random Forest directo** | **0,8793** [0,863–0,895] | **0,8750** [0,857–0,891] | **0,8132** | 4,40% |
| | XGBoost directo (CV ✓) | 0,8787 [0,860–0,897] | 0,8738 [0,854–0,893] | 0,8106 | 4,53% |
| | Híbrido AHP (PROVISÓRIO) | 0,8633 [0,845–0,879] | 0,8548 | 0,7880 | **4,13%** |

#### Matriz de Confusão de T5 (`resultados/cm_T5_xgb.csv`, Teste $n=300$)

| Real \ Previsto | Calcário | Confinado | Livre | Salino Costeiro | Sem Aquífero | Semiconfinado | Recall |
|:----------------|:--------:|:---------:|:-----:|:---------------:|:------------:|:-------------:|:------:|
| **Calcário** ($n=17$) | **9** | 0 | 8 | 0 | 0 | 0 | 52,9% |
| **Confinado** ($n=32$) | 1 | **26** | 4 | 0 | 1 | 0 | 81,2% |
| **Livre** ($n=149$) | 3 | 2 | **122** | 13 | 7 | 2 | 81,9% |
| **Salino Costeiro** ($n=53$) | 0 | 0 | 6 | **46** | 0 | 1 | 86,8% |
| **Sem Aquífero** ($n=17$) | 1 | 1 | 2 | 0 | **13** | 0 | 76,5% |
| **Semiconfinado** ($n=32$)| 1 | 0 | 4 | 0 | 0 | **27** | 84,4% |

*Calibração (`resultados/brier_ece.csv`):* A calibração isotónica reduz o ECE de **0,0560 → 0,0198** em T1 (`Brier 0,1563 → 0,1470`) e de **0,1229 → 0,0598** em T2 (`Brier 0,3550 → 0,3349`).

### 10.2. Painel de Regressão (Teste `v2`)

| Tarefa | Modelo | MAE (IC 95%) | $R^2$ | $\pm 3\text{ m}$ | $\pm 20\%$ |
|:-------|:-------|:------------:|:-----:|:----------------:|:----------:|
| **T3a — Topo Aquífero** | **Duas Etapas (CV ✓)** | **3,131 m** [2,03–4,49] | 0,5052 | **83,48%** | **85,27%** |
| | XGBoost (`ctx0`) | 4,142 m [3,38–5,05] | **0,7379** | 62,05% | 54,02% |
| | XGBoost (`ctx1`) | 4,238 m [3,46–5,11] | 0,7323 | 61,61% | 57,59% |
| | SVM (`ctx0`) | 4,483 m [3,77–5,19] | 0,7081 | 57,14% | 51,34% |
| | Random Forest (`ctx0`) | 4,494 m [3,71–5,55] | 0,6708 | 57,59% | 58,48% |
| **T3b — Nível Freático** | **XGBoost (`ctx0`)** | **3,842 m** [3,26–4,49] | **0,7127** | **65,72%** | 57,24% |
| | Random Forest (`ctx0`, CV ✓) | 4,328 m [3,65–5,07] | 0,6198 | 61,84% | **61,48%** |
| | SVM (`ctx0`) | 4,404 m [3,76–5,15] | 0,6514 | 61,48% | 57,95% |
| **T3c — Espessura Aquífero** | **Duas Etapas** | **3,658 m** | **0,7874** | **62,05%** | **69,64%** |
| | XGBoost (`ctx0`, CV ✓) | 4,439 m [3,83–5,05] | 0,7627 | 50,00% | 61,61% |
| | Random Forest (`ctx0`) | 4,602 m [4,02–5,16] | 0,7489 | 50,45% | 59,38% |
| **T3d — Topo da Argila** | **Random Forest (`ctx0`, CV ✓)** | **4,934 m** [4,22–5,78] | **0,7832** | **52,24%** | **64,93%** |
| | XGBoost (`ctx0`) | 5,215 m [4,44–6,04] | 0,7749 | 48,51% | 59,70% |
| **T3e — Topo Substrato** | **XGBoost (`ctx0`)** | **14,605 m** [12,93–16,26] | **0,7245** | **15,11%** | 71,22% |
| | Random Forest (`ctx0`, CV ✓) | 14,855 m [13,11–16,48] | 0,7102 | 13,31% | **72,66%** |
| **T4 — Salinidade (SDT)** | **Random Forest (`ctx1`)** | **2 721 mg/L** [2430–3001] | **0,8463** | — | — |
| | Random Forest (`ctx0`, CV ✓) | 2 798 mg/L [2481–3096] | 0,8405 | — | — |
| | XGBoost (`ctx1` / `ctx0`) | 2 745 / 2 856 mg/L | 0,8410 / 0,8305 | — | — |
| | SVM (`ctx1` / `ctx0`) | 7 505 / 7 351 mg/L | -0,1885 / -0,1519 | — | — |

Em escala $\log_{10}(\text{SDT})$ (`resultados/t4_log10_classes.csv`), `T4_rf` obtém $\text{MAE} = 0,2335$ com **79,32%** de acerto na classe hidroquímica (`T4_rf_ctx0`: MAE = `0,2365`, acerto = `79,04%`).

### 10.3. Comparação Calibrada (`A6`) e Generalização LOSO
- **Treino `v2` vs `calibrado` vs `v2+calibrado` (`resultados/comparacao_calibrado.csv`):** Em `T2_potencial`, um modelo treinado apenas em `v2` cai de `0,770` (teste `v2`) para `0,575` no teste calibrado (`RF`). O treino combinado `v2+calibrado` com XGBoost atinge **0,750** no teste `v2` e sobe para **0,692** no teste calibrado.
- **LOSO (`resultados/loso_resultados.csv`):** Ao reter um cenário inteiro fora do treino, a exactidão média de `T2` é **0,5607** (melhor: `cunha_salina = 0,9056`; pior: `aquifero_confinado_profundo = 0,2720`) e a de `T5` é **0,2460** (pois tipos de aquífero associados a um único cenário nunca foram vistos no treino).

---

## 11. Avaliação Multicritério AHP (Potencial por Camada)

O módulo `src/potencial_ahp.py` implementa o **Analytic Hierarchy Process (AHP)** (Saaty, 1980) sobre 7 critérios: `Resistividade`, `Espessura`, `Profundidade`, `Contraste_Topo`, `Contraste_Base`, `Qualidade_Agua_Provavel` e `Posicao_Estratigrafica`.

> **Modo PROVISÓRIO Obrigatório:** O ficheiro `data/real/ahp_matriz_TEMPLATE.csv` encontra-se vazio. Na ausência de uma matriz preenchida pelo autor, o sistema opera com pesos iguais ($w_i = 1/7$). Em 1 000 perturbações Dirichlet (`resultados/ahp_sensibilidade.json`), **22,54%** das camadas mudam de classe em média (P5–P95: **0,75%–46,6%**), e a concordância do melhor horizonte AHP com `y_Potencial` global é de **27,6%**.

---

## 12. Resultados e Previsões nas SEVs Reais

As 3 sondagens invertidas foram avaliadas pelos modelos finais `v2+calibrado` sem contexto geográfico (`modelos/v2cal/`). Todos os números abaixo provêm de `resultados/previsoes_sev_reais.csv` e `resultados/previsoes_camadas_reais.csv`:

### Ficha SEV01
- **Localização:** Cabo Ledo (coordenadas GPS pendentes).
- **Dados e Inversão:** 80 registos (63 QC válidos → 39 pontos $AB/2$ únicos, $AB/2_{\max} = 550\text{ m}$); 4 camadas BIC divididas em 5 para inferência ($\text{RMS} = 8,3\%$).
- **Verificação de Domínio:** Distância `v2+calibrado` = **0,1315** ($\le 0,2178$) / `v2` = **0,1775** $\rightarrow$ **Dentro do domínio**.
- **Potencial (T2 `v2cal_cal`):** `medio` (Confiança: **45,8%** — *resultado incerto*).
- **Tipo de Aquífero (T5 `v2cal`):** `livre` (Confiança: **99,0%**).
- **Qualidade da Água Indicativa (T4 ML):** `salobra` (SDT indicativo = **3 229,1 mg/L**). *(Requer análise físico-química).*
- **Profundidades e Intervalo CV (80%):**
  - Topo do aquífero: **4,0 m** [0,4 – 6,8 m];
  - Nível freático: **3,6 m** [0,3 – 5,8 m];
  - Espessura prevista: **29,3 m** [21,7 – 37,1 m] (base prevista / furo sugerido: **33,3 m**);
  - Topo da argila: **30,6 m** [22,1 – 39,0 m];
  - Topo do substrato: **173,2 m** [145,7 – 201,5 m].
- **AHP (PROVISÓRIO):** `alto` (score **0,8167**, camada 3, transmissividade estimada **6,54 – 6 540 m²/dia**).
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

### Ficha SEV02
- **Localização:** Cabo Ledo (coordenadas GPS pendentes).
- **Dados e Inversão:** 45 registos (40 QC válidos → 36 pontos $AB/2$ únicos, $AB/2_{\max} = 500\text{ m}$); 3 camadas BIC divididas em 5 ($\text{RMS} = 12,1\%$).
- **Verificação de Domínio:** Distância `v2+calibrado` = **0,0923** ($\le 0,2178$) / `v2` = **0,1281** $\rightarrow$ **Dentro do domínio** (perfil mais próximo do conjunto calibrado).
- **Potencial (T2 `v2cal_cal`):** `medio` (Confiança: **66,6%**).
- **Tipo de Aquífero (T5 `v2cal`):** `livre` (Confiança: **97,7%**).
- **Qualidade da Água Indicativa (T4 ML):** `salobra` (SDT indicativo = **2 130,2 mg/L**). *(Requer análise físico-química).*
- **Profundidades e Intervalo CV (80%):**
  - Topo do aquífero: **3,5 m** [0,3 – 6,2 m];
  - Nível freático: **4,5 m** [0,6 – 7,2 m];
  - Espessura prevista: **57,9 m** [50,3 – 65,7 m] (base prevista / furo sugerido: **61,4 m**);
  - Topo da argila: **49,0 m** [40,6 – 57,5 m];
  - Topo do substrato: **196,9 m** [169,3 – 225,1 m].
- **AHP (PROVISÓRIO):** `alto` (score **0,8378**, camada 4, transmissividade estimada **4,03 – 4 026 m²/dia**).
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

### Ficha SEV04
- **Localização:** Cabo Ledo (coordenadas GPS pendentes).
- **Dados e Inversão:** 73 registos (65 QC válidos → 42 pontos $AB/2$ únicos, $AB/2_{\max} = 700\text{ m}$); 4 camadas BIC ($\text{RMS} = 14,4\%$, substrato não resolvido limitado a 20 $\Omega\cdot\text{m}$ na versão de 5 camadas).
- **Verificação de Domínio:** Distância `v2+calibrado` = **0,1218** ($\le 0,2178$) / `v2` = **0,1218** $\rightarrow$ **Dentro do domínio**.
- **Potencial (T2 `v2cal_cal`):** `baixo` (Confiança: **79,0%**).
- **Tipo de Aquífero (T5 `v2cal`):** `salino_costeiro` (Confiança: **56,1%**).
- **Qualidade da Água Indicativa (T4 ML):** `salobra` (SDT indicativo = **3 764,7 mg/L**). *(Requer análise físico-química).*
- **Profundidades e Intervalo CV (80%):**
  - Topo do aquífero: **5,3 m** [0,8 – 8,9 m];
  - Nível freático: **29,9 m** [23,5 – 35,1 m];
  - Espessura prevista: **40,7 m** [33,1 – 48,4 m] (sem profundidade de furo sugerida devido a potencial baixo);
  - Topo da argila: **47,0 m** [38,6 – 55,5 m];
  - Topo do substrato: **150,8 m** [123,2 – 179,0 m].
- **AHP (PROVISÓRIO):** `medio` (score **0,4417**, camada 1; $T = 0,0\text{ m}^2\text{/dia}$).
- **Aviso:** *Inversão preliminar, sem verdade de campo — NÃO é validação.*

---

## 13. O Dashboard v3.6 — Guia Completo

O dashboard (`app/app_streamlit.py`) opera em modo único centrado exclusivamente nas **SEVs reais de campo**, sem painel administrativo nem palavras-passe no código, estruturado em **7 separadores**:

1. **Visão Geral:** KPIs operacionais das SEVs reais, mapa Leaflet sobre Cabo Ledo (fronteira e filtro por classe; edita coordenadas GPS pendentes), distribuição e confiança T2, e tabela resumo.
2. **Modelos:** Secção 1 (Classificação T1/T2/T5 com matrizes de confusão reais, calibração Brier/ECE, permutação + LOSO e comparação dos modelos base v2 nas SEVs reais), Secção 2 (Regressão T3a–e / T4 com dispersão Real vs Previsto e resíduos), e Secção 3 (Impacto dos dados calibrados `A6` e verificação de domínio).
3. **Análise:** Ficha detalhada da SEV real seleccionada, curva de campo $(\rho_a \text{ vs } AB/2)$ com sinalizador QC, profundidades e metadados.
4. **Perfis:** Perfil geoeléctrico 1D em profundidade (5 camadas), classificação litológica por camada (`T1`) e inversão BIC original de 3–4 camadas.
5. **Profundidade:** Comparação gráfica e exportação CSV de nível freático, espessura, topo da argila e topo do substrato.
6. **Dados:** Tabela filtrável das SEVs reais, contagem QC por sondagem, edição de GPS pendente e upload de novas SEVs (`.stg`, `.csv`, `.xlsx` com limite de 5 MB e inversão preliminar em memória + armazenamento atómico via `src/armazenamento.py`).
7. **Sobre:** Metodologia, restrições e referências.

Na barra lateral estão disponíveis filtros persistentes e botões de exportação directa (`CSV`, `Excel`, modelo Excel `.xlsx` e pacote **Power BI `.pbip` em `BytesIO`** via `src/exportar_powerbi.py`).

---

## 14. Figuras e Visualizações

O directório `resultados/figuras/` contém as 6 figuras geradas automaticamente por `src/avaliar.py`:
1. `01_histograma_resistividade.png`: Sobreposição de densidades de $\log_{10}(\rho)$ por litologia.
2. `02_confusao_T1.png`: Matriz de confusão T1 (Random Forest, 7 classes).
3. `03_confusao_T2.png`: Matriz de confusão T2 (Random Forest, potencial).
4. `04_profundidade_scatter.png`: Dispersão Real vs Previsto com banda de $\pm 3\text{ m}$.
5. `05_importancia_T1.png`: Importância por permutação em T1.
6. `06_loso_cenarios.png`: Validação Leave-One-Scenario-Out por cenário geológico.

---

## 15. Limitações do Sistema

1. **Preponderância Estratigráfica da Camada 3 (C5):** Nos dados simulados `v2`, 72,7% dos aquíferos úteis (810 de 1 114 SEVs com aquífero) encontram-se na Camada 3, podendo induzir viés posicional.
2. **Equivalência Simulada entre T3b e T3a (N4):** `y_Depth_Water_Table_m` aproxima o topo da zona saturada e não representa nível piezométrico em aquíferos confinados.
3. **Inversões Reais Preliminares:** As SEVs reais possuem 3–4 camadas BIC adaptadas a 5 camadas para compatibilidade; o substrato da SEV04 (3 000 $\Omega\cdot\text{m}$) é um limite imposto não resolvido.
4. **Modo AHP PROVISÓRIO e Ausência de Furos Reais:** Falta preencher `ahp_matriz_TEMPLATE.csv`, GPS definitivo e logs reais de furos para validação externa de campo.

---

## 16. Referências

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785–794.
- Fetter, C. W. (2001). *Applied Hydrogeology* (4ª ed.). Prentice Hall.
- Maillet, R. (1947). The fundamental equations of electrical prospecting. *Geophysics*, 12(4), 529–556.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill, New York.
- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied Geophysics* (2ª ed.). Cambridge University Press.
- Zohdy, A. A. R. (1989). A new method for the automatic interpretation of Schlumberger sounding curves. *Geophysics*, 54(2), 245–253.

---
*Relatório técnico sincronizado com `resultados/` e `data/` — v3.6.*
