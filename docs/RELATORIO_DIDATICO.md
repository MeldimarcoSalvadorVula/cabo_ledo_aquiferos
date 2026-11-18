# Relatório Didáctico — Sistema de Modelagem Hidrogeológica de Aquíferos em Cabo Ledo

**Projecto Académico · 2026**
**Área: Geofísica Aplicada · Hidrogeologia · Aprendizagem Automática**

> **Aviso.** Todos os dados utilizados neste sistema são simulados (gerados computacionalmente, semente 42). Os resultados demonstram e validam a metodologia; não devem ser usados para decisões de perfuração sem dados reais de campo.

---

## Índice

1. [Objectivo do Projecto](#1-objectivo-do-projecto)
2. [Enquadramento Teórico](#2-enquadramento-teórico)
3. [O Que é uma SEV](#3-o-que-é-uma-sev)
4. [Descrição dos Dados](#4-descrição-dos-dados)
5. [Variáveis (Features) e a Sua Importância](#5-variáveis-features-e-a-sua-importância)
6. [Pipeline de Aprendizagem Automática](#6-pipeline-de-aprendizagem-automática)
7. [Modelos Utilizados](#7-modelos-utilizados)
8. [Treino dos Modelos](#8-treino-dos-modelos)
9. [Avaliação Pós-Treino](#9-avaliação-pós-treino)
10. [Resultados e Métricas](#10-resultados-e-métricas)
11. [O Dashboard — Guia Completo](#11-o-dashboard--guia-completo)
12. [Figuras e Visualizações](#12-figuras-e-visualizações)
13. [Limitações e Trabalho Futuro](#13-limitações-e-trabalho-futuro)
14. [Referências](#14-referências)

---

## 1. Objectivo do Projecto

O projecto visa desenvolver uma **metodologia computacional** para avaliar o potencial de aquíferos na região de **Cabo Ledo, Angola**, utilizando dados de **Sondagens Eléctricas Verticais (SEV)** e algoritmos de **aprendizagem automática** (*machine learning*).

**Problema central:** A prospecção de água subterrânea em Angola depende tradicionalmente da interpretação manual de perfis geofísicos por especialistas. Este processo é lento, subjectivo e requer profissionais com formação avançada. O nosso sistema propõe automatizar parte desta análise, classificando:

- O **tipo de cada camada geológica** com base na sua resistividade eléctrica;
- O **potencial hidrogeológico** global de cada ponto de sondagem (baixo, médio ou alto);
- A **profundidade estimada** do topo do melhor aquífero;
- A **qualidade da água** (salinidade) das camadas saturadas.

**Resultado esperado:** Uma ferramenta de apoio à decisão que permite a um técnico, mesmo sem formação avançada em geofísica, obter uma avaliação preliminar do potencial hídrico de um local a partir dos resultados de uma SEV.

---

## 2. Enquadramento Teórico

### 2.1. Hidrogeologia da Região

Cabo Ledo situa-se na faixa costeira de Angola, a sul de Luanda. A geologia local inclui formações sedimentares com alternância de areias, argilas, calcários e folhelhos, em contextos que vão desde ambientes costeiros (com influência de cunha salina) até zonas interiores e lagunares.

A disponibilidade de água subterrânea depende da presença de **aquíferos** — camadas permeáveis (tipicamente areias ou calcários saturados) capazes de armazenar e transmitir água em quantidade utilizável. A qualidade da água é condicionada pela salinidade, especialmente em zonas próximas à costa onde a intrusão marinha pode contaminar os aquíferos com água salgada.

### 2.2. Resistividade Eléctrica e Geologia

A **resistividade eléctrica** (ρ, em Ω·m) é uma propriedade física que mede a resistência de um material à passagem de corrente eléctrica. No subsolo:

| Material | Resistividade Típica (Ω·m) | Significado Hidrogeológico |
|----------|---------------------------|--------------------------|
| Areia seca | 500 – 5 000 | Sem água — não é aquífero |
| Areia com água doce | 30 – 200 | **Aquífero de boa qualidade** |
| Areia com água salobra | 5 – 30 | Aquífero de qualidade limitada |
| Areia com água salgada | 0,5 – 5 | Água imprópria para consumo |
| Argila | 1 – 20 | Impermeável — barreira |
| Calcário saturado | 50 – 500 | Possível aquífero cársico |
| Folhelho gipsífero | 10 – 100 | Baixa permeabilidade |

A resistividade é a chave que liga a medição geofísica à informação hidrogeológica: **camadas com resistividade moderada (30–200 Ω·m) em areias são as mais favoráveis** para captação de água doce.

### 2.3. Método Científico Adoptado

O projecto segue a metodologia de **aprendizagem supervisionada**, onde:

1. **Geram-se dados sintéticos** com física realista (simulador com 9 cenários geológicos);
2. **Extraem-se variáveis** (features) dos perfis geofísicos;
3. **Treinam-se modelos** de classificação e regressão;
4. **Avaliam-se os modelos** com dados nunca vistos (conjunto de teste, 20%);
5. **Valida-se o pipeline** com furos simulados (prova de conceito);
6. **Futuro:** validação com dados reais de campo.

---

## 3. O Que é uma SEV

### 3.1. Princípio da Sondagem Eléctrica Vertical

Uma **Sondagem Eléctrica Vertical (SEV)** é uma técnica de prospecção geofísica que permite investigar a estrutura do subsolo sem escavar. O procedimento:

1. Colocam-se **quatro eléctrodos** na superfície do solo, alinhados: dois de corrente (A e B) e dois de potencial (M e N);
2. Injeta-se corrente eléctrica pelos eléctrodos A e B;
3. Mede-se a diferença de potencial nos eléctrodos M e N;
4. Calcula-se a **resistividade aparente** (ρₐ) a partir da geometria e das medições;
5. **Aumenta-se progressivamente** a separação AB/2 (de 1,5 m até 500–875 m), investigando camadas cada vez mais profundas;
6. Repete-se 9 pontos por década logarítmica com 5 aberturas de MN.

### 3.2. Da Curva à Inversão

A curva de campo (ρₐ vs AB/2) é submetida a um processo de **inversão numérica** que calcula o modelo de camadas 1D mais provável: quantas camadas, qual a resistividade e espessura de cada uma. No nosso sistema, usamos um modelo fixo de **5 camadas** (4 camadas + substrato semi-infinito).

A inversão introduz incerteza (erro típico de ±20–40% nas camadas intermédias), que é uma das razões pelas quais o machine learning é útil — pode aprender a lidar com esta incerteza de forma probabilística.

### 3.3. Profundidade de Investigação

A profundidade investigada é aproximadamente 0,4 × AB/2 (regra prática AB/5). Com AB/2 máximo de 500 m, investiga-se até ~200 m de profundidade. Esta é uma **estimativa**, não a profundidade exacta de uma camada.

---

## 4. Descrição dos Dados

### 4.1. Organização das Pastas

O projecto tem exactamente **3 pastas de dados**:

| Pasta | Conteúdo | Quem Usa |
|-------|----------|----------|
| `data/treino/` | Dados prontos para ML: `treino_camadas.csv` (7 500 linhas), `treino_sev.csv` (1 500 linhas), `variaveis.json` | Treino e avaliação |
| `data/real/` | 4 SEVs reais reconstituídas, furos reais (a confirmar) | Futuro — validação de campo |
| `data/_fonte_simulacao/` | Fonte dos dados simulados: curvas, camadas, auditoria, parâmetros, GPS fictício, furos simulados | Auditoria e reprodução |

### 4.2. Simulação dos Dados

Os 1 500 perfis de SEV foram gerados computacionalmente usando **9 cenários geológicos** realistas:

| Cenário | Descrição | N.º de SEVs |
|---------|-----------|-------------|
| `aquifero_superficial` | Aquífero de água doce raso (< 20 m) | ~167 |
| `aquifero_confinado_profundo` | Aquífero a > 50 m, confinado por argila | ~167 |
| `cunha_salina` | Intrusão marinha — camadas de água salgada | ~167 |
| `sem_aquifero` | Perfil sem aquífero utilizável | ~167 |
| `aquifero_salobro` | Aquífero com água salobra (SDT 1 000–10 000 mg/L) | ~167 |
| `lente_agua_doce` | Lente de água doce sobre camada salgada | ~167 |
| `calcario_aquifero` | Aquífero cársico em calcário | ~167 |
| `argila_superficial` | Camada espessa de argila sobre aquífero | ~166 |
| `sanduiche_doce_argila_salgada` | Camada doce intercalada entre argila e camada salgada | ~166 |

Cada cenário define resistividades verdadeiras, espessuras e tipos de camada. A simulação adiciona **ruído realista**: erro de 3% na resistividade aparente, saltos nos eléctrodos MN e 1% de pontos anómalos.

### 4.3. Tabelas de Dados

#### `treino_camadas.csv` — 7 500 linhas (5 camadas × 1 500 SEVs)

Cada linha descreve **uma camada** de um perfil de SEV. Contém:
- **Identificação:** `SEV_ID`, `Layer_Index` (1 = superfície, 5 = substrato)
- **Variáveis geofísicas:** resistividade, espessura, profundidades, gradientes, contrastes
- **Variáveis-alvo (y_*):** classe da camada, classe da água, SDT, se é candidata a aquífero

#### `treino_sev.csv` — 1 500 linhas (uma por sondagem)

Cada linha resume **uma SEV inteira** com estatísticas agregadas do perfil de 5 camadas:
- **Identificação:** `SEV_ID`, `Zona`, `Cenário`
- **Variáveis geofísicas:** resistividades das 5 camadas, espessuras, bases, parâmetros de Dar Zarrouk (S, T), tipo de curva
- **Contexto geográfico:** `Dist_Costa_m`, `Dist_Lagoa_m`
- **Variáveis-alvo (y_*):** potencial, presença de aquífero, profundidade do topo, qualidade da água

---

## 5. Variáveis (Features) e a Sua Importância

### 5.1. Variáveis por Camada (15 features base + 2 contexto)

| Variável | O Que Mede | Importância |
|----------|-----------|-------------|
| `Layer_Index` | Posição da camada (1–5) | Ajuda a contextualizar — camadas superficiais vs profundas |
| `log10_Resistivity` | Logaritmo da resistividade | **A variável mais importante** — discrimina directamente os tipos de rocha/água |
| `Layer_Top_Depth_m` | Profundidade do topo (m) | Indica se o aquífero é raso ou profundo |
| `Layer_Thickness_m` | Espessura da camada (m) | Camadas mais espessas de areia saturada = maior potencial |
| `Is_Substrate` | Se é a última camada (0/1) | O substrato tem comportamento diferente na inversão |
| `Longitudinal_Conductance_S` | S = h / ρ (Siemens) | Parâmetro de Dar Zarrouk — detecta camadas condutoras (água salobra/salgada) |
| `Transverse_Resistance_Ohm_m2` | T = h × ρ (Ω·m²) | Parâmetro de Dar Zarrouk — detecta camadas resistentes (areia seca, calcário) |
| `Resistivity_Gradient_Above/Below` | Δρ/Δz entre camadas vizinhas | Detecta transições abruptas (interface água doce/salgada, argila/areia) |
| `Log_Contrast_Above/Below` | Δlog₁₀(ρ) | Versão logarítmica do gradiente — mais estável numericamente |
| `Rho_Rank_In_Profile` | Posição da resistividade na SEV (1 = mais condutora) | Localiza a camada mais condutora (possível aquífero salobro/salgado) |
| `Rho_Rel_To_Profile_Median` | ρ relativa à mediana do perfil | Normaliza para comparar entre SEVs com diferentes gamas de ρ |
| `Cumulative_S_Above` | Soma da condutância acima | Detecta acumulação de camadas condutoras sobrejacentes |
| `Fit_RMS_Percent` | Erro do ajuste da inversão (%) | Indica a confiança no modelo de camadas |
| `Dist_Costa_m` | Distância à costa (m) | **Contexto geográfico** — zonas costeiras têm maior risco de intrusão salina |
| `Dist_Lagoa_m` | Distância à lagoa (m) | **Contexto geográfico** — influência da lagoa na recarga |

### 5.2. Variáveis por SEV (28 features base + 2 contexto)

| Variável | O Que Mede |
|----------|-----------|
| `log10_rho_1..5` | Resistividade de cada camada (log₁₀) |
| `h_1..4` | Espessura de cada camada (m) |
| `base_1..4` | Profundidade da base de cada camada (m) |
| `S_total_S` | Condutância longitudinal total (S total = Σ hᵢ/ρᵢ) |
| `T_total_Ohm_m2` | Resistência transversal total (T total = Σ hᵢ·ρᵢ) |
| `log10_rho_L / log10_rho_T` | Resistividades média longitudinal e transversal |
| `Anisotropy_lambda` | Coeficiente de anisotropia (λ = √(ρ_T / ρ_L)) |
| `Idx_Min_Rho / Idx_Max_Rho` | Índice da camada mais/menos resistente |
| `log10_rho_min / log10_rho_max` | Extremos de resistividade no perfil |
| `Curve_Type_Code` | Código do tipo de curva (0–15, baseado nos sinais das 4 transições de ρ) |
| `log10_rhoa_min/max/last` | Estatísticas da curva de campo (ρₐ aparente) |
| `Slope_Tail_rhoa` | Inclinação do ramo final da curva — indica o substrato |

### 5.3. Variáveis-Alvo (nunca usadas como input)

| Alvo | Tarefa | Significado |
|------|--------|-------------|
| `y_Layer_Class` | T1 | Tipo geológico da camada (7 classes) |
| `y_Potencial` | T2 | Potencial hidrogeológico global (baixo/médio/alto) |
| `y_Depth_To_Aquifer_Top_m` | T3 | Profundidade do topo do melhor aquífero (m) |
| `y_SDT_mg_L` | T4 | Sólidos dissolvidos totais (mg/L) — salinidade |
| `y_Is_Candidate` | T3 (aux) | Se a camada é a melhor candidata a aquífero |
| `y_Has_Aquifer` | Filtro | Se a SEV tem aquífero explorável |
| `y_Best_Layer_Index` | T3 (aux) | Índice da melhor camada aquífera |
| `y_Water_Class` | Apoio | Classe da água (doce/salobra/salgada/não aplicável) |
| `y_Water_Quality_Best` | Apoio | Qualidade da água do melhor aquífero |

> **Regra fundamental:** Colunas com prefixo `y_` são rótulos (respostas conhecidas na simulação). Nunca entram como variáveis de entrada dos modelos — isso constituiria **fuga de dados** (*data leakage*) e produziria resultados falsamente optimistas.

---

## 6. Pipeline de Aprendizagem Automática

O pipeline segue uma arquitectura em 4 passos sequenciais, executados por `run_all.py`:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  1. Verificar│───▶│  2. Treinar  │───▶│  3. Avaliar  │───▶│  4. Validar  │
│    Dados     │    │   Modelos    │    │  Resultados  │    │  com Furos   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                           │                   │                   │
                           ▼                   ▼                   ▼
                     modelos/*.joblib   resultados/         resultados/
                                        metricas.csv        validacao_furos.csv
                                        figuras/*.png
                                        relatorio_automatico.md
```

### 6.1. Divisão Treino/Teste

A divisão é feita ao **nível da SEV** (não da camada), usando `GroupShuffleSplit`:

- **80% para treino** (1 200 SEVs = 6 000 camadas)
- **20% para teste** (300 SEVs = 1 500 camadas)

Isto garante que **todas as 5 camadas da mesma SEV ficam no mesmo grupo** (treino ou teste). Se se separassem camadas da mesma SEV, o modelo aprenderia padrões intra-perfil que inflacionariam artificialmente as métricas.

### 6.2. Prevenção de Fuga de Dados

O sistema implementa várias salvaguardas:
- Colunas `y_*`, `Scenario` e `truth_*` são **excluídas** das variáveis de entrada;
- A partição por `SEV_ID` evita contaminação treino↔teste;
- O LOSO (*Leave-One-Scenario-Out*) avalia a generalização a cenários geológicos não vistos;
- Os furos simulados e reais são **separados** do conjunto de treino.

---

## 7. Modelos Utilizados

### 7.1. Random Forest (RF)

O **Random Forest** é um *ensemble* de árvores de decisão. Cada árvore é treinada com uma amostra aleatória dos dados e das variáveis; a decisão final é a votação maioritária (classificação) ou a média (regressão).

**Configuração:**
- 200 árvores (`n_estimators=200`)
- Mínimo de 2 amostras por folha (`min_samples_leaf=2`)
- Pesos balanceados por classe (`class_weight="balanced"`) — compensa classes sub-representadas

**Vantagens:** Robusto a overfitting, não requer normalização, fornece importância das variáveis (Gini), interpretável.

### 7.2. XGBoost (Extreme Gradient Boosting)

O **XGBoost** constrói árvores de forma sequencial, onde cada nova árvore corrige os erros das anteriores (*boosting*). É geralmente mais preciso que o RF, mas mais sensível a hiperparâmetros.

**Configuração:**
- 300 árvores (`n_estimators=300`)
- Profundidade máxima 5 (`max_depth=5`)
- Taxa de aprendizagem 0,06 (classificação) ou 0,05 (regressão)
- Subamostragem 90% (`subsample=0.9`)

**Vantagens:** Maior precisão em datasets complexos, regularização interna, eficiente.

### 7.3. Calibração de Probabilidades

Após o treino, os melhores modelos (T1 XGBoost e T2 Random Forest) são submetidos a **calibração isotónica** (`CalibratedClassifierCV`). Isto ajusta as probabilidades previstas para que reflictam a confiança real: se o modelo diz 70% de probabilidade, o resultado deve estar correcto ~70% das vezes.

A calibração é essencial para o **índice de confiança** exibido no dashboard.

### 7.4. Abordagem de Duas Etapas (T3)

Para estimar a profundidade do aquífero, o sistema oferece **duas abordagens**:

**T3a — Regressão Directa:** Um XGBoost de regressão prevê directamente `y_Depth_To_Aquifer_Top_m` a partir das variáveis da SEV.

**T3b — Duas Etapas:**
1. Um classificador XGBoost identifica qual das 5 camadas é a **candidata a aquífero** (`y_Is_Candidate`);
2. A profundidade do topo dessa camada (`Layer_Top_Depth_m`) é usada como previsão.

| Abordagem | MAE (m) | R² | ±3 m | Nota |
|-----------|---------|-----|------|------|
| Directa | 4,19 | **0,74** | 59,8% | R² mais alto, mas erros maiores |
| Duas Etapas | **3,24** | 0,49 | **83,0%** | MAE melhor, mas R² mais baixo |

> **Interpretação:** As duas etapas produzem erros menores na maioria dos casos (83% dentro de ±3 m), mas quando escolhem a camada errada, o erro é grande, o que reduz o R². Nenhuma abordagem "vence" em todos os critérios.

---

## 8. Treino dos Modelos

### 8.1. As Quatro Tarefas

| Tarefa | Tipo | Input | Output | Modelos |
|--------|------|-------|--------|---------|
| **T1** | Classificação (7 classes) | Variáveis por camada | Classe geológica | RF + XGBoost, com e sem contexto |
| **T2** | Classificação (3 classes) | Variáveis por SEV | Potencial (baixo/médio/alto) | RF + XGBoost, com e sem contexto |
| **T3** | Regressão | Variáveis por SEV | Profundidade do aquífero (m) | XGBoost directo + Duas Etapas |
| **T4** | Regressão | Variáveis por camada | SDT (mg/L) — salinidade | RF + XGBoost |

### 8.2. Variantes Com e Sem Contexto

Cada tarefa de classificação é treinada em **duas variantes**:
- **ctx0 (sem contexto):** Apenas variáveis geofísicas — o modelo decide com base na física pura;
- **ctx1 (com contexto):** Adiciona `Dist_Costa_m` e `Dist_Lagoa_m` — o modelo sabe a localização.

Isto permite avaliar o **impacto do contexto geográfico** (ablação). Na prática, o contexto ajuda pouco nas métricas globais, mas pode ser decisivo em casos ambíguos perto da costa.

### 8.3. Reprodutibilidade

Todo o pipeline usa **semente 42** (`SEED = 42`) em todos os geradores aleatórios (NumPy, scikit-learn, XGBoost). Isto garante que qualquer pessoa que corra `python run_all.py` obtém exactamente os mesmos resultados.

---

## 9. Avaliação Pós-Treino

### 9.1. Métricas Utilizadas

#### Classificação (T1, T2)

| Métrica | O Que Mede | Como Interpretar |
|---------|-----------|-----------------|
| **Accuracy** | % de previsões correctas | Boa métrica geral, mas pode ser enganosa com classes desequilibradas |
| **F1-macro** | Média harmónica de precisão e recall, por classe | Penaliza classes com mau desempenho — preferível a accuracy |
| **Cohen's Kappa** | Concordância além do acaso | > 0,6 = concordância substancial; > 0,8 = excelente |
| **Erro Grave** | % de confusões baixo↔alto | A confusão mais perigosa: recomendar perfuração onde não há potencial, ou o contrário |

#### Regressão (T3, T4)

| Métrica | O Que Mede | Como Interpretar |
|---------|-----------|-----------------|
| **MAE** | Erro absoluto médio | Quanto, em média, a previsão se afasta do real |
| **R²** | Coeficiente de determinação | 1 = previsão perfeita; 0 = tão bom como a média |
| **% ±3 m** | % de previsões dentro de ±3 m | Relevância prática: 3 m de erro é aceitável na perfuração |

### 9.2. LOSO — Leave-One-Scenario-Out

O LOSO é uma avaliação de **generalização a cenários geológicos desconhecidos**. Para cada um dos 9 cenários:
1. Remove-se todas as SEVs desse cenário do treino;
2. Treina-se o modelo com os 8 cenários restantes;
3. Avalia-se no cenário removido.

Isto simula a situação real: o modelo encontra geologia que nunca viu. Os cenários com pior desempenho LOSO (`lente_agua_doce`, `aquifero_confinado_profundo`) são os que mais diferem dos restantes.

### 9.3. Validação com Furos

O script `src/validar_furos.py` compara as previsões do modelo com dados de furos de prospecção. Para cada furo:
- Identifica a SEV mais próxima;
- Compara a profundidade prevista com a profundidade real do aquífero;
- Compara a qualidade da água prevista com a classe medida (baseada nos SDT);
- Compara o potencial previsto com o potencial calculado a partir do caudal.

> **Atenção:** Os furos simulados vêm do mesmo simulador que os dados de treino — só servem para testar o pipeline. A validação real requer furos de campo confirmados.

---

## 10. Resultados e Métricas

### 10.1. Resumo dos Resultados

| Tarefa | Melhor Modelo | Métrica Principal | Valor | Referência |
|--------|--------------|-------------------|-------|------------|
| T1 — Classe de camada | RF (sem contexto) | Accuracy | **90,3%** | 89–90% |
| T2 — Potencial | RF (sem contexto) | Accuracy | **77,0%** | 75–77% |
| T2 — Erro grave | RF (sem contexto) | % baixo↔alto | **6,3%** | 5,7–6,7% |
| T3 — Profundidade | Duas Etapas | MAE | **3,24 m** | ≈ 3,2 m |
| T3 — Profundidade | Duas Etapas | % ±3 m | **83,0%** | — |
| T4 — Salinidade | RF | MAE | **2 721 mg/L** | — |
| T4 — Salinidade | RF | R² | **0,85** | — |

### 10.2. Interpretação

- **T1 (90,3%):** O modelo identifica correctamente a classe geológica de 9 em cada 10 camadas. As confusões mais frequentes são entre `argila` e `areia_agua_salgada` (resistividades sobrepostas) e entre `areia_agua_doce` e `calcario_saturado`.

- **T2 (77,0%):** Cerca de 3 em cada 4 SEVs são classificadas correctamente quanto ao potencial. O erro grave (confundir baixo com alto ou vice-versa) ocorre em apenas 6,3% dos casos.

- **T3 (MAE = 3,24 m):** Em 83% dos casos, a profundidade estimada está dentro de 3 m da real. Este nível de precisão é relevante para a planificação de perfurações.

- **T4 (R² = 0,85):** O modelo explica 85% da variância da salinidade, permitindo uma estimativa útil da qualidade da água.

---

## 11. O Dashboard — Guia Completo

O dashboard é uma aplicação web construída com **Streamlit** que permite explorar interactivamente os resultados. É lançado com `streamlit run app/app_streamlit.py`.

### 11.1. Barra Lateral (Sidebar)

A barra lateral contém:

- **Logótipo e versão** do sistema
- **Filtros:**
  - **Zona:** Filtra por zona geográfica (costa, interior, lagoa)
  - **Potencial:** Filtra por classe de potencial (baixo, médio, alto)
- **Configuração:**
  - **SEVs seleccionadas / com aquífero:** Contagem das SEVs visíveis após os filtros
  - **Modo Técnico:** Activar para ver informação detalhada (métricas, matrizes de confusão, importância das variáveis)

### 11.2. Separadores (Tabs)

#### Tab 1 — Visão Geral

**KPIs (cartões no topo):**
- **SEV Analisadas:** Total de sondagens no dataset filtrado
- **Camadas:** Total de camadas (5 × n.º de SEVs)
- **Cenários Geológicos:** Número de cenários representados (máximo 9)
- **T1 Accuracy:** Desempenho na classificação de camadas
- **T2 Accuracy:** Desempenho na classificação de potencial

**Gráficos:**
- **Distribuição das classes de camada:** Histograma mostrando quantas camadas de cada tipo existem no dataset filtrado
- **N.º de SEV por potencial:** Quantas SEVs em cada classe (baixo/médio/alto)
- **Distribuição de confiança do modelo:** Histograma da confiança das previsões de potencial, colorido por classe prevista

**Modo Técnico adiciona:**
- Matrizes de confusão interactivas (T1 e T2)
- Gráfico de importância das variáveis (top 15, Random Forest)
- Tabela completa de métricas de todos os modelos
- Desempenho LOSO por cenário geológico

#### Tab 2 — Modelos

Comparação detalhada entre modelos de classificação e regressão. Inclui tabelas com todas as métricas e, em modo técnico, gráficos de dispersão profundidade real vs prevista.

#### Tab 3 — Mapa

Mapa interactivo baseado em **OpenStreetMap** (tiles) renderizado com **Plotly/Mapbox GL JS**, centrado na zona de Cabo Ledo.

- Cada ponto representa uma SEV
- **Cores:** potencial previsto (verde = alto, laranja = médio, vermelho = baixo)
- **Hover:** mostra SEV_ID, zona, distâncias à costa e lagoa
- **Legenda:** "Localização esquemática (coordenadas fictícias)" — as posições são aproximações, não GPS real
- SEVs reais (REAL_SEV1..4) marcadas como "posição a confirmar"

#### Tab 4 — Consultar SEV

Permite seleccionar uma SEV individual e ver:
- **Perfil de camadas:** Gráfico de barras horizontais mostrando cada camada com a sua resistividade, espessura e classe prevista
- **Potencial global:** Classificação prevista com índice de confiança
- **Detalhes técnicos:** Tabela com todas as variáveis da SEV

#### Tab 5 — Dados

Exportação e visualização das tabelas brutas de dados (filtrados pela sidebar).

#### Tab 6 — Sobre

Informação sobre o projecto, metodologia, limitações e avisos legais.

### 11.3. Modo Técnico

O **Modo Técnico** é um interruptor na barra lateral que, quando activado, revela informação detalhada em vários separadores:

| O Que Aparece | Onde | Para Quê |
|--------------|------|----------|
| Matrizes de confusão | Visão Geral | Ver exactamente que classes são confundidas |
| Importância das variáveis | Visão Geral | Perceber quais variáveis o modelo mais usa |
| Tabela completa de métricas | Visão Geral | Comparar todos os modelos e variantes |
| LOSO por cenário | Visão Geral | Identificar cenários geológicos difíceis |
| Mapa por zona | Mapa | Ver a distribuição espacial por zona geográfica |
| Profundidade scatter plot | Modelos | Ver real vs previsto para T3 |

O modo técnico é destinado a **técnicos, investigadores e orientadores** que precisam de avaliar a qualidade do modelo em detalhe.

---

## 12. Figuras e Visualizações

O sistema gera **6 figuras estáticas** em `resultados/figuras/`:

### Figura 1 — Histograma de Resistividade por Classe (`01_histograma_resistividade.png`)

**O que mostra:** A distribuição de log₁₀(ρ) para cada uma das 7 classes de camada.

**Para que serve:** Demonstra visualmente que as classes têm **resistividades sobrepostas** — não é possível classificar uma camada apenas pelo valor de ρ. É por isso que o ML é necessário: combina múltiplas variáveis para resolver a ambiguidade.

**Insight chave:** `argila` e `areia_agua_salgada` têm distribuições muito semelhantes (ambas com ρ baixa), explicando porque o modelo as confunde.

### Figura 2 — Matriz de Confusão T1 (`02_confusao_T1.png`)

**O que mostra:** Para cada classe real (linhas), quantas camadas foram classificadas como cada classe (colunas).

**Para que serve:** Identifica os **pares de classes mais confundidos**. A diagonal (previsões correctas) deve ter os valores mais altos.

**Como ler:** Se a célula (argila, areia_agua_salgada) tem um valor alto, significa que muitas camadas de argila foram erroneamente classificadas como areia com água salgada.

### Figura 3 — Matriz de Confusão T2 (`03_confusao_T2.png`)

**O que mostra:** A mesma lógica da Figura 2, mas para as 3 classes de potencial (baixo/médio/alto).

**Para que serve:** Verifica se o modelo confunde `baixo` com `alto` (erro grave, o mais perigoso) ou se os erros são entre classes adjacentes (baixo↔médio ou médio↔alto, menos graves).

### Figura 4 — Profundidade Real vs Prevista (`04_profundidade_scatter.png`)

**O que mostra:** Gráfico de dispersão onde cada ponto é uma SEV: eixo X = profundidade real, eixo Y = profundidade prevista. A linha vermelha tracejada é a previsão perfeita; a faixa verde é a margem de ±3 m.

**Para que serve:** Visualiza a **precisão e dispersão** das previsões de profundidade. Pontos dentro da faixa verde são previsões úteis na prática.

**Insight chave:** A maioria dos pontos concentra-se na faixa verde, confirmando o MAE baixo. Os pontos fora da faixa são SEVs onde o modelo falhou significativamente (geralmente porque escolheu a camada errada na abordagem de duas etapas).

### Figura 5 — Importância das Variáveis T1 (`05_importancia_T1.png`)

**O que mostra:** As 15 variáveis mais importantes para o modelo Random Forest de classificação de camadas, ordenadas por importância (Gini impurity).

**Para que serve:** Permite perceber **quais características geofísicas o modelo mais valoriza** para distinguir os tipos de camada.

**Insight chave:** `log10_Resistivity` é tipicamente a variável mais importante, seguida por `Layer_Top_Depth_m` e as variáveis de contraste/gradiente. As variáveis de contexto (`Dist_Costa_m`) têm importância menor mas não nula.

### Figura 6 — LOSO por Cenário (`06_loso_cenarios.png`)

**O que mostra:** A accuracy do modelo T2 quando cada cenário geológico é **removido do treino** e usado apenas para teste.

**Para que serve:** Avalia a **capacidade de generalização** do modelo a geologia desconhecida. Cenários com accuracy baixa no LOSO são aqueles para os quais o modelo precisa de mais dados ou features.

**Insight chave:** `cunha_salina` e `sanduiche_doce_argila_salgada` têm bom LOSO (> 0,85), porque os seus sinais geofísicos são distintos. `lente_agua_doce` e `aquifero_confinado_profundo` têm LOSO baixo (< 0,35), porque se parecem com outros cenários quando vistos apenas pelas variáveis disponíveis.

---

## 13. Limitações e Trabalho Futuro

### 13.1. Limitações Actuais

1. **Dados simulados:** Os modelos foram treinados e avaliados com dados gerados computacionalmente. A realidade geológica é mais complexa do que qualquer simulação.

2. **Modelo 1D:** A inversão assume camadas horizontais infinitas. Na prática, o subsolo tem variações laterais que podem afectar as medições.

3. **Apenas 5 camadas:** O modelo fixo de 5 camadas pode ser insuficiente para perfis geológicos complexos.

4. **9 cenários:** A geologia real pode apresentar combinações não contempladas nos 9 cenários simulados.

5. **Coordenadas fictícias:** As posições no mapa são aproximações — sem GPS real não é possível correlacionar com a geologia de superfície.

6. **Limiares de caudal assumidos:** Os limiares para classificar potencial alto (≥ 3 m³/h), médio (0,8–3) e baixo (< 0,8) são pressupostos que devem ser revistos pelo orientador.

### 13.2. Trabalho Futuro

1. **Validação com dados reais:** Usar as 4 SEVs de campo e furos reais (quando confirmados) para avaliar o desempenho em condições reais.

2. **Mais cenários:** Adicionar cenários geológicos para melhorar a generalização (LOSO).

3. **Features adicionais:** Incluir informação topográfica, geologia de superfície, dados de poços próximos.

4. **Modelo 2D/3D:** Integrar com inversões 2D para captar variações laterais.

5. **Interface de campo:** Adaptar o dashboard para uso com tablet em campo, permitindo entrada directa de medições.

---

## 14. Referências

### Métodos Geofísicos

- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied Geophysics* (2ª ed.). Cambridge University Press. — Referência clássica para SEV e resistividade eléctrica.

- Loke, M. H. (2004). *Tutorial: 2-D and 3-D electrical imaging surveys*. — Introdução prática à inversão de dados de resistividade.

- Zohdy, A. A. R. (1989). A new method for the automatic interpretation of Schlumberger and Wenner sounding curves. *Geophysics*, 54(2), 245–253. — Inversão automática de curvas SEV.

### Hidrogeologia

- Fetter, C. W. (2001). *Applied Hydrogeology* (4ª ed.). Prentice Hall. — Fundamentos de hidrogeologia e aquíferos.

- Maillet, R. (1947). The fundamental equations of electrical prospecting. *Geophysics*, 12(4), 529–556. — Parâmetros de Dar Zarrouk (S e T) usados como features.

### Aprendizagem Automática

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. — Algoritmo Random Forest.

- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD*, 785–794. — Algoritmo XGBoost.

- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830. — Biblioteca de ML usada.

### Aplicações em Hidrogeologia com ML

- Gómez, A. D., et al. (2020). Machine learning approaches for groundwater potential mapping. *Water*, 12(3), 847. — Revisão de ML para potencial de aquíferos.

- Nhu, V. H., et al. (2020). Mapping of groundwater spring potential in karst aquifer system using novel ensemble bivariate and multivariate models. *Water*, 12(4), 985.

### Ferramentas de Software

- Streamlit (https://streamlit.io/) — Framework para dashboards interactivos em Python.
- Plotly (https://plotly.com/) — Biblioteca de visualização interactiva.
- OpenStreetMap (https://www.openstreetmap.org/) — Tiles cartográficos do mapa.

---

*Documento gerado como parte do projecto académico de Modelagem Hidrogeológica de Aquíferos em Cabo Ledo, Angola.*
*Todos os dados são simulados (semente 42) — não utilizar para decisões de perfuração.*
