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

O projecto visa desenvolver um **protótipo metodológico** para avaliar o potencial de aquíferos na região de **Cabo Ledo, Angola**, utilizando dados de **Sondagens Eléctricas Verticais (SEV)** e algoritmos de **aprendizagem automática** (*machine learning*).

**Problema central:** A prospecção de água subterrânea em Angola depende tradicionalmente da interpretação manual de perfis geofísicos por especialistas. Este processo é lento, subjectivo e requer profissionais com formação avançada. O nosso sistema propõe automatizar parte desta análise, classificando:

- O **tipo de cada camada geológica** com base na sua resistividade eléctrica;
- O **potencial hidrogeológico** global de cada ponto de sondagem (baixo, médio ou alto);
- A **profundidade estimada** do topo do melhor aquífero;
- A **qualidade da água** (salinidade) das camadas saturadas.

**Estado actual:** Protótipo metodológico validado em dados simulados. A utilidade no terreno depende de validação com dados reais de campo — SEVs com GPS, furos de prospecção com litologia e caudal confirmados, e revisão por geofísico/hidrogeólogo qualificado.

---

## 2. Enquadramento Teórico

### 2.1. Hidrogeologia da Região

Cabo Ledo situa-se na faixa costeira de Angola, a sul de Luanda. A geologia local inclui formações sedimentares com alternância de areias, argilas, calcários e folhelhos, em contextos que vão desde ambientes costeiros (com influência de cunha salina) até zonas interiores e lagunares.

A disponibilidade de água subterrânea depende da presença de **aquíferos** — camadas permeáveis (tipicamente areias ou calcários saturados) capazes de armazenar e transmitir água em quantidade utilizável. A qualidade da água é condicionada pela salinidade, especialmente em zonas próximas à costa onde a intrusão marinha pode contaminar os aquíferos com água salgada.

### 2.2. Resistividade Eléctrica e Geologia

A **resistividade eléctrica** (ρ, em Ω·m) é uma propriedade física que mede a resistência de um material à passagem de corrente eléctrica. A tabela abaixo compara valores clássicos de referência com os obtidos na simulação (mediana e percentis 5–95 de `True_Resistivity_Ohm_m` por classe em `sev_camadas.csv`):

| Material | ρ de referência (Ω·m) | ρ simulada: mediana (p5–p95) | Significado Hidrogeológico |
|----------|----------------------|------------------------------|--------------------------|
| Areia seca | 100 – 5 000 | 109 (36–356) | Sem água — não é aquífero |
| Areia c/ água doce | 30 – 200 | 37 (18–117) | **Aquífero de boa qualidade** |
| Areia c/ água salobra | 5 – 30 | 9,8 (3,2–30) | Aquífero de qualidade limitada |
| Areia c/ água salgada | 0,5 – 5 | 1,8 (0,8–4,6) | Água imprópria para consumo |
| Argila | 1 – 20 | 3,4 (1,1–12) | Impermeável — barreira |
| Calcário saturado | 50 – 500 | 104 (8–1 166) | Possível aquífero cársico |
| Folhelho gipsífero | 5 – 100 | 14 (5,9–36) | Baixa permeabilidade |

A resistividade é a chave que liga a medição geofísica à informação hidrogeológica: **camadas com resistividade moderada (18–117 Ω·m nos dados simulados) em areias são as mais favoráveis** para captação de água doce. Note-se a sobreposição entre argila (mediana 3,4 Ω·m) e areia com água salgada (mediana 1,8 Ω·m), que é a principal fonte de confusão nos modelos.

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

A inversão introduz incerteza (erro típico de ±20–40% nas camadas intermédias); o erro da inversão é uma das fontes de ambiguidade que o modelo tem de tolerar.

> **Nota importante:** O sistema recebe o perfil **já invertido** (5 camadas com resistividade e espessura). Para aplicar o sistema a uma SEV real de campo, é necessário primeiro fazer a inversão 1D com software próprio (por exemplo IPI2Win, IX1D, ou pyGIMLi) e introduzir o resultado no dashboard.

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

Os 1 500 perfis de SEV foram gerados computacionalmente usando **9 cenários geológicos** realistas. A contagem de SEVs por cenário não é uniforme — depende dos pesos por zona geográfica definidos em `parametros_simulacao.json`. Contagem real (de `sev_auditoria_simulacao.csv`):

| Cenário | N.º de SEVs | Descrição |
|---------|-------------|-----------|
| `lente_agua_doce` | 234 | Areia seca, transição vadosa, **areia com água doce** (SDT 150–1 000 mg/L), argila, folhelho. Topo do aquífero a 3,5–30 m |
| `cunha_salina` | 233 | Areia com água salgada, depois argila (60%) ou areia salgada (40%), folhelho. Sem aquífero útil |
| `aquifero_salobro` | 211 | Estrutura semelhante à lente doce, mas com água salobra (SDT 1 000–10 000 mg/L) |
| `aquifero_superficial` | 179 | Aquífero (50% doce, 50% salobro) logo abaixo de camada seca fina; topo a 1–4 m |
| `calcario_aquifero` | 154 | Calcário saturado (doce 40%, salobro 50%, salgado 10%), com argila ou folhelho por baixo |
| `argila_superficial` | 143 | Argila espessa (4–35 m) à superfície sobre areia saturada (doce 35%, salobra 45%, salgada 20%), argila e folhelho |
| `aquifero_confinado_profundo` | 125 | Areia seca, vadosa, argila, **aquífero** (areia doce 45%, salobra 35%, calcário 20%) com topo a 19–83 m (mediana ≈ 45 m), folhelho |
| `sanduiche_doce_argila_salgada` | 111 | Areia seca, vadosa, **areia doce, argila, areia salgada** (substrato) |
| `sem_aquifero` | 110 | Areia seca espessa (15–70 m), argila, argila ou folhelho. Sem aquífero explorável |

Cada cenário define resistividades verdadeiras, espessuras e tipos de camada. A simulação adiciona **ruído realista**: erro de 3% na resistividade aparente, saltos nos eléctrodos MN e 1% de pontos anómalos.

### 4.3. Tabelas de Dados

#### `treino_camadas.csv` — 7 500 linhas (5 camadas × 1 500 SEVs)

Cada linha descreve **uma camada** de um perfil de SEV. Contém:
- **Identificação:** `SEV_ID`, `Layer_Index` (1 = superfície, 5 = substrato)
- **Variáveis geofísicas:** resistividade, espessura, profundidades, gradientes, contrastes
- **Variáveis-alvo (y_*):** classe da camada, classe da água, SDT, se é candidata a aquífero

#### `treino_sev.csv` — 1 500 linhas (uma por sondagem)

Cada linha resume **uma SEV inteira** com estatísticas agregadas do perfil de 5 camadas:
- **Identificação:** `SEV_ID`, `Zona`
- **Variáveis geofísicas:** resistividades das 5 camadas, espessuras, bases, parâmetros de Dar Zarrouk (S, T), tipo de curva
- **Contexto geográfico:** `Dist_Costa_m`, `Dist_Lagoa_m`
- **Variáveis-alvo (y_*):** potencial, presença de aquífero, profundidade do topo, qualidade da água

> **Nota:** `treino_sev.csv` **não contém** a coluna `Scenario` (cenário geológico). O cenário é informação de auditoria e está apenas em `sev_auditoria_simulacao.csv`. O LOSO lê-o de lá para evitar que entre como variável de entrada.

---

## 5. Variáveis (Features) e a Sua Importância

### 5.1. Variáveis por Camada (15 features base + 2 contexto)

| Variável | O Que Mede | Importância |
|----------|-----------|-------------|
| `Layer_Index` | Posição da camada (1–5) | Ajuda a contextualizar — camadas superficiais vs profundas |
| `log10_Resistivity` | Logaritmo da resistividade | **A variável mais importante** (importância permutação = 0,092; Gini = 0,159) — discrimina directamente os tipos de rocha/água |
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
| `Idx_Min_Rho` | Índice da camada **menos resistente** (mais condutora) |
| `Idx_Max_Rho` | Índice da camada **mais resistente** |
| `log10_rho_min / log10_rho_max` | Extremos de resistividade no perfil |
| `Curve_Type_Code` | Código do tipo de curva (0–15, baseado nos sinais das 4 transições de ρ) |
| `log10_rhoa_min/max/last` | Estatísticas da curva de campo (ρₐ aparente) |
| `Slope_Tail_rhoa` | Inclinação do ramo final da curva — indica o substrato |
| `Fit_RMS_Percent` | Erro do ajuste da inversão (%) |

### 5.3. Importância das Variáveis

#### Importância por Permutação (principal)

A importância por permutação mede quanto a accuracy diminui quando uma variável é embaralhada aleatoriamente no conjunto de **teste**. É mais fiável do que a importância de Gini porque não favorece variáveis contínuas nem infla variáveis correlacionadas.

**T1 — Classificação de Camadas (RF, ctx0, top 10):**

| Pos. | Variável | Importância (± std) |
|------|----------|-------------------|
| 1 | `log10_Resistivity` | 0,0915 (± 0,006) |
| 2 | `Layer_Index` | 0,0740 (± 0,004) |
| 3 | `Transverse_Resistance_Ohm_m2` | 0,0216 (± 0,005) |
| 4 | `Resistivity_Gradient_Below` | 0,0181 (± 0,003) |
| 5 | `Log_Contrast_Below` | 0,0173 (± 0,004) |
| 6 | `Cumulative_S_Above` | 0,0166 (± 0,004) |
| 7 | `Longitudinal_Conductance_S` | 0,0147 (± 0,003) |
| 8 | `Layer_Top_Depth_m` | 0,0124 (± 0,003) |
| 9 | `Rho_Rel_To_Profile_Median` | 0,0121 (± 0,002) |
| 10 | `Resistivity_Gradient_Above` | 0,0093 (± 0,002) |

**T2 — Potencial Hidrogeológico (RF, ctx0, top 10):**

| Pos. | Variável | Importância (± std) |
|------|----------|-------------------|
| 1 | `log10_rho_3` | 0,2307 (± 0,017) |
| 2 | `h_3` | 0,0440 (± 0,014) |
| 3 | `base_3` | 0,0207 (± 0,015) |
| 4 | `log10_rho_2` | 0,0190 (± 0,009) |
| 5 | `log10_rho_4` | 0,0170 (± 0,005) |
| 6 | `T_total_Ohm_m2` | 0,0083 (± 0,006) |
| 7 | `Idx_Min_Rho` | 0,0083 (± 0,003) |
| 8 | `base_4` | 0,0040 (± 0,004) |
| 9 | `log10_rho_T` | 0,0040 (± 0,006) |
| 10 | `base_2` | 0,0033 (± 0,006) |

> **Leitura:** Em T2, a resistividade da 3.ª camada (`log10_rho_3`) domina com importância de 0,231 — cinco vezes mais do que qualquer outra variável. Isto é coerente: a 3.ª camada corresponde ao aquífero principal em **72,7% das SEVs com aquífero** (810/1 114). As camadas 2 e 4 são aquífero em apenas 16,1% e 11,2% dos casos.
>
> **Ressalva:** Esta concentração reflecte a estratigrafia regular do simulador (5 camadas fixas, aquífero quase sempre na camada 3). Numa geologia real, com sequências mais variadas, o modelo poderá depender menos de `log10_rho_3` e mais de variáveis de perfil global. A tabela abaixo confirma que T2 é menos preciso quando o aquífero não está na camada 3.

**Desempenho de T2 por posição do aquífero (conjunto de teste, RF ctx0):**

| Posição do aquífero | n (teste) | Accuracy T2 | n (total) |
|---------------------|-----------|-------------|-----------|
| Camada 2 | 41 | 48,8% | 179 |
| Camada 3 | 151 | 78,1% | 810 |
| Camada 4 | 32 | 65,6% | 125 |

> A accuracy cai de 78% (camada 3) para 49% (camada 2) e 66% (camada 4), confirmando que o modelo está muito dependente do padrão com aquífero na 3.ª camada.

#### Importância de Gini (secundária)

> **Aviso:** A importância de Gini (Mean Decrease Impurity) favorece variáveis contínuas de alta cardinalidade e infla variáveis correlacionadas. Deve ser lida como indicador complementar, não como ranking definitivo.

**T1 — Top 15 (RF, Gini):**

| Pos. | Variável | Importância (Gini) |
|------|----------|-------------------|
| 1 | `log10_Resistivity` | 0,159 |
| 2 | `Longitudinal_Conductance_S` | 0,104 |
| 3 | `Layer_Index` | 0,086 |
| 4 | `Transverse_Resistance_Ohm_m2` | 0,083 |
| 5 | `Layer_Thickness_m` | 0,079 |
| 6 | `Layer_Top_Depth_m` | 0,071 |
| 7 | `Rho_Rel_To_Profile_Median` | 0,067 |
| 8 | `Resistivity_Gradient_Below` | 0,066 |
| 9 | `Cumulative_S_Above` | 0,065 |
| 10 | `Log_Contrast_Below` | 0,052 |
| 11 | `Resistivity_Gradient_Above` | 0,044 |
| 12 | `Log_Contrast_Above` | 0,041 |
| 13 | `Rho_Rank_In_Profile` | 0,033 |
| 14 | `Is_Substrate` | 0,028 |
| 15 | `Fit_RMS_Percent` | 0,023 |

### 5.4. Variáveis-Alvo (nunca usadas como input)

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

> **Regra fundamental:** Colunas com prefixo `y_` são rótulos (respostas conhecidas na simulação). Nunca entram como variáveis de entrada dos modelos — isso constituiria **fuga de dados** (*data leakage*) e produziria resultados falsamente optimistas. Da mesma forma, `Scenario` está apenas no ficheiro de auditoria e nunca entra nos dados de treino.

---

## 6. Pipeline de Aprendizagem Automática

O pipeline segue uma arquitectura em 4 passos sequenciais, executados por `run_all.py`:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  1. Verificar│───▶│  2. Treinar  │───▶│  3. Avaliar  │───▶│  4. Validar  │
│    Dados     │    │   Modelos    │    │  Resultados  │    │  com Furos   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

### 6.1. Divisão Treino/Teste

A divisão é feita ao **nível da SEV** (não da camada), usando `GroupShuffleSplit`:

- **80% para treino** (1 200 SEVs = 6 000 camadas)
- **20% para teste** (300 SEVs = 1 500 camadas)

Isto garante que **todas as 5 camadas da mesma SEV ficam no mesmo grupo** (treino ou teste).

### 6.2. Prevenção de Fuga de Dados

- Colunas `y_*` e `Scenario` **excluídas** das variáveis de entrada;
- `Scenario` não existe em `treino_sev.csv` — está apenas em `sev_auditoria_simulacao.csv`;
- A partição por `SEV_ID` evita contaminação treino↔teste;
- O LOSO avalia generalização a cenários não vistos (lê o cenário do ficheiro de auditoria).

---

## 7. Modelos Utilizados

### 7.1. Random Forest (RF)

Configuração: 200 árvores, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`, `n_jobs=1`.

### 7.2. XGBoost (Extreme Gradient Boosting)

Configuração: 300 árvores, `max_depth=5`, `learning_rate=0.06` (classificação) / `0.05` (regressão), `subsample=0.9`.

### 7.3. Calibração de Probabilidades

Os melhores modelos de cada tarefa de classificação são submetidos a **calibração isotónica** (`CalibratedClassifierCV`, `cv=5`):

- **T1:** `T1_rf_ctx0` (Random Forest, sem contexto) — o melhor por accuracy (90,3%).
- **T2:** `T2_rf_ctx0` (Random Forest, sem contexto) — o melhor por accuracy (77,0%).

A calibração ajusta as probabilidades para que reflictam a confiança real: se o modelo diz 70% de probabilidade, o resultado deve estar correcto ~70% das vezes. Os modelos calibrados (`T1_rf_ctx0_cal`, `T2_rf_ctx0_cal`) são usados no dashboard para gerar as probabilidades e o indicador de confiança.

**Métricas de calibração** (de `resultados/brier_ece.csv`):

| Modelo | Brier (antes) | Brier (depois) | ECE (antes) | ECE (depois) |
|--------|--------------|----------------|-------------|-------------|
| T1_rf_ctx0 | 0,1563 | **0,1470** | 0,0560 | **0,0198** |
| T2_rf_ctx0 | 0,3550 | **0,3349** | 0,1229 | **0,0598** |

> **Definições e notas:**
> - **Brier score multiclasse:** Média de Σᵢ (pᵢ − yᵢ)² sobre as amostras, onde pᵢ é a probabilidade prevista e yᵢ é 1 para a classe real e 0 para as restantes. Varia de 0 (perfeito) a 2 no pior caso teórico (K classes); valores típicos ficam abaixo de 1.
> - **ECE (Expected Calibration Error):** Medido com 10 bins de confiança: média ponderada de |accuracy − confiança| por bin.
> - Ambas as métricas são calculadas no **conjunto de teste** (300 SEVs para T2, 1 500 camadas para T1).
> - A calibração reduz o ECE de T1 em 65% (0,056 → 0,020) e o de T2 em 51% (0,123 → 0,060). Com 300 SEVs em T2, a redução do ECE é indicativa mas pode ter variância apreciável; com mais dados de validação a estimativa seria mais robusta.
> - As métricas da tabela 10.1 referem-se aos **modelos não calibrados**.

### 7.4. Abordagem de Duas Etapas (T3)

Para estimar a profundidade do aquífero, o sistema oferece **duas abordagens**:

**T3a — Regressão Directa:** XGBoost prevê `y_Depth_To_Aquifer_Top_m` directamente.

**T3b — Duas Etapas:**
1. Um classificador identifica qual das 5 camadas é a **candidata a aquífero**;
2. A profundidade do topo dessa camada é a previsão.

| Abordagem | MAE (m) | R² | ±3 m |
|-----------|---------|-----|------|
| Directa | 4,187 | **0,740** | 59,8% |
| Duas Etapas | **3,239** | 0,491 | **83,0%** |
| Baseline (média) | 9,835 | — | — |

> As duas etapas produzem erros menores na maioria dos casos (83,0% dentro de ±3 m), mas quando escolhem a camada errada, o erro é grande — o que reduz o R². **Nenhuma abordagem "vence" em todos os critérios.** O R² mais alto da abordagem directa não significa maior utilidade prática.

**Distribuição do erro (T3 directa, conjunto de teste):** O P50 do erro absoluto é 2,2 m, mas o P85 é 8,3 m e o P90 é 9,7 m. Isto significa que o intervalo ±3 m só cobre 60% dos casos. O dashboard usa ±8 m no hover (cobertura ~83%), que é mais honesto do que ±3 m.

---

## 8. Treino dos Modelos

### 8.1. As Quatro Tarefas

| Tarefa | Tipo | Input | Output | Modelos |
|--------|------|-------|--------|---------|
| **T1** | Classificação (7 classes) | Variáveis por camada | Classe geológica | RF + XGBoost, com e sem contexto |
| **T2** | Classificação (3 classes) | Variáveis por SEV | Potencial (baixo/médio/alto) | RF + XGBoost, com e sem contexto |
| **T3** | Regressão | Variáveis por SEV | Profundidade do aquífero (m) | XGBoost directo + Duas Etapas |
| **T4** | Regressão | Variáveis por camada | SDT (mg/L) — salinidade | RF + XGBoost |

### 8.2. Ablação: Impacto do Contexto Geográfico

Cada tarefa de classificação é treinada em **duas variantes** para medir o impacto das variáveis de contexto (`Dist_Costa_m`, `Dist_Lagoa_m`):

**T1 — Classificação de Camadas:**

| Modelo | Contexto | Accuracy | F1-macro | Kappa |
|--------|----------|----------|----------|-------|
| T1_rf_ctx0 | Não | **0,9033** | **0,8095** | **0,8754** |
| T1_rf_ctx1 | Sim | 0,8980 | 0,7946 | 0,8684 |
| T1_xgb_ctx0 | Não | 0,8933 | 0,7795 | 0,8618 |
| T1_xgb_ctx1 | Sim | 0,8893 | 0,7767 | 0,8564 |

**T2 — Potencial Hidrogeológico:**

| Modelo | Contexto | Accuracy | F1-macro | Kappa | Erro Grave |
|--------|----------|----------|----------|-------|------------|
| T2_rf_ctx0 | Não | **0,7700** | **0,7383** | **0,6241** | 6,33% |
| T2_rf_ctx1 | Sim | 0,7633 | 0,7301 | 0,6137 | 7,00% |
| T2_xgb_ctx0 | Não | 0,7433 | 0,7098 | 0,5791 | 7,00% |
| T2_xgb_ctx1 | Sim | 0,7433 | 0,7091 | 0,5826 | **6,00%** |

Observação: a adição do contexto geográfico **não melhora as métricas globais** nestes dados. Os modelos sem contexto (ctx0) têm accuracy ligeiramente superior. A razão provável é que o perfil de resistividades (5 camadas) já contém quase toda a informação que as distâncias à costa e à lagoa dariam — o simulador usa pesos de cenário por zona, mas essa influência já se reflecte nas resistividades geradas.

### 8.3. Reprodutibilidade

Todo o pipeline usa **semente 42** (`SEED = 42`) em todos os geradores aleatórios.

---

## 9. Avaliação Pós-Treino

### 9.1. Métricas Utilizadas

#### Classificação (T1, T2)

| Métrica | O Que Mede | Como Interpretar |
|---------|-----------|-----------------|
| **Accuracy** | % de previsões correctas | Boa métrica geral |
| **F1-macro** | Média harmónica de precisão e recall, por classe | Penaliza classes com mau desempenho |
| **Cohen's Kappa** | Concordância além do acaso | > 0,6 = substancial; > 0,8 = excelente |
| **Erro Grave** | % de confusões baixo↔alto (distância ordinal = 2) | A confusão mais perigosa |

#### Regressão (T3, T4)

| Métrica | O Que Mede |
|---------|-----------|
| **MAE** | Erro absoluto médio |
| **R²** | Coeficiente de determinação |
| **% ±3 m** | % de previsões dentro de ±3 m |

### 9.2. T1 — Desempenho por Classe

Precisão e recall de cada classe (modelo T1_rf_ctx0 — Random Forest sem contexto, de `resultados/cm_T1.csv`):

| Classe | Recall | Precisão | n (teste) | Confusões principais |
|--------|--------|----------|-----------|---------------------|
| Areia seca | 0,985 | 0,989 | 527 | Praticamente sem confusões |
| Areia c/ água doce | 0,796 | 0,768 | 108 | Confundida com salobra (9%), seca (6%) e calcário (6%) |
| Areia c/ água salobra | 0,656 | 0,642 | 93 | Confundida com doce (11%), salgada (11%) e argila (12%) |
| Areia c/ água salgada | 0,852 | 0,773 | 128 | Confundida com **argila (10%)** e salobra (5%) |
| Argila | 0,864 | 0,890 | 308 | Confundida com **areia salgada (7%)** e salobra (4%) |
| Calcário saturado | 0,542 | 0,650 | 24 | Confundida com doce (29%) e argila (8%) — a classe mais difícil |
| Folhelho gipsífero | 0,965 | 0,977 | 312 | Praticamente sem confusões |

> **Destaque:** A confusão areia_agua_salgada → argila (10% das amostras de areia salgada classificadas como argila) e argila → areia_agua_salgada (7%) reflecte a sobreposição de resistividades entre estas duas classes (mediana 3,4 vs 1,8 Ω·m). O calcário saturado tem o pior recall (54,2%) por ter apenas 24 amostras no teste e resistividade altamente variável (8–1 166 Ω·m). Comparado com o XGBoost, o RF (ctx0) melhora o recall de salobra (65,6% vs 54,8%), salgada (85,2% vs 73,4%) e calcário (54,2% vs 41,7%).

### 9.3. LOSO — Leave-One-Scenario-Out

O LOSO avalia a **generalização a cenários geológicos desconhecidos**. Para cada cenário, remove-se todas as suas SEVs do treino e avalia-se nelas. **Tarefa:** T2 (potencial, 3 classes). **Modelo:** XGBoost (ctx1). **Média:** média aritmética dos 9 cenários.

| Cenário | Accuracy LOSO | Interpretação |
|---------|---------------|---------------|
| cunha_salina | 0,9099 | Assinatura eléctrica muito distinta |
| sanduiche_doce_argila_salgada | 0,8559 | Padrão doce+argila+salgada reconhecível |
| argila_superficial | 0,7203 | Argila espessa é detectável |
| aquifero_salobro | 0,6398 | Alguma ambiguidade com outros cenários |
| sem_aquifero | 0,5000 | Difícil de distinguir de outros perfis secos |
| calcario_aquifero | 0,4740 | Calcário varia muito em resistividade |
| aquifero_superficial | 0,3687 | Única fonte principal de aquífero raso — sem ele no treino, o padrão desaparece |
| lente_agua_doce | 0,3291 | Única fonte principal de lente doce — sem ele no treino, o modelo não reconhece o padrão |
| aquifero_confinado_profundo | 0,2720 | O mais difícil — padrão único de aquífero profundo, sem exposição no treino |
| **Média** | **0,5633** | Média dos 9 cenários |

> **Interpretação:** Os cenários com LOSO baixo (`lente_agua_doce`, `aquifero_confinado_profundo`, `aquifero_superficial`) são a **única ou principal fonte** de certos padrões de potencial alto/médio. Quando removidos do treino, o modelo nunca viu esse padrão e falha. Os cenários com LOSO alto (`cunha_salina`, `sanduiche`) têm assinaturas geofísicas tão distintas que outros cenários do treino já fornecem exemplos semelhantes.

### 9.4. Validação com Furos Simulados

> **⚠ Teste do pipeline com furos simulados — NÃO é validação de campo.**
> Os furos simulados vêm do mesmo simulador que os dados de treino e não provam utilidade no terreno.

**40 furos** corresponderam a SEVs: **6 no grupo de teste** e **34 no grupo de treino** (resultados optimistas — SEVs vistas durante o treino).

O potencial verdadeiro é o **y_Potencial da SEV** (não derivado do caudal — ver nota abaixo). Os critérios de aprovação são: (i) MAE do topo do aquífero e % a ±3 m; (ii) classe de água medida pelo SDT do furo vs a classe verdadeira da SEV (`y_Water_Quality_Best`), excluindo SEVs sem aquífero.

**Tabela — Furos no grupo de teste (n=6):**

| Furo | SEV | Potencial real | Potencial previsto | Conf. | Prof. real | Prof. prevista | Caudal | Água (SDT) |
|------|-----|----------------|-------------------|-------|-----------|---------------|--------|-----------|
| FS01 | SIM1402 | medio | baixo | 46,9% | 4,1 m | 3,5 m | 4,06 m³/h | salobra |
| FS12 | SIM0905 | baixo | baixo | 90,2% | — | — | 0,16 m³/h | salgada |
| FS15 | SIM0372 | medio | baixo | 55,2% | 35,6 m | 33,4 m | 6,00 m³/h | salobra |
| FS20 | SIM0680 | baixo | baixo | 51,3% | 16,7 m | 19,1 m | 0,81 m³/h | salobra |
| FS23 | SIM0276 | baixo | baixo | 79,2% | — | — | 0,31 m³/h | salgada |
| FS34 | SIM1237 | alto | alto | 54,0% | 36,4 m | 40,0 m | 14,07 m³/h | doce |

**Métricas — grupo de teste (n=6):**
- Profundidade: MAE = 2,19 m, within ±3 m = 75,0%
- Classe de água (SDT vs SEV, excluindo sem_aquifero): accuracy = 100% (n=4). FS12 e FS23 excluídos: a SEV diz "sem_aquifero" (y_Has_Aquifer=0), logo a classe de água da SEV não é comparável com a água encontrada no furo.
- Erros de potencial: 2 erros medio→baixo (FS01, FS15); **0 erros graves** (baixo↔alto)

**Métricas — grupo de treino (n=34, optimista):**
- Profundidade: MAE = 1,52 m, within ±3 m = 88,0%
- Classe de água (SDT vs SEV, excluindo sem_aquifero): accuracy = 96,0% (n=25). 5 furos excluídos por sem_aquifero.

**Caudal como indicador (não como verdade):**
Correlação de Spearman entre caudal e potencial previsto (ordinal 0/1/2):
- Teste (n=6): ρ = 0,655 (p = 0,158) — tendência positiva mas sem significância (n pequeno)
- Treino (n=34): ρ = 0,913 (p < 0,001) — forte correlação (optimista)

> **Nota sobre o caudal:** Os limiares de caudal originais (alto ≥ 3, médio 0,8–3, baixo < 0,8 m³/h) são incompatíveis com a simulação, onde os intervalos de caudal por classe se sobrepõem (alto 3,7–25; médio 0,8–6; baixo 0–2 m³/h). Nenhum limiar fixo de caudal separa as classes. Por isso, o potencial verdadeiro vem de y_Potencial da SEV (atribuído pelo simulador com base no cenário geológico), e o caudal é reportado apenas como indicador de correlação.

### 9.5. T4 — Salinidade

| Modelo | MAE (mg/L) | R² | MAE log₁₀(SDT) | Accuracy classe água |
|--------|------------|-----|----------------|---------------------|
| T4_rf | 2 721 | 0,846 | **0,234** | **79,3%** |
| T4_xgb | 2 814 | 0,832 | 0,244 | 79,6% |

> **Nota:** O MAE em mg/L (2 721) é dominado pelos valores elevados de SDT nas camadas salgadas (SDT > 10 000 mg/L). O MAE em log₁₀(SDT) = 0,234 é mais informativo: corresponde a um factor de erro médio de 10^0,234 ≈ 1,7× (a previsão erra por ~70% em média na escala original).

**Matriz de confusão da classe de água (T4_rf):**

| Real \ Previsto | Doce | Salobra | Salgada |
|-----------------|------|---------|---------|
| **Doce** | 77 | 38 | 0 |
| **Salobra** | 13 | 79 | 17 |
| **Salgada** | 0 | 5 | 124 |

> A principal confusão é doce → salobra (38/115 = 33% das amostras doce). Salgada é bem separada (accuracy 96%). A classe doce tem recall de 67% — o modelo é conservador, tendendo a classificar água doce como salobra (sobreestima a salinidade).

---

## 10. Resultados e Métricas

### 10.1. Resumo dos Resultados (de `resultados/metricas.csv`)

| Tarefa | Melhor Modelo | Métrica Principal | Valor | Referência |
|--------|--------------|-------------------|-------|------------|
| T1 — Classe de camada | RF (ctx0) | Accuracy | **90,3%** | 89–90% |
| T2 — Potencial | RF (ctx0) | Accuracy | **77,0%** | 75–77% |
| T2 — Erro grave | RF (ctx0) | % baixo↔alto | **6,33%** | 5,7–6,7% |
| T3 — Profundidade (directa) | XGBoost | MAE | **4,187 m** | 4,3 m |
| T3 — Profundidade (2 etapas) | — | MAE | **3,239 m** | 3,2 m |
| T3 — Profundidade (2 etapas) | — | ±3 m | **83,0%** | — |
| T4 — Salinidade | RF | MAE | **2 721 mg/L** | — |
| T4 — Salinidade | RF | R² | **0,846** | — |
| T4 — Salinidade | RF | MAE log₁₀(SDT) | **0,234** | — |
| T4 — Salinidade | RF | Accuracy classe água | **79,3%** | — |

### 10.2. Comparação com Referência (de `docs/baseline_referencia.json`)

| Métrica | Referência | Obtido | Δ |
|---------|------------|--------|---|
| T1 RF acc | 0,9000 | 0,9033 | +0,003 |
| T2 RF acc | 0,7733 | 0,7700 | −0,003 |
| T3 direto MAE | 4,299 | 4,187 | −0,112 |
| T3 2-etapas MAE | 3,243 | 3,239 | −0,004 |

---

## 11. O Dashboard — Guia Completo

O dashboard é uma aplicação web construída com **Streamlit**. Tem dois modos de operação:

### 11.1. Modo Público (4 separadores)

Destinado ao **público geral e técnicos não especializados**. Usa linguagem acessível, sem jargão estatístico.

#### Resumo
- **Cartões:** Pontos estudados, % com bom potencial, profundidade típica da água
- **Gráfico:** Distribuição do potencial (N.º de SEV por classe: baixo/médio/alto)

#### Mapa
- Mapa OpenStreetMap centrado em Cabo Ledo com pontos coloridos (verde/amarelo/vermelho)
- Hover com frase do tipo: *"Potencial ALTO. Água a cerca de 18 m (±8 m). Qualidade provável: doce. Confiança: 82%."*
- Legenda: "Localização esquemática (coordenadas fictícias)"

#### Consultar um Ponto
- Seleccionar uma SEV existente para ver o perfil de camadas e a classificação
- Formulário para introduzir um novo perfil de 5 camadas (resistividade e espessura)
- Os modelos usados são os calibrados **sem contexto geográfico**: `T1_rf_ctx0_cal` (camadas), `T2_rf_ctx0_cal` (potencial), `T3_direto_xgb` (profundidade), `T4_rf` (salinidade). O formulário não pede distância à costa nem à lagoa — o perfil de 5 camadas é suficiente (ver ablação na secção 8.2).
- Resultado: semáforo + frase + barra de confiança + "o que fazer a seguir"
- Se confiança < 55%: *"Resultado incerto — confirme com furo de pesquisa ou nova SEV"*

#### Como Funciona
- Explicação didáctica do que é uma SEV, o que fazem os modelos, e limitações

### 11.2. Modo Técnico (adiciona 2 separadores)

Activado por um interruptor na barra lateral. Adiciona:

#### Modelos
- Comparação de todos os modelos (T1–T4) com gráficos de barras
- Matrizes de confusão interactivas
- Importância das variáveis (Gini)
- Desempenho LOSO por cenário

#### Dados
- Tabelas brutas exportáveis (SEVs, camadas, previsões, métricas)

---

## 12. Figuras e Visualizações

O sistema gera **6 figuras estáticas** em `resultados/figuras/`:

### Figura 1 — Histograma de Resistividade por Classe (`01_histograma_resistividade.png`)

**O que mostra:** A distribuição de log₁₀(ρ) para cada uma das 7 classes de camada.

**Para que serve:** Demonstra visualmente que as classes têm **resistividades sobrepostas** — não é possível classificar uma camada apenas pelo valor de ρ.

### Figura 2 — Matriz de Confusão T1 (`02_confusao_T1.png`)

**O que mostra:** Para cada classe real, quantas camadas foram classificadas como cada classe.

**Para que serve:** Identifica os pares de classes mais confundidos. A diagonal deve ter os valores mais altos.

### Figura 3 — Matriz de Confusão T2 (`03_confusao_T2.png`)

**O que mostra:** A mesma lógica para potencial (3 classes). Verifica se os erros graves (baixo↔alto) são raros.

### Figura 4 — Profundidade Real vs Prevista (`04_profundidade_scatter.png`)

**O que mostra:** Scatter plot com faixa de ±3 m (verde). **59,8%** dos pontos estão dentro da faixa (T3 directo); 83,0% na abordagem de duas etapas.

### Figura 5 — Importância das Variáveis T1 (`05_importancia_T1.png`)

**O que mostra:** Top 15 variáveis do RF (importância por **permutação** no conjunto de teste). `log10_Resistivity` domina (0,092), seguida por `Layer_Index` (0,074) e `Transverse_Resistance_Ohm_m2` (0,022). A permutação é mais fiável do que a importância de Gini (ver secção 5.3).

### Figura 6 — LOSO por Cenário (`06_loso_cenarios.png`)

**O que mostra:** Accuracy por cenário com média de 0,5633. `cunha_salina` (0,91) é o melhor; `aquifero_confinado_profundo` (0,27) o pior.

---

## 13. Limitações e Trabalho Futuro

### 13.1. Limitações Actuais

1. **Dados simulados:** Os modelos foram treinados e avaliados com dados gerados computacionalmente.
2. **Modelo 1D:** Assume camadas horizontais infinitas.
3. **5 camadas fixas:** Pode ser insuficiente para perfis complexos.
4. **9 cenários:** A geologia real pode apresentar combinações não contempladas.
5. **Coordenadas fictícias:** Sem GPS real não é possível correlacionar com geologia de superfície.

### 13.2. Trabalho Futuro

1. Validação com dados reais (SEVs de campo + furos confirmados)
2. Adicionar mais cenários geológicos (melhorar LOSO dos cenários fracos)
3. Incluir features topográficas e geologia de superfície
4. Interface de campo para tablet

---

## 14. Referências

### Métodos Geofísicos

- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied Geophysics* (2ª ed.). Cambridge University Press.

- Loke, M. H. (2004). *Tutorial: 2-D and 3-D electrical imaging surveys*.

- Zohdy, A. A. R. (1989). A new method for the automatic interpretation of Schlumberger and Wenner sounding curves. *Geophysics*, 54(2), 245–253.

### Hidrogeologia

- Fetter, C. W. (2001). *Applied Hydrogeology* (4ª ed.). Prentice Hall.

- Maillet, R. (1947). The fundamental equations of electrical prospecting. *Geophysics*, 12(4), 529–556.

### Aprendizagem Automática

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD*, 785–794.

- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

### Hidrogeologia com ML e SIG

- Gómez-Escalonilla, V., Martínez-Santos, P. e Martín-Loeches, M. (2022). Preprocessing approaches in machine-learning-based groundwater potential mapping: an application to the Koulikoro and Bamako regions, Mali. *Hydrology and Earth System Sciences*, 26(2).

- Martínez-Santos, P. e Renard, P. (2020). Mapping groundwater potential through an ensemble of big data methods. *Groundwater*, 58(4), 583–597.

- Nhu, V. H., et al. (2020). Mapping of groundwater spring potential in karst aquifer system using novel ensemble bivariate and multivariate models. *Water*, 12(4), 985.

### Ferramentas de Software

- Streamlit (https://streamlit.io/) — Framework para dashboards interactivos em Python.
- Plotly (https://plotly.com/) — Biblioteca de visualização interactiva.
- OpenStreetMap (https://www.openstreetmap.org/) — Tiles cartográficos do mapa.

---

*Documento gerado como parte do projecto académico de Modelagem Hidrogeológica de Aquíferos em Cabo Ledo, Angola.*
*Todos os dados são simulados (semente 42) — não utilizar para decisões de perfuração.*
*Todos os valores numéricos foram extraídos de `resultados/metricas.csv`, `resultados/cm_T1.csv`, `resultados/cm_T2.csv`, `resultados/cm_T4_rf.csv`, `resultados/brier_ece.csv`, `resultados/t4_log10_classes.csv`, `resultados/importancia_variaveis.csv`, `resultados/validacao_furos.csv`, `resultados/previsoes_pontos.csv` e `data/_fonte_simulacao/sev_auditoria_simulacao.csv`.*
