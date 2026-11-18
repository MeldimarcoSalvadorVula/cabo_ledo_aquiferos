# PROMPT PARA O AGENTE DE CÓDIGO — Projecto Cabo Ledo v2

> Cola este documento inteiro no teu agente de código (Claude Code, Cursor, etc.), a partir da pasta raiz do projecto.
> O agente deve executar as fases **por ordem** e **parar para te mostrar o relatório de cada fase** só se um critério de aceitação falhar.

---

## 0. PAPEL, REGRAS E CONTEXTO

Tu és o engenheiro de software e de ciência de dados responsável por reconstruir o projecto **"Sistema Integrado de Modelação Preditiva e Avaliação do Potencial Hidrogeológico de Aquíferos em Cabo Ledo, Angola"** numa **versão 2 limpa, honesta e compreensível**.

O projecto actual está em `C:\Users\Mauro Dias\Downloads\cabo_ledo_aquiferos\cabo_ledo_aquiferos` (Windows, PowerShell, Python 3.12). **Nunca uses caminhos absolutos no código**; usa `pathlib` e caminhos relativos à raiz do projecto.

### Regras gerais (obrigatórias)
1. **Backup antes de apagar.** Nada é apagado antes da Fase 0 estar concluída e verificada.
2. **Não inventes dados.** Os dados novos já foram gerados e são fornecidos (ver Fase 3). Todos são **simulados** e têm de estar identificados como tal em todo o lado (colunas `Origem`, dashboard, relatórios).
3. **Fuga de informação (data leakage) é o erro nº 1 a evitar.** Colunas `y_*`, o ficheiro `sev_auditoria_simulacao.csv` e a coluna `Scenario` **nunca** entram como variáveis de entrada.
4. **Particionar sempre por SEV (`SEV_ID`)**, nunca por linha/camada. Camadas da mesma SEV não podem estar uma no treino e outra no teste.
5. **Não "afines" até atingir um número.** Reporta o que obténs. Se for pior do que a referência (Secção 9), diz-o e investiga a causa; não alteres rótulos, dados ou regras para subir métricas.
6. **Linguagem:** código e nomes de colunas em inglês (como nos ficheiros fornecidos); comentários, mensagens, dashboard e documentos em **português (Angola)**.
7. **Reprodutibilidade:** semente `42` em tudo; fixa versões em `requirements.txt`; `python run_all.py` deve refazer tudo de ponta a ponta com um único comando.
8. Faz **commits git** no fim de cada fase (`git init` se ainda não existir) com mensagens claras (`fase-1: limpeza`, etc.).

### O que está errado na versão 1 (e porque se refaz)
| # | Problema na v1 | Consequência |
|---|---|---|
| 1 | O rótulo `classe_potencial` era calculado por **limiares de ρ e espessura** (função `classificar_camada`) e o modelo recebia **as mesmas variáveis** (ρ, h, S, T) | O modelo apenas "reaprendeu a regra". A exactidão de 98,8 % é **circular** e não mede capacidade de previsão real |
| 2 | As 400 SEVs eram **4 perfis reais × 100 variações** | Pseudo-replicação: a divisão aleatória 80/20 pôs "quase-cópias" no treino e no teste; só o LOPO (66–100 %) é honesto |
| 3 | A "melhor camada" era quase sempre a **camada 3** | A regressão de profundidade era quase trivial (soma de espessuras fixas) |
| 4 | Regra `ρ < 10 Ω·m → baixo` juntava **argila e água salgada** | Era exactamente a confusão que o projecto devia resolver |
| 5 | Dezenas de ficheiros de treino/saída, 3 "dashboards" (Streamlit, Power BI, mapa HTML), 10+ scripts numerados | Confusão para o autor e para quem lê |

---

## FASE 0 — BACKUP E PRESERVAÇÃO DOS DADOS REAIS (antes de apagar qualquer coisa)

1. Cria o backup **fora** da pasta do projecto:
   `C:\Users\Mauro Dias\Downloads\cabo_ledo_BACKUP_v1.zip` (usa `shutil.make_archive`). Verifica que o zip abre e contém `config.py`, `data/`, `resultados_parceiro/`. Escreve o SHA-256 do zip em `BACKUP_v1_SHA256.txt` (fora do projecto também).
2. **Congela as métricas da v1** (para o relatório de comparação) em `docs/v1_metricas_congeladas.json`: copia o conteúdo de `resultados_parceiro/metricas_modelos.csv`, `metricas_regressao.csv`, `perfis_resumo.csv` e a distribuição de classes (33 baixo / 169 médio / 198 alto).
3. **Preserva os 4 perfis reais** (isto é o único dado "de campo" que existe):
   - A partir de `data/raw/parceiro/sev_camadas.csv` e `sev_curvas_brutas.csv`, calcula para cada `perfil_base` (SEV1…SEV4) a **mediana** de `resistividade_ohm_m`, `espessura_m` e de `rho_aparente_ohm_m` por `ab2_m`.
   - Grava em `data/real/sev_reais_reconstituidos.csv` com as colunas do formato novo (`SEV_ID` = `REAL_SEV1`…`REAL_SEV4`, `Origem = real_reconstituido_relatorio`, `Layer_Index`, `True_Resistivity_Ohm_m`, `Layer_Top_Depth_m`, `Layer_Bottom_Depth_m`) e `data/real/sev_reais_curvas.csv` (`AB_2_m`, `MN_2_m`, `Apparent_Resistivity_Ohm_m`).
   - Estes 4 perfis foram **reconstituídos a partir do relatório**, não são leituras brutas do aparelho. Se existirem os ficheiros de campo originais (Excel/CSV do SAS/ABEM/Syscal), **pede-os ao utilizador** e usa-os em vez dos reconstituídos.
   - Se `data/raw/validacao_furos.csv` contiver furos **reais**, move-o para `data/real/furos_reais_A_CONFIRMAR.csv` (formato do `furos_reais_TEMPLATE.csv`, com coluna `Origem = real_a_confirmar`). **Os 40 furos do utilizador têm origem por confirmar:** não os uses para avaliar nem para treinar até o utilizador confirmar quem os mediu, quando e onde. Se contiver dados fictícios, não o uses. **Nunca os mistures com `furos_simulados.csv`.**
4. Critério de aceitação: backup verificado + os 3 ficheiros em `data/real/` existem e têm 4 SEVs cada.

---

## FASE 1 — LIMPEZA DA PASTA

Depois da Fase 0, **apaga** (git rm quando aplicável):

| Apagar | Motivo |
|---|---|
| `data/raw/parceiro/` (inclui `.bak`, `LEIA-ME.md`) | Dados v1 (200 sintéticos antigos + 400 pseudo-replicados). Já preservados no backup |
| `data/raw/sev_cabo_ledo.csv`, `data/raw/sev_parceiro.csv` | Duplicados / demonstração |
| `data/processed_parceiro/` | Features antigas |
| `resultados_parceiro/` (modelos, figuras, métricas) | Substituídos por `modelos/` e `resultados/` |
| `powerbi_parceiro/`, `dashboard_powerbi/` | Dois dashboards a mais. O dashboard oficial passa a ser **só o Streamlit** |
| `docs-relatorio/` (manual PDF antigo e `gerar_pdf_manual.py`) | Desactualizado; o novo relatório está em `docs/` |
| Scripts: `00_importar_dados_parceiro.py`, `02_preprocessamento.py`, `03_treino_avaliacao.py`, `03b_regressao_profundidade.py`, `04b_resultados_coord_relativas.py`, `06_exportar_powerbi_excel.py`, `07_mapa_html.py`, `08_gerar_pbip.py`, `09_analise_por_perfil.py`, `limpar_e_reclassificar.py`, `modelos_extra.py` | Substituídos por `src/` |
| Qualquer `*.bak`, `__pycache__/`, `.ipynb_checkpoints/`, ficheiros `.joblib` antigos | Lixo |

**Mantém e reescreve:** `config.py`, `run_all.py`, `requirements.txt`, `app_streamlit.py` (passa para `app/`).

Critério: `git status` limpo; a árvore de pastas é exactamente a da Fase 2 (sem pastas extra).

---

## FASE 2 — ESTRUTURA NOVA (e só esta)

```
cabo_ledo_aquiferos/
├── README.md                      # 1 página: o que é, como correr, como abrir o dashboard
├── CHANGELOG.md                   # v1 -> v2 (resumo; o detalhe está no relatório)
├── requirements.txt
├── config.py                      # caminhos (pathlib), semente 42, limiares, nomes de classes
├── run_all.py                     # orquestrador: gerar/verificar dados -> features -> treino -> avaliação -> tabelas do dashboard
├── data/                          # SÓ 3 pastas
│   ├── treino/                    # FORNECIDO. O que o modelo lê: treino_camadas.csv, treino_sev.csv, variaveis.json
│   ├── real/                      # dados de campo: 4 SEVs reconstituídas + furos reais (quando existirem) + TEMPLATE
│   └── _fonte_simulacao/          # FORNECIDO. Origem dos dados de treino (regenerável); só para auditoria: sev_curvas, sev_camadas, sev_resumo, sev_auditoria_simulacao, gps_ficticio, furos_simulados, parametros_simulacao.json, DICIONARIO_DADOS.md
├── src/
│   ├── gerar_dataset.py           # FORNECIDO (não alterar sem registar no CHANGELOG)
│   ├── features.py                # construir_features(): MESMA lógica do gerar_dataset.py (ver Fase 3)
│   ├── treino.py                  # treino das 4 tarefas
│   ├── avaliar.py                 # métricas, matrizes de confusão, LOSO, ablação, perfis reais
│   ├── validar_furos.py           # compara previsões com furos (simulados agora; reais quando confirmados)
│   ├── previsao.py                # classe Predictor usada pelo dashboard (carrega modelos, devolve texto simples + confiança)
│   └── modelos_extra.py           # DuasEtapasRegressor (nova versão, ver Fase 4)
├── modelos/                       # SÓ os modelos finais (.joblib) + modelo_info.json
├── resultados/
│   ├── metricas.csv               # UMA tabela oficial (todas as tarefas e modelos)
│   ├── matrizes_confusao.csv
│   ├── importancia_variaveis.csv
│   ├── previsoes_pontos.csv       # 1 linha por SEV: alvo, previsão, confiança (alimenta o dashboard)
│   ├── relatorio_automatico.md    # métricas finais preenchidas pelo código
│   └── figuras/                   # no máximo 6 PNG (lista na Fase 5)
├── app/
│   ├── app_streamlit.py
│   └── textos_pt.py               # todos os textos visíveis ao público, num só sítio
├── docs/
│   ├── v1_metricas_congeladas.json
│   ├── baseline_referencia.json   # FORNECIDO (métricas de referência da Secção 9)
│   └── ARQUITECTURA.md            # 1 página
└── tests/
    └── test_pipeline.py           # testes de aceitação (Fase 8)
```

Copia os ficheiros fornecidos para os locais acima: o zip já traz `data/`, `src/gerar_dataset.py` e `docs/` (com `baseline_referencia.py` e `baseline_referencia.json`) nas posições finais; basta copiar o conteúdo para a raiz do projecto. Os scripts correm a partir da raiz (`python src/gerar_dataset.py 1500 .`, `python docs/baseline_referencia.py`). **Regra do autor: o mínimo de pastas e ficheiros.** Só existem `treino`, `real` e `_fonte_simulacao` dentro de `data/`; não cries mais nenhuma pasta de dados (nada de "parceiro", "processado", "modificado", "backup").

---

## FASE 3 — DADOS NOVOS E ENGENHARIA DE ATRIBUTOS

### 3.1 O que são os dados (explicação curta; detalhe em `DICIONARIO_DADOS.md`)
- 1 500 SEVs **simuladas** com física real: SDT (sólidos dissolvidos) → condutividade da água → resistividade da rocha (Lei de Archie + condução de argila) → curva Schlumberger (Pekeris/Stefanescu, filtro de Hankel de Key 2009) → ruído de campo → **inversão 1D** → modelo de 5 camadas.
- 9 cenários geológicos (lente de água doce, aquífero salobro, cunha salina, argila superficial, calcário aquífero, sem aquífero, sanduíche doce-argila-salgada, aquífero superficial, aquífero confinado profundo). O aquífero pode estar nas camadas 2, 3 ou 4.
- Os **rótulos vêm da verdade da simulação** (litologia e SDT reais), **não** de limiares sobre a resistividade. Por isso o modelo tem de **inferir** e comete erros realistas, em particular a confusão **argila ↔ areia com água salgada**.

### 3.2 Verificação dos dados
- O modelo lê **apenas** `data/treino/` (`treino_camadas.csv`, `treino_sev.csv`, `variaveis.json`). `data/_fonte_simulacao/` só serve para gerar/auditar e para o teste LOSO (cenário).
- Confirma contagens: `_fonte_simulacao/sev_curvas.csv` 37 506 linhas; `sev_camadas.csv` 7 500; `sev_resumo.csv` 1 500; `treino_camadas.csv` 7 500×22; `treino_sev.csv` 1 500×41.
- Confirma que `Layer_Class` tem 7 classes e `y_Potencial` tem baixo≈699 / médio≈411 / alto≈390.
- Faz um gráfico de controlo (não vai para o dashboard): histogramas de `True_Resistivity_Ohm_m` por `y_Layer_Class` (mostra a sobreposição argila × água salgada).

### 3.3 `src/features.py`
Implementa `construir_features(camadas, resumo, curvas)` **com a mesma lógica** da função homónima em `gerar_dataset.py` (copia e limpa; não reinventes). Teste de aceitação: regenerar `treino_camadas.csv` e `treino_sev.csv` a partir de `data/_fonte_simulacao/*` e verificar com os de `data/treino/`: `np.allclose(..., atol=1e-4)` com os ficheiros fornecidos.

Variáveis por camada (lista oficial em `variaveis.json`): `Layer_Index, log10_Resistivity, Layer_Top_Depth_m, Layer_Thickness_m, Is_Substrate, Longitudinal_Conductance_S (h/ρ), Transverse_Resistance_Ohm_m2 (h·ρ), Resistivity_Gradient_Above/Below (Δρ/Δz), Log_Contrast_Above/Below, Rho_Rank_In_Profile, Rho_Rel_To_Profile_Median, Cumulative_S_Above, Fit_RMS_Percent`. Contexto opcional: `Dist_Costa_m, Dist_Lagoa_m`.

Porque estas variáveis (para escreveres nos docstrings): argila e areia com água salgada têm ρ baixa e parecida; o que as separa é o **contexto no perfil** — contraste com as camadas vizinhas, posição na coluna, condutância acumulada acima, espessura, distância ao mar/lagoa. **Nota honesta (inclui no docstring):** estas variáveis são funções de ρ e h, logo não acrescentam informação nova por si; ajudam o modelo a ver o padrão. Informação genuinamente nova (SDT medido, IP/cargabilidade, diagrafias, logs de furos) só pode vir de novas campanhas.

---

## FASE 4 — METODOLOGIA DE TREINO

### 4.1 Protocolo de validação (igual para todas as tarefas)
1. **Divisão 80/20 por `SEV_ID`** (`GroupShuffleSplit`, `random_state=42`). O conjunto de teste só é usado **uma vez**, no fim.
2. **`GroupKFold(5)` por `SEV_ID`** dentro do treino para a procura de hiperparâmetros (`GridSearchCV` ou `RandomizedSearchCV` modestos; grelhas pequenas).
3. **Leave-One-Scenario-Out (LOSO)** na tarefa T2, usando `sev_auditoria_simulacao.csv` **apenas para obter o cenário** (nunca como variável). Serve de teste de stress: "e se aparecer uma geologia que o modelo nunca viu?".
4. **Ablação do contexto:** treinar cada modelo com e sem `Dist_Costa_m`/`Dist_Lagoa_m`; reportar a diferença. Modelo final = o melhor em CV (em empate, o **sem contexto**, mais simples e menos dependente da geografia).
5. **Perfis reais:** passar os 4 perfis de `data/real/` pelo mesmo pipeline e guardar as previsões em `resultados/` (verificação de plausibilidade; **não** se calcula exactidão porque não há verdade de referência independente).

### 4.2 As 4 tarefas
| Tarefa | Unidade | Alvo | Modelos a comparar | Métricas |
|---|---|---|---|---|
| **T1 — O que é cada camada?** | camada (7 500) | `y_Layer_Class` (7 classes) | RandomForest, XGBoost, SVM (RBF, com `StandardScaler`) | exactidão, F1-macro, Kappa; **matriz de confusão**; recall e taxa de confusão **argila ↔ areia_agua_salgada** |
| **T2 — Potencial do ponto** | SEV (1 500) | `y_Potencial` (baixo/médio/alto, ordinal) | RF, XGBoost, SVM + **Modelo B híbrido** (opcional): usa T1 + T4 e aplica as regras hidrogeológicas de `parametros_simulacao.json` | exactidão, F1-macro, Kappa ponderado, **erro grave** (baixo↔alto, calculado com a ordem baixo<médio<alto e nunca com a ordem alfabética do `LabelEncoder`), LOSO |
| **T3 — A que profundidade está a água?** | SEV com aquífero (`y_Has_Aquifer==1`, 1 114) | `y_Depth_To_Aquifer_Top_m` | (a) XGBoost directo; (b) **Duas Etapas**; (c) média simples (linha de base) | MAE, RMSE, R², % dentro de ±3 m, % dentro de ±20 % |
| **T4 — Quão salgada é a água?** *(opcional mas recomendada)* | camada saturada (≈1 680) | `log10(y_SDT_mg_L)` | RF e XGBoost regressores | MAE em log10, exactidão da classe doce/salobra/salgada derivada |

### 4.3 Regressor "Duas Etapas" (`src/modelos_extra.py`)
Reescreve a classe para o novo problema (a camada do aquífero **já não é sempre a 3**):
1. Classificador binário ao nível da camada: probabilidade de `y_Is_Candidate==1` (features por camada, **inclui o contexto se o ablation o escolher**).
2. Em cada SEV, escolhe a camada com maior probabilidade → profundidade = `Layer_Top_Depth_m` invertida dessa camada (= soma das espessuras acima).
3. Devolve também a camada escolhida e a probabilidade (confiança).
Compara com o regressor directo; reporta qual vence e por quanto. **Intervalo de incerteza:** calcula o quantil 90 % do erro absoluto em validação cruzada e devolve "profundidade ± erro típico" ao dashboard.

### 4.4 Calibração e confiança
Calibra as probabilidades dos classificadores de T1 e T2 (`CalibratedClassifierCV`, isotónica ou sigmoide, por `GroupKFold`). A confiança mostrada ao público é a **probabilidade calibrada da classe prevista**. Se `< 0,55`, o resultado é marcado como **"incerto"**.

### 4.5 Validação por furos (`src/validar_furos.py`) — teste do pipeline, não validação de campo
- **GPS e furos fornecidos são FICTÍCIOS** (`data/_fonte_simulacao/gps_ficticio.csv` e `furos_simulados.csv`, coluna `Origem = simulado`). Foram gerados a pedido do autor para poder construir e testar o mapa e o código de validação **antes** de haver dados reais.
- O script compara, para cada furo, a previsão da SEV indicada em `SEV_mais_proximo` com o que o furo "mediu": erro da profundidade do topo do aquífero (m), concordância da classe de água (doce/salobra/salgada, a partir de `SDT_mg_L`) e concordância do potencial com o caudal (alto ≥ 3 m³/h; médio 0,8–3; baixo < 0,8; limiares editáveis em `config.py`, são pressupostos).
- Grava `resultados/validacao_furos.csv` e uma linha-resumo em `metricas.csv` com `split = furos_simulados`. **Toda a saída deve levar a etiqueta "teste do pipeline com furos simulados — não é validação de campo".**
- Os furos simulados são gerados pelo mesmo simulador que os dados de treino; por isso as métricas **não provam utilidade no terreno**. Só servem para verificar que o código corre e para mostrar a ideia.
- Quando houver furos reais confirmados, o mesmo script corre sobre `data/real/furos_reais.csv` (coluna `Origem = real`) e só então se podem reportar métricas de validação.

### 4.6 Guardar
- `modelos/`: apenas `t1_camadas.joblib`, `t2_potencial.joblib`, `t3_profundidade.joblib`, `t4_salinidade.joblib` (se existir) e `modelo_info.json` (versão do código, data, semente, lista de variáveis, versões de sklearn/xgboost, métricas de CV).
- `resultados/metricas.csv`: **uma só tabela** com colunas `tarefa, modelo, contexto(0/1), split(cv/teste), metrica, valor`.

---

## FASE 5 — FIGURAS (máximo 6)

1. Histograma de resistividade por tipo de camada (mostra a sobreposição argila × salgada).
2. Matriz de confusão T1 (normalizada por linha, com percentagens).
3. Matriz de confusão T2.
4. Previsto vs observado da profundidade (T3) com a linha de 1:1 e a faixa ±3 m.
5. Importância das variáveis (permutação, top 10) para T1.
6. Desempenho por cenário (LOSO).
Cada figura: título em forma de **frase** ("O modelo confunde 1 em cada 5 areias salgadas com argila"), eixos em português, unidades explícitas, paleta amiga de daltónicos.

---

## FASE 6 — DASHBOARD PARA O PÚBLICO GERAL (`app/app_streamlit.py`)

**Princípio:** mantém todo o rigor, mas só mostra ao público o que ele consegue ler em 10 segundos. Os detalhes técnicos ficam **atrás de um interruptor** "Modo técnico".

### 6.1 Regras de design
- **Banner fixo no topo, sempre visível:** "Versão de demonstração com dados simulados (calibrados com 4 sondagens reais de Cabo Ledo). Não use estes resultados para decidir onde furar sem confirmação no terreno."
- Português simples. **Proibido** no modo público: "resistividade aparente", "inversão", "Kappa", "F1", "AUC", "Dar-Zarrouk". Usar: "água doce / salobra / salgada", "argila (terreno que não dá água)", "profundidade da água", "confiança".
- Semáforo com **cor + ícone + palavra** (nunca só cor): 🟢 Alto, 🟡 Médio, 🔴 Baixo. Paleta amiga de daltónicos.
- Máximo **1 mensagem principal por ecrã** e **no máximo 1 gráfico por separador** no modo público.
- Todos os textos em `app/textos_pt.py`.
- Telemóvel primeiro: colunas que colapsam, letras ≥16 px, botões grandes.

### 6.2 Separadores (modo público)
1. **Resumo** — 3 cartões grandes: "Pontos estudados", "Pontos com bom potencial (%)", "Profundidade típica da água (m)". Um único gráfico de barras simples: potencial por zona (lagoa / costa / interior) com a frase de título.
2. **Mapa** — pontos coloridos pelo semáforo; clique → balão com texto-frase: "Potencial **ALTO**. Água a cerca de **18 m** (±3 m). Qualidade provável: **doce**. Confiança: **82 %**." Filtro único: zona. (Usa `folium` + `streamlit-folium`; coordenadas lidas de `data/_fonte_simulacao/gps_ficticio.csv`, que são **fictícias**; mostra no mapa a legenda "Localização esquemática (coordenadas fictícias)". Quando existir o GPS real, substitui as linhas `REAL_SEV1..4` e a origem em `parametros_simulacao.json`; a regeneração (`python src/gerar_dataset.py extras .`) recalcula as coordenadas dos pontos simulados.)
3. **Consultar um ponto** — o utilizador escolhe um ponto do mapa **ou** preenche o formulário simples de uma nova sondagem (5 camadas: resistividade e espessura, com um botão "Preencher exemplo"). Resultado em cartão: semáforo + frase + barra de confiança + "o que fazer a seguir" (ex.: "Resultado incerto: confirme com um furo de pesquisa").
4. **Como funciona** — 5 passos ilustrados em texto (medimos a corrente no solo → o modelo reconhece o tipo de terreno → estima a água → dá semáforo e confiança) + **glossário** (6–8 termos) + **limitações** (dados simulados; argila e água salgada podem confundir-se; precisa de confirmação no terreno).

### 6.3 Modo técnico (interruptor na barra lateral)
Acrescenta: matrizes de confusão, tabela de métricas, importância das variáveis, curva de uma SEV (ρ aparente vs AB/2) e o perfil de camadas. Cada gráfico com legenda "como ler" em 1 frase.

### 6.4 Componentes e dados
- Lê apenas `resultados/previsoes_pontos.csv` e usa `src/previsao.py` para o formulário. Nunca recalcula o treino.
- Cache com `st.cache_data`/`st.cache_resource`.
- Gráficos com `plotly` ou `matplotlib`; paleta única; sem 3D, sem ROC, sem *heatmaps* no modo público.
- **Não** gera Power BI. Se o utilizador precisar de exportar, um botão "Descarregar tabela (CSV)" basta.

---

## FASE 7 — DOCUMENTAÇÃO MÍNIMA

- `README.md` (1 página): objectivo; aviso "dados simulados"; instalação (`python -m venv .venv`, `pip install -r requirements.txt`); `python run_all.py`; `streamlit run app/app_streamlit.py`.
- `CHANGELOG.md`: lista curta v1 → v2.
- `docs/ARQUITECTURA.md`: diagrama de texto do fluxo e tabela de ficheiros.
- `resultados/relatorio_automatico.md`: gerado pelo código com as métricas finais, para colar no relatório da v2.

---

## FASE 8 — TESTES E CRITÉRIOS DE ACEITAÇÃO (`tests/test_pipeline.py`)

| Teste | Critério |
|---|---|
| Features reproduzem os ficheiros fornecidos | `allclose(atol=1e-4)` |
| Sem fuga | nenhuma coluna `y_*`, `Scenario`, `truth_*` em `X`; nenhuma `SEV_ID` em treino **e** teste |
| Partição por grupo | `set(ids_treino) ∩ set(ids_teste) == ∅` |
| Modelos carregam e prevêem | `Predictor` devolve classe, confiança e profundidade para um exemplo |
| Dashboard arranca | `streamlit run` sem excepções; banner de dados simulados presente |
| `run_all.py` de raiz | corre do zero (apagando `modelos/` e `resultados/`) |
| Furos | `validar_furos.py` corre com `furos_simulados.csv` e a saída contém a etiqueta "furos simulados — não é validação de campo" |
| Pasta limpa | sem `.bak`, `parceiro`, `powerbi`, `pbip`, `__pycache__` no repositório |

---

## 9. RESULTADOS DE REFERÊNCIA (obtidos no planeamento com `baseline_referencia.py`)

Conjunto de teste (300 SEVs / 1 500 camadas, divisão por SEV, semente 42). **Não são metas a atingir**; servem para detectar erros (se obtiveres 99 %, há fuga de dados).

| Tarefa | Referência | Nota |
|---|---|---|
| T1 camadas (XGBoost, RF) | exactidão ≈ 0,89–0,90; F1-macro ≈ 0,78–0,80 | ≈ 20 % das areias salgadas são previstas como argila |
| T2 potencial (RF, XGB) | exactidão ≈ 0,75–0,77; Kappa ≈ 0,61–0,63; erro grave (baixo↔alto) ≈ 6–7 % | o contexto geográfico quase não ajuda |
| T2 LOSO (XGB) | de 0,28 (cenário confinado profundo) a 0,90 (cunha salina) | cenário nunca visto = desempenho cai |
| T3 profundidade | Duas Etapas MAE ≈ 3,2 m (R² ≈ 0,50; 83 % dentro de ±3 m); direto XGB MAE ≈ 4,3 m (R² ≈ 0,72, melhor que o das Duas Etapas, que tem R² ≈ 0,50 porque, quando escolhe a camada errada, o erro é grande); média simples ≈ 9,8 m | camada certa escolhida em ≈ 92 % |

Se os teus valores diferirem muito (> 5 pontos percentuais em exactidão ou > 1 m em MAE), **investiga antes de seguir** (versões, semente, divisão por grupo, features).

---

## 10. ARMADILHAS A EVITAR

1. Usar `y_*`, `Scenario` ou `truth_*` como variável de entrada.
2. Dividir por linha em vez de por SEV.
3. Reportar métricas no treino ou escolher o modelo pelo teste.
4. Reintroduzir limiares de ρ como "regra" para criar rótulos.
5. Deixar a palavra "calibrado" ou "real" colada a dados simulados.
6. Caminhos absolutos (`C:\Users\Mauro Dias\...`) dentro do código.
7. Criar pastas ou ficheiros de dados além dos 3 definidos (`treino`, `real`, `_fonte_simulacao`) ou guardar backups dentro do projecto.
8. Mostrar ao público gráficos que exigem formação em geofísica.
9. Apresentar `gps_ficticio.csv` ou `furos_simulados.csv` como dados reais, ou reportar métricas dos furos simulados como validação de campo.
10. Misturar os 40 furos reais por confirmar com os simulados.

---

## 11. ENTREGÁVEIS E RELATÓRIO FINAL DO AGENTE

No fim, responde-me com:
1. Árvore final de ficheiros (`tree /F`) e confirmação de que a pasta está limpa.
2. Tabela de métricas finais vs. referência da Secção 9, com comentário a qualquer desvio.
3. Capturas de ecrã (ou descrição) dos 4 separadores do dashboard.
4. Lista de decisões que tomaste e que eu deva rever (por exemplo, escolha do modelo final, uso ou não do contexto geográfico).
5. Pontos em aberto: GPS real do P01; leituras originais de campo; dados de furos reais para validação.

---

## ANEXO A — Pressupostos físicos e regras de rotulagem (em `parametros_simulacao.json`)

- Água: `ρ_água [Ω·m] = 10 000 / CE [µS/cm]`; `CE = SDT / k`, `k ∈ [0,55; 0,75]` (incerteza real).
- Classes de água: doce `< 1 000 mg/L`; salobra `1 000–10 000`; salgada `> 10 000`.
- Areia saturada: `σ = φ^m · σ_água / a + σ_superfície(fracção de argila)`; φ 0,25–0,40, m 1,5–2,0, a 0,6–1,0.
- Calcário saturado: Archie com φ 0,12–0,30, m 1,7–2,3. Argila: `σ` de argila 0,04–0,40 S/m + poros. Folhelho gipsífero: ρ mediana 14 Ω·m. Areia seca: mediana 90–130 Ω·m.
- Potencial (rótulo, a partir da melhor camada produtiva): **alto** = SDT < 1 000 e h ≥ 15 m e topo < 150 m; **médio** = (SDT < 1 000 e 6 ≤ h < 15) ou (1 000 ≤ SDT < 3 000 e h ≥ 10) ou (SDT < 1 000 e h ≥ 15 e topo ≥ 150); **baixo** = restante (inclui sem aquífero e SDT ≥ 3 000).
- Ruído: 3 % gaussiano, saltos de MN de 2 %, 1 % de pontos anómalos de ±15 %.
- Inversão: modelo inicial = verdade perturbada (±40 % em ρ, ±30 % em h); ajuste MAP com prior log-normal (σ = 0,5) — equivale a uma inversão guiada por informação geológica prévia.
- **Estes limiares são pressupostos de planeamento e devem ser revistos pelo autor/hidrogeólogo.** Alterá-los = editar `parametros_simulacao.json` e regenerar (`python src/gerar_dataset.py 1500 .`).
