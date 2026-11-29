# Dicionário de dados — Cabo Ledo v2 (dados SIMULADOS)

## Leia primeiro: só 3 pastas de dados
| Pasta | O que tem | Precisas de abrir? |
|---|---|---|
| `data/treino/` | `treino_camadas.csv`, `treino_sev.csv`, `variaveis.json` — **os únicos ficheiros que o modelo usa** | Sim |
| `data/real/` | Dados verdadeiros de campo (4 perfis reconstituídos + furos reais quando existirem) | Sim, para validar |
| `data/_fonte_simulacao/` | Origem dos dados de treino (curvas, camadas, resumo, auditoria, parâmetros). Regenerável com `gerar_dataset.py` | Não (só para auditoria) |

> Todos os ficheiros em `data/_fonte_simulacao/` e `data/treino/` são **simulados** (coluna `Origem = simulado`).
> Foram gerados por `gerar_dataset.py` (semente 42) com a física descrita em `parametros_simulacao.json`.
> Não são medições de campo. Servem para treinar e testar o método; a validação final tem de ser feita com SEVs e furos reais.

Regra de ouro: **colunas `y_*` são rótulos (respostas). Nunca entram como variáveis de entrada do modelo.**

## 1. `sev_curvas.csv` — curvas de campo simuladas (37 506 linhas, 1 500 SEVs)
| Coluna | Significado |
|---|---|
| SEV_ID | Identificador (SIM0001…SIM1500) |
| Origem | `simulado` |
| AB_2_m | Semi-distância entre eléctrodos de corrente (m), de 1,5 m até 500/750/875 m, 9 pontos por década |
| MN_2_m | Semi-distância entre eléctrodos de potencial (m): 0,5 · 2 · 5 · 15 · 50 |
| Apparent_Resistivity_Ohm_m | Resistividade aparente com ruído de campo (3 % + saltos de MN + 1 % de pontos anómalos) |
| Estimated_Depth_m | Profundidade de investigação aproximada = 0,4 × AB/2 (regra AB/5). É uma estimativa, não a profundidade de uma camada |

## 2. `sev_camadas.csv` — modelo pós-inversão 1D (7 500 linhas = 1 500 SEVs × 5 camadas)
| Coluna | Significado |
|---|---|
| Layer_Index | 1 (superfície) a 5 (substrato semi-infinito) |
| True_Resistivity_Ohm_m | Resistividade da camada **obtida por inversão da curva ruidosa** (tem erro típico de ±20–40 % nas camadas 3–4) |
| Layer_Top_Depth_m / Layer_Bottom_Depth_m | Topo e base da camada (m). Base da camada 5 = vazio (semi-espaço) |
| y_Layer_Class | **Rótulo**: areia_seca · areia_agua_doce · areia_agua_salobra · areia_agua_salgada · calcario_saturado · argila · folhelho_gipsifero |
| y_Water_Class | **Rótulo**: doce (<1 000 mg/L) · salobra (1 000–10 000) · salgada (>10 000) · nao_aplicavel |
| y_SDT_mg_L | **Rótulo**: sólidos dissolvidos totais reais da água da camada (só camadas saturadas) |
| y_Is_Candidate | **Rótulo**: 1 se for a melhor camada produtiva da SEV |

## 3. `sev_resumo.csv` — uma linha por SEV (1 500)
Contexto: `Zona` (lagoa/costa/interior), `x_rel_m`, `y_rel_m` (esquemáticos), `Dist_Costa_m`, `Dist_Lagoa_m`, `AB2_max_m`, `Fit_RMS_Percent` (qualidade do ajuste da inversão).
Rótulos: `y_Potencial` (baixo/medio/alto) · `y_Has_Aquifer` (0/1) · `y_Best_Layer_Index` · `y_Depth_To_Aquifer_Top_m` · `y_Water_Quality_Best` (doce/salobra/sem_aquifero).

## 4. `sev_auditoria_simulacao.csv` — A VERDADE da simulação (só para auditoria)
Cenário geológico, resistividades e espessuras verdadeiras (antes do ruído e da inversão). **Proibido usar no treino.** Serve para medir o erro da inversão e para a análise "leave-one-scenario-out".

## 5. `parametros_simulacao.json` — todos os pressupostos físicos e regras de rotulagem (editáveis)

## 6. `data/treino/` — tabelas prontas para ML (as únicas que o modelo lê)
* `treino_camadas.csv` (7 500 × 22): variáveis por camada + rótulos `y_*`.
* `treino_sev.csv` (1 500 × 41): variáveis por SEV + contexto + rótulos `y_*`.
* `variaveis.json`: listas oficiais das variáveis (`camadas_base`, `contexto`, `sev_base`) e dos alvos.
* As métricas de referência estão em `docs/baseline_referencia.json` (obtidas com `baseline_referencia.py`).

### Variáveis por camada (`camadas_base`)
Layer_Index · log10_Resistivity · Layer_Top_Depth_m · Layer_Thickness_m · Is_Substrate · Longitudinal_Conductance_S (S=h/ρ) · Transverse_Resistance_Ohm_m2 (T=h·ρ) · Resistivity_Gradient_Above/Below (Δρ/Δz entre centros de camadas vizinhas) · Log_Contrast_Above/Below (Δlog10ρ) · Rho_Rank_In_Profile (1 = mais condutiva) · Rho_Rel_To_Profile_Median · Cumulative_S_Above · Fit_RMS_Percent.
Contexto opcional (`contexto`): Dist_Costa_m · Dist_Lagoa_m.

### Variáveis por SEV (`sev_base`)
log10_rho_1..5 · h_1..4 · base_1..4 · S_total_S · T_total_Ohm_m2 · log10_rho_L · log10_rho_T · Anisotropy_lambda · Idx_Min_Rho · Idx_Max_Rho · log10_rho_min/max · Curve_Type_Code (sinais das 4 transições de ρ, 0–15) · log10_rhoa_min/max/last · Slope_Tail_rhoa · Fit_RMS_Percent.

## 7. `gps_ficticio.csv` e `furos_simulados.csv` — ficheiros FICTÍCIOS (a pedido do autor)

> **Aviso.** Não são localizações nem furos reais. Foram criados para poder desenhar o mapa e testar o código de validação antes de haver dados de campo. Não devem aparecer na dissertação como dados reais.

* **`gps_ficticio.csv`** (1 504 linhas): `SEV_ID`, `Latitude`, `Longitude`, `Origem_GPS`. As 1 500 sondagens simuladas usam as suas coordenadas relativas (x para leste a partir da costa, y para norte) convertidas a partir de uma origem **fictícia aproximada** a Cabo Ledo (`parametros_simulacao.json`, chave `gps_ficticio`). As 4 SEVs reais (`REAL_SEV1..4`) estão em P01 (SEV1 e SEV2, mesmo centro) e P02 (SEV3 e SEV4, mesmo centro, 1,5 km a sul): são **placeholders** a substituir pelo GPS real.
* **`furos_simulados.csv`** (40 furos, colunas iguais ao `furos_reais_TEMPLATE.csv` mais `Origem = simulado`): 12 em pontos de potencial alto, 12 médio e 16 baixo. Cada furo fica a 20–300 m de uma sondagem simulada e herda a verdade dessa sondagem com **variação lateral** (±12 % na profundidade) e **erro de medição** independente da inversão (SDT ±12 %, caudal sorteado por classe de potencial). Os furos secos têm profundidade total entre 30 e 80 m e topo de aquífero vazio. `Data_Perfuracao` fica em branco de propósito.
* **Limite.** Como vêm do mesmo simulador que os dados de treino, só servem para testar o pipeline. Não provam desempenho de campo.
* Regeneração sem tocar nos dados de treino: `python src/gerar_dataset.py extras .` (semente própria, SEED + 1).

## 8. Alvos acrescentados na v3 (em `sev_resumo.csv` e `treino_sev.csv`; são rótulos `y_*`, nunca entram como variáveis)
| Coluna | Significado |
|---|---|
| `y_Aquifer_Type` | livre · semiconfinado · confinado · calcario · salino_costeiro · sem_aquifero. **Definição de trabalho** derivada do cenário simulado (mapa em `parametros_simulacao.json`, chave `tipos_aquifero`); deve ser revista por um hidrogeólogo. O modelo só reproduz esta lógica |
| `y_Depth_Water_Table_m` | Profundidade geológica/hidrogeológica: topo da zona saturada. Igual ao nível freático em aquíferos livres; **não é** o nível piezométrico dos confinados (o simulador não o modela). Nos dados simulados coincide com o topo do aquífero sempre que há aquífero |
| `y_Depth_To_Aquifer_Top_m` | (já existia) topo do aquífero |
| `y_Depth_Aquifer_Base_m` | Base do aquífero (topo + espessura da melhor camada); vazio se não há aquífero |
| `y_Depth_Clay_Top_m` | Profundidade geológica: topo da 1.ª camada de argila (vazio se não existe) |
| `y_Depth_Substrate_Top_m` | Profundidade geológica: topo do folhelho gipsífero (substrato); vazio se não existe |

Contagens: tipo de aquífero — livre 735, salino_costeiro 233, calcario 154, semiconfinado 143, confinado 125, sem_aquifero 110. Regeneração: `python src/gerar_dataset.py extras .` (não altera nenhuma variável de entrada).

## 9. Dados SIMULADOS CALIBRADOS com as SEVs reais (v3): `calibrado_*` e `treino_*_calibrado`
> Simulados, não reais, **sem rótulos de campo**. Gerados por `src/gerar_calibrado.py` (semente 45). As 3 SEVs reais completas (SEV01, SEV02, SEV04) servem só para calibrar a geometria, o ruído e o modo de inversão; **não são usadas como amostras de treino**.

| Ficheiro | Conteúdo |
|---|---|
| `_fonte_simulacao/calibrado_curvas.csv` | 21 471 pontos de curva (600 SEVs `CAL0001…CAL0600`), com a coluna `QC` (ok/outlier, mesmo controlo de qualidade das reais) |
| `_fonte_simulacao/calibrado_auditoria.csv` | A verdade: cenário, ρ e h verdadeiros, geometria real usada. **Nunca entra no treino** |
| `treino/treino_camadas_calibrado.csv` | 3 000 camadas (600 × 5), mesmas colunas de `treino_camadas.csv` + `Fonte_Simulacao` |
| `treino/treino_sev_calibrado.csv` | 600 SEVs, mesmas colunas de `treino_sev.csv` (incluindo os alvos novos) + `Fonte_Simulacao` |

**Como se distinguem dos dados v2** (`Fonte_Simulacao = v3_calibrada_real` contra a v2, que não tem a coluna: ao juntar, preencher `v2_guiada`):
1. **Geometria real:** cada SEV usa o conjunto de aberturas (AB/2, MN/2) de uma das SEVs reais, com ~8 % de pontos perdidos.
2. **Ruído real:** 5 % gaussiano; desvios estáticos por MN/2 (8 %; 25 % em MN/2 = 75 m); heterogeneidade lateral suave de 12 %; 5 % de pontos fora de linha. O QC das reais é aplicado antes da inversão.
3. **Inversão livre** (sem usar a verdade): 3 ou 4 camadas por BIC, dividida em 5 como nas SEVs reais; substrato não resolvido limitado a 20 Ω·m. Ajuste com RMS mediano de 9,3 % (reais: 8 a 14 %).
4. **Rótulos transferidos por sobreposição:** cada camada invertida recebe a classe, o SDT e o sinal de candidata da camada verdadeira com maior sobreposição de profundidade.
5. **Cenários:** os 9 originais mais 3 "tipo real" (`tipo_real_arenoso_salobro` 79, `tipo_real_argiloso` 87, `tipo_real_lente_fina` 87), ~45 % do total. Neles a ambiguidade argila / areia salobra / areia salgada é sorteada (≈ 50/50): **são pressupostos do autor do simulador, não conhecimento de campo**.
6. **Distribuição:** potencial 54 % baixo, 30 % médio, 16 % alto; tipo de aquífero livre 319, salino_costeiro 111, sem_aquifero 71, semiconfinado 36, calcario 33, confinado 30.

Regeneração (1 núcleo: ~18 min, por blocos): `for k in 0 1 2 3 4 5; do python src/gerar_calibrado.py . 600 parte $k 6; done; python src/gerar_calibrado.py . 600 final`.
Experiência de referência: `docs/eval_calibrado.py` (resultados no prompt v3, secção A6).

## 10. Posição geográfica e área de estudo (v3.3)
* **`data/real/sev_reais_gps.csv`** (SEVs reais; substitui o antigo `..._TEMPLATE`): `Latitude`, `Longitude`, `Cota_m`, `Azimute_graus`, `Azimute_origem`, `Sistema_Referencia`, `Origem_GPS`, `Ponto_do_relatorio`, `Linha_AB2_max_m`, `Observacoes`. **As posições são PROVISÓRIAS e FICTÍCIAS** (`Origem_GPS = ficticio_placeholder`): parti do centro aproximado da localidade de Cabo Ledo (9,650°S; 13,233°E, fonte pública), SEV01 e SEV02 em P01, SEV04 e SEV3_parcial em P02 (1,5 km a sul, valor do relatório v1). Os azimutes vêm do relatório (SEV01 e SEV04 E-W; SEV02 e SEV3 N-S), a confirmar; a correspondência ficheiro ↔ perfil está por confirmar. **Substituir pelo GPS real.**
* **`data/real/area_estudo.geojson`**: polígono **fictício** (cápsula de 1 km à volta de P01 e P02; `Origem = ficticio_placeholder`). Substituir pelo limite real.
* `data/_fonte_simulacao/gps_ficticio.csv`: só as 1 500 simuladas (`ficticio_aleatorio`), para uso interno e para a vista opcional "mostrar simuladas" do modo técnico.
* Ficheiro opcional a fornecer pelo autor: `data/real/limites_administrativos.geojson` (encarte do mapa cartográfico). Nota: fontes públicas divergem sobre se Cabo Ledo é comuna de Quiçama, na província de Luanda, ou município da província de Icolo e Bengo; confirmar antes de rotular o encarte.

## 11. Dados sintéticos em modo normal (v3.4)
* Os dados reais (`data/real/`) ficam **guardados e intactos, mas não são usados** (`FONTE_DADOS = "sintetico"` em `config.py`).
* `gps_ficticio.csv` tem agora as **2 100 simuladas** (1 500 v2 + 600 calibradas, posições fictícias); `data/real/area_estudo.geojson` é um polígono fictício à volta delas.
* **Conjunto de demonstração:** as SEVs de **teste** (fora da amostra de treino) de cada fonte, divisão 80/20 por `SEV_ID`, semente 42, `GroupShuffleSplit`: 300 da v2 + 120 calibradas = **420**.
* `docs/exemplos_upload/`: dois CSV de curvas **sintéticas** para demonstrar o carregamento de SEVs (`AB_2_m`, `MN_2_m`, `Apparent_Resistivity_Ohm_m`).
