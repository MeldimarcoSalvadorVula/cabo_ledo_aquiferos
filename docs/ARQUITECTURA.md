# Arquitectura do Sistema — Cabo Ledo v3

## Visão Geral

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────┐    ┌─────────────┐
│ data/treino/    │───▶│ src/features.py  │───▶│ src/        │───▶│ modelos/    │
│ data/real/      │    │ construir_       │    │ treino_v3.py│    │ v2cal/      │
│ data/_fonte_sim/│    │ features*()      │    │ T1–T6,T3a–e │    │ (.joblib)   │
└─────────────────┘    └──────────────────┘    └─────────────┘    └──────┬──────┘
                                                                          │
         ┌────────────────────────────────────────────────────────────────┤
         │                                                                │
         ▼                                                                ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────┐  ┌────────────────┐
│ src/avaliar.py   │───▶│  resultados/     │    │src/prever_   │  │  Dashboard     │
│ métricas, LOSO,  │    │  metricas.csv    │    │  reais.py    │  │  Streamlit     │
│ perm. importance │    │  figuras/*.png   │    │  SEVs campo  │  │  (7 tabs)      │
└──────────────────┘    │  relatorio_*.md  │    └──────────────┘  └────────────────┘
                        └──────────────────┘
```

## Pipeline (`run_all.py`) — 9 Passos

| Passo | Módulo | Acção |
|-------|--------|-------|
| 1 | `src/features.py` | Verificar ficheiros base de treino (`treino_camadas.csv`, `treino_sev.csv`, `variaveis.json`) |
| 2 | `src/ler_sev_reais.py` | Ler `.stg` SuperSting, QC, inversão 1D preliminar (apenas se existirem `.stg`) |
| 3 | `src/gerar_calibrado.py` | Verificar / gerar dados calibrados (`_fonte_simulacao/calibrado_curvas.csv`) — A6 |
| 4 | `src/potencial_ahp.py` | Calcular AHP multicritério (modo PROVISÓRIO) → `y_Potencial_Camada` |
| 5 | `src/treino_v3.py` | Treinar T1–T6, T3a–e (RF + XGBoost + SVM), GroupKFold + Bootstrap IC95% + v2 vs calibrado |
| 6 | `src/avaliar.py` | Métricas, LOSO, importância por permutação, 6 figuras, relatório automático |
| 7 | `src/prever_reais.py` + `src/dominio.py` | Verificação domínio (v2 e v2+calibrado) + previsões finais nas 3 SEVs reais |
| 8 | `src/validar_furos.py` | Validação com furos simulados (C1 — predição T4) |
| 9 | `src/gerar_resumo_sev.py` | `resultados/resumo_sev.csv` (37 colunas, esquema N5) |

## Dados

### Entrada (`data/treino/`)
- `treino_camadas.csv` — 7 500 linhas (1 500 SEVs × 5 camadas), 23 colunas (22 originais + `y_Potencial_Camada` N8)
  - SHA256 entradas camadas (`SEV_ID` + 15 base + 2 contexto): `f73f9c85a27a09be918f939c3d94ebcb3b330f2b78ce05cf148e60e8b7a1f17c`
- `treino_sev.csv` — 1 500 linhas (1 por SEV), 46 colunas (41 originais + 5 alvos `y_*`)
  - SHA256 entradas SEV (`SEV_ID` + 28 base + 2 contexto): `a82dad688d42c049177b9d9a1e2c0cb0d02960519598c48419902ed90a3914da`
- `treino_camadas_calibrado.csv`, `treino_sev_calibrado.csv` — 600 SEVs calibradas (A6)
- `variaveis.json` — listas oficiais de features (`camadas_base`, `sev_base`, `contexto`) e alvos

### SEVs Reais (`data/real/`)
- `SEV01.stg`, `SEV02.stg`, `SEV04.stg` — ficheiros brutos SuperSting R8-IP
- `SEV3.stg` — INCOMPLETO (apenas segmento `SEV3.3`, cópia de `SEV01.stg`), excluído da inversão e previsão
- `sev_reais_curvas.csv` — resistividade aparente + sinalizador QC
- `sev_reais_inversao_preliminar.csv` — inversão BIC (3–4 camadas)
- `sev_reais_inversao_5camadas.csv` — modelo dividido em 5 camadas (apenas para alimentar o pipeline)
- `sev_reais_gps_TEMPLATE.csv`, `furos_reais_TEMPLATE.csv`, `furos_reais_A_CONFIRMAR.csv`
- `ahp_matriz_TEMPLATE.csv` — template 7×7 AHP (a preencher pelo autor)

### Auditoria (`data/_fonte_simulacao/`)
- Ficheiros de simulação originais (`sev_curvas.csv`, `sev_camadas.csv`, `sev_resumo.csv`, `gps_ficticio.csv`, `furos_simulados.csv`)
- `sev_auditoria_simulacao.csv` — verdade da simulação (cenário, parâmetros reais)
- `parametros_simulacao.json` — pressupostos físicos e descrição da área de estudo (`area_estudo`)
- `calibrado_curvas.csv`, `calibrado_auditoria.csv` — 600 SEVs calibradas com geometria e ruído reais (A6)

## Modelos

| ID | Tarefa | Nível | Algoritmos | Features (`ctx0`) | Modelos finais p/ SEVs reais (`modelos/v2cal/`) |
|----|--------|-------|------------|-------------------|-------------------------------------------------|
| T1 | Classe da camada (7 classes) | Camada | RF · XGB · SVM | `camadas_base` (15) | `T1_camada_v2cal_cal.joblib` (XGBoost calibrado) |
| T2 | Potencial aquífero (3 classes) | SEV | RF · XGB · SVM | `sev_base` (28) | `T2_potencial_v2cal_cal.joblib` (XGBoost calibrado) |
| T5 | Tipo de aquífero (6 classes) | SEV | RF · XGB · SVM | `sev_base` (28) | `T5_tipo_aquifero_v2cal.joblib` (XGBoost) |
| T3a | Topo do aquífero (m) | SEV | XGB · DuasEtapas · RF · SVM | `sev_base` (28) / `camadas_base` (15) | `T3a_v2cal.joblib` (XGBoost) + `T3_clf_candidata_v2cal.joblib` |
| T3b–e | Profundidades (nível freático, espessura, argila, substrato) | SEV | XGB · RF · SVM | `sev_base` (28) | `T3b_v2cal.joblib` (RF), `T3c_v2cal.joblib` (XGB), `T3d_v2cal.joblib` (RF), `T3e_v2cal.joblib` (RF) |
| T4 | Salinidade da água (SDT mg/L) | Camada | RF · XGB · SVM | `camadas_base` (15) | `T4_v2cal.joblib` (RF) |
| T6* | Potencial por camada (AHP / ML) | Camada | AHP + RF · XGB · SVM | `camadas_base` (15) | `T6_potencial_camada_v2cal.joblib` (XGB) / AHP PROVISÓRIO |

> \* `T6` / `y_Potencial_Camada`: AHP multicritério PROVISÓRIO (pesos iguais 1/7) sem matriz do autor. Concordância ponto-AHP vs `y_Potencial`: 27,6%.

## Partição de Dados

- **GroupShuffleSplit** com `groups=SEV_ID`, `test_size=0.2`, `random_state=42`
- Garante que todas as camadas de uma SEV ficam no mesmo split
- Cross-validation: **GroupKFold(5)** por `SEV_ID`; selecção do vencedor CV exclusivamente por CV (`cv_score`)
- Bootstrap IC95%: 400 reamostras por `SEV_ID` para intervalos das métricas de teste; quantis OOF de CV para intervalos de profundidade (N4/C2)
- **Dois testes separados** (A6): `teste_v2` (300 sondagens) e `teste_calibrado` (120 sondagens) — nunca misturados numa média única

## Verificação de Domínio (A5 + A6)

- Distância euclidiana em $\log_{10}(\rho_a)$ interpolada em $AB/2 = 5, 20, 100, 300\text{ m}$
- Limiar = Percentil 95 da distância *leave-one-out* entre SEVs simuladas (`0,2260` em v2; `0,2178` em v2+calibrado)
- SEV01 (`0,1315`), SEV02 (`0,0923`) e SEV04 (`0,1218`): **todas dentro do domínio** ($\le 0,2178$)
- Resultados: `resultados/dominio_calibrado.csv` e `resultados/previsoes_sev_reais.csv`

## Validação LOSO (*Leave-One-Scenario-Out*)

Treina em 8 cenários geológicos, testa no 9.º. Mede generalização para geologia não vista.
- **T2 (RF ctx0)** — média LOSO: `0,5607` (melhor: `cunha_salina = 0,9056`; pior: `aquifero_confinado_profundo = 0,2720`)
- **T5 (XGB)** — média LOSO: `0,2460` (limitado por tipos de aquífero exclusivos por cenário)

## Invariantes de Integridade

| Invariante | Verificação |
|-----------|------------|
| `Scenario`, `Fonte_Simulacao` **nunca** nas features `X` | `construir_features()`, `construir_features_reais()` |
| Nenhuma coluna `y_*` nas features `X` | Listas `sev_base`, `camadas_base`, `contexto` em `variaveis.json` |
| Hash SHA256 das entradas de treino imutável | `tests/test_pipeline.py::TestDados::test_hash_colunas_entrada_inalteradas` |
| Importância por permutação (não apenas Gini) | `avaliar.py` → `permutation_importance()` |
| Modelos finais para SEVs reais: `ctx0` (`v2+calibrado`) | `prever_reais.py` → `modelos/v2cal/` |
| `SEV3_parcial` excluída de inversão e previsões | `ler_sev_reais.py`, `features.py`, `prever_reais.py` |
| Exactidão **nunca** calculada para SEVs reais | `prever_reais.py` |
| Dados reais e simulados **nunca** misturados | Separação estrita por `Origem` em todos os CSVs e no dashboard |

## Reprodutibilidade

- Semente `42` em todos os algoritmos e splits; semente AHP = `44` (`SEED + 2`)
- `python run_all.py` reproduz modelos, resultados e resumo
- Versões fixadas em `requirements.txt`
- `CHANGELOG.md` mantém registo das alterações a QC, regras, testes e correcções
