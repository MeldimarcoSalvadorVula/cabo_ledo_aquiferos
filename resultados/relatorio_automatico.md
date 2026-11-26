# Relatório Automático — Cabo Ledo v3

> **Separação estrita de dados:** As métricas de modelo são avaliadas em dados **SIMULADOS**
> (`v2_guiada`, semente 42, e `v3_calibrada_real`, semente 45). As medições reais SuperSting
> (`SEV01`, `SEV02`, `SEV04`) possuem **inversão preliminar, sem verdade de campo — NÃO é validação**.

## 1. Dados de Treino e Teste
- **Conjunto v2:** 1200 SEVs treino / 300 SEVs teste (7500 camadas).
- **Conjunto calibrado (A6):** 480 SEVs treino / 120 SEVs teste (geometria, ruído e inversão livre das reais).

## 2. Comparação de Modelos (Teste v2 — 2 painéis, N6)

### Painel de Classificação

| Tarefa | Modelo | CV F1 (±dp) | Escolhido CV | Accuracy (IC 95%) | F1-macro (IC 95%) | Kappa | Erro Grave |
|--------|--------|-------------|:------------:|-------------------|-------------------|-------|------------|
| T1_camada | T1_rf_ctx0 | 0.791 (±0.011) |  | 0.9033 [0.887, 0.919] | 0.8095 [0.772, 0.841] | 0.8754 | — |
| T1_camada | T1_xgb_ctx0 | 0.792 (±0.006) | ✓ | 0.8933 [0.877, 0.908] | 0.7831 [0.742, 0.816] | 0.8617 | — |
| T1_camada | T1_svm_ctx0 | 0.766 (±0.013) |  | 0.8693 [0.850, 0.887] | 0.7580 [0.719, 0.791] | 0.8331 | — |
| T1_camada | T1_rf_ctx1 | 0.786 (±0.009) |  | 0.8980 [0.881, 0.913] | 0.7946 [0.752, 0.826] | 0.8684 | — |
| T1_camada | T1_xgb_ctx1 | 0.790 (±0.006) |  | 0.8893 [0.873, 0.903] | 0.7749 [0.733, 0.806] | 0.8563 | — |
| T1_camada | T1_baseline | 0.074 (±0.000) |  | 0.3513 [0.341, 0.360] | 0.0743 nan | 0.0 | — |
| T2_potencial | T2_rf_ctx0 | 0.712 (±0.033) |  | 0.7700 [0.723, 0.820] | 0.7383 [0.684, 0.788] | 0.6241 | 0.0633 |
| T2_potencial | T2_xgb_ctx0 | 0.734 (±0.020) | ✓ | 0.7467 [0.697, 0.797] | 0.7105 [0.653, 0.764] | 0.5846 | 0.0633 |
| T2_potencial | T2_svm_ctx0 | 0.635 (±0.009) |  | 0.6933 [0.640, 0.743] | 0.6570 [0.599, 0.711] | 0.5126 | 0.0533 |
| T2_potencial | T2_rf_ctx1 | 0.718 (±0.025) |  | 0.7633 [0.713, 0.810] | 0.7301 [0.673, 0.782] | 0.6137 | 0.0700 |
| T2_potencial | T2_xgb_ctx1 | 0.732 (±0.037) |  | 0.7533 [0.700, 0.800] | 0.7166 [0.657, 0.767] | 0.5959 | 0.0633 |
| T2_potencial | T2_baseline | 0.222 (±0.000) |  | 0.5000 [0.450, 0.553] | 0.2222 nan | 0.0 | 0.2567 |
| T5_tipo_aquifero | T5_rf | 0.747 (±0.013) |  | 0.7567 [0.710, 0.800] | 0.7239 [0.656, 0.771] | 0.6731 | — |
| T5_tipo_aquifero | T5_xgb | 0.770 (±0.020) | ✓ | 0.8100 [0.760, 0.850] | 0.7698 [0.701, 0.821] | 0.7269 | — |
| T5_tipo_aquifero | T5_svm | 0.696 (±0.013) |  | 0.7400 [0.683, 0.790] | 0.7085 [0.641, 0.766] | 0.6361 | — |
| T5_tipo_aquifero | T5_baseline | 0.111 (±0.000) |  | 0.4967 [0.443, 0.553] | 0.1106 nan | 0.0 | — |
| T6_potencial_camada | T6_rf_directo | 0.855 (±0.011) |  | 0.8793 [0.863, 0.895] | 0.8750 [0.857, 0.891] | 0.8132 | 0.0440 |
| T6_potencial_camada | T6_xgb_directo | 0.859 (±0.012) | ✓ | 0.8787 [0.860, 0.897] | 0.8738 [0.854, 0.893] | 0.8106 | 0.0453 |
| T6_potencial_camada | T6_svm_directo | 0.839 (±0.013) |  | 0.8620 [0.843, 0.878] | 0.8578 [0.838, 0.874] | 0.7886 | 0.0533 |
| T6_potencial_camada | T6_Hibrido_AHP (PROVISORIO) | — |  | 0.8633 [0.845, 0.879] | 0.8548 nan | 0.788 | 0.0413 |
| T2_potencial | T2_Hibrido_AHP_Ponto (PROVISORIO) | — |  | 0.2700 nan | 0.1831 nan | 0.0199 | 0.4167 |
| T6_potencial_camada | T6_baseline | 0.211 (±0.000) |  | 0.4647 [0.445, 0.482] | 0.2115 nan | 0.0 | 0.2180 |

### Painel de Regressão

| Tarefa | Modelo | CV MAE (±dp) | Escolhido CV | MAE (IC 95%) | R² (IC 95%) | ±3 m | ±20% |
|--------|--------|--------------|:------------:|--------------|-------------|------|------|
| T3a_profundidade | T3a_direto_xgb | 4.732 (±0.346) |  | 4.238 [3.46, 5.11] | 0.7323 [0.579, 0.834] | 61.6% | 57.6% |
| T3a_profundidade | T3a_rf | 4.561 (±0.403) |  | 4.494 [3.71, 5.55] | 0.6708 [0.418, 0.810] | 57.6% | 58.5% |
| T3a_profundidade | T3a_xgb_ctx0 | 4.698 (±0.301) |  | 4.142 [3.38, 5.05] | 0.7379 [0.570, 0.842] | 62.1% | 54.0% |
| T3a_profundidade | T3a_svm | 5.366 (±0.522) |  | 4.568 [3.83, 5.31] | 0.6955 [0.614, 0.769] | 57.1% | 51.3% |
| T3a_profundidade | T3a_svm_ctx0 | 5.341 (±0.511) |  | 4.483 [3.77, 5.19] | 0.7081 [0.629, 0.781] | 57.1% | 51.3% |
| T3a_profundidade | T3a_duas_etapas | 3.355 (±0.820) | ✓ | 3.131 [2.03, 4.49] | 0.5052 [-0.070, 0.843] | 83.5% | 85.3% |
| T3a_profundidade | T3a_media_simples | 9.978 (±0.000) |  | 9.835 nan | — | — | — |
| T3b_Nível freático | T3b_xgb | 4.491 (±0.361) |  | 3.842 [3.26, 4.49] | 0.7127 [0.554, 0.808] | 65.7% | 57.2% |
| T3b_Nível freático | T3b_rf | 4.348 (±0.402) | ✓ | 4.328 [3.65, 5.07] | 0.6198 [0.385, 0.764] | 61.8% | 61.5% |
| T3b_Nível freático | T3b_svm | 4.888 (±0.548) |  | 4.404 [3.76, 5.15] | 0.6514 [0.565, 0.726] | 61.5% | 58.0% |
| T3b_Nível freático | T3b_baseline | 9.181 (±0.000) |  | 8.838 nan | — | — | — |
| T3c_Espessura do aquífero | T3c_xgb | 4.733 (±0.238) | ✓ | 4.439 [3.83, 5.05] | 0.7627 [0.671, 0.827] | 50.0% | 61.6% |
| T3c_Espessura do aquífero | T3c_rf | 4.898 (±0.330) |  | 4.602 [4.02, 5.16] | 0.7489 [0.675, 0.808] | 50.4% | 59.4% |
| T3c_Espessura do aquífero | T3c_svm | 5.631 (±0.376) |  | 5.378 [4.72, 6.00] | 0.6470 [0.554, 0.732] | 43.8% | 55.4% |
| T3c_Espessura do aquífero | T3c_duas_etapas | — |  | 3.658 nan | 0.7874 nan | 62.1% | 69.6% |
| T3c_Espessura do aquífero | T3c_baseline | 10.811 (±0.000) |  | 10.322 nan | — | — | — |
| T3d_Topo da argila | T3d_xgb | 5.661 (±0.377) |  | 5.215 [4.44, 6.04] | 0.7749 [0.674, 0.841] | 48.5% | 59.7% |
| T3d_Topo da argila | T3d_rf | 5.330 (±0.308) | ✓ | 4.934 [4.22, 5.78] | 0.7832 [0.693, 0.851] | 52.2% | 64.9% |
| T3d_Topo da argila | T3d_svm | 7.128 (±0.295) |  | 6.491 [5.73, 7.28] | 0.7088 [0.647, 0.767] | 38.8% | 56.0% |
| T3d_Topo da argila | T3d_baseline | 14.010 (±0.000) |  | 13.555 nan | — | — | — |
| T3e_Topo do substrato | T3e_xgb | 18.016 (±0.721) |  | 14.605 [12.93, 16.26] | 0.7245 [0.647, 0.785] | 15.1% | 71.2% |
| T3e_Topo do substrato | T3e_rf | 17.902 (±0.777) | ✓ | 14.855 [13.11, 16.48] | 0.7102 [0.636, 0.779] | 13.3% | 72.7% |
| T3e_Topo do substrato | T3e_svm | 19.105 (±1.373) |  | 15.695 [13.97, 17.87] | 0.6855 [0.611, 0.745] | 14.0% | 70.9% |
| T3e_Topo do substrato | T3e_baseline | 34.105 (±0.000) |  | 30.677 nan | — | — | — |
| T4_salinidade | T4_rf | 2437.782 (±219.679) |  | 2721.2 [2430.3, 3000.5] | 0.8463 [0.817, 0.873] | — | — |
| T4_salinidade | T4_xgb | 2503.646 (±178.387) |  | 2745.2 [2420.0, 3064.7] | 0.8410 [0.807, 0.871] | — | — |
| T4_salinidade | T4_svm | 6693.997 (±446.543) |  | 7505.1 [6595.2, 8397.6] | -0.1885 [-0.275, -0.108] | — | — |
| T4_salinidade | T4_rf_ctx0 | 2421.733 (±202.267) | ✓ | 2797.7 [2481.4, 3095.5] | 0.8405 [0.813, 0.868] | — | — |
| T4_salinidade | T4_xgb_ctx0 | 2472.764 (±190.144) |  | 2856.0 [2508.7, 3193.1] | 0.8305 [0.796, 0.860] | — | — |
| T4_salinidade | T4_svm_ctx0 | 6583.596 (±447.484) |  | 7350.6 [6449.6, 8232.9] | -0.1519 [-0.238, -0.076] | — | — |
| T4_salinidade | T4_baseline | 8248.000 (±0.000) |  | 8701.4 nan | 0.0000 nan | — | — |

## 3. Comparação Treino v2 vs Calibrado vs v2+Calibrado (A6)
> **Nota:** Os resultados em `teste_v2` são **optimistas para dados reais** (mesma distribuição do treino v2).
> `teste_v2` e `teste_calibrado` são sempre reportados separadamente (nunca em média conjunta).

| Tarefa | Algoritmo | Treino | Teste v2 (Acc / F1 / MAE) | Teste Calibrado (Acc / F1 / MAE) |
|--------|-----------|--------|---------------------------|----------------------------------|
| T1_camada | RF | v2 | Acc=0.903, F1=0.809 | Acc=0.552, F1=0.431 |
| T1_camada | RF | calibrado | Acc=0.735, F1=0.605 | Acc=0.692, F1=0.573 |
| T1_camada | RF | v2+calibrado | Acc=0.897, F1=0.799 | Acc=0.703, F1=0.572 |
| T1_camada | XGBoost | v2 | Acc=0.893, F1=0.783 | Acc=0.548, F1=0.422 |
| T1_camada | XGBoost | calibrado | Acc=0.754, F1=0.537 | Acc=0.728, F1=0.561 |
| T1_camada | XGBoost | v2+calibrado | Acc=0.893, F1=0.786 | Acc=0.723, F1=0.572 |
| T1_camada | SVM | v2 | Acc=0.869, F1=0.758 | Acc=0.418, F1=0.271 |
| T1_camada | SVM | calibrado | Acc=0.656, F1=0.547 | Acc=0.635, F1=0.536 |
| T1_camada | SVM | v2+calibrado | Acc=0.870, F1=0.762 | Acc=0.612, F1=0.496 |
| T2_potencial | RF | v2 | Acc=0.770, F1=0.738 | Acc=0.575, F1=0.534 |
| T2_potencial | RF | calibrado | Acc=0.573, F1=0.525 | Acc=0.658, F1=0.627 |
| T2_potencial | RF | v2+calibrado | Acc=0.757, F1=0.721 | Acc=0.658, F1=0.612 |
| T2_potencial | XGBoost | v2 | Acc=0.747, F1=0.711 | Acc=0.583, F1=0.496 |
| T2_potencial | XGBoost | calibrado | Acc=0.553, F1=0.436 | Acc=0.608, F1=0.530 |
| T2_potencial | XGBoost | v2+calibrado | Acc=0.750, F1=0.717 | Acc=0.692, F1=0.641 |
| T2_potencial | SVM | v2 | Acc=0.693, F1=0.657 | Acc=0.533, F1=0.352 |
| T2_potencial | SVM | calibrado | Acc=0.520, F1=0.481 | Acc=0.658, F1=0.618 |
| T2_potencial | SVM | v2+calibrado | Acc=0.730, F1=0.697 | Acc=0.625, F1=0.585 |
| T5_tipo_aquifero | XGBoost | v2 | Acc=0.810, F1=0.770 | Acc=0.450, F1=0.199 |
| T5_tipo_aquifero | XGBoost | calibrado | Acc=0.527, F1=0.246 | Acc=0.608, F1=0.393 |
| T5_tipo_aquifero | XGBoost | v2+calibrado | Acc=0.833, F1=0.792 | Acc=0.583, F1=0.318 |
| T5_tipo_aquifero | RF | v2 | Acc=0.757, F1=0.724 | Acc=0.358, F1=0.212 |
| T5_tipo_aquifero | RF | calibrado | Acc=0.493, F1=0.371 | Acc=0.508, F1=0.339 |
| T5_tipo_aquifero | RF | v2+calibrado | Acc=0.767, F1=0.733 | Acc=0.492, F1=0.333 |
| T5_tipo_aquifero | SVM | v2 | Acc=0.740, F1=0.709 | Acc=0.558, F1=0.191 |
| T5_tipo_aquifero | SVM | calibrado | Acc=0.450, F1=0.362 | Acc=0.533, F1=0.402 |
| T5_tipo_aquifero | SVM | v2+calibrado | Acc=0.747, F1=0.722 | Acc=0.475, F1=0.315 |
| T6_potencial_camada | RF | v2 | Acc=0.879, F1=0.875 | Acc=0.668, F1=0.667 |
| T6_potencial_camada | RF | calibrado | Acc=0.795, F1=0.763 | Acc=0.745, F1=0.741 |
| T6_potencial_camada | RF | v2+calibrado | Acc=0.880, F1=0.876 | Acc=0.727, F1=0.726 |
| T6_potencial_camada | XGBoost | v2 | Acc=0.879, F1=0.874 | Acc=0.682, F1=0.663 |
| T6_potencial_camada | XGBoost | calibrado | Acc=0.743, F1=0.706 | Acc=0.733, F1=0.728 |
| T6_potencial_camada | XGBoost | v2+calibrado | Acc=0.877, F1=0.872 | Acc=0.733, F1=0.726 |
| T3a_profundidade | XGBoost | v2 | MAE=4.142, R²=0.738 | MAE=13.145, R²=-0.763 |
| T3a_profundidade | XGBoost | calibrado | MAE=8.703, R²=0.201 | MAE=6.532, R²=0.304 |
| T3a_profundidade | XGBoost | v2+calibrado | MAE=4.365, R²=0.736 | MAE=6.8, R²=0.242 |
| T3b_Nível freático | RF | v2 | MAE=4.328, R²=0.620 | MAE=15.889, R²=-0.052 |
| T3b_Nível freático | RF | calibrado | MAE=7.918, R²=0.237 | MAE=12.162, R²=0.047 |
| T3b_Nível freático | RF | v2+calibrado | MAE=4.382, R²=0.659 | MAE=12.245, R²=0.064 |
| T3c_Espessura do aquífero | XGBoost | v2 | MAE=4.439, R²=0.763 | MAE=22.154, R²=-0.628 |
| T3c_Espessura do aquífero | XGBoost | calibrado | MAE=12.057, R²=-0.432 | MAE=14.446, R²=0.325 |
| T3c_Espessura do aquífero | XGBoost | v2+calibrado | MAE=4.872, R²=0.736 | MAE=13.39, R²=0.384 |
| T3d_Topo da argila | RF | v2 | MAE=4.934, R²=0.783 | MAE=22.749, R²=-0.405 |
| T3d_Topo da argila | RF | calibrado | MAE=13.296, R²=0.033 | MAE=15.664, R²=0.293 |
| T3d_Topo da argila | RF | v2+calibrado | MAE=5.418, R²=0.748 | MAE=16.317, R²=0.248 |
| T3e_Topo do substrato | RF | v2 | MAE=14.855, R²=0.710 | MAE=85.07, R²=-1.599 |
| T3e_Topo do substrato | RF | calibrado | MAE=33.18, R²=-0.155 | MAE=43.768, R²=0.357 |
| T3e_Topo do substrato | RF | v2+calibrado | MAE=15.83, R²=0.686 | MAE=44.81, R²=0.317 |
| T4_salinidade | RF | v2 | MAE=2797.67, R²=0.841 | MAE=4073.853, R²=0.461 |
| T4_salinidade | RF | calibrado | MAE=3683.591, R²=0.760 | MAE=2768.023, R²=0.734 |
| T4_salinidade | RF | v2+calibrado | MAE=2828.414, R²=0.839 | MAE=2855.814, R²=0.719 |

## LOSO — Leave-One-Scenario-Out (T2 e T5)

| Cenário | T2 Accuracy | T5 Accuracy |
|---------|-------------|-------------|
| aquifero_confinado_profundo | 0.2720 | 0.0000 |
| aquifero_salobro | 0.6303 | 0.6635 |
| aquifero_superficial | 0.3687 | 0.0838 |
| argila_superficial | 0.7413 | 0.0000 |
| calcario_aquifero | 0.4740 | 0.0000 |
| cunha_salina | 0.9056 | 0.0000 |
| lente_agua_doce | 0.3077 | 0.5299 |
| sanduiche_doce_argila_salgada | 0.8288 | 0.9369 |
| sem_aquifero | 0.5182 | 0.0000 |
| **Média** | **0.5607** | **0.2460** |

## 4. Potencial por Camada e AHP (N8)
- **Modo activo:** `PROVISORIO (pesos iguais — sem matriz do autor)`.
- **Sensibilidade (1 000 sorteios Dirichlet):** média de **22.54%** das camadas mudam de classe (intervalo P5–P95: 0.75%–46.6%).
- **Concordância melhor camada AHP vs `y_Potencial` original:** 27.6%.

## 5. Limitações Conhecidas (Obrigatórias)
- **Estratigrafia regular do simulador (C5):** os modelos dependem da estratigrafia regular do simulador (**aquífero na camada 3 em 73 % dos casos**), o que pode sobrevalorizar variáveis posicionais da camada 3.
- **Nível freático vs. piezométrico (N4):** `y_Depth_Water_Table_m` corresponde ao topo da zona saturada. Nos dados simulados é igual ao topo do aquífero sempre que há aquífero e **não representa** o nível piezométrico em aquíferos confinados.
- **Dados reais:** `SEV01`, `SEV02`, `SEV04` usam inversão 1D preliminar sem furos reais (`SEV3_parcial` incompleta, excluída).
- **AHP em modo PROVISORIO:** sem matriz preenchida pelo autor, os pesos são iguais (1/7); a resistividade não mede condutividade hidráulica K nem fracturação.

---
*Gerado automaticamente por `src/avaliar.py` — Cabo Ledo v3.*