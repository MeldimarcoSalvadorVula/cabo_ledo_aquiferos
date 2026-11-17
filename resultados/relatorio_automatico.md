# Relatório Automático — Cabo Ledo v2

> ⚠️ Todos os dados são **SIMULADOS**. Os resultados reflectem o desempenho
> dos modelos em dados gerados computacionalmente, não em medições de campo.

## Dados
- **SEVs de treino:** 1200
- **SEVs de teste:** 300
- **Total de camadas:** 7500 (5 por SEV)

## T1 — Classificação de Camadas (7 classes)

| Modelo | Accuracy | F1-macro | Kappa |
|--------|----------|----------|-------|
| T1_rf_ctx0 | 0.9033 | 0.8095 | 0.8754 |
| T1_xgb_ctx0 | 0.8933 | 0.7795 | 0.8618 |
| T1_rf_ctx1 | 0.898 | 0.7946 | 0.8684 |
| T1_xgb_ctx1 | 0.8893 | 0.7767 | 0.8564 |

## T2 — Potencial Hidrogeológico (3 classes)

| Modelo | Accuracy | F1-macro | Kappa | Adj. Error |
|--------|----------|----------|-------|------------|
| T2_rf_ctx0 | 0.77 | 0.7383 | 0.6241 | 0.0533 |
| T2_xgb_ctx0 | 0.7433 | 0.7098 | 0.5791 | 0.0633 |
| T2_rf_ctx1 | 0.7633 | 0.7301 | 0.6137 | 0.0567 |
| T2_xgb_ctx1 | 0.7433 | 0.7091 | 0.5826 | 0.0767 |

## T3 — Profundidade do Aquífero

| Modelo | MAE (m) | R² | Within ±3m | Camada Certa |
|--------|---------|----|------------|--------------|
| T3_direto_xgb | 4.187 | 0.7402 | 0.5982 | nan |
| T3_duas_etapas | 3.239 | 0.4912 | 0.8304 | 0.933 |
| T3_media_simples | 9.835 | nan | nan | nan |

## LOSO — Leave-One-Scenario-Out (T2)

| Cenário | Accuracy |
|---------|----------|
| aquifero_confinado_profundo | 0.272 |
| aquifero_salobro | 0.6398 |
| aquifero_superficial | 0.3687 |
| argila_superficial | 0.7203 |
| calcario_aquifero | 0.474 |
| cunha_salina | 0.9099 |
| lente_agua_doce | 0.3291 |
| sanduiche_doce_argila_salgada | 0.8559 |
| sem_aquifero | 0.5 |
| **Média** | **0.5633** |

## T4 — Salinidade (SDT)

| Modelo | MAE (mg/L) | R² |
|--------|------------|-----|
| T4_rf | 2721.2 | 0.8463 |
| T4_xgb | 2814.0 | 0.8316 |

## Comparação com Referência (baseline_referencia.json)

| Métrica | Referência | Obtido | Diferença |
|---------|------------|--------|-----------|
| T1 RF acc | 0.9000 | 0.9033 | +0.0033 |
| T2 RF acc | 0.7733 | 0.7700 | -0.0033 |
| T3 direto MAE | 4.299 | 4.187 | -0.112 |
| T3 2-etapas MAE | 3.243 | 3.239 | -0.004 |

---
*Gerado automaticamente por `src/avaliar.py` — semente 42.*