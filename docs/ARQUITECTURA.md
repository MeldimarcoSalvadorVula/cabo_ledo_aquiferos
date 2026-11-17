# Arquitectura do Sistema — Cabo Ledo v2

## Visão Geral

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
│ data/treino │───▶│ src/treino.py│───▶│  modelos/   │───▶│ Dashboard  │
│ (CSV+JSON)  │    │              │    │  (.joblib)  │    │ (Streamlit)│
└─────────────┘    └──────┬───────┘    └─────────────┘    └────────────┘
                          │
                   ┌──────▼───────┐    ┌─────────────┐
                   │src/avaliar.py│───▶│ resultados/ │
                   │              │    │ (CSV+PNG+MD)│
                   └──────────────┘    └─────────────┘
```

## Pipeline (`run_all.py`)

1. **Carregar dados** — `src/features.py` lê `treino_camadas.csv` e `treino_sev.csv`
2. **Treinar modelos** — `src/treino.py` treina T1–T4 com GroupShuffleSplit 80/20
3. **Avaliar** — `src/avaliar.py` calcula métricas, LOSO, ablação
4. **Gerar figuras** — 6 PNGs em `resultados/figuras/`
5. **Gerar relatório** — `resultados/relatorio_automatico.md`

## Dados

### Entrada (data/treino/)
- `treino_camadas.csv` — 7 500 linhas (1 500 SEVs × 5 camadas), 22 colunas
- `treino_sev.csv` — 1 500 linhas (1 por SEV), 41 colunas
- `variaveis.json` — listas oficiais de features e targets

### Auditoria (data/_fonte_simulacao/)
- Ficheiros de simulação originais (curvas, camadas, resumo)
- `sev_auditoria_simulacao.csv` — verdade da simulação (cenário, parâmetros reais)
- `parametros_simulacao.json` — pressupostos físicos da simulação

### Validação (data/real/)
- 4 SEVs reconstituídas do relatório de campo
- Template para furos reais (quando disponíveis)

## Modelos

| ID | Tarefa | Nível | Algoritmo | Features |
|----|--------|-------|-----------|----------|
| T1 | Classe da camada | Camada | RF / XGBoost | camadas_base + contexto |
| T2 | Potencial | SEV | RF / XGBoost | sev_base + contexto |
| T3 | Profundidade | SEV | XGBoost / DuasEtapas | sev_base + contexto |
| T4 | Salinidade | Camada | RF / XGBoost | camadas_base + contexto |

## Partição de dados

- **GroupShuffleSplit** com `groups=SEV_ID`, `test_size=0.2`, `random_state=42`
- Garante que todas as camadas de uma SEV ficam juntas (treino ou teste, nunca separadas)
- Cross-validation interna: **GroupKFold(5)** por SEV_ID

## Validação cruzada especial: LOSO

**Leave-One-Scenario-Out**: treina em 8 cenários geológicos, testa no 9º.
Mede se o modelo generaliza para geologia que nunca viu.
Esperamos desempenho mais baixo que o holdout padrão — isso é normal e honesto.

## Reprodutibilidade

- Semente 42 em todos os algoritmos e splits
- `python run_all.py` refaz tudo do zero
- Versões fixadas em `requirements.txt`
