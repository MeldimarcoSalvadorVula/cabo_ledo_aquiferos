# Sistema Integrado de Modelação Preditiva — Aquíferos de Cabo Ledo

Sistema de machine learning para avaliação do potencial hidrogeológico de aquíferos
na região de Cabo Ledo, Angola, com base em Sondagens Eléctricas Verticais (SEV).

> ⚠️ **Todos os dados de treino são SIMULADOS.** Servem para desenvolver e validar
> a metodologia. A aplicação real requer dados de campo.

## Como Correr

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Executar pipeline completo (treino + avaliação + resultados)
python run_all.py

# 3. Abrir o dashboard
streamlit run app/app_streamlit.py
```

## Estrutura do Projecto

```
cabo_ledo_aquiferos/
├── config.py              # Configuração central (caminhos, semente, classes)
├── run_all.py             # Orquestrador: treino → avaliação → resultados
├── data/
│   ├── treino/            # Dados para ML (treino_camadas.csv, treino_sev.csv)
│   ├── real/              # 4 SEVs reais reconstituídas + template de furos
│   └── _fonte_simulacao/  # Origem dos dados (auditoria, parâmetros)
├── src/
│   ├── features.py        # Carregamento e validação de features
│   ├── treino.py          # Treino dos 4 modelos (T1–T4)
│   ├── avaliar.py         # Métricas, LOSO, ablação, matrizes de confusão
│   └── previsao.py        # Classe Predictor para o dashboard
├── modelos/               # Modelos treinados (.joblib)
├── resultados/            # Métricas, tabelas, figuras
├── app/                   # Dashboard Streamlit
│   ├── app_streamlit.py   # Aplicação principal
│   └── textos_pt.py       # Textos em português
├── docs/                  # Documentação e referências
└── tests/                 # Testes de aceitação
```

## Tarefas de ML

| Tarefa | Descrição | Modelo |
|--------|-----------|--------|
| T1 | Classificação de camadas (7 classes) | RF / XGBoost |
| T2 | Potencial hidrogeológico (baixo/médio/alto) | RF / XGBoost |
| T3 | Profundidade do aquífero (regressão) | XGBoost / Duas Etapas |
| T4 | Salinidade (regressão SDT) | RF / XGBoost |

## Licença

Projecto académico — uso educacional.
