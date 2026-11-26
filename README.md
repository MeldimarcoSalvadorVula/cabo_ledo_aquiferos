# Sistema Integrado de Modelação Preditiva — Aquíferos de Cabo Ledo (v3.6)

Sistema de *machine learning* para avaliação do potencial hidrogeológico de aquíferos
na região de **Cabo Ledo, Angola**, a partir de Sondagens Eléctricas Verticais (SEV).

> ⚠️ **Todos os dados de treino são SIMULADOS** (semente 42). A aplicação real requer dados de campo.
> As SEVs reais disponíveis (SEV01, SEV02, SEV04) têm **inversão preliminar, sem verdade de campo — NÃO é validação.**

---

## Como Correr Localmente

```bash
# 1. Instalar dependências (versões fixas)
pip install -r requirements.txt

# 2. Executar pipeline de treino (apenas na primeira vez ou após mudança de dados)
python run_all.py

# 3. Iniciar o dashboard
streamlit run app/app_streamlit.py
```

> **Nota (primeira execução):** `ler_sev_reais.py` usa `empymod`, que compila filtros via Numba na primeira execução.
> Pode demorar 1–2 minutos. As execuções seguintes são instantâneas (cache em `%TEMP%\numba_cache`).
> Se o ambiente não tiver acesso a disco temporário, defina `NUMBA_CACHE_DIR` manualmente antes de correr.

> Os ficheiros `.bat` (`EXECUTAR_APP.bat`) são atalhos locais opcionais. **Não abrem o Power BI**
> automaticamente (o Power BI gera-se e descarrega-se no dashboard).

---

## Implantação num Servidor

### Pré-requisitos
- Python 3.12
- Variável de ambiente opcional: `DATA_REAL_DIR` — caminho absoluto para a pasta de dados reais (por defeito: `data/real/`)

### Arranque
```bash
pip install -r requirements.txt
python run_all.py          # treino (apenas uma vez ou após mudança de dados)
streamlit run app/app_streamlit.py --server.port 8501 --server.headless true
```

### Streamlit Cloud / Render / Railway
1. Verificar que `DATA_REAL_DIR` aponta para armazenamento persistente (se a plataforma usar disco efémero, o dashboard avisa e oferece backup/restauro em ZIP).
2. Comando de início: `streamlit run app/app_streamlit.py`.

---

## Estrutura do Projecto

```
cabo_ledo_aquiferos/
├── config.py                   # Configuração central (caminhos, semente, classes)
├── run_all.py                  # Orquestrador completo
├── requirements.txt            # Dependências com versões fixas (Python 3.12)
├── data/
│   ├── treino/                 # Dados ML: treino_camadas.csv, treino_sev.csv, variaveis.json
│   ├── real/                   # SEVs reais: .stg, curvas, inversão, GPS template
│   └── _fonte_simulacao/       # Auditoria, parâmetros, GPS fictício, furos simulados
├── src/
│   ├── features.py             # Features para ML
│   ├── treino.py               # Wrapper compatível com run_all.py
│   ├── treino_v3.py            # Treino T1–T6 + T3a–e (RF, XGBoost, SVM)
│   ├── avaliar.py              # Métricas, LOSO, importância por permutação
│   ├── previsao.py             # Predictor para dashboard (formulário)
│   ├── dominio.py              # Verificação de domínio de treino
│   ├── prever_reais.py         # Previsões nas SEVs reais (modelos/v2cal)
│   ├── potencial_ahp.py        # AHP multicritério (modo PROVISÓRIO sem matriz)
│   ├── ler_sev_reais.py        # Leitura de ficheiros .stg SuperSting
│   ├── armazenamento.py        # Backend de persistência (disco local; interface trocável)
│   ├── exportar_powerbi.py     # Gerador de projecto .pbip em memória (BytesIO)
│   ├── gerar_resumo_sev.py     # Tabela resumo_sev.csv (simuladas + reais)
│   ├── gerar_dataset.py        # Gerador sintético de SEVs e furos simulados
│   ├── gerar_calibrado.py      # Geração de dados calibrados para verificação de domínio
│   └── validar_furos.py        # Validação com furos simulados (C1 — predição T4)
├── modelos/                    # Modelos treinados (.joblib)
├── resultados/                 # Métricas CSV, matrizes CM, figuras, previsões reais
├── app/
│   ├── app_streamlit.py        # Dashboard v3.6 (7 separadores)
│   └── textos_pt.py            # Textos e cores em português
├── docs/
│   ├── RELATORIO_DIDATICO.md   # Relatório técnico completo v3
│   ├── ARQUITECTURA.md         # Arquitectura técnica do sistema v3
│   ├── AREA_GEOLOGICA.md       # Descrição da área de estudo
│   └── DESIGN_HERDADO_DA_V1.md # Registo do que foi herdado do backup v1
└── tests/
    ├── test_pipeline.py        # 75 testes de aceitação (D1–D8, pipeline v3)
    └── test_v32.py             # 32 testes de funcionalidades v3.2 (armazenamento, PowerBI, upload)
```

---

## Tarefas de ML (v3)

| Tarefa | Descrição | Melhor Modelo (Teste v2) | Métrica Principal |
|:-------|:----------|:-------------------------|:-----------------:|
| **T1** | Classificação de camadas (7 classes) | RF (`ctx0`) | Acc=90,3% |
| **T2** | Potencial aquífero (baixo/médio/alto) | RF (`ctx0`) | Acc=77,0% |
| **T5** | Tipo de aquífero (6 classes) | XGBoost | Acc=81,0% |
| **T3a** | Topo do aquífero (m) | Duas Etapas | MAE=3,13 m |
| **T3b** | Nível freático (m) | XGBoost *(CV: RF)* | MAE=3,84 m *(4,33 m)* |
| **T3c** | Espessura do aquífero (m) | Duas Etapas / XGBoost | MAE=3,66 m / 4,44 m |
| **T3d** | Topo da argila (m) | RF | MAE=4,93 m |
| **T3e** | Topo do substrato (m) | XGBoost *(CV: RF)* | MAE=14,61 m *(14,86 m)* |
| **T4** | Salinidade SDT (mg/L) | RF (`ctx1` / `ctx0`) | R²=0,846 / 0,841 |
| **T6** | Potencial por camada (AHP / ML) | RF directo | Acc=87,9% |

---

## Acesso ao Dashboard

O dashboard tem um único modo de acesso público (sem autenticação). Todos os utilizadores podem:
- Ver, filtrar e explorar resultados
- Pré-visualizar upload de SEVs (sessão local)
- Exportar relatório e ficheiro Power BI

---

*Projecto académico — uso educacional.*
