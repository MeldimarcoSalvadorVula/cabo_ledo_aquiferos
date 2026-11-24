# Sistema Integrado de Modelação Preditiva — Aquíferos de Cabo Ledo (v3.2)

Sistema de *machine learning* para avaliação do potencial hidrogeológico de aquíferos
na região de **Cabo Ledo, Angola**, a partir de Sondagens Eléctricas Verticais (SEV).

> ⚠️ **Todos os dados de treino são SIMULADOS** (semente 42). A aplicação real requer dados de campo.
> As SEVs reais disponíveis (SEV01, SEV02, SEV04) têm **inversão preliminar, sem verdade de campo — NÃO é validação.**

---

## Implantação num Servidor (v3.2)

### Pré-requisitos
- Python 3.12
- Variáveis de ambiente:
  - `ADMIN_PASSWORD` — palavra-passe de administrador (nunca no código nem no repositório)
  - `DATA_REAL_DIR` *(opcional)* — caminho absoluto para a pasta de dados reais (por defeito: `data/real/`)

### Arranque
```bash
# 1. Instalar dependências (versões fixas)
pip install -r requirements.txt

# 2. Executar pipeline de treino (apenas na primeira vez ou após mudança de dados)
python run_all.py

# 3. Iniciar o dashboard (produção)
streamlit run app/app_streamlit.py --server.port 8501 --server.headless true

# 3b. Alternativa com variável de ambiente
ADMIN_PASSWORD=suapassword streamlit run app/app_streamlit.py --server.port 8501
```

### Streamlit Cloud / Render / Railway
1. Adicionar `ADMIN_PASSWORD` como *secret* ou variável de ambiente no painel da plataforma.
2. Verificar que `DATA_REAL_DIR` aponta para armazenamento persistente (se a plataforma usar disco efémero, o dashboard avisa e oferece backup/restauro em ZIP).
3. Comando de início: `streamlit run app/app_streamlit.py`.

### `.streamlit/secrets.toml` (local — NÃO commitar)
```toml
ADMIN_PASSWORD = "suapassword"
```

---

## Como Correr Localmente

```bash
pip install -r requirements.txt
python run_all.py          # treino (primeira vez)
streamlit run app/app_streamlit.py
```

> Os ficheiros `.bat` (`EXECUTAR_APP.bat`) são atalhos locais opcionais. **Não abrem o Power BI** automaticamente (o Power BI gera-se e descarrega-se no dashboard).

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
│   ├── treino_v3.py            # Treino T1–T5 + T3a–e (RF, XGBoost, SVM)
│   ├── avaliar.py              # Métricas, LOSO, importância por permutação
│   ├── previsao.py             # Predictor para dashboard (formulário)
│   ├── dominio.py              # Verificação de domínio de treino
│   ├── prever_reais.py         # Previsões nas SEVs reais
│   ├── potencial_ahp.py        # AHP multicritério (modo PROVISÓRIO sem matriz)
│   ├── ler_sev_reais.py        # Leitura de ficheiros .stg SuperSting
│   ├── armazenamento.py        # Backend de persistência (disco local; interface trocável)
│   ├── exportar_powerbi.py     # Gerador de projecto .pbip em memória (BytesIO)
│   ├── gerar_resumo_sev.py     # Tabela resumo_sev.csv (simuladas + reais)
│   └── validar_furos.py        # Validação com furos simulados (C1 — predição T4)
├── modelos/                    # Modelos treinados (.joblib)
├── resultados/                 # Métricas CSV, matrizes CM, figuras, previsões reais
├── app/
│   ├── app_streamlit.py        # Dashboard v3.2 (alojado)
│   └── textos_pt.py            # Textos e cores em português
├── docs/
│   ├── RELATORIO_DIDATICO.md   # Relatório técnico completo v3
│   ├── AREA_GEOLOGICA.md       # Descrição da área de estudo
│   └── DESIGN_HERDADO_DA_V1.md # Registo do que foi herdado do backup v1
└── tests/
    └── test_pipeline.py        # 67 testes de aceitação (D1–D8)
```

---

## Tarefas de ML (v3)

| Tarefa | Descrição | Melhor Modelo | Métrica Principal |
|:-------|:----------|:--------------|:-----------------:|
| **T1** | Classificação de camadas (7 classes) | RF (ctx0) | Acc=90,3% |
| **T2** | Potencial aquífero (baixo/médio/alto) | RF (ctx0) | Acc=77,0% |
| **T5** | Tipo de aquífero (6 classes) | XGBoost | Acc=81,3% |
| **T3a** | Topo do aquífero (m) | Duas Etapas | MAE=3,24 m |
| **T3b** | Nível freático (m) | XGBoost | MAE=3,79 m |
| **T3c** | Espessura do aquífero (m) | XGBoost | MAE=4,58 m |
| **T3d** | Topo da argila (m) | RF | MAE=4,93 m |
| **T3e** | Topo do substrato (m) | RF | MAE=14,9 m |
| **T4** | Salinidade SDT (mg/L) | RF | R²=0,846 |

---

## Acesso ao Dashboard

| Perfil | Pode fazer |
|:-------|:-----------|
| **Visitante** | Ver, filtrar, pré-visualizar upload (sessão local), exportar |
| **Administrador** | + Gravar SEVs na base, editar GPS, apagar, restaurar backup |

A palavra-passe de administrador é definida em `ADMIN_PASSWORD` (variável de ambiente ou `st.secrets`) — **nunca no código ou no repositório**.

---

*Projecto académico — uso educacional.*
