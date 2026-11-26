# CHANGELOG — Cabo Ledo Aquíferos

## v3.6 (2026-11-26) — Correcções, sincronização de métricas e documentação

### Correcções
- **`tests/test_pipeline.py`** (`test_t1_accuracy_razoavel`, `test_t2_accuracy_razoavel`): modelos `baseline` e `hibrido`
  excluídos das verificações de exactidão por intervalo (esses modelos não-ML têm exactidão esperadamente inferior
  aos intervalos `[0,80–0,98]` e `[0,65–0,90]`).
- **`src/ler_sev_reais.py`**: `NUMBA_CACHE_DIR` definido via `os.environ.setdefault` antes de `import empymod`;
  substituído `empymod.filters.key_201_2009()` por `empymod.filters.Hankel().key_201_2009` (elimina `DeprecationWarning`).
- **`src/previsao.py`** (`Predictor` / `prever_sev_formulario`): passa arrays NumPy explícitos para eliminar `UserWarning` do scikit-learn,
  prioriza modelos finais `v2+calibrado` (`modelos/v2cal/`) com fallback para `T3a_xgb` (`ctx0`) e `T3a_rf`.
- **`.gitignore`**: normalizado para UTF-8 e adicionado padrão `cabo_ledo_v3*.zip`.
- **`app/app_streamlit.py`** (Dashboard v3.6):
  - Títulos dos gráficos T1/T5 e cartão resumo T4 passados a ler directamente dos DataFrames de métricas
    (corrigindo o valor desactualizado de T5 `0.772 / 81.3%` para `0.770 / 81.0%`).
  - Secção 3 (Calibrado A6 e Domínio) actualizada para reflectir fielmente `resultados/dominio_calibrado.csv` e
    explicar a separação entre `metricas.csv` (`v2`) e modelos de inferência `v2+calibrado` (`modelos/v2cal/`).
  - Separador **Perfis** (T1) alinhado com `resultados/previsoes_camadas_reais.csv` (`v2cal`, incluindo coluna AHP PROVISÓRIO),
    com fallback para novas sondagens carregadas.
  - Pré-visualização e carregamento de novas SEVs em **Dados** passam a calcular previsões com `prever_sev_formulario()`.
  - Separador **Sobre** actualizado para v3.6, métricas exactas e remoção da flag inexistente `--retreinar`.

### Documentação
- **`docs/ARQUITECTURA.md`**: actualizado para v3 (9 passos, 28 features em `sev_base`, modelos finais em `modelos/v2cal/`,
  limiares de domínio `v2` e `v2+calibrado`, resultados LOSO, invariantes).
- **`docs/RELATORIO_DIDATICO.md`**: sincronizado integralmente com `resultados/` e `data/` (métricas T1–T6 e T3a–e,
  matriz de confusão T5, importâncias por permutação, domínio calibrado A6, previsões finais `v2cal` para SEV01/SEV02/SEV04
  e guia do dashboard v3.6).
- **`README.md`**: actualizado para v3.6 — removida referência a `ADMIN_PASSWORD`, contagem corrigida para 107 testes,
  métricas exactas da tabela de tarefas ML e nota sobre `NUMBA_CACHE_DIR`.

### Estado dos testes
- **107 testes** passam (`75` em `tests/test_pipeline.py` + `32` em `tests/test_v32.py`), 0 avisos do projecto (1 aviso externo do plugin `anyio`).

---

## v3.2 (2026-11-24) — Dashboard alojado em servidor

### Bloco 1: Armazenamento atómico e configuração de servidor
- **`src/armazenamento.py`** (novo): `ArmazenamentoDisco` com escrita atómica (temp + rename),
  bloqueio `filelock` com fallback gracioso, deduplicação por SHA-256, `guardar_sev_nova()`,
  `actualizar_gps()`, `exportar_zip()`, `importar_zip()`, fábrica `obter_armazenamento()`.
- **`.streamlit/config.toml`**: `maxUploadSize = 5`, `fastReruns = true`.
- **`requirements.txt`**: versões fixas, Python 3.12, `filelock==3.15.4`.
- **`README.md`**: instruções de alojamento (Streamlit Cloud, Render, Railway), variáveis de
  ambiente, `secrets.toml`, estrutura do projecto, tabelas de tarefas ML e níveis de acesso.

### Bloco 2: Exportador Power BI e design herdado
- **`src/exportar_powerbi.py`** (novo): `gerar_zip_pbip()` gera ficheiro `.pbip` inteiramente
  em memória (`BytesIO`) com 4 páginas de relatório (Visão Geral, Perfis e Locais, Profundidade,
  Modelos v3), tabelas `Resumo_SEV`, `Camadas`, `Modelos`, `AVISO`, `Curvas`, `Validacao_furos`,
  medidas DAX, modelo semântico TMDL, caminhos relativos via `PastaDados`, `LEIA-ME.txt`.
  **Sem** `os.startfile`, `subprocess`, `webbrowser` — descarregamento via `st.download_button`.
- **`docs/DESIGN_HERDADO_DA_V1.md`** (novo): registo de o que foi aproveitado, reescrito e
  porquê (CSS, cores, separadores, mapa, estrutura Power BI, formato de upload).

### Bloco 3: Dashboard v3.2 completo
- **`app/app_streamlit.py`** (reescrito ~700 linhas): 6 separadores (Visão Geral · Modelos ·
  Perfis · Profundidade · Dados · Sobre); barra lateral (Upload, Filtros, Exportar, Admin);
  autenticação via `st.secrets`/`ADMIN_PASSWORD`; mapa Leaflet em HTML inline; filtros
  persistentes por `st.session_state`; SEVs reais sem GPS → painel "sem coordenadas"; legenda
  "COORDENADAS FICTÍCIAS"; "Verdade da simulação" só no modo técnico e só para simuladas;
  aviso obrigatório de inversão preliminar no upload; exportação Power BI via `st.download_button`.

### Bloco 4: Funções de suporte e testes
- **`src/ler_sev_reais.py`**: adicionado `processar_ficheiro_upload()` — processa `.stg`,
  `.csv` e `.xlsx` em memória, faz QC, inversão 1D (30 inícios, BIC), converte para 5 camadas,
  devolve `{"curvas", "inversao", "rms", "n_camadas", "n_registos", "erro", "avisos"}`.
- **`src/previsao.py`**: adicionado `prever_sev_formulario()` — faz previsões de potencial e
  profundidade a partir do DataFrame de inversão em 5 camadas; inclui aviso de domínio.
- **`data/real/modelo_upload_sevs_v3.xlsx`** (novo): modelo Excel para upload com folhas
  "Curvas" e "Notas", compatível com v1.
- **`scripts/criar_modelo_xlsx.py`** (novo): script para regenerar o modelo Excel.
- **`tests/test_v32.py`** (novo): 32 testes cobrindo `ArmazenamentoDisco`, `gerar_zip_pbip`,
  `processar_ficheiro_upload`, e invariantes estáticos do dashboard (sem auto-open, sem "Cenário"
  público, limites de upload, autenticação).

### Não portado da v1 (por design)
- Abertura automática do Power BI (`os.startfile`) — incompatível com servidor.
- Limite de 200 MB de upload → substituído por 5 MB.
- Rótulo "posição provisória" → substituído por "COORDENADAS FICTÍCIAS".
- Texto da página Sobre da v1 (falava em "200 SEV de cenários genéricos") → reescrito para v2.

---

## v3.0 (2026-11-24) — Dados reais, novos modelos, AHP

### A1: Dados reais de campo
- **4 ficheiros SuperSting .stg** integrados: SEV01, SEV02, SEV04, SEV3 (parcial)
- `src/ler_sev_reais.py`: leitura, QC automático, inversão 1D preliminar
- Integrado em `run_all.py` como passo opcional (só corre se `.stg` existirem)
- CSVs gerados: `sev_reais_curvas.csv`, `sev_reais_inversao_preliminar.csv`, `sev_reais_inversao_5camadas.csv`
- SEV3 marcada como `SEV3_parcial` (19 registos, cópia de SEV01; NÃO invertida)
- Apagado `sev_reais_reconstituidos.csv` (substituído pelos dados de campo)
- **QC:** V/I ≤ 0, desvio > 100, outliers por mediana de 4 vizinhos em AB/2

### Novos alvos (treino_sev.csv)
- 5 colunas `y_*` novas: `y_Aquifer_Type`, `y_Depth_Water_Table_m`, `y_Depth_Aquifer_Base_m`, `y_Depth_Clay_Top_m`, `y_Depth_Substrate_Top_m`
- Colunas de entrada e `treino_camadas.csv` INALTERADOS

### N1: Área geológica
- `docs/AREA_GEOLOGICA.md` criado (só informação do autor, sem formações inventadas)
- Chave `area_estudo` em `parametros_simulacao.json`

### Configuração
- `config.py` actualizado para v3: novos caminhos, classes de aquífero, domínio, AHP, tarefas T3b–e, SVM

---

## v2.0 (2026-11-17) — Reconstrução completa

### Dados
- **1 500 SEVs simuladas** (9 cenários geológicos) substituem as 400 pseudo-replicadas da v1
- 7 classes de camada (antes 3), com física baseada na lei de Archie
- Rótulos provêm da *verdade da simulação*, não de limiares de resistividade
- Coluna `Origem = simulado` em todos os ficheiros de dados

### Modelos
- **T1** — Classificação de camadas (7 classes): RF + XGBoost
- **T2** — Potencial hidrogeológico (3 classes): RF + XGBoost
- **T3** — Profundidade do aquífero: XGBoost directo + Duas Etapas
- **T4** — Salinidade (SDT): RF + XGBoost
- Partição sempre por `SEV_ID` (GroupShuffleSplit), nunca por linha
- Calibração de probabilidades com CalibratedClassifierCV
- Análise LOSO (Leave-One-Scenario-Out) para medir generalização

### Dashboard
- Dashboard único em **Streamlit** (removidos Power BI e mapa HTML)
- 4 separadores: Resumo, Mapa, Consultar SEV, Como Funciona
- Banner permanente "dados simulados"
- Modo técnico opcional

### Limpeza
- Removidos ~30 ficheiros e ~10 pastas da v1
- Estrutura simplificada para 5 pastas principais
- `run_all.py` reproduz tudo de ponta a ponta

### Correcções
- Eliminada circularidade no rótulo (v1: modelo reaprendia a regra de classificação)
- Eliminada pseudo-replicação (v1: 4 perfis × 100 variações)
- Separação argila vs água salgada agora é uma tarefa de classificação real

---

## v1.0 (2026-10 / 2026-11) — Versão original

- 400 SEVs (4 perfis reais × 100 variações sintéticas)
- 3 classes de potencial por limiares de resistividade
- Exactidão de 98,8% (circular — modelo reaprendia a regra)
- Múltiplos dashboards (Streamlit + Power BI + mapa HTML)
- Backup preservado em `cabo_ledo_BACKUP_v1.zip`
