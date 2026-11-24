# CHANGELOG — Cabo Ledo Aquíferos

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
