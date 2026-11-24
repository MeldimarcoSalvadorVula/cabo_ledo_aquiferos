# Design Herdado da v1 — Cabo Ledo Aquíferos

**Referência:** `C:\Users\Mauro Dias\Downloads\cabo_ledo_BACKUP_v1\cabo_ledo_aquiferos\app_streamlit.py` (53 937 bytes)  
**Data de análise:** Novembro de 2026  
**Propósito:** Registar o que foi aproveitado, o que foi reescrito e as decisões arquitecturais no redesenho v3.2.

---

## 1. O Que Foi Aproveitado (portado e adaptado)

| Elemento v1 | Localização v1 | Decisão na v3.2 | Notas |
|:---|:---|:---|:---|
| **CSS completo** (Inter, Material Symbols, hero azul-escuro, disclaimers, cartões métricos, barra lateral) | `app_streamlit.py` linhas 59–110 | ✅ **Herdado e alargado** | As classes `.hero`, `.disclaimer`, `.sidebar-brand`, `.sidebar-section`, `.sidebar-stat`, `.info-box` foram mantidas; adicionadas classes `.upload-box`, `.sev-card`, `.admin-badge`, `.no-gps-panel` |
| **Paleta de cores semáforo** (`#c0392b` / `#d4a017` / `#1a8a5c`) | `COR = {...}` | ✅ **Idêntica** | Mantida a correspondência cor + ícone (✖/!/✔) + palavra (BAIXO/MÉDIO/ALTO) |
| **Separadores da v1** (`Visão Geral`, `Modelos`, `Análise`, `Perfis`, `Profundidade`, `Dados`, `Sobre`) | `st.tabs([...])` | ✅ **Herdados, reorganizados** | `Análise` foi fundida com `Perfis` (por-perfil); novo separador `Visão Geral` passa a ter mapa completo |
| **Barra lateral:** marca (gota + "Cabo Ledo · Potencial Aquífero"), upload, filtros, contador | `with st.sidebar:` | ✅ **Herdada** | Adicionadas: Exportar, secção Admin |
| **Filtros:** Local, Classe prevista, Confiança mínima (slider) | Sidebar | ✅ **Alargados** | Adicionados: Origem, SEV (pesquisável), Tipo de aquífero; atalhos "Limpar filtros" e filtro que actualiza dashboard inteiro via `st.session_state` |
| **Mapa Leaflet/Folium** com satélite, pop-ups, legenda | `07_mapa_html.py` + componente HTML | ✅ **Herdado e alargado** | Pontos com cor + ícone + palavra; camadas costa/lagoa/geologia opcionais; SEVs reais sem GPS isoladas num painel "sem coordenadas"; legenda "COORDENADAS FICTÍCIAS" (substitui "POSIÇÃO PROVISÓRIA") |
| **Pontos de referência** P01, P02 | `07_mapa_html.py` | ✅ **Herdados** | Substituídos por coordenadas reais quando GPS disponível |
| **Hover/pop-up** do mapa | `07_mapa_html.py` | ✅ **Herdado** | Texto: *"Potencial ALTO. Água a cerca de 18 m. Qualidade: doce. Confiança: 82 %."* |
| **Comparação de modelos** (RF, XGBoost, SVM, barras, tabela) | Separador Modelos | ✅ **Alargado** | Adicionados: IC 95% por bootstrap, matriz de posições, tempo de treino/previsão, nota "dados simulados" |
| **Power BI:** 3 páginas, tabelas, medidas DAX, caminhos relativos | `08_gerar_pbip.py` | ✅ **Herdado e adaptado** | Portado para `src/exportar_powerbi.py`; removida toda a chamada de abertura (`os.startfile`, `subprocess`, `webbrowser`); adicionada 4ª página "Modelos v3"; tabela `AVISO` com textos de dados simulados e de inversão preliminar |
| **Excel de upload** (`modelo_upload_sevs.xlsx`, multi-folha) | `criar_arquivos_excel.py` | ✅ **Herdado** | Formato mantido (folhas `sev_resumo`, `sev_camadas`, `sev_curvas_brutas`, `Instruções`); adicionada folha `sev_reais` com colunas v3 |
| **Tema Streamlit** (`config.toml`) | `.streamlit/config.toml` | ✅ **Idêntico** | Adicionado `[server] maxUploadSize = 5` para alojamento |
| **Função `plotly_layout`** | `app_streamlit.py` | ✅ **Idêntica** | Fonte Inter, margens, grid subtil |
| **Função `icon(name, size, color)`** | `app_streamlit.py` | ✅ **Idêntica** | Material Symbols Rounded |

---

## 2. O Que Foi Reescrito (e Porquê)

| Elemento v1 | Decisão na v3.2 | Razão |
|:---|:---|:---|
| **`iniciar_sistema.py`** (abre Power BI localmente, corria `.bat` de pipeline) | ❌ **Não portado** | Nunca executar num servidor; substituído por `src/armazenamento.py` e botões `st.download_button` |
| **`.bat` de automação** (`ATUALIZAR_AUTOMATICO.bat`, `EXECUTAR_GERAL.bat`, `EXECUTAR_PARCEIRO.bat`) | ⚠️ **Mantidos como atalhos locais opcionais** | Apenas atalhos locais; removida a chamada ao Power BI Desktop |
| **Separador "Sobre"** | 🔄 **Reescrito** | O texto v1 falava em "200 SEV de cenários genéricos" e "400 SEV a partir de 4 perfis" (arquitectura v1); substituído pela descrição da metodologia v3 |
| **Rótulo "posição provisória"** | 🔄 **Substituído por "coordenadas fictícias"** | Mais preciso: as SEVs simuladas nunca terão posição real |
| **Cartão "exactidão 98,8%"** como manchete pública | ❌ **Removido** | Número da v1, não representativo da v3; inadmissível como KPI público sem contexto |
| **Upload por "Importar e recalcular"** (que corria `run_all.py --parceiro`) | 🔄 **Reescrito** | No servidor, o retreino é proibido sem rótulos de furos; fluxo redefinido: upload → QC → inversão → previsão → pré-visualização → "Guardar" (só admin) |
| **Limite de 200 MB** | 🔄 **Substituído por 5 MB / 500 registos** | Adequado ao servidor; validado em `.streamlit/config.toml` e no código |
| **`subprocess.run(run_all.py)`** no dashboard | ❌ **Removido** | Nunca correr subprocessos de treino no servidor web |
| **Página Modelos v1** (3 páginas no Power BI: Visão geral, Perfis e locais, Profundidade) | 🔄 **Alargado** | Adicionada 4ª página "Modelos v3" com SVM, matrizes de confusão, importância por permutação |

---

## 3. Decisões de Arquitectura

1. **Separador "Análise" fundido com "Perfis":** A v1 tinha um separador "Análise" separado que, ao inspeccionar o código, servia para visualizações por-perfil (posições relativas, curvas). Na v3.2, toda a lógica por-perfil foi consolidada em "Perfis" (selecção de SEV, ficha, três perfis e formulário). Não havia funcionalidade exclusiva no "Análise" que justificasse um separador separado.

2. **Mapa no Streamlit em vez de HTML externo:** A v1 gerava um HTML separado (`mapa_cabo_ledo.html`) que era embutido com `components.html()`. A v3.2 gera o mapa Folium directamente no Streamlit usando `streamlit-folium` (ou `folium` + `components.html` em memória), eliminando a dependência de um ficheiro de saída intermédio.

3. **Escrita atómica:** A v1 sobrescrevia CSVs directamente. Na v3.2, toda a escrita usa `src/armazenamento.py` com bloqueio de ficheiro (`filelock`) e escrita em ficheiro temporário + rename atómica.

4. **Power BI sem abertura automática:** Todo e qualquer `os.startfile`, `subprocess.Popen`, `webbrowser.open` foi removido. O `.zip` com o `.pbip` é gerado em memória (`BytesIO`) e servido por `st.download_button`.

---

## 4. Ficheiros Inspeccionados no Backup

| Ficheiro | Tamanho | Usado na v3.2 |
|:---|:---:|:---|
| `app_streamlit.py` | 54 KB | CSS, layout, cores, funções helper, lógica de sidebar, mapa HTML |
| `.streamlit/config.toml` | 202 B | Tema (idêntico) |
| `07_mapa_html.py` | 8 849 B | HTML Leaflet, pop-ups, legenda, camadas |
| `06_exportar_powerbi_excel.py` | 5 544 B | Lógica de Excel e GeoJSON |
| `08_gerar_pbip.py` | 19 949 B | Estrutura PBIP/TMDL, medidas DAX, caminhos relativos |
| `criar_arquivos_excel.py` | 8 757 B | Formato multi-folha, estilos openpyxl |
| `modelo_upload_sevs.xlsx` | 13 857 B | Formato de upload (mantido compatível) |
| `dataset_teste_upload/` | — | Dados de teste do upload v1 (apenas referência) |
| `dashboard_cabo_ledo.pbix` | 192 020 B | Referência visual; binário, não gerado por código |

---

*Documento gerado automaticamente durante o upgrade v3.2 · Novembro 2026*
