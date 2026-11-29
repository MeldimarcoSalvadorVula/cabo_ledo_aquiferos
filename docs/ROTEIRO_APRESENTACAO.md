# Roteiro de Apresentação — Modelagem Hidrogeológica de Aquíferos (Cabo Ledo)

**Duração alvo:** 5 a 7 minutos · **Modo do painel:** Normal com dados sintéticos de teste (`FONTE_DADOS = "sintetico"`).

---

## 1. O Problema, o que é uma SEV e Origem dos Dados (~1 min)

- **O problema:** Em zonas costeiras e sedimentares como Cabo Ledo, perfurar sem caracterização prévia do subsolo leva a furos secos, águas salobras ou captagens de baixo caudal com elevado custo financeiro.
- **O que é uma SEV:** A Sondagem Eléctrica Vertical (SEV, arranjo Schlumberger) injecta corrente eléctrica no terreno através de eléctrodos à superfície (`AB/2`) e mede a variação da resistividade aparente em profundidade, revelando contrastes entre areias secas, aquíferos com água doce, água salobra/salgada e camadas impermeáveis de argila.
- **Transparência imediata sobre os dados:** Os perfis e mapas mostrados nesta demonstração utilizam **dados sintéticos do conjunto de teste (420 SEVs fora da amostra de treino)** porque em campo dispomos apenas de 4 ficheiros reais de resistivímetro em dois locais e **sem furos de validação** para calibrar ou medir exactidão real de terreno.

---

## 2. Visão Geral: Mapa, Semáforo, Confiança e Filtro (~1 min)

1. Mostrar os **cartões no topo** calculados nas **420 SEVs de teste** (300 da simulação `v2_guiada` + 120 da simulação calibrada `v3_calibrada_real`):
   - **SEVs analisadas:** `420` | **Acertos do potencial (T2):** `73,8 %` (`310/420`) | **Nível freático típico:** calculado no conjunto filtrado.
2. No **Mapa**, explicar o sistema de semáforo (**Verde ✔ Alto**, **Amarelo ! Médio**, **Vermelho ✖ Baixo**) e alternar no controlo de camadas entre **Classe prevista** e **Classe observada (valor conhecido no simulador)** para visualizar directamente onde o modelo concorda ou diverge.
3. No menu lateral, **filtrar por uma SEV específica** (ex.: `SIM0030`) para focar o mapa, o histograma/barra de confiança e a tabela de resumo.

---

## 3. Perfis: Previsão vs. Valor Conhecido — 1 Acerto e 1 Falha (~1,5 min)

Navegar ao separador **Análise** (ficha técnica com selo **N9**) e ao separador **Perfis** (T1 camada a camada vs. **Classe observada**):

| Caso | `SEV_ID` (Teste) | Origem / Fonte | Previsto (T2) | Observado (Simulador) | Confiança & Selo N9 | Justificação Hidrogeofísica |
|---|---|---|---|---|---|---|
| **Acerto** | **`SIM0030`** | `simulado` (`v2_guiada`) | **ALTO** (aquífera **livre**, freático **14,9 m**) | **ALTO** (livre, freático **16,9 m**) | **87,6 %** · **N9: Alta (3/3)** | Contraste geoeléctrico nítido: 5/5 camadas correctas (`areia_seca` superficial >67 Ω·m → `areia_agua_doce` a `29,0 Ω·m` entre `17,1–42,5 m` → `argila` condutiva a `2,9 Ω·m`). |
| **Falha** | **`CAL0011`** | `simulado` (`v3_calibrada_real`) | **BAIXO** (freático **24,1 m**) | **ALTO** (livre, freático **3,7 m**) | **39,1 %** · **N9: Baixa (incerta)** | Camada 2 (`3,0–20,8 m`) sofreu distorção de inversão por ruído realista (`ρ = 200,0 Ω·m`), levando o T1 a classificá-la como `areia_seca` em vez de `areia_agua_doce`. O próprio painel assinala o risco: **confiança abaixo de 65 % e selo N9 Baixa**. |

---

## 4. Modelos: Melhor por Tarefa e Empates Técnicos (~1 min)

No separador **Modelos**, destacar que nenhum algoritmo vence isoladamente em todas as tarefas e mostrar os intervalos de confiança:
- **T1 — Litologia por camada (7 classes):** **Random Forest** (`Acc = 90,3 %`, `F1 = 0,810`) com **empate técnico** face ao **XGBoost** (`Acc = 89,3 %`, `F1 = 0,783`, ICs 95 % sobrepostos).
- **T2 — Potencial global:** **Random Forest** (`Acc = 77,0 %`, `F1 = 0,738`), em empate técnico próximo com **XGBoost** (`74,7 %`, `F1 = 0,711`).
- **T5 — Tipo de aquífero:** **XGBoost** (`Acc = 81,0 %`, `F1 = 0,770`) supera claramente RF (`75,7 %`) e SVM (`74,0 %`).
- **T3a–e (Profundidades) e T4 (Salinidade SDT):** XGBoost lidera no freático/espessura/topo (`MAE = 3,8–4,4 m`), RF lidera no topo de argila (`4,9 m`) e salinidade SDT (`R² = 0,841`).
- **Secção Calibrada:** Mostrar que modelos treinados só no simulador `v2` caem de **~90 % para ~55 %** no teste calibrado, enquanto o treino **v2 + calibrado** (`modelos/v2cal/`) mantém **~90 %** em `v2` e recupera para **~70–72 %** no conjunto calibrado.

---

## 5. Upload de Sondagem e Exportação para Power BI (~1 min)

1. Na barra lateral, clicar em **Descarregar modelo** (CSV com `AB_2_m, MN_2_m, Apparent_Resistivity_Ohm_m`) e carregar **`docs/exemplos_upload/exemplo_sintetico_1.csv`** (`CAL0030`).
2. Abrir o separador **Dados**, clicar em **Pré-visualizar inversão** (QC automático + inversão 1D multi-início + previsão sem alterar os modelos). Com sessão de administrador, clicar em **Guardar na base de dados** — entra com `Origem = carregada` e aparece no mapa e nos filtros.
3. Na barra lateral, clicar em **Aplicação Power BI (.pbip)** (ou Excel) e confirmar que exporta apenas as SEVs seleccionadas com a coluna **`Origem`** intacta.

---

## 6. Perguntas Difíceis — Respostas Honestamente Fundamentadas

- **“Porque estão a usar dados sintéticos em vez de dados reais?”**  
  Porque em Cabo Ledo temos apenas **4 SEVs reais em 2 locais e 0 furos com ensaios litológicos ou de condutividade**. Sem furos rotulados é impossível treinar aprendizagem supervisionada ou calcular exactidão real no campo sem inventar números.
- **“Quão fiável é este sistema na prática?”**  
  As métricas (`~74–90 %`) medem a validade do **método** no conjunto de teste fora da amostra, não a exactidão garantida num furo real específico. Quando calibrámos 600 curvas com a geometria e o ruído das SEVs reais, os modelos treinados apenas no simulador antigo **caíram de 90,3 % para 55,2 %** em T1 — por isso treinamos em `v2 + calibrado` e acompanhamos cada previsão com o índice de domínio e o selo **N9**.
- **“E a confusão entre argila e areia com água salgada?”**  
  É uma **limitação física da resistividade eléctrica DC**: ambas apresentam resistividades muito baixas (sobreposição entre ~1 e 10 Ω·m). Nenhuma inversão de resistividade isolada elimina completamente esta equivalência; apenas **medições em furos de sondagem** (perfilagem + condutividade eléctrica da água) conseguem separar os dois casos com segurança.
- **“O que falta para colocar o sistema em operação real em campo?”**  
  Três elementos: (1) **GPS real** de alta precisão de cada sondagem e polígono oficial definitivo da concessão; (2) **mais SEVs de campo** distribuídas espacialmente por diferentes sectores geológicos; e (3) **furos de sondagem com descrição litológica, nível estático, caudal e condutividade da água** para calibrar e validar em condições reais (e depois alternar `FONTE_DADOS` em `config.py`).
