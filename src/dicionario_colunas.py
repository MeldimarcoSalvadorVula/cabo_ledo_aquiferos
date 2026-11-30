# -*- coding: utf-8 -*-
"""src/dicionario_colunas.py — Catálogo completo, programático e auditável de todas
as variáveis e colunas presentes nos ficheiros de treino (`data/treino/`) e nos
ficheiros utilizados actualmente na dashboard (`resultados/` e `_fonte_simulacao/`).

Cada entrada explica para a respectiva coluna:
  - Nomenclatura e significado simples/técnico;
  - Definição científica, fórmula ou origem;
  - Unidade de medida / formato;
  - Papel no projecto (feature, alvo y, metadado, saída ML, verdade simulada, etc.);
  - Como o modelo ou a dashboard interpreta e utiliza essa coluna;
  - Importância medida (Gini / Permutação quando aplicável) e impacto no resultado final;
  - Exemplo real extraído dinamicamente do respectivo ficheiro e sua interpretação.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config as C


def _meta(
    grupo: str,
    nomenclatura: str,
    definicao: str,
    unidade: str,
    papel: str,
    uso_modelo_painel: str,
    importancia: str,
) -> dict[str, str]:
    return {
        "grupo": grupo,
        "nomenclatura": nomenclatura,
        "definicao": definicao,
        "unidade": unidade,
        "papel": papel,
        "uso_modelo_painel": uso_modelo_painel,
        "importancia": importancia,
    }


def _especificacao_colunas() -> dict[str, dict[str, str]]:
    """Devolve metadados rigorosos para cada nome de coluna único do projecto."""
    E: dict[str, dict[str, str]] = {}

    # ── 1. IDENTIFICADORES, ORIGEM E METADADOS DE PARTIÇÃO / CAMPO ────────────
    E["SEV_ID"] = _meta(
        "Identificador & Auditoria",
        "Identificador Único da Sondagem Eléctrica Vertical (SEV)",
        "Código textual único da sondagem (ex.: SIM0001..SIM1500 na v2_guiada, CAL0001..CAL0600 na v3_calibrada_real, SEV01..SEV04 em campo).",
        "Texto",
        "Identificador / Chave Primária (NUNCA entra como feature X)",
        "Agrupa as 5 camadas da mesma SEV no GroupShuffleSplit (80/20) e GroupKFold (5 folds), liga curvas/GPS/camadas e dá nome ao marcador no mapa.",
        "CRÍTICO contra fuga de dados (data leakage): garante que nenhuma camada da mesma SEV aparece no treino e no teste em simultâneo.",
    )
    E["Origem"] = _meta(
        "Identificador & Auditoria",
        "Natureza dos Dados ('simulado' vs. 'real')",
        "Etiqueta textual que distingue curvas e perfis gerados computacionalmente ('simulado') de medições de terreno ('real').",
        "Texto",
        "Atributo de Auditoria / Segurança (excluído de X)",
        "A dashboard e os scripts verificam Origem para exibir avisos transparentes ao utilizador e impedir mistura silenciosa entre simulação e campo.",
        "Essencial para integridade científica: evita confundir demonstração sintética com prova hidrogeológica real.",
    )
    E["Fonte_Simulacao"] = _meta(
        "Identificador & Auditoria",
        "Sub-gerador Físico da Simulação ('v2_guiada' ou 'v3_calibrada_real')",
        "Identifica se a SEV provém do simulador clássico com inversão MAP guiada (v2_guiada, 1 500 SEVs) ou do gerador calibrado à geometria e ruído das .stg reais (v3_calibrada_real, 600 SEVs; presente explicitamente em *_calibrado.csv e resumo_sev.csv).",
        "Texto",
        "Atributo de Origem / Segmentação",
        "Permite separar métricas entre curvas ideais e curvas calibradas e controla se a distância de domínio está preenchida (calculada nas 120 calibradas).",
        "Alta utilidade diagnóstica: mostra o ganho sim-to-real (+5 a +18 pp) do treino combinado modelos/v2cal/.",
    )
    E["Zona"] = _meta(
        "Contexto Simulado",
        "Macro-zona hidrogeológica sintética ('costa', 'lagoa', 'interior')",
        "Região esquemática atribuída no gerador físico para sortear cenários típicos (intrusão marinha na costa, salobra em lagoas, areias/calcários no interior).",
        "Texto categórico",
        "Atributo Auxiliar / Auditoria (excluído de X)",
        "Excluída dos modelos preditivos operacionais para evitar atalhos geográficos; aparece em treino_sev*.csv e previsoes_sev_demo.csv para auditoria.",
        "Útil na análise de erros por ambiente sem criar dependência espacial artificial.",
    )
    E["x_rel_m"] = _meta(
        "Contexto Simulado",
        "Coordenada local X relativa ao transecto sintético",
        "Posição transversal esquemática (m) desde a linha de costa simulada (50 a 3 999 m).",
        "Metros (m)",
        "Coordenada Sintética (excluída de X)",
        "Removida explicitamente por preparar_X_y() antes de treinar ou prever qualquer modelo.",
        "Zero impacto directo na previsão (propositadamente bloqueada contra overfitting espacial).",
    )
    E["y_rel_m"] = _meta(
        "Contexto Simulado",
        "Coordenada local Y relativa ao transecto sintético",
        "Posição longitudinal esquemática (−2 800 a +800 m) no domínio do simulador.",
        "Metros (m)",
        "Coordenada Sintética (excluída de X)",
        "Removida explicitamente por preparar_X_y().",
        "Zero impacto directo na previsão (anti-fuga espacial).",
    )
    E["Dist_Costa_m"] = _meta(
        "Contexto Simulado",
        "Distância simulada até à linha de costa atlântica",
        "Distância planar aproximada ao litoral no simulador v2/v3 (50 a 3 999 m).",
        "Metros (m)",
        "Feature Experimental ctx1 ONLY (excluída de ctx0/v2cal)",
        "Mantida em treino_* para comparar ctx0 vs ctx1, mas excluída dos modelos operacionais v2cal porque faltam levantamentos GPS definitivos em campo.",
        "Não usada nas previsões do painel actual.",
    )
    E["Dist_Lagoa_m"] = _meta(
        "Contexto Simulado",
        "Distância simulada até lagoas costeiras salobras",
        "Distância euclidiana no gerador até lagos/lagoas costeiras (0 a 3 487 m).",
        "Metros (m)",
        "Feature Experimental ctx1 ONLY (excluída de ctx0/v2cal)",
        "Mesmo critério que Dist_Costa_m: ausente dos modelos operacionais v2cal.",
        "Não usada nas previsões do painel actual.",
    )
    E["AB2_max_m"] = _meta(
        "Aquisição / Geometria SEV",
        "Semi-abertura máxima dos eléctrodos de corrente (AB/2 máximo)",
        "Maior semidistância AB/2 atingida na abertura de cabos da sondagem (400–875 m). Determina a profundidade máxima de investigação (~0,4 × AB/2).",
        "Metros (m)",
        "Metadado Técnico / Controlo de Profundidade",
        "Exibida nos cartões e gráficos da curva; informa se a SEV teve alcance suficiente para atingir o substrato profundo.",
        "Limita fisicamente até que profundidade a inversão 1D tem sinal eléctrico sensível.",
    )
    E["Linha_AB2_max_m"] = _meta(
        "Aquisição / Geometria SEV",
        "Comprimento semi-abertura registado na linha cartográfica do mapa",
        "Igual a AB2_max_m; usado em src/geoespacial.py (linha_dispositivo_coords) para desenhar o segmento real do dispositivo no mapa segundo o azimute.",
        "Metros (m)",
        "Atributo Geoespacial (Dashboard Mapa / Excel)",
        "Exibida no resumo geográfico e usada para projectar linhas de cabo em coordenadas métricas UTM/WGS84.",
        "Garante fidelidade cartográfica do ensaio quando o azimute estiver preenchido.",
    )
    E["N_pontos"] = _meta(
        "Aquisição / Geometria SEV",
        "Número de aberturas AB/2 válidas após Controlo de Qualidade",
        "Contagem de pontos limpos disponíveis na curva ρa(AB/2) (23 a 41 nas teste sintéticas; mínimo exigido = 6 para inversão).",
        "Inteiro (contagem)",
        "Indicador de Densidade Amostral (Dashboard resumo_sev)",
        "Mostrado no detalhe da SEV e exportações; reflecte perda realista (~8%) nas curvas calibradas.",
        "Curvas com muito poucos pontos aumentam a ambiguidade de camadas finas na inversão 1D.",
    )
    E["N_camadas"] = _meta(
        "Inversão 1D",
        "Número padronizado de estratos do modelo geoeléctrico",
        "Vale sempre 5 no esquema tabular operacional (C1 superfície .. C5 substrato basal semi-infinito).",
        "Inteiro (= 5)",
        "Constante Estrutural de Padronização",
        "Garante que toda a entrada tabular tem dimensão fixa (5 linhas por SEV em camadas, 5 colunas rho_1..5 em resumo_sev).",
        "Assegura compatibilidade directa entre inversões BIC (3–5L) e algoritmos tabulares RF/XGB/SVM.",
    )
    E["Particao"] = _meta(
        "Auditoria Treino/Teste",
        "Partição Atribuída no Split 80/20 ('TREINO (80%)' vs 'TESTE (20%)')",
        "Etiqueta gravada pelo gerador dos livros Excel organizados confirmando a divisão por SEV_ID (semente 42).",
        "Texto",
        "Auditoria Metodológica",
        "Permite filtrar em Excel apenas os casos inéditos de teste ou de treino.",
        "Documenta ausência total de vazamento treino→teste.",
    )
    E["Nota"] = _meta(
        "Auditoria Dashboard",
        "Nota Informativa de Rastreabilidade do Registo",
        "Texto explicativo exibido em ficheiros e exportações (ex.: 'Conjunto de teste sintético (semente 42)').",
        "Texto",
        "Rastreabilidade / Transparência",
        "Incluída em resumo_sev.csv, previsoes_*_demo.csv e folhas Excel de teste para que relatórios/Power BI preservem o contexto dos dados.",
        "Prevenção contra interpretações erróneas fora da interface.",
    )

    # ── 2. GPS E GEORREFERENCIAÇÃO (DASHBOARD + TESTE) ────────────────────────
    E["Latitude"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Latitude Geográfica Decimal (WGS84 / EPSG:4326)",
        "Coordenada Norte-Sul do centro da sondagem (−9,685° a −9,653° no conjunto demo em Cabo Ledo).",
        "Graus decimais (°)",
        "Posicionamento Cartográfico (NÃO entra nos modelos ML)",
        "Posiciona cada marcador colorido no mapa Leaflet da dashboard (Visão Geral) e nas cartas cartográficas.",
        "Indispensável para visualização espacial em Cabo Ledo; no modo sintético provém de gps_ficticio.csv.",
    )
    E["Longitude"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Longitude Geográfica Decimal (WGS84 / EPSG:4326)",
        "Coordenada Este-Oeste do centro da sondagem (13,230° a 13,270° em Cabo Ledo).",
        "Graus decimais (°)",
        "Posicionamento Cartográfico (NÃO entra nos modelos ML)",
        "Usada com Latitude para desenhar o ponto no mapa e validar pertença ao polígono oficial area_estudo.geojson.",
        "Permite mapear concentrações costeiras e comparar visualmente pontos vizinhos.",
    )
    E["Origem_GPS"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Fonte das Coordenadas ('ficticio_aleatorio' vs GPS medido)",
        "Declara explicitamente se as coordenadas são pontos fictícios ilustrativos dentro de Cabo Ledo ou levantamentos GPS reais.",
        "Texto",
        "Atributo de Transparência Cartográfica",
        "Lida pelo mapa para avisar o utilizador quando as posições são meramente demonstrativas.",
        "Separa demonstração espacial de levantamento topográfico certificado.",
    )
    E["Sistema_Referencia"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Datum / Sistema Geodésico de Referência Original",
        "Indica 'WGS84' ou 'UTM 33S / EPSG:32733' usado aquando da entrada/carregamento da sondagem.",
        "Texto",
        "Metadado Cartográfico",
        "Governa conversões automáticas UTM ↔ WGS84 em src/geoespacial.py.",
        "Prevenção de deslocamentos de centenas de metros entre projecções.",
    )
    E["Cota_m"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Altitude / Cota Topográfica do Terreno",
        "Elevação do ponto à superfície acima do nível médio do mar (vazia/NaN nos dados sintéticos; preenchida em uploads com cota medida).",
        "Metros (m) [−500..6000]",
        "Metadado Topográfico Auxiliar",
        "Armazenada para referenciar futuramente cotas piezométricas absolutas após levantamento de campo.",
        "Necessária futuramente para converter profundidades em elevações hidráulicas.",
    )
    E["Azimute_graus"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Orientação Geográfica da Linha de Eléctrodos AB",
        "Ângulo horário de 0° (Norte) a 360° da linha estendida no terreno (NaN nas sintéticas; opcional nos uploads reais).",
        "Graus (°) [0..360]",
        "Metadado de Geometria de Campo",
        "Quando presente, desenha a orientação exacta dos cabos no mapa interactivo e carta UTM.",
        "Relevante para detectar anisotropia lateral junto à linha de costa.",
    )
    E["Ponto_do_relatorio"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Referência ao Ponto de Campanha do Relatório de Campo",
        "Ligação a designações originais de campo (ex.: P01, P02 nas SEVs reais .stg; NaN no conjunto sintético).",
        "Texto",
        "Atributo de Rastreabilidade de Campo",
        "Mantém alinhamento entre etiquetas internas do ficheiro e cadernetas originais de prospecção.",
        "Facilita auditoria cruzada entre campanha geofísica e pasta de relatórios.",
    )
    E["Dentro_da_Area_Estudo"] = _meta(
        "Georreferenciação (Dashboard Mapa)",
        "Indicador Topológico de Pertença aos Limites de Cabo Ledo",
        "Vale 1 se o ponto (Latitude, Longitude) cai dentro do polígono real data/real/area_estudo.geojson (geoBoundaries ADM3) e 0 se fora.",
        "Binário (0 ou 1)",
        "Controlo Geoespacial (Ray-Casting / Shapely)",
        "Mostrado no resumo_sev e validado em uploads reais (avisando o operador quando um ponto cai fora de Cabo Ledo).",
        "Garante coerência territorial das sondagens carregadas no projecto.",
    )

    # ── 3. FEATURES POR CAMADA (15 DE camadas_base — data/treino/treino_camadas*.csv) ──
    E["Layer_Index"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Índice Vertical da Camada (1 = superfície .. 5 = substrato)",
        "Posição ordinal de cima para baixo dentro da coluna invertida de 5 estratos. Presente em treino_camadas*.csv e previsoes_camadas_demo.csv.",
        "Inteiro [1..5]",
        "Feature ML (camadas_base) + Chave de Tabela",
        "Informa T1/T4/T6 se o estrato está próximo da superfície seca ou no semi-espaço basal profundo.",
        "2.ª VARIÁVEL-CHAVE em T1 (Permutação teste = 0,0740; Gini treino = 0,0860): resolve ambiguidades entre areia seca superficial (C1) e calcário profundo.",
    )
    E["log10_Resistivity"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Logaritmo Decimal da Resistividade Verdadeira Invertida",
        "Transformação log10(True_Resistivity_Ohm_m) da resistividade eléctrica específica da camada obtida na inversão 1D.",
        "log10(Ω·m) [−0,30 .. 3,48]",
        "Feature ML PRINCIPAL (camadas_base)",
        "Comprime 3+ ordens de grandeza numa escala linear uniforme para árvores e SVM distinguirem fluidos salinos, argilas, água doce e areias secas.",
        "VARIÁVEL-CHAVE #1 EM T1 (Gini = 0,1587; Permutação teste = 0,0915 ± 0,0059): maior discriminador individual de litologia e mineralização.",
    )
    E["Layer_Top_Depth_m"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Profundidade do Topo da Camada desde a Superfície",
        "Soma acumulada das espessuras das camadas superiores (0,0 m na Camada 1).",
        "Metros (m) [0 .. 601,8]",
        "Feature ML (camadas_base) + Visualização Perfil",
        "Usada em T1/T4/T6 e também exibida na tabela de camadas do painel Detalhe SEV.",
        "Alta relevância (Gini 0,0710; Perm. 0,0124): separa horizontes superficiais vadosos de aquíferos confinados profundos.",
    )
    E["Layer_Thickness_m"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Espessura Vertical Finita da Camada (Base − Topo)",
        "Diferença entre profundidade de base e topo (NaN na Camada 5 semi-infinita). Exibida igualmente em Detalhe SEV e calculada para transmissividade AHP.",
        "Metros (m) [0,47 .. 300; NaN em C5]",
        "Feature ML (camadas_base) + Cálculo AHP/T",
        "Entra nos classificadores de camada, entra no cálculo T = K·b do AHP e define os limiares >= 15 m / >= 6 m.",
        "Gini 0,0792 (Perm. 0,0081): crucial para distinguir lentes finas de aquíferos espessos produtivos.",
    )
    E["Is_Substrate"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Indicador Binário de Substrato Semi-Infinito (Camada 5)",
        "Vale 1 apenas quando Layer_Index == 5 (base indefinida/infinita) e 0 nas camadas 1 a 4.",
        "Binário (0 ou 1)",
        "Feature ML (camadas_base)",
        "Indica explicitamente às árvores e à SVM que um NaN em Layer_Thickness_m significa semi-espaço basal e não dado omisso acidental.",
        "Gini 0,0281 (Perm. 0,0011): estabiliza o comportamento da Camada 5 basal.",
    )
    E["Longitudinal_Conductance_S"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Condutância Longitudinal Unitária de Maillet (S_i)",
        "Calculada por S_i = h_i / ρ_i (0 na Camada 5 basal). Parâmetro clássico de Dar-Zarrouk (Maillet, 1947).",
        "Siemens (S) [0 .. 156,7]",
        "Feature ML Física (Dar-Zarrouk)",
        "Identifica automaticamente pacotes muito condutores e espessos (argilas marinhas e zonas salinizadas).",
        "2.ª maior importância de Gini no treino T1 (0,1039; Permutação teste = 0,0147).",
    )
    E["Transverse_Resistance_Ohm_m2"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Resistência Transversal Unitária de Maillet (T_i)",
        "Calculada por T_i = h_i · ρ_i (0 na Camada 5 basal). Segundo parâmetro clássico de Dar-Zarrouk (Maillet, 1947).",
        "Ω·m² [0 .. 51 300]",
        "Feature ML Física (Dar-Zarrouk)",
        "Caracteriza pacotes espessos de média/alta resistividade (areias secas espessas ou bons aquíferos doces espessos).",
        "3.ª importância mais alta por permutação no teste T1 (0,0216 ± 0,0053; Gini = 0,0825).",
    )
    E["Resistivity_Gradient_Above"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Gradiente Vertical de Resistividade com a Camada Superior",
        "Taxa linear Δρ / Δz_mid = (ρ_i − ρ_{i-1}) / (z_mid,i − z_mid,i-1) (0 na C1).",
        "Ω·m / m",
        "Feature ML (Contexto Vertical)",
        "Informa quão abrupta é a mudança eléctrica logo acima da camada analisada.",
        "Gini 0,0443 (Permutação 0,0093): capta saltos bruscos de cobertura arenosa para argila/água.",
    )
    E["Resistivity_Gradient_Below"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Gradiente Vertical de Resistividade com a Camada Inferior",
        "Taxa linear (ρ_{i+1} − ρ_i) / (z_mid,i+1 − z_mid,i) (0 na C5).",
        "Ω·m / m",
        "Feature ML (Contexto Vertical)",
        "Detecta transição ascendente para o substrato rochoso/gipsífero versus queda contínua para cunha salina.",
        "Gini 0,0659 (Permutação teste 0,0181 — 4.ª em teste T1).",
    )
    E["Log_Contrast_Above"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Contraste Logarítmico com a Camada Acima",
        "Razão adimensional em escala log10: log10(ρ_i / ρ_{i-1}) = log10(ρ_i) − log10(ρ_{i-1}) (0 na C1).",
        "Adimensional [−3,78 .. +3,78]",
        "Feature ML (Contraste Vertical)",
        "Mede multiplicações/divisões de resistividade (ex.: −1,0 significa camada 10× mais condutora que a de cima), independentemente da magnitude absoluta.",
        "Gini 0,0406 (Permutação 0,0082): invariante de escala para transições areia→água→argila.",
    )
    E["Log_Contrast_Below"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Contraste Logarítmico com a Camada Abaixo",
        "Razão logarítmica para o estrato subjacente: log10(ρ_{i+1} / ρ_i) (0 na C5).",
        "Adimensional [−3,78 .. +3,78]",
        "Feature ML (Contraste Vertical)",
        "Ajuda a separar o fundo de um aquífero sobre argila (contraste negativo) de areia sobre calcário (positivo).",
        "Gini 0,0523 (Permutação 0,0173 — 5.ª em teste T1).",
    )
    E["Rho_Rank_In_Profile"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Posição Ordenada da Resistividade Dentro das 5 Camadas da SEV",
        "Ordem crescente de resistividade dentro da mesma sondagem: 1 = camada menos resistiva do furo .. 5 = camada mais resistiva.",
        "Ordem [1..5]",
        "Feature ML (Normalização Intra-SEV)",
        "Indica se aquela camada é o mínimo ou máximo relativo local da sondagem.",
        "Gini 0,0325 (Permutação 0,0031); forte complementaridade com Idx_Min_Rho.",
    )
    E["Rho_Rel_To_Profile_Median"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Desvio Logarítmico Face à Mediana das Resistividades da SEV",
        "log10(ρ_i) − mediana_j(log10 ρ_j) calculado nas 5 camadas da mesma SEV.",
        "log10(Ω·m) relativo",
        "Feature ML (Fundo Geológico Local)",
        "Centra cada camada relativamente ao «fundo eléctrico» daquela região, compensando solos mais resistivos ou condutores.",
        "Gini 0,0671 (Permutação teste 0,0121).",
    )
    E["Cumulative_S_Above"] = _meta(
        "Treino — Camadas (Feature T1/T4/T6)",
        "Condutância Longitudinal Acumulada Acima da Camada",
        "Σ_{k < i} (h_k / ρ_k) — soma da condutância de todas as camadas sobrepostas.",
        "Siemens (S) [0 .. 316,3]",
        "Feature ML (Indicador de Blindagem Geoeléctrica)",
        "Mede quanta cobertura condutora (argilas superficiais/intermédias) existe acima a atenuar as linhas de corrente eléctrica antes de atingirem a camada i.",
        "Gini 0,0651 (Permutação teste 0,0166): informa o modelo sobre incerteza física por blindagem.",
    )
    E["Fit_RMS_Percent"] = _meta(
        "Treino (Camadas & SEV) + Dashboard",
        "Erro Quadrático Médio Percentual do Ajuste na Inversão 1D",
        "Desvio relativo (%) entre a curva ρa medida/simulada e a curva directa gerada pelo modelo invertido de camadas.",
        "Percentagem (%) [1,33 .. 36,0]",
        "Feature ML (T1 & T2/T3/T5) + Indicador de Qualidade na Dashboard",
        "Nos modelos sinaliza confiabilidade da inversão; na dashboard mostra a qualidade física do ajuste (valores altos > 15% alertam para ruído).",
        "Em T1 tem permutação muito baixa (0,0005), provando que os modelos NÃO fazem batota pelo nível de ruído, usando-o apenas como moderador de confiança.",
    )

    # ── 4. FEATURES POR SONDAGEM SEV (28 DE sev_base — data/treino/treino_sev*.csv) ──
    for idx_c, desc_c in [
        (1, "Camada 1 (superfície/cobertura)"),
        (2, "Camada 2 (sub-superficial)"),
        (3, "Camada 3 (horizonte intermédio principal)"),
        (4, "Camada 4 (horizonte profundo acima do substrato)"),
        (5, "Camada 5 (substrato basal semi-infinito)"),
    ]:
        imp_txt = (
            "VARIÁVEL-CHAVE GLOBAL #1 EM T2 (Gini treino = 0,1694; Permutação teste = 0,2307 ± 0,0170), pois a Camada 3 intersecta o aquífero em 72,7% das SEVs simuladas v2."
            if idx_c == 3 else
            f"Complementa a assinatura eléctrica vertical no estrato {idx_c} (Gini T2 = "
            + {1: "0,0213", 2: "0,0369 (2.º estrato mais condutor/freático)", 4: "0,0450 (nível profundo/confinado)", 5: "0,0276"}[idx_c]
            + ")."
        )
        E[f"log10_rho_{idx_c}"] = _meta(
            "Treino — SEV (Feature T2/T3/T5)",
            f"Logaritmo da Resistividade Verdadeira da {desc_c}",
            f"log10(ρ_{idx_c}) obtida da inversão 1D da sondagem para a {desc_c}.",
            "log10(Ω·m)",
            "Feature ML (sev_base)" + (" — CHAVE #1" if idx_c == 3 else ""),
            "Entra directamente em T2 (Potencial), T3a–T3e (Profundidades) e T5 (Tipo de Aquífero) e distingue areias secas, doces, salobras e argilas a esse nível.",
            imp_txt,
        )

    for idx_h, desc_h, imp_h in [
        (1, "Espessura da Camada 1 (cobertura superficial)", "Gini T2 = 0,0210: define quanto solo seco/superficial precede os horizontes saturados."),
        (2, "Espessura da Camada 2", "Gini T2 = 0,0299: importante quando o aquífero raso ou argila selante começa logo na C2."),
        (3, "Espessura da Camada 3 (horizonte intermédio)", "2.ª VARIÁVEL-CHAVE GLOBAL EM T2 (Gini treino = 0,0833; Permutação teste = 0,0440 ± 0,0136): espessura ≥ 15 m vs 6–15 m vs < 6 m distingue Alto, Médio e Baixo."),
        (4, "Espessura da Camada 4 (sobre o substrato)", "Gini T2 = 0,0323: controla espessura de aquíferos profundos e profundidade do substrato basal (T3e)."),
    ]:
        E[f"h_{idx_h}"] = _meta(
            "Treino — SEV (Feature T2/T3/T5)",
            desc_h,
            f"Espessura geométrica vertical h_{idx_h} = base_{idx_h} − base_{idx_h-1 if idx_h>1 else 0} [m] na coluna de 5 camadas.",
            "Metros (m)",
            "Feature ML (sev_base)" + (" — CHAVE #2" if idx_h == 3 else ""),
            "Fornece aos regressores T3 e classificadores T2/T5 a potência geométrica de cada estrato.",
            imp_h,
        )

    for idx_b, desc_b, imp_b in [
        (1, "Profundidade da base da Camada 1 (= topo da Camada 2)", "Gini T2 = 0,0189; ajuda T3b/T3a em aquíferos muito rasos."),
        (2, "Profundidade acumulada da base da Camada 2 (= topo da Camada 3)", "Gini T2 = 0,0324; baliza o início frequente do aquífero na C3."),
        (3, "Profundidade acumulada da base da Camada 3 (h_1 + h_2 + h_3)", "3.ª VARIÁVEL-CHAVE GLOBAL EM T2 (Gini = 0,0609; Permutação teste = 0,0207): controla o limite económico de profundidade útil (< 150 m) e apoia T3c/T3d."),
        (4, "Profundidade acumulada da base da Camada 4 (= topo do substrato C5)", "Gini T2 = 0,0291; âncora física principal para a regressão T3e (topo do substrato)."),
    ]:
        E[f"base_{idx_b}"] = _meta(
            "Treino — SEV (Feature T2/T3/T5)",
            f"Profundidade da Base da Camada {idx_b} (Σ_{'{k≤'}{idx_b}{'}'} h_k)",
            desc_b,
            "Metros (m)",
            "Feature ML (sev_base)" + (" — CHAVE #3" if idx_b == 3 else ""),
            "Dá ao modelo as fronteiras de profundidade absoluta para T3a–T3e e avaliação de profundidade económica em T2.",
            imp_b,
        )

    E["S_total_S"] = _meta(
        "Treino — SEV (Feature Dar-Zarrouk)",
        "Condutância Longitudinal Total das Camadas Finitas (S_total)",
        "Soma S_total = Σ_{i=1}^4 (h_i / ρ_i) das quatro camadas finitas (excluindo o substrato C5 semi-infinito).",
        "Siemens (S) [0,04 .. 316,3]",
        "Feature ML Física Global (sev_base)",
        "Mede a capacidade condutora acumulada até ao substrato; valores muito elevados sinalizam domínio salino costeiro ou pacotes espessos de argila.",
        "Gini T2 = 0,0296: síntese global estável sob princípio da equivalência.",
    )
    E["T_total_Ohm_m2"] = _meta(
        "Treino — SEV (Feature Dar-Zarrouk)",
        "Resistência Transversal Total das Camadas Finitas (T_total)",
        "Soma T_total = Σ_{i=1}^4 (h_i · ρ_i) das quatro camadas finitas.",
        "Ω·m² [68,3 .. 74 150]",
        "Feature ML Física Global (sev_base)",
        "Quantifica a resistência acumulada do pacote acima do substrato, destacando sequências arenosas/calcárias espessas.",
        "Gini T2 = 0,0395 (Perm. 0,0083): ajuda a diferenciar perfis arenosos espessos de coberturas pobres.",
    )
    E["log10_rho_L"] = _meta(
        "Treino — SEV (Feature Dar-Zarrouk)",
        "Logaritmo da Resistividade Longitudinal Média (ρ_L = H / S_total)",
        "log10 da espessura total H = base_4 dividida pela condutância total S_total (média harmónica ponderada pela espessura).",
        "log10(Ω·m)",
        "Feature ML Física (sev_base)",
        "Representa a resistividade efectiva se a corrente fluísse paralelamente às camadas horizontais.",
        "Gini T2 = 0,0250: resume a condutividade média do pacote sedimentar.",
    )
    E["log10_rho_T"] = _meta(
        "Treino — SEV (Feature Dar-Zarrouk)",
        "Logaritmo da Resistividade Transversal Média (ρ_T = T_total / H)",
        "log10 de T_total / base_4 (média aritmética ponderada pela espessura).",
        "log10(Ω·m)",
        "Feature ML Física (sev_base)",
        "Representa a resistividade efectiva para correntes perpendiculares à estratificação.",
        "Alta importância em T2 (Gini = 0,0429, Perm. = 0,0040): sensível a horizontes resistivos internos.",
    )
    E["Anisotropy_lambda"] = _meta(
        "Treino — SEV (Feature Dar-Zarrouk)",
        "Coeficiente de Pseudo-Anisotropia Eléctrica (λ = √(ρ_T / ρ_L))",
        "Razão adimensional ≥ 1 que mede o contraste eléctrico entre estratos horizontais. Perfil uniforme → λ = 1; alternâncias extremas areia/argila/salgada → λ alto (até ~32,4).",
        "Adimensional [1,00 .. 32,40]",
        "Feature ML Física (sev_base)",
        "Detecta estratificação forte (sistemas sanduíche ou confinados) sem depender de espessuras isoladas.",
        "Gini T2 = 0,0241; discrimina aquíferos homogéneos de pacotes muito alternados em T5.",
    )
    E["Idx_Min_Rho"] = _meta(
        "Treino — SEV (Feature Extremos)",
        "Índice da Camada Menos Resistiva da Sondagem",
        "Número da camada (1 a 5) onde ocorre min(ρ_1..ρ_5).",
        "Inteiro [1..5]",
        "Feature ML Estrutural (sev_base)",
        "Indica se o nível mais condutor (argila ou cunha salina) está no topo (argila superficial/selante) ou no fundo (salinização basal).",
        "VARIÁVEL MUITO FORTE EM T5 (XGB gain ~0,255 em T5; Gini T2 = 0,0249, Perm. T2 = 0,0083).",
    )
    E["Idx_Max_Rho"] = _meta(
        "Treino — SEV (Feature Extremos)",
        "Índice da Camada Mais Resistiva da Sondagem",
        "Número da camada (1 a 5) onde ocorre max(ρ_1..ρ_5).",
        "Inteiro [1..5]",
        "Feature ML Estrutural (sev_base)",
        "Indica onde aparece a areia seca superficial (1) ou um banco calcário/substrato resistivo profundo (3–5).",
        "Forte em T5 (XGB gain ~0,113 em T5) para separar aquífero livre de calcário/confinado.",
    )
    E["log10_rho_min"] = _meta(
        "Treino — SEV (Feature Extremos)",
        "Logaritmo da Menor Resistividade Verdadeira do Perfil",
        "min(log10_rho_1..5) — valor do nível mais condutor atravessado pela sondagem.",
        "log10(Ω·m)",
        "Feature ML (sev_base)",
        "Detecta imediatamente presença de água salgada (< 2 Ω·m → log10 < 0,3) ou argila condutora (~3,4 Ω·m).",
        "Gini T2 = 0,0257: trava falsos positivos Altos quando o furo toca água salina.",
    )
    E["log10_rho_max"] = _meta(
        "Treino — SEV (Feature Extremos)",
        "Logaritmo da Maior Resistividade Verdadeira do Perfil",
        "max(log10_rho_1..5) — maior valor verdadeiro invertido na coluna.",
        "log10(Ω·m)",
        "Feature ML (sev_base)",
        "Identifica cobertura vadosa seca ou bancadas carbonatadas muito compactas.",
        "Gini T2 = 0,0199.",
    )
    E["Curve_Type_Code"] = _meta(
        "Treino — SEV (Feature Forma Curva)",
        "Código Binário da Sequência de Degraus da Curva (Tipo H/A/K/Q)",
        "Inteiro de 0 a 15 formado pelos 4 bits b_i = 1 se ρ_{i+1} > ρ_i senão 0 (equivalente computacional automático às formas clássicas A, H, K, Q, HK, KH...).",
        "Inteiro [0..15]",
        "Feature ML Morfológica (sev_base)",
        "Resume numa única variável a geometria subida/descida da coluna geoeléctrica.",
        "Gini T2 = 0,0135: orienta T5 sobre a sequência vertical típica de cada aquífero.",
    )
    E["log10_rhoa_min"] = _meta(
        "Treino — SEV (Feature Curva Bruta)",
        "Logaritmo da Menor Resistividade Aparente Medida na Superfície",
        "min(log10 ρa(AB/2)) directamente na curva observada/simulada limpa antes da inversão.",
        "log10(Ω·m)",
        "Feature ML Directa da Curva (sev_base)",
        "Ancora o modelo directamente nas medições eléctricas brutas para resistir a instabilidades da inversão 1D.",
        "Gini T2 = 0,0315.",
    )
    E["log10_rhoa_max"] = _meta(
        "Treino — SEV (Feature Curva Bruta)",
        "Logaritmo da Maior Resistividade Aparente Medida",
        "max(log10 ρa(AB/2)) directamente na curva limpa.",
        "log10(Ω·m)",
        "Feature ML Directa da Curva (sev_base)",
        "Capta picos resistivos superficiais ou intermédios independentemente do ajuste 1D.",
        "Gini T2 = 0,0188.",
    )
    E["log10_rhoa_last"] = _meta(
        "Treino — SEV (Feature Curva Bruta)",
        "Logaritmo da Última Resistividade Aparente na Maior Abertura AB/2",
        "Valor de log10(ρa) medido no maior espaçamento de cabos da sondagem.",
        "log10(Ω·m)",
        "Feature ML Directa da Curva (sev_base)",
        "Mostra se a sondagem termina em baixa resistividade condutora (argila/intrusão salina) ou sobe para substrato/calcário.",
        "Gini T2 = 0,0288; útil especialmente para T3e (substrato) e cunha salina.",
    )
    E["Slope_Tail_rhoa"] = _meta(
        "Treino — SEV (Feature Curva Bruta)",
        "Declive Log-Log na Cauda Terminal da Curva (Últimos 5 Pontos)",
        "Regressão linear Δlog10(ρa) / Δlog10(AB/2) nos últimos 5 espaçamentos da sondagem.",
        "Adimensional [−4,73 .. +3,04]",
        "Feature ML Directa da Curva (sev_base)",
        "Indica tendência ascendente (>0, entrando em substrato resistivo) ou descendente (<0, entrando em meio salino/condutor) na máxima profundidade.",
        "Alta importância em Gini T2 (0,0420 — top 6 de T2): ajuda quando a inversão basal é incerta.",
    )

    # ── 5. ALVOS POR CAMADA E POR SONDAGEM (y_* em data/treino/ + demo) ──────
    E["y_Layer_Class"] = _meta(
        "Treino & Auditoria Camada — Alvo y (T1)",
        "Litologia Verdadeira / Simulada da Camada (7 classes — T1)",
        "Verdade conhecida de cada camada: areia_seca, areia_agua_doce, areia_agua_salobra, areia_agua_salgada, argila, calcario_saturado, folhelho_gipsifero.",
        "Texto (7 classes)",
        "Variável Alvo y (Treino T1; nunca em X)",
        "Treina os classificadores T1 (RF/XGB/SVM) e, em previsoes_camadas_demo.csv, é exibida no Detalhe SEV como classe observada para calcular Acerto_Camada.",
        "Define a classificação petrofísica básica que alimenta o modelo híbrido AHP.",
    )
    E["y_Water_Class"] = _meta(
        "Treino & Auditoria Camada — Alvo y (T4)",
        "Classe de Salinidade da Água por Camada (T4)",
        "Derivada dos limiares de SDT: 'doce' (< 1 000 mg/L), 'salobra' (1 000–10 000 mg/L), 'salgada' (> 10 000 mg/L) ou 'nao_aplicavel' (camadas não aquíferas/argilas/areia seca).",
        "Texto (4 categorias)",
        "Variável Alvo y (Auditoria T4; nunca em X)",
        "Avalia a exactidão categórica de T4 (79,3%–79,9% em 3 classes) e aparece na auditoria da tabela de camadas demo.",
        "Permite traduzir mg/L indicativos em potabilidade imediata para consumo humano.",
    )
    E["y_SDT_mg_L"] = _meta(
        "Treino & Auditoria Camada — Alvo y (T4 Regressão)",
        "Concentração de Sólidos Dissolvidos Totais (SDT) da Camada",
        "Teor real simulado de sais minerais dissolvidos nos poros (150,7 a 37 930 mg/L nas camadas saturadas úteis; NaN onde não aplicável).",
        "mg/L (NaN se seca/argila)",
        "Variável Alvo y (Treino T4; nunca em X)",
        "Treina os regressores T4_rf e T4_xgb (observando-se que SVR linear falha neste alvo assimétrico).",
        "Rege a distinção potável vs salobra e alimenta a ponderação de qualidade da água no sistema AHP.",
    )
    E["y_Is_Candidate"] = _meta(
        "Treino & Auditoria Camada — Alvo y",
        "Marcador Binário de Camada Candidata a Aquífero Útil",
        "Vale 1 se a camada é areia_agua_doce, areia_agua_salobra ou calcario_saturado com SDT < 10 000 mg/L; 0 caso contrário.",
        "Binário (0 ou 1)",
        "Variável Alvo y (Treino Porteiro T3; nunca em X)",
        "Treina o classificador binário da Etapa 1 (T3_clf_candidata / Duas Etapas) e determina o nível máximo da SEV em previsoes_camadas_demo.csv.",
        "Elimina o viés de perfis secos antes de estimar profundidades úteis.",
    )
    E["y_Potencial_Camada"] = _meta(
        "Treino & Auditoria Camada — Alvo y (T6)",
        "Potencial Hidrogeológico Individual da Camada ('alto'/'medio'/'baixo')",
        "Classe alvo por camada obtida aplicando as regras físicas/AHP sobre a verdade geológica simulada.",
        "Texto (3 classes)",
        "Variável Alvo y (Treino T6; nunca em X)",
        "Treina T6 directo (87,9%) e audita o modelo híbrido AHP (86,33%; erro grave 4,13%) em Teste_Camadas_2100.",
        "Permite ranquear individualmente qual das 5 camadas perfurar com filtro.",
    )
    E["y_Potencial"] = _meta(
        "Treino SEV — Alvo y (T2 Principal)",
        "Potencial Hidrogeológico Global da Sondagem ('alto'/'medio'/'baixo')",
        "Alvo principal T2 em treino_sev*.csv determinado sobre a melhor camada candidata da vertical pelas regras de SDT (<1000 mg/L), espessura (≥15 m / 6–15 m) e topo (<150 m).",
        "Texto (3 classes)",
        "Variável Alvo PRINCIPAL y (Treino T2; nunca em X)",
        "Treina T2 RF/XGB/SVM e a calibração isotónica operacional T2_potencial_v2cal_cal.joblib exibida no mapa da dashboard.",
        "Alvo central da decisão do projecto (prioridade de perfuração).",
    )
    E["y_Has_Aquifer"] = _meta(
        "Treino SEV — Alvo y (Porteiro T3)",
        "Indicador de Existência de Pelo Menos Uma Camada Aquífera na SEV",
        "Vale 1 se max(y_Is_Candidate) == 1 na sondagem e 0 se todas as camadas são estéreis ou excessivamente salgadas.",
        "Binário (0 ou 1)",
        "Variável Alvo y (Treino T3_clf_candidata)",
        "Governa a Etapa 1 do modelo Duas Etapas e também aparece como obs_Has_Aquifer em previsoes_sev_demo.csv.",
        "Impede estimar profundidade de aquífero inexistente.",
    )
    E["y_Best_Layer_Index"] = _meta(
        "Treino SEV — Alvo y (Auditoria)",
        "Índice da Melhor Camada Produtiva da Sondagem",
        "Camada (2 a 4; NaN se y_Has_Aquifer == 0) que maximizou peso_qualidade × espessura_m no simulador.",
        "Inteiro [2..4] / NaN",
        "Variável Alvo de Auditoria",
        "Documenta que estrato determinou o rótulo T2 da SEV (mostrando 72,7% na C3 no simulador v2).",
        "Explica fisicamente por que log10_rho_3 e h_3 lideram a importância global.",
    )
    E["y_Depth_To_Aquifer_Top_m"] = _meta(
        "Treino SEV — Alvo y (T3a)",
        "Profundidade Real Simulada até ao Topo do Aquífero Principal",
        "Profundidade (m) onde começa a melhor camada aquífera (NaN se sem aquífero).",
        "Metros (m) / NaN",
        "Variável Alvo y (Treino Regressão T3a)",
        "Treina os regressores T3a (Duas Etapas: MAE 3,13 m, 83,5% dentro de ±3 m).",
        "Determina a profundidade mínima de revestimento sanitário e início dos filtros do furo.",
    )
    E["y_Water_Quality_Best"] = _meta(
        "Treino SEV — Alvo y (Qualidade Global)",
        "Qualidade Química da Água na Melhor Camada da SEV",
        "Classe dominante da melhor camada produtiva ('doce', 'salobra' ou 'sem_aquifero').",
        "Texto (3 classes)",
        "Variável Alvo y (Auditoria Global)",
        "Comparada nas exportações e validação de pontos com pred_qualidade_agua.",
        "Define aptidão para abastecimento potável vs. usos agrícolas/salobros.",
    )
    E["y_Aquifer_Type"] = _meta(
        "Treino SEV — Alvo y (T5)",
        "Tipologia Hidrogeológica Estrutural do Sistema Aquífero (6 classes)",
        "Classifica o sistema como: 'livre', 'semiconfinado', 'confinado', 'calcario', 'salino_costeiro' ou 'sem_aquifero'.",
        "Texto (6 classes)",
        "Variável Alvo y (Treino T5)",
        "Treina T5 (XGBoost vencedor 81,0% teste v2; modelo v2cal usado na dashboard em Tipo_Aquifero).",
        "Orienta o método de perfuração (cimentação contra águas salobras superficiais vs furo livre).",
    )
    E["y_Depth_Water_Table_m"] = _meta(
        "Treino SEV — Alvo y (T3b)",
        "Profundidade do Nível Freático / Topo da Primeira Zona Saturada",
        "Profundidade (m) do primeiro horizonte saturado de água doce/salobra/calcário (NaN se seco/salino completo).",
        "Metros (m) / NaN",
        "Variável Alvo y (Treino Regressão T3b)",
        "Treina T3b_xgb (MAE 3,84 m; R² 0,7127) e alimenta Nivel_Freatico_m no painel.",
        "Nota crítica: em aquíferos confinados refere-se apenas ao topo da saturação e não à cota piezométrica artesiana.",
    )
    E["y_Depth_Aquifer_Base_m"] = _meta(
        "Treino SEV — Alvo y (Base / T3c)",
        "Profundidade da Base do Aquífero Principal",
        "Profundidade até ao fundo da melhor camada produtiva; a diferença (Base − Topo) define a espessura alvo T3c.",
        "Metros (m) / NaN",
        "Variável Alvo y (Treino T3c)",
        "Treina os estimadores de espessura/base úteis exibidos em Espessura_Aquifero_m e Base_Aquifero_m.",
        "Fixa até onde se deve aprofundar a câmara de bombagem do furo.",
    )
    E["y_Depth_Clay_Top_m"] = _meta(
        "Treino SEV — Alvo y (T3d)",
        "Profundidade até ao Topo da Primeira Camada Argilosa Significativa",
        "Profundidade (m) onde inicia a primeira camada de argila (NaN se o perfil não contém argila).",
        "Metros (m) / NaN",
        "Variável Alvo y (Treino Regressão T3d)",
        "Treina T3d_rf (MAE 4,93 m; R² 0,7832), alimentando Topo_Argila_m na dashboard.",
        "Ajuda o engenheiro de obra a antecipar zonas de colapso de parede ou selo impermeável natural.",
    )
    E["y_Depth_Substrate_Top_m"] = _meta(
        "Treino SEV — Alvo y (T3e)",
        "Profundidade até ao Topo do Substrato Basal (Camada 5)",
        "Profundidade (m) do limite geológico basal de interesse (NaN se não resolvido claramente na simulação).",
        "Metros (m) / NaN",
        "Variável Alvo y (Treino Regressão T3e)",
        "Treina T3e_xgb/rf (MAE ~14,6 m em grandes profundidades), alimentando Topo_Substrato_m.",
        "Estabelece a profundidade máxima económica de perfuração recomendada.",
    )

    # ── 6. SAÍDAS OPERACIONAIS DA DASHBOARD (resumo_sev.csv & previsoes_sev_demo.csv) ──
    for col, nom, defn, uni, pap, uso, imp in [
        ("rho_1", "Resistividade Verdadeira Linear C1", "10^(log10_rho_1) em Ohm-metro lineares (camada superficial).", "Ω·m", "Entrada Bruta Legível (Dashboard)", "Mostrada no perfil estratigráfico visual do Detalhe SEV e exportações resumo_sev.csv.", "Facilita leitura humana imediata (em vez de log10)."),
        ("rho_2", "Resistividade Verdadeira Linear C2", "10^(log10_rho_2) em Ohm-metro lineares (camada 2).", "Ω·m", "Entrada Bruta Legível (Dashboard)", "Idem no perfil 5 camadas da dashboard.", "Permite comparar directamente com faixas de litologia (ex.: doce ~30–60 Ω·m)."),
        ("rho_3", "Resistividade Verdadeira Linear C3", "10^(log10_rho_3) em Ohm-metro lineares (camada 3 — horizonte principal).", "Ω·m", "Entrada Bruta Legível (Dashboard)", "Destacada no Detalhe SEV porque a C3 concentra o maior peso preditivo em T2.", "Corresponde directamente à variável-chave log10_rho_3 em escala linear."),
        ("rho_4", "Resistividade Verdadeira Linear C4", "10^(log10_rho_4) em Ohm-metro lineares (camada 4).", "Ω·m", "Entrada Bruta Legível (Dashboard)", "Completa o perfil vertical na dashboard e exportações.", "Detecta argilas selantes ou horizontes profundos."),
        ("rho_5", "Resistividade Verdadeira Linear C5", "10^(log10_rho_5) em Ohm-metro lineares (substrato basal).", "Ω·m", "Entrada Bruta Legível (Dashboard)", "Mostrada como última barra/camada semi-infinita na dashboard.", "Sinaliza folhelho gipsífero (~10–30 Ω·m) vs água salgada basal (~1–2 Ω·m)."),
        ("topo_1", "Profundidade do Topo da Camada 1", "Sempre 0,0 m (superfície do terreno).", "Metros (m)", "Geometria Legível (Dashboard)", "Inicia o desenho da coluna vertical em Detalhe SEV.", "Referência zero da sondagem."),
        ("topo_2", "Profundidade do Topo da Camada 2", "Equivale a base_1 (h_1) [m].", "Metros (m)", "Geometria Legível (Dashboard)", "Define a cota de entrada da 2.ª camada no gráfico vertical.", "Marca a base da cobertura superficial."),
        ("topo_3", "Profundidade do Topo da Camada 3", "Equivale a base_2 (h_1 + h_2) [m].", "Metros (m)", "Geometria Legível (Dashboard)", "Mostrada no Detalhe SEV e nos exemplos de relatório.", "Indica quão rasa está a camada mais frequente de aquífero."),
        ("topo_4", "Profundidade do Topo da Camada 4", "Equivale a base_3 (m).", "Metros (m)", "Geometria Legível (Dashboard)", "Desenha o topo da 4.ª camada na interface.", "Ligada directamente à 3.ª variável-chave base_3."),
        ("topo_5", "Profundidade do Topo do Substrato (C5)", "Equivale a base_4 (soma das 4 espessuras finitas) [m].", "Metros (m)", "Geometria Legível (Dashboard)", "Define o início do semi-espaço basal no gráfico de camadas.", "Marca o limite inferior das camadas finitas."),
        ("Potencial", "Previsão T2 Operacional da SEV ('alto'/'medio'/'baixo')", "Classe com maior probabilidade calibrada devolvida por T2_potencial_v2cal_cal.joblib.", "Texto (3 classes)", "SAÍDA PRINCIPAL DA DASHBOARD", "Define a cor do ponto no mapa Leaflet (verde/âmbar/vermelho), os contadores KPI do topo, os filtros e os popups.", "Decisão síntese que orienta a triagem de pontos para perfuração."),
        ("pred_potencial", "Previsão T2 (nome interno em previsoes_sev_demo / pontos)", "Exactamente equivalente a Potencial em resumo_sev.csv.", "Texto (3 classes)", "SAÍDA ML EQUIVALENTE", "Armazenada nos ficheiros detalhados de previsão carregados pelo dashboard.", "Mantém rastreabilidade directa com o módulo src/prever_reais.py."),
        ("Confianca", "Confiança Calibrada da Previsão T2 (0 a 1)", "Valor max(prob_baixo, prob_medio, prob_alto) após calibração isotónica 5-fold (sinónimo de confianca_potencial).", "Probabilidade [0..1]", "Métrica de Fiabilidade (Dashboard)", "Exibida em percentagem nos KPIs e no Detalhe SEV; valores < 0,65 activam o alerta visual de incerteza N9.", "Evita tomar decisões de perfuração caras com base em probabilidades baixas (~35–55%)."),
        ("confianca_potencial", "Confiança Calibrada T2 (nome em previsoes_sev_demo / pontos)", "Idêntica a Confianca em resumo_sev.csv.", "Probabilidade [0..1]", "Métrica de Fiabilidade (Dashboard)", "Usada pelo gerador do resumo e módulo de incerteza.", "Permite comparar previsões estáveis vs duvidosas."),
        ("incerto_potencial", "Indicador Booleano de Baixa Confiança (previsoes_sev_demo)", "True quando Confianca < 0,65; False caso contrário (nome abreviado 'incerto' em previsoes_pontos.csv).", "Booleano (True/False)", "Sinalizador de Incerteza", "Alimenta estatísticas de incerteza operacional.", "Destaca limiares ambíguos Médio/Alto ou Médio/Baixo."),
        ("incerto", "Indicador Booleano de Baixa Confiança (previsoes_pontos.csv)", "Equivalente a Confianca < 0,65 na tabela de validação de pontos.", "Booleano", "Sinalizador de Incerteza", "Usado no separador Histórico/Pontos.", "Garante alerta rápido abaixo de 65%."),
        ("modelo_T2", "Nome do Ficheiro de Modelo T2 Aplicado (previsoes_sev_demo)", "Regista 'T2_potencial_v2cal_cal.joblib' como modelo produtor da previsão.", "Texto", "Rastreabilidade de Versão ML", "Mostra exactamente que artefacto serializado gerou os valores exibidos na dashboard.", "Auditoria de reprodutibilidade."),
        ("prob_baixo", "Probabilidade Calibrada de Potencial Baixo", "Saída probabilística isotónica da classe 'baixo' (T2).", "Probabilidade [0..1]", "SAÍDA PROBABILÍSTICA (Dashboard)", "Mostrada nas barras de distribuição de probabilidades do Detalhe SEV (a soma prob_baixo+prob_medio+prob_alto = 1,0).", "Mede o risco quantificado de o furo ser improdutivo/salgado."),
        ("prob_medio", "Probabilidade Calibrada de Potencial Médio", "Saída probabilística isotónica da classe 'medio' (T2).", "Probabilidade [0..1]", "SAÍDA PROBABILÍSTICA (Dashboard)", "Exibida nas barras de probabilidade do Detalhe SEV.", "Quantifica cenários marginais ou profundos (>150 m)."),
        ("prob_alto", "Probabilidade Calibrada de Potencial Alto", "Saída probabilística isotónica da classe 'alto' (T2).", "Probabilidade [0..1]", "SAÍDA PROBABILÍSTICA (Dashboard)", "Exibida nas barras do Detalhe SEV e usada para ranquear os melhores locais.", "Mede a força da evidência para furo produtivo doce."),
        ("AHP_Potencial_Ponto", "Classificação Híbrida AHP no Melhor Estrato da SEV", "Classe resultante do score S_AHP máximo entre as camadas da sondagem (src/potencial_ahp.py).", "Texto (3 classes)", "SAÍDA HÍBRIDA AHP (Dashboard)", "Mostrada no painel Detalhe SEV e exportações para confronto físico com T2 directo.", "Dá uma segunda opinião física multicritério que reduz erros graves (4,13%)."),
        ("AHP_Score_Max", "Pontuação Numérica AHP Máxima na Sondagem (0 a 1)", "Máximo de S_AHP entre as 5 camadas da SEV (registado em previsoes_sev_demo.csv).", "Índice contínuo [0,03..0,94]", "SAÍDA HÍBRIDA AHP", "Permite ordenar pontos dentro da mesma classe (ex.: Alto de 0,88 vs Alto de 0,66).", "Sensível à matriz de pesos (~22,5% em Dirichlet até validação local)."),
        ("AHP_Melhor_Camada", "Índice da Camada Escolhida como Melhor pelo AHP (1..5)", "Número da camada (1 a 5) com maior pontuação S_AHP na sondagem.", "Inteiro [1..5]", "SAÍDA HÍBRIDA AHP", "Indica qual a camada alvo sugerida pela grelha multicritério.", "Orienta o posicionamento dos ralos do furo em profundidade."),
        ("AHP_Modo", "Estado Oficial da Ponderação AHP ('PROVISORIO ...')", "Declara 'PROVISORIO (pesos iguais — sem matriz do autor)' enquanto não existir matriz comparada por hidrogeólogos angolanos.", "Texto", "AVISO CIENTÍFICO OBRIGATÓRIO", "Renderizado em banner/cartão no painel Detalhe SEV e separador AHP.", "Impede tomar pesos iguais 1/7 como ponderação hidrogeológica definitiva."),
        ("Transmissividade_min_m2_dia", "Transmissividade Hidráulica Estimada Mínima (T_min = K_min · b)", "Limite inferior da gama de transmissividade hidráulica indicativa baseada na litologia T1 prevista e espessura.", "m²/dia [0 .. 11,2]", "SAÍDA HIDRÁULICA INDICATIVA", "Exibida no Detalhe SEV e camada a camada como ordem de grandeza conservadora de capacidade do aquífero.", "Não substitui ensaio de bombagem real em furo."),
        ("Transmissividade_max_m2_dia", "Transmissividade Hidráulica Estimada Máxima (T_max = K_max · b)", "Limite superior da gama de transmissividade hidráulica indicativa.", "m²/dia [0 .. 11 150]", "SAÍDA HIDRÁULICA INDICATIVA", "Exibida em par com Transmissividade_min_m2_dia no painel.", "Traduz espessura + litologia em grandeza de engenharia hidráulica."),
        ("Tipo_Aquifero", "Arquitectura Estrutural Prevista T5 (Dashboard resumo_sev)", "Classe devolvida por T5_tipo_aquifero_v2cal.joblib ('livre', 'confinado', 'semiconfinado', 'calcario', 'salino_costeiro', 'sem_aquifero'; sinónimo de pred_tipo_aquifero).", "Texto (6 classes)", "SAÍDA T5 (Dashboard)", "Mostrada nos KPIs do Detalhe SEV e cartões do mapa para informar o desenho construtivo do furo.", "Distingue aquíferos abertos à recarga de aquíferos selados ou costeiros."),
        ("pred_tipo_aquifero", "Previsão T5 (nome interno em previsoes_sev_demo)", "Exactamente equivalente a Tipo_Aquifero em resumo_sev.csv.", "Texto (6 classes)", "SAÍDA ML T5", "Alimenta a montagem de resumo_sev.csv e métricas de avaliação.", "Mantém rastreabilidade entre previsão bruta e tabela resumo."),
        ("Confianca_Tipo", "Probabilidade Prevista da Classe T5 (0 a 1)", "Probabilidade atribuída à classe escolhida em Tipo_Aquifero (sinónimo de confianca_tipo).", "Probabilidade [0..1]", "Métrica de Fiabilidade T5", "Exibida ao lado de Tipo_Aquifero na dashboard.", "Quantifica certeza estrutural da arquitectura prevista."),
        ("confianca_tipo", "Probabilidade T5 (nome em previsoes_sev_demo)", "Idêntica a Confianca_Tipo.", "Probabilidade [0..1]", "Métrica de Fiabilidade T5", "Usada no resumo operacional.", "Sinaliza fronteiras entre semiconfinado e livre."),
        ("modelo_T5", "Ficheiro de Modelo T5 Aplicado (previsoes_sev_demo)", "Regista 'T5_tipo_aquifero_v2cal.joblib'.", "Texto", "Rastreabilidade de Versão ML", "Documenta o artefacto produtor de T5.", "Reprodutibilidade de auditoria."),
        ("Qualidade_Agua", "Potabilidade Indicativa Global Prevista ('doce'/'salobra'/'salgada')", "Derivada de T4 sobre a melhor camada produtiva ou dominante da SEV (sinónimo de pred_qualidade_agua).", "Texto (3 classes)", "SAÍDA INDICATIVA T4 (Dashboard)", "Exibida no Detalhe SEV e exportações acompanhada do aviso de que resistividade não mede química iónica directa.", "Alerta precoce contra risco de água salobra/salgada."),
        ("pred_qualidade_agua", "Potabilidade Indicativa T4 (previsoes_sev_demo)", "Equivalente a Qualidade_Agua em resumo_sev.csv.", "Texto (3 classes)", "SAÍDA INDICATIVA T4", "Ligada a nota_qualidade_agua.", "Auditoria de classe química estimada."),
        ("Pred_SDT_mg_L_indicativo", "Salinidade Indicativa Prevista T4 (mg/L)", "Valor contínuo estimado pelo regressor T4 para Sólidos Dissolvidos Totais (sinónimo de pred_SDT_mg_L_indicativo).", "mg/L [316 .. 29 370]", "SAÍDA INDICATIVA T4 (Dashboard)", "Mostrado no painel com ressalva explícita: é uma tradução empírica da resistividade invertida.", "Serve de indicador preliminar antes da colheita laboratorial."),
        ("pred_SDT_mg_L_indicativo", "Salinidade Indicativa T4 (previsoes_sev_demo)", "Idêntico a Pred_SDT_mg_L_indicativo.", "mg/L", "SAÍDA INDICATIVA T4", "Alimentado directamente por T4_rf.", "Base numérica da etiqueta de potabilidade."),
        ("nota_qualidade_agua", "Etiqueta de Ressalva sobre Previsão Química T4", "Texto 'Indicativo (T4 ML)' anexo em previsoes_sev_demo.csv.", "Texto", "Aviso Metodológico", "Reforça nos ficheiros exportados que T4 não substitui análise físico-química.", "Boas práticas científicas em hidrogeologia."),
        ("Topo_Aquifero_m", "Profundidade Prevista do Topo do Aquífero T3a (Dashboard)", "Estimativa em metros devolvida por T3a v2cal (sinónimo de pred_y_Depth_To_Aquifer_Top_m).", "Metros (m)", "SAÍDA T3a (Dashboard)", "Mostrada no resumo da SEV, perfil vertical e cálculo de intervalo sugerido do furo.", "Define onde termina a zona vadosa/selante e começa a captação."),
        ("Nivel_Freatico_m", "Profundidade Prevista do Nível Freático T3b (Dashboard)", "Estimativa (m) devolvida por T3b (sinónimo de pred_y_Depth_Water_Table_m).", "Metros (m)", "SAÍDA T3b (Dashboard)", "Traçada como linha de água no gráfico do Detalhe SEV (apenas topo da saturação).", "Ajuda a dimensionar profundidade da bomba submersível."),
        ("Espessura_Aquifero_m", "Espessura Útil Prevista do Aquífero T3c (Dashboard)", "Estimativa (m) do pacote aquífero útil (sinónimo de pred__espessura_aquifero).", "Metros (m)", "SAÍDA T3c (Dashboard)", "Mostrada nos cartões KPI do Detalhe SEV e usada para calcular Base_Aquifero_m.", "Impacta directamente os limiares 6 m / 15 m do potencial."),
        ("Base_Aquifero_m", "Profundidade Prevista da Base do Aquífero (Topo + Espessura)", "Soma operacional Topo_Aquifero_m + Espessura_Aquifero_m (sinónimo de pred_base_aquifero_m).", "Metros (m)", "SAÍDA T3 CALCULADA (Dashboard)", "Mostrada no painel de geometria recomendada da perfuração.", "Baliza a profundidade do filtro de captação."),
        ("Topo_Argila_m", "Profundidade Prevista do Topo da Argila T3d (Dashboard)", "Estimativa (m) da primeira barreira argilosa (sinónimo de pred_y_Depth_Clay_Top_m).", "Metros (m)", "SAÍDA T3d (Dashboard)", "Mostrada na tabela de profundidades previstas em Detalhe SEV.", "Alerta para horizontes impermeáveis ou instabilidade mecânica de furo."),
        ("Topo_Substrato_m", "Profundidade Prevista do Topo do Substrato Basal T3e (Dashboard)", "Estimativa (m) da base sedimentar/substrato (sinónimo de pred_y_Depth_Substrate_Top_m).", "Metros (m)", "SAÍDA T3e (Dashboard)", "Indica até onde prolongar o reconhecimento geológico no perfil.", "Define limite económico máximo de perfuração."),
        ("profundidade_furo_sugerida_m", "Sugestão Indicativa de Profundidade Final do Furo (Dashboard)", "Calculada em previsoes_sev_demo.csv quando há aquífero previsto útil (~Base + margem operacional, NaN quando sem indicação segura).", "Metros (m) / NaN", "RECOMENDAÇÃO OPERACIONAL", "Exibida no cartão de decisão técnica do separador Detalhe SEV.", "Tradução prática directa de T3a+T3c para orçamento preliminar de perfuração."),
        ("Dentro_do_dominio", "Indicador de Domínio Físico P95 (0 = fora, 1 = dentro)", "Comparação da distância euclidiana 4D em log10(ρa) face ao limiar LOO P95 do treino. NaN nas 300 SEVs v2 legadas e calculado (0/1) nas 120 calibradas e uploads reais.", "0, 1 ou NaN", "SEGURANÇA OUT-OF-DISTRIBUTION", "Se valer 0, força N9_estabilidade para 'Baixa (fora domínio)' no painel.", "Impede decisões confiantes em curvas atípicas ou inéditas."),
        ("distancia", "Distância Euclidiana 4D ao Treino (previsoes_sev_demo)", "Distância mínima no espaço interpolado log10(ρa) em AB/2 = [5, 20, 100, 300] m até ao vizinho mais próximo do conjunto de treino.", "Unid. log10(ρa)", "Métrica Numérica de Domínio", "Comparada contra 'limiar' para decidir Dentro_do_dominio (src/dominio.py).", "Quanto menor, mais parecida a curva é com os exemplos estudados."),
        ("limiar", "Limiar LOO P95 de Aceitação de Domínio (previsoes_sev_demo)", "Percentil 95 das distâncias Leave-One-Out do treino (0,2321/0,2178 conforme artefacto carregado).", "Unid. log10(ρa)", "Limiar de Referência", "Fronteira objectiva entre interpolação segura e extrapolação arriscada.", "Controla taxa de falso alarme a 5% dentro da distribuição conhecida."),
        ("vizinhos_30_cenarios", "Distribuição dos 30 Vizinhos Mais Próximos no Treino (previsoes_sev_demo)", "Lista dos 30 perfis de treino mais próximos da curva analisada agrupados por cenário geológico (ex.: cunha_salina:23; aquifero_superficial:3...).", "Texto contabilizado", "Explicabilidade por Analogia", "Exibida em Detalhe SEV (quando disponível) para mostrar que geologias reais mais se assemelham à curva.", "Explica o contexto geológico por detrás da previsão."),
        ("N9_estabilidade", "Semáforo de Estabilidade Multi-Modelo N9 (Dashboard)", "Classificação final de fiabilidade combinando consenso T2 + Confiança ≥ 0,65 + Domínio: 'Alta' (3/3 e ≥0,65), 'Moderada' (≥2/3 ou <0,65), 'Baixa (incerta)' ou 'Baixa (fora domínio)'.", "Texto (4 níveis)", "SELO DE FIABILIDADE PRINCIPAL", "Badge destacado no Detalhe SEV e filtros de confiança.", "Resume num só olhar se a previsão é estável ou exige confirmação."),
        ("N9_consenso_T2", "Razão de Acordo Entre os 3 Modelos RF + XGB + SVM em T2", "Fraccão textual '3/3', '2/3' ou '1/3' contando quantos dos três algoritmos de famílias diferentes previram a mesma classe T2.", "Fraccão ('3/3','2/3','1/3')", "Métrica de Consenso (Dashboard)", "Mostrada no cartão N9 do Detalhe SEV (substitui números simples garantindo diversidade RF/XGB/SVM).", "Detecta instantaneamente casos fronteiriços onde árvores e kernel RBF discordam."),
    ]:
        E[col] = _meta("Dashboard & Previsões", nom, defn, uni, pap, uso, imp)

    # Nomes internos sinónimos pred_y_* e intervalos quantílicos IC_min / IC_max
    for col, base_lab, pap, imp in [
        ("pred_y_Depth_To_Aquifer_Top_m", "Previsão Pontual T3a — Topo do Aquífero", "SAÍDA T3a", "Base para Topo_Aquifero_m e intervalo IC."),
        ("pred_y_Depth_To_Aquifer_Top_m_ic_min", "Limite Inferior Quantílico Q10 do Topo do Aquífero", "Incerteza CV T3a", "Mostra cenário mais raso plausível (banda Q10–Q90 em CV)."),
        ("pred_y_Depth_To_Aquifer_Top_m_ic_max", "Limite Superior Quantílico Q90 do Topo do Aquífero", "Incerteza CV T3a", "Mostra cenário mais profundo plausível no painel Detalhe SEV."),
        ("pred_y_Depth_Water_Table_m", "Previsão Pontual T3b — Nível Freático", "SAÍDA T3b", "Base para Nivel_Freatico_m."),
        ("pred_y_Depth_Water_Table_m_ic_min", "Limite Inferior Quantílico Q10 do Nível Freático", "Incerteza CV T3b", "Banda mínima esperada do nível de água."),
        ("pred_y_Depth_Water_Table_m_ic_max", "Limite Superior Quantílico Q90 do Nível Freático", "Incerteza CV T3b", "Banda máxima esperada do nível de água."),
        ("pred__espessura_aquifero", "Previsão Pontual T3c — Espessura Útil do Aquífero", "SAÍDA T3c", "Base para Espessura_Aquifero_m e Base_Aquifero_m."),
        ("pred__espessura_aquifero_ic_min", "Limite Inferior Quantílico Q10 da Espessura Útil", "Incerteza CV T3c", "Avalia pior caso de espessura reduzida."),
        ("pred__espessura_aquifero_ic_max", "Limite Superior Quantílico Q90 da Espessura Útil", "Incerteza CV T3c", "Avalia cenário mais espesso plausível."),
        ("pred_y_Depth_Clay_Top_m", "Previsão Pontual T3d — Topo da Argila", "SAÍDA T3d", "Base para Topo_Argila_m."),
        ("pred_y_Depth_Clay_Top_m_ic_min", "Limite Inferior Quantílico Q10 do Topo da Argila", "Incerteza CV T3d", "Margem rasante da primeira argila."),
        ("pred_y_Depth_Clay_Top_m_ic_max", "Limite Superior Quantílico Q90 do Topo da Argila", "Incerteza CV T3d", "Margem inferior da primeira argila."),
        ("pred_y_Depth_Substrate_Top_m", "Previsão Pontual T3e — Topo do Substrato", "SAÍDA T3e", "Base para Topo_Substrato_m."),
        ("pred_y_Depth_Substrate_Top_m_ic_min", "Limite Inferior Quantílico Q10 do Topo do Substrato", "Incerteza CV T3e", "Margem superior do substrato basal."),
        ("pred_y_Depth_Substrate_Top_m_ic_max", "Limite Superior Quantílico Q90 do Topo do Substrato", "Incerteza CV T3e", "Margem profunda do substrato basal."),
        ("pred_base_aquifero_m", "Previsão Calculada da Base do Aquífero (Topo + Espessura)", "SAÍDA T3 CALCULADA", "Base para Base_Aquifero_m."),
    ]:
        E[col] = _meta(
            "Dashboard — Regressões & Incerteza (IC)",
            base_lab,
            f"Coluna interna de previsoes_sev_demo.csv para {base_lab.lower()} obtida dos modelos v2cal / quantis residuais de validação cruzada.",
            "Metros (m)",
            pap,
            "Alimentam os intervalos ± (IC Q10–Q90) exibidos na aba Detalhe SEV ao utilizador.",
            imp,
        )

    # ── 7. COLUNAS DE VERDADE OBSERVADA NO SIMULADOR (Dashboard Teste Demo) ──
    for col, nom, orig_y, uni in [
        ("Potencial_Observado", "Potencial Real do Simulador (Dashboard resumo_sev)", "y_Potencial", "Texto (3 classes)"),
        ("obs_potencial", "Potencial Real do Simulador (previsoes_sev_demo)", "y_Potencial", "Texto (3 classes)"),
        ("real_potencial", "Potencial Real do Simulador (previsoes_pontos / validacao_furos)", "y_Potencial", "Texto (3 classes)"),
        ("Tipo_Aquifero_Observado", "Tipo de Aquífero Real do Simulador (resumo_sev)", "y_Aquifer_Type", "Texto (6 classes)"),
        ("obs_tipo_aquifero", "Tipo de Aquífero Real do Simulador (previsoes_sev_demo)", "y_Aquifer_Type", "Texto (6 classes)"),
        ("Qualidade_Agua_Observada", "Qualidade da Água Real do Simulador (resumo_sev)", "y_Water_Quality_Best", "Texto (3 classes)"),
        ("obs_qualidade_agua", "Qualidade da Água Real do Simulador (previsoes_sev_demo)", "y_Water_Quality_Best", "Texto (3 classes)"),
        ("Topo_Aquifero_Obs_m", "Topo do Aquífero Real do Simulador (resumo_sev)", "y_Depth_To_Aquifer_Top_m", "Metros (m) / NaN"),
        ("obs_Topo_Aquifero_m", "Topo do Aquífero Real do Simulador (previsoes_sev_demo)", "y_Depth_To_Aquifer_Top_m", "Metros (m) / NaN"),
        ("Nivel_Freatico_Obs_m", "Nível Freático Real do Simulador (resumo_sev)", "y_Depth_Water_Table_m", "Metros (m) / NaN"),
        ("obs_Nivel_Freatico_m", "Nível Freático Real do Simulador (previsoes_sev_demo)", "y_Depth_Water_Table_m", "Metros (m) / NaN"),
        ("Espessura_Aquifero_Obs_m", "Espessura Útil Real do Simulador (resumo_sev)", "y_Depth_Aquifer_Base − Top", "Metros (m) / NaN"),
        ("obs_Espessura_Aquifero_m", "Espessura Útil Real do Simulador (previsoes_sev_demo)", "y_Depth_Aquifer_Base − Top", "Metros (m) / NaN"),
        ("Base_Aquifero_Obs_m", "Base do Aquífero Real do Simulador (resumo_sev)", "y_Depth_Aquifer_Base_m", "Metros (m) / NaN"),
        ("obs_Base_Aquifero_m", "Base do Aquífero Real do Simulador (previsoes_sev_demo)", "y_Depth_Aquifer_Base_m", "Metros (m) / NaN"),
        ("Topo_Argila_Obs_m", "Topo da Argila Real do Simulador (resumo_sev)", "y_Depth_Clay_Top_m", "Metros (m) / NaN"),
        ("obs_Topo_Argila_m", "Topo da Argila Real do Simulador (previsoes_sev_demo)", "y_Depth_Clay_Top_m", "Metros (m) / NaN"),
        ("Topo_Substrato_Obs_m", "Topo do Substrato Real do Simulador (resumo_sev)", "y_Depth_Substrate_Top_m", "Metros (m) / NaN"),
        ("obs_Topo_Substrato_m", "Topo do Substrato Real do Simulador (previsoes_sev_demo)", "y_Depth_Substrate_Top_m", "Metros (m) / NaN"),
        ("obs_Has_Aquifer", "Existência Real de Aquífero no Simulador (previsoes_sev_demo)", "y_Has_Aquifer", "0 ou 1"),
        ("obs_Best_Layer_Index", "Índice da Melhor Camada Real do Simulador (previsoes_sev_demo)", "y_Best_Layer_Index", "Inteiro [2..4] / NaN"),
        ("Acerto_Potencial", "Indicador de Acerto Exacto entre Previsto T2 e Observado", "Potencial == Observado", "Booleano (True/False)"),
        ("Acerto_Tipo_Aquifero", "Indicador de Acerto Exacto em Tipo de Aquífero T5", "Tipo == obs_tipo", "Booleano (True/False)"),
    ]:
        E[col] = _meta(
            "Dashboard — Verdade Simulada & Auditoria",
            nom,
            f"Valor de referência conhecido do simulador ({orig_y}) nas 420 SEVs cegas de teste. NUNCA utilizado como entrada dos modelos.",
            uni,
            "Verdade Simulada ('Classe observada' no painel)",
            "Exibida lado a lado no Detalhe SEV e popups do mapa para o avaliador comparar o previsto vs real no simulador (310/420 = 73,8% acerto em Potencial).",
            "Garante transparência absoluta sobre erros e acertos sem maquilhagem.",
        )

    # ── 8. CAMADAS DE PREVISÃO DEMO (previsoes_camadas_demo.csv — 25 cols) ───
    for col, nom, defn, uni, pap, uso, imp in [
        ("pred_T1_Layer_Class", "Litologia Prevista por Camada (T1 v2cal)", "Classe prevista para esta camada pelo classificador T1 calibrado.", "Texto (7 classes)", "SAÍDA T1 POR CAMADA (Dashboard Detalhe SEV)", "Mostrada para cada uma das 5 camadas na tabela do Detalhe SEV.", "Permite ler a coluna geológica estimada estrato a estrato."),
        ("conf_T1", "Confiança Calibrada da Previsão Litológica T1", "Maior probabilidade isotónica entre as 7 litologias naquela camada.", "Probabilidade [0..1]", "Fiabilidade T1", "Acompanha a classe prevista na tabela por camada do painel.", "Sinaliza dúvidas entre areia seca e calcário ou argila/salobra."),
        ("pred_SDT_T4_indicativo", "Salinidade SDT Prevista por Camada (T4 Indicativo)", "Concentração estimada de Sólidos Dissolvidos Totais nesta camada.", "mg/L", "SAÍDA T4 POR CAMADA", "Mostrada na tabela de camadas e usada na pontuação de qualidade AHP.", "Alimenta o indicador químico de cada estrato."),
        ("pred_agua_T4_indicativo", "Classe Química Prevista por Camada (T4 Indicativo)", "'doce', 'salobra', 'salgada' ou 'nao_aplicavel' conforme litologia/SDT previstos.", "Texto (4 categorias)", "SAÍDA T4 POR CAMADA", "Resume visualmente se aquela camada individual terá água doce ou salgada.", "Protege contra mistura de estratos doces com salgados durante perfuração."),
        ("pred_saturacao_T3b", "Indicador Binário de Saturação Prevista da Camada (T3b)", "Vale 1 se a camada prevista fica a ou abaixo do nível freático previsto; 0 acima.", "Binário (0 ou 1)", "Atributo Derivado (Dashboard/AHP)", "Mostra no Detalhe SEV se a camada está seca (vadosa) ou saturada.", "Impede classificar areias secas acima do freático como boas produtoras."),
        ("AHP_Score_Hibrido", "Pontuação Multicritério AHP desta Camada (0 a 1)", "S_AHP = Σ (1/7)·s_j calculado para esta camada (src/potencial_ahp.py).", "Índice [0,03..0,94]", "SAÍDA AHP POR CAMADA", "Ranqueia o valor hidrogeológico relativo das 5 camadas dentro do Detalhe SEV.", "Base numérica de AHP_Potencial_Camada."),
        ("AHP_Potencial_Camada", "Classe de Potencial AHP da Camada ('alto'/'medio'/'baixo')", "Conversão de AHP_Score_Hibrido pelos limiares <0,40 / 0,40–0,65 / ≥0,65.", "Texto (3 classes)", "SAÍDA AHP POR CAMADA", "Mostrada lado a lado com y_Potencial_Camada na tabela de camadas.", "Atinge 86,33% de exactidão global no teste T6."),
        ("True_Resistivity_Ohm_m", "Resistividade Verdadeira Linear Invertida da Camada", "Valor linear ρ_i = 10^(log10_Resistivity) em Ohm-metro.", "Ω·m [0,5 .. 3 000]", "Entrada Físico-Legível (Camadas Demo)", "Exibida em texto/gráficos do perfil vertical na dashboard.", "Unidade física directa que geofísicos interpretam em campo."),
        ("Layer_Bottom_Depth_m", "Profundidade da Base da Camada (Topo + Espessura)", "Cota inferior em metros desde a superfície (NaN na Camada 5 semi-infinita).", "Metros (m) / NaN", "Geometria da Camada (Detalhe SEV)", "Fecha os rectângulos do gráfico vertical de estratos na dashboard.", "Define a extensão útil de cada camada."),
        ("Acerto_Camada", "Acerto Litológico T1 na Camada (pred_T1 == y_Layer_Class)", "Booleano que indica se o modelo T1 acertou exactamente a litologia simulada daquela camada.", "Booleano", "Auditoria por Camada (Dashboard Demo)", "Permite auditar instantaneamente onde a inteligência artificial acertou ou errou nas 5 camadas.", "Regista taxa de acerto por estrato (ex.: 5/5 em SIM0030 vs falha de inversão em CAL0011)."),
    ]:
        E[col] = _meta("Dashboard — Camadas (previsoes_camadas_demo)", nom, defn, uni, pap, uso, imp)

    # ── 9. FICHEIROS AUXILIARES (sevs_demo, previsoes_pontos, curvas) ────────
    E["SEV_no_teste"] = _meta(
        "Auditoria Pontos (previsoes_pontos.csv)",
        "Indicador de Pertença ao Conjunto de Teste Cego 20%",
        "Vale 1 para as 300 SEVs de teste v2 e 0 para as 1 200 SEVs de treino em resultados/previsoes_pontos.csv.",
        "Binário (0 ou 1)",
        "Filtro Anti-Overfitting",
        "Evita misturar métricas optimistas do treino com previsões fora da amostra.",
        "Controlo estrito de validação.",
    )
    E["AB_2_m"] = _meta(
        "Curvas Geofísicas (sev_curvas / calibrado_curvas / campo)",
        "Semidistância entre Eléctrodos de Corrente A e B (AB/2)",
        "Metade da distância total entre os dois eléctrodos exteriores de injecção de corrente no dispositivo Schlumberger (1,5 a 875 m).",
        "Metros (m)",
        "Eixo X das Curvas SEV (Gráficos & Inversão 1D)",
        "Traça o eixo horizontal logarítmico das curvas na dashboard e governa a profundidade sondada.",
        "Sem AB/2 crescente o ensaio não sondaria camadas profundas.",
    )
    E["MN_2_m"] = _meta(
        "Curvas Geofísicas (sev_curvas / calibrado_curvas / campo)",
        "Semidistância entre Eléctrodos de Potencial M e N (MN/2)",
        "Metade do espaçamento entre os eléctrodos internos que medem tensão ΔV (0,5 a 75 m). Necessário para o factor geométrico exacto K e saltos de embreagem MN.",
        "Metros (m)",
        "Parâmetro Físico do Arranjo Schlumberger",
        "Utilizada pela modelagem directa finita em src/ler_sev_reais.py (Hankel via empymod).",
        "Impede distorções de inversão quando MN/2 muda durante a abertura dos cabos.",
    )
    E["Apparent_Resistivity_Ohm_m"] = _meta(
        "Curvas Geofísicas (sev_curvas / calibrado_curvas / campo)",
        "Resistividade Aparente Medida / Simulada (ρa)",
        "Calculada por ρa = K · (ΔV / I). Medida mista ponderada das camadas atravessadas pelas linhas de corrente até à profundidade correspondente a AB/2.",
        "Ω·m",
        "Medida Bruta Principal da Curva (Gráfico + Entrada Inversão 1D)",
        "Plottada no gráfico ρa vs AB/2 do Detalhe SEV; alimenta a inversão 1D e o cálculo da distância de domínio (4 aberturas [5,20,100,300]).",
        "É o dado eléctrico primário colhido no terreno antes de qualquer modelo.",
    )
    E["Estimated_Depth_m"] = _meta(
        "Curvas Geofísicas (sev_curvas / calibrado_curvas / campo)",
        "Profundidade Indicativa Empírica (0,4 × AB/2)",
        "Estimativa prática rápida baseada na regra empírica de ~40% da semidistância AB/2 (apenas orientativa).",
        "Metros (m)",
        "Referência Visual Rápida",
        "Permite ao técnico ter noção imediata da ordem de grandeza de profundidade ao olhar para a tabela da curva.",
        "Auxílio de leitura humana; a profundidade real vem apenas da inversão 1D.",
    )
    E["QC"] = _meta(
        "Curvas Geofísicas (calibrado_curvas / campo)",
        "Etiqueta do Controlo Automático de Qualidade ('ok' vs exclusões)",
        "Marca pontos aprovados ('ok') vs excluídos por outlier (|Δlog10 ρa| > 0,45), desvio > 100 ou V/I ≤ 0.",
        "Texto",
        "Auditoria de Limpeza de Dados",
        "Só pontos com QC == 'ok' entram na inversão 1D; outliers são graficados separadamente nos perfis diagnósticos.",
        "Garante que maus contactos eléctricos não corrompem as camadas invertidas.",
    )
    return E


def gerar_catalogo_completo_dataframe() -> pd.DataFrame:
    """Inspecciona os CSVs reais de `data/treino/` e `resultados/` usados pela dashboard
    e constrói um DataFrame exaustivo explicando TODAS as colunas (1 linha por coluna e contexto).
    """
    esp = _especificacao_colunas()
    imp_df = (
        pd.read_csv(C.DIR_RESULTADOS / "importancia_variaveis.csv")
        if (C.DIR_RESULTADOS / "importancia_variaveis.csv").exists()
        else pd.DataFrame()
    )

    def _imp_val(tarefa: str, modelo: str, var: str) -> float | float:
        if imp_df.empty:
            return np.nan
        s = imp_df[(imp_df["tarefa"] == tarefa) & (imp_df["modelo"] == modelo) & (imp_df["variavel"] == var)]
        return round(float(s["importancia"].iloc[0]), 4) if not s.empty else np.nan

    fontes_csv: list[tuple[str, str, Path]] = [
        ("Treino — Camadas (23–24 col.)", "data/treino/treino_camadas.csv & treino_camadas_calibrado.csv", C.TREINO_CAMADAS_CALIBRADO),
        ("Treino — Camadas v2", "data/treino/treino_camadas.csv", C.TREINO_CAMADAS),
        ("Treino — Sondagens SEV (46–47 col.)", "data/treino/treino_sev.csv & treino_sev_calibrado.csv", C.TREINO_SEV_CALIBRADO),
        ("Treino — Sondagens SEV v2", "data/treino/treino_sev.csv", C.TREINO_SEV),
        ("Dashboard — Tabela Mestre (59 col.)", "resultados/resumo_sev.csv", C.RESUMO_SEV),
        ("Dashboard — Previsões & IC (62 col.)", "resultados/previsoes_sev_demo.csv", C.DIR_RESULTADOS / "previsoes_sev_demo.csv"),
        ("Dashboard — Camadas Detalhe (25 col.)", "resultados/previsoes_camadas_demo.csv", C.PREVISOES_CAMADAS_DEMO),
        ("Dashboard — Filtro Demo (2 col.)", "resultados/sevs_demo.csv", C.DIR_RESULTADOS / "sevs_demo.csv"),
        ("Dashboard — Pontos v2 (9 col.)", "resultados/previsoes_pontos.csv", C.DIR_RESULTADOS / "previsoes_pontos.csv"),
        ("Curvas & GPS Auxiliares", "data/_fonte_simulacao/calibrado_curvas.csv & gps_ficticio.csv", C.ROOT / "data" / "_fonte_simulacao" / "calibrado_curvas.csv"),
        ("GPS Sintético Mapa", "data/_fonte_simulacao/gps_ficticio.csv", C.ROOT / "data" / "_fonte_simulacao" / "gps_ficticio.csv"),
    ]

    dfs_cache: dict[str, pd.DataFrame] = {}
    col_to_files: dict[str, list[str]] = {}
    col_example: dict[str, str] = {}
    ordered_cols: list[tuple[str, str]] = []
    seen_cols: set[str] = set()

    for orig_cat, f_label, f_path in fontes_csv:
        if not f_path.exists():
            continue
        df = pd.read_csv(f_path, low_memory=False)
        dfs_cache[f_label] = df
        fname_short = f_path.name
        for c in df.columns:
            col_to_files.setdefault(c, [])
            if fname_short not in col_to_files[c]:
                col_to_files[c].append(fname_short)
            if c not in col_example:
                non = df[c].dropna()
                if len(non):
                    v0 = non.iloc[0]
                    s0 = f"{v0:.4f}" if isinstance(v0, float) else str(v0)
                    if len(s0) > 65:
                        s0 = s0[:62] + "..."
                    col_example[c] = s0
                else:
                    col_example[c] = "NaN (preenchido apenas quando aplicável em campo)"
            if c not in seen_cols:
                seen_cols.add(c)
                ordered_cols.append((orig_cat, c))

    # Garantir cobertura absoluta de 100% das colunas encontradas nos CSVs
    faltam = [c for _, c in ordered_cols if c not in esp]
    assert not faltam, f"Colunas sem definição em src/dicionario_colunas.py: {faltam}"

    rows = []
    for idx, (orig_cat, col) in enumerate(ordered_cols, 1):
        m = esp[col]
        # Procurar Gini/Permutação em T1 ou T2 conforme o nível da variável
        if col in set(pd.read_csv(C.TREINO_CAMADAS, nrows=1).columns):
            g_val = _imp_val("T1", "RF_gini", col)
            p_val = _imp_val("T1", "RF_ctx0_perm", col)
        else:
            g_val = _imp_val("T2", "RF_gini", col)
            p_val = _imp_val("T2", "RF_ctx0_perm", col)
        if np.isnan(g_val):
            g_val = _imp_val("T2", "RF_gini", col)
        if np.isnan(p_val):
            p_val = _imp_val("T2", "RF_ctx0_perm", col)

        rows.append({
            "Ordem": idx,
            "Origem_Principal": m["grupo"],
            "Coluna_Exacta": col,
            "Nomenclatura_e_Significado": m["nomenclatura"],
            "Ficheiros_Onde_Aparece": ", ".join(col_to_files[col]),
            "Definicao_Tecnica_e_Formula": m["definicao"],
            "Unidade_Formato": m["unidade"],
            "Papel_no_Projecto": m["papel"],
            "Como_Modelo_ou_Dashboard_Usa": m["uso_modelo_painel"],
            "Importancia_Gini_Treino": g_val,
            "Importancia_Permutacao_Teste": p_val,
            "Importancia_para_Resultado_Final": m["importancia"],
            "Exemplo_Valor_Real": col_example.get(col, ""),
        })
    return pd.DataFrame(rows)
