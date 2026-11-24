# Área Geológica — Cabo Ledo

> Este documento contém **apenas** informação fornecida pelo autor.
> Não se inventam nomes de formações geológicas, idades ou contactos.

## Localização

- **Nome:** Cabo Ledo
- **País:** Angola
- **Contexto:** Faixa costeira a sul de Luanda

## Geologia (a completar pelo autor)

> [!IMPORTANT]
> As secções seguintes ficam **em branco** até o autor fornecer:
> - Mapa geológico da zona
> - Nomes e idades das formações aflorantes
> - Descrição litológica (tipos de rocha, espessuras, contactos)
> - Estrutura tectónica (falhas, dobramentos)
> - Referências bibliográficas

### Formações

| Formação | Idade | Litologia | Espessura (m) | Referência |
|----------|-------|-----------|---------------|------------|
| *(a preencher)* | | | | |

### Hidrogeologia

| Unidade | Tipo de aquífero | Produtividade | Referência |
|---------|-----------------|---------------|------------|
| *(a preencher)* | | | |

## Dados disponíveis no projecto

- **SEVs de campo:** SEV01, SEV02, SEV04 (SuperSting R8-IP). SEV3 incompleta.
- **Furos:** Nenhum dado de furo real fornecido (`furos_reais_TEMPLATE.csv` vazio).
- **GPS:** Pendente (`sev_reais_gps_TEMPLATE.csv` com `Origem_GPS = pendente`).
- **Mapa geológico:** Não fornecido (`geologia.geojson` não existe).
- **Linha de costa / lagoa:** Não fornecidos (`costa.geojson`, `lagoa.geojson` não existem).

## Simulação vs. Realidade

O simulador (semente 42) usa **9 cenários geológicos** com intervalos de resistividade
e profundidade calibrados pela literatura genérica (Archie, Telford et al.).
Os intervalos do simulador estão em `data/_fonte_simulacao/parametros_simulacao.json`.

> [!WARNING]
> Se os dados reais sugerirem intervalos fora do domínio simulado,
> propor alterações num documento separado para aprovação do autor.
> **Não alterar `parametros_simulacao.json` sem aprovação.**

A verificação de domínio (secção A5) é a protecção principal:
o dashboard avisa sempre que um perfil de SEV real está fora do domínio
do conjunto de treino simulado.

---

*Ficheiro criado em v3. Actualizar quando o autor fornecer dados geológicos.*
