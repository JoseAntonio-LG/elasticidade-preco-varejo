# Sensibilidade do varejo brasileiro — elasticidade-preço por categoria

Estimativa de elasticidade-preço da demanda por categoria do varejo brasileiro,
com tradução para a decisão de **MDR** (Merchant Discount Rate) via
*pass-through*. Três camadas: **(1)** econometria, **(2)** classificador de
lojista via LLM, **(3)** retreino mensal automático com alerta de drift.

## Tradução [empresa] (pass-through → MDR)

O gráfico abaixo mede **elasticidade-preço da demanda do consumidor final** por
categoria, não a reação direta do lojista a MDR. MDR entra na leitura via
**pass-through**: quanto mais elástica a demanda da categoria, menor o repasse
viável do custo do lojista ao preço de prateleira e, portanto, menor a margem
para Pricing reajustar MDR sem corroer volume.

![Elasticidade-preço da demanda por categoria](outputs/elasticidade_por_categoria.png)

A classificação aplica esse raciocínio aos thresholds (especificação com
tendência + sazonalidade):

| Classificação | Critério | Leitura para MDR (via pass-through) |
|---|---|---|
| **tolerante** | `\|β\| < 0,5` | Demanda pouco elástica permite pass-through quase integral — lojista repassa aumento de MDR ao preço com pouca perda de volume; espaço para Pricing avaliar reajuste. |
| **neutra** | `0,5 ≤ \|β\| ≤ 1,5` | Elasticidade intermediária implica pass-through parcial — sem sinal claro a favor ou contra reajuste de MDR; manter taxa atual e monitorar. |
| **resistente** | `\|β\| > 1,5` | Demanda muito elástica restringe o pass-through — repasse de MDR ao preço derruba volume rapidamente; recomendação para Pricing manter ou recuar. |

A classificação alimenta diretamente a recomendação por lojista produzida
pela Camada 2 (`classificador/recomendacoes.csv`).

## Camada 1 — Econometria

`analise/elasticidade_varejo.ipynb` ajusta, para cada uma das seis categorias
da PMC ampliada, uma regressão OLS log-log:

```
ln(volume_t) = α + β · ln(preço_relativo_t) + γ · tendência_t + δ_m · dummies_mensais + ε_t
```

com três especificações lado a lado por categoria — baseline · com tendência ·
com tendência + sazonalidade — para evidenciar estabilidade do β. A
inferência reportada (EP e IC 95%) vem da especificação completa.

**Fontes**: PMC IBGE (SIDRA tabela 8883, base 2022=100) para volume real;
IPCA IBGE (SIDRA tabela 7060) para preço relativo da categoria contra a
cesta agregada. Janela: jan/2020 em diante (piso da tabela 7060).

**Saída**: `classificador/elasticidades.json`, validada contra
`contracts/elasticidades.schema.json`.

## Camada 2 — Classificador + Recomendação de MDR

`classificador/classificador.py` recebe um CSV de lojistas (nome fictício),
chama **Claude Haiku 4.5** com *forced tool use* (`classify_merchant`,
schema em `contracts/classifier_tool.schema.json`, `temperature=0`) e
devolve, para cada lojista, a categoria inferida, a confiança subjetiva
e a recomendação de MDR derivada do β da categoria via Tradução [empresa].
Saída em `classificador/recomendacoes.csv` (separador `;`, decimal `,`).

**Acurácia do classificador: 100% em amostra manual de 10 lojistas**
ground-truthados contra o mapping PMC/IPCA do `research.md` (D4); o
único caso de baixa confiança (`Perfumaria Aroma Bonito`, 0,30 → `outro`)
está correto, pois o subgrupo IPCA 61 cobre produtos farmacêuticos e
óticos, não perfumaria pura.

## Custo da camada de IA

Estimativa com tarifa pública de **Claude Haiku 4.5** (entrada
US$ 1,00 / 1M tokens; saída US$ 5,00 / 1M tokens) e câmbio de
referência R$ 5,00 / US$:

| Item | Custo |
|---|---|
| Batch do classificador (50 lojistas × ~600 tokens E/S) | ≈ **R$ 0,05** |
| Chamada `explain_drift` por categoria com drift | ≈ **R$ 0,01** |
| Recorrente mensal (1 batch + ~1 chamada de drift) | ≈ **R$ 0,06 /mês** |

Ordem de grandeza compatível com o uso operacional do retreino mensal —
sem custo material para a Camada 3 (Principle II do constitution: toda
chamada de LLM é *forced tool use* e tem custo previsto e auditado).

## Camada 3 — Retreino sob demanda + alerta de drift

`.github/workflows/retreina.yml` re-executa as Camadas 1 e 2 e dispara o
orquestrador `scripts/run_drift_pipeline.py`, que compara o β atual ao
do snapshot anterior em `historico.json`. Quando `|Δβ / β_prev| > 15%`
em alguma categoria, faz uma chamada `explain_drift` ao Haiku 4.5
(forced tool use, schema em `contracts/drift_hypothesis_tool.schema.json`)
e abre uma issue rotulada `drift` com hipótese estruturada, fatores
considerados e confiança qualitativa — output sempre estruturado, nunca
texto livre.

**Cadência**: o workflow está configurado com `workflow_dispatch` apenas
— gatilho manual via aba *Actions*. O `cron` mensal (`0 9 1 * *`) está
implementado e documentado no próprio yaml, mas mantido comentado para
não consumir crédito Anthropic em um artefato pessoal de estudo.
Reativar é descomentar duas linhas.

### Execução de referência (CI run em 2026-05-25)

Dispatch manual do workflow em runner `ubuntu-latest` ([run #26404596601](https://github.com/JoseAntonio-LG/elasticidade-preco-varejo/actions/runs/26404596601)):

| Etapa | Wall-clock |
|---|---:|
| `pip install` (`requirements.txt` pinado) | 29 s |
| **Camada 1** — `papermill` do notebook (PMC + IPCA via SIDRA, OLS log-log nas 6 categorias) | 86 s |
| **Camada 2** — 40 chamadas Haiku 4.5 (`classify_merchant`, forced tool use) | 55 s |
| **Camada 3** — drift detection + append snapshot | 1 s |
| **Total** | **2 min 58 s** |

Issues de drift abertas: **0** (a segunda execução contra a mesma janela
de dados não produz drift contra o snapshot da primeira, conforme
esperado pela escolha do threshold de 15 p.p.). Custo Haiku: dentro da
ordem de grandeza estimada em "Custo da camada de IA" acima.

## Como reproduzir

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
papermill analise/elasticidade_varejo.ipynb analise/_executed.ipynb
```

Wall-clock observado: **~15 s** em máquina local (≪ SC-001 de 2 minutos).

### Reprodução local do retreino (Camada 3)

Se o GitHub Action estiver indisponível, o ciclo mensal completo roda
localmente em três comandos:

```powershell
papermill analise/elasticidade_varejo.ipynb analise/_executed.ipynb
python classificador/classificador.py
python -m scripts.run_drift_pipeline
```

Para inspecionar drifts sem efeitos colaterais (sem abrir issue, sem
appendar snapshot), use diretamente o detector puro:

```powershell
python -m scripts.compare_drift
```

## Limitações declaradas

- A PMC mede volume de vendas do varejo amplo, **não** transações com cartão.
  É usada como proxy aceitável para a elasticidade-preço da demanda do
  consumidor final. Essa elasticidade não é idêntica à sensibilidade do
  lojista a aumento de MDR, mas é o limite superior do pass-through possível
  — e é nessa qualidade, como insumo de pass-through e não como medida direta
  de reação a MDR, que ela é traduzida em recomendação acima.
- Janela limitada a jan/2020 em diante pela cobertura da IPCA 7060. Estender
  para 2012 exigiria concatenar com a tabela 1419 (encerrada em dez/2019);
  fora de escopo neste artefato.
