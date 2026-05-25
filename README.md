# Sensibilidade do varejo brasileiro — elasticidade-preço por categoria

Estimativa econométrica de **elasticidade-preço da demanda** por categoria
do varejo brasileiro (PMC × IPCA do IBGE), traduzida em
**recomendação operacional de MDR** (Merchant Discount Rate) por lojista
via pass-through. Três camadas: econometria → classificador LLM →
retreino automatizado com alerta de drift estruturado. Tudo executável
em **menos de 3 minutos** em CI.

## Arquitetura — três camadas

```
Camada 1 — ANÁLISE (econometria)
  PMC IBGE (SIDRA 8883) + IPCA IBGE (SIDRA 7060)
  → OLS log-log com tendência + sazonalidade mensal (statsmodels)
  → β por categoria com EP e IC 95% — saída em classificador/elasticidades.json

Camada 2 — IA (decisão operacional)
  nome do lojista (classificador/lojistas_amostra.csv)
  → Claude Haiku 4.5 com forced tool use (classify_merchant, temperature=0)
  → categoria inferida × β → recomendação de MDR
  Saída em classificador/recomendacoes.csv (sep ;, decimal ,)

Camada 3 — AUTOMAÇÃO (MLOps)
  GitHub Action (workflow_dispatch) → re-roda Camadas 1 e 2
  → compara β atual vs. snapshot anterior em historico.json
  → se |Δβ / β_prev| > 15%, abre issue rotulada drift com hipótese
    estruturada via Haiku 4.5 (forced tool use, schema em contracts/)
```

Camada 1 é inegociável (estatística aplicada com inferência reportada);
Camadas 2 e 3 são cuttable nessa ordem se o cronograma apertar.

## Resultado — elasticidade-preço por categoria

![Elasticidade-preço da demanda por categoria](outputs/elasticidade_por_categoria.png)

## Tradução [empresa] (pass-through → MDR)

O gráfico mede elasticidade-preço da demanda do **consumidor final**, não
a reação direta do lojista a MDR. MDR entra na leitura via **pass-through**:
quanto mais elástica a demanda da categoria, menor o repasse viável do
custo (incl. MDR) ao preço de prateleira, e portanto menor a margem para
Pricing reajustar MDR sem corroer volume.

| Classificação | Critério | Leitura para MDR (via pass-through) |
|---|---|---|
| **tolerante** | `\|β\| < 0,5` | Demanda pouco elástica → pass-through quase integral; lojista repassa MDR ao preço sem perder volume; espaço para Pricing avaliar reajuste. |
| **neutra** | `0,5 ≤ \|β\| ≤ 1,5` | Pass-through parcial; sem sinal claro a favor ou contra reajuste de MDR; manter taxa atual e monitorar. |
| **resistente** | `\|β\| > 1,5` | Pass-through restrito; repasse de MDR derruba volume rapidamente; recomendação para Pricing manter ou recuar. |

A classificação é renderizada por lojista em `classificador/recomendacoes.csv`.

## Acurácia do classificador

**100% em amostra manual de 10 lojistas**, ground-truthados contra o
mapping PMC/IPCA documentado em `research.md` (D4). O único caso de
baixa confiança — `Perfumaria Aroma Bonito` (0,30 → `outro`) — está
correto, pois o subgrupo IPCA 61 cobre produtos farmacêuticos e óticos,
não perfumaria pura.

## Custo da camada de IA

Tarifa pública de Claude Haiku 4.5 (entrada US$ 1,00 / 1M tokens; saída
US$ 5,00 / 1M tokens) e câmbio referência R$ 5,00 / US$:

| Item | Custo estimado | Verificação empírica |
|---|---|---|
| Batch do classificador (40 lojistas) | ≈ **R$ 0,05** | Dentro da ordem de grandeza (CI run #26404596601) |
| `explain_drift` por categoria com drift | ≈ **R$ 0,01** | Não exercido na run de referência (0 drifts) |
| Recorrente (1 batch + ~1 drift) **/mês** (cadência mensal de projeto) | ≈ **R$ 0,06 /mês** | — |

Toda chamada LLM é *forced tool use* (Principle II do constitution):
output sempre estruturado, validado contra schema, custo previsto e
auditado — nenhum texto livre, em nenhum lugar do pipeline.

## Drift threshold

Alerta dispara quando `|β_atual − β_anterior| / |β_anterior| > 15%` para
qualquer categoria presente em ambos os snapshots consecutivos. Categorias
ausentes em um dos lados são silenciosamente ignoradas (graceful handling).
Quando dispara, o orquestrador chama `explain_drift` no Haiku 4.5 (schema
em `contracts/drift_hypothesis_tool.schema.json`) para produzir um
parágrafo único de hipótese (≤ 800 chars, pt-BR), 1–4 fatores
considerados em enum fechado, e confiança qualitativa (`alta`/`media`/
`baixa`). Tudo é injetado no template de issue em
`contracts/drift_issue_body.template.md`.

**Execução de referência** ([run #26404596601](https://github.com/JoseAntonio-LG/elasticidade-preco-varejo/actions/runs/26404596601),
2026-05-25, ubuntu-latest): wall-clock total **2 min 58 s** (`pip install`
29 s + Camada 1 86 s + Camada 2 55 s + Camada 3 1 s + commit 4 s);
**0 issues de drift** abertas (esperado para 2ª execução na mesma janela
de dados — o detector não dispara em ruído numérico de OLS).

**Cadência**: `workflow_dispatch` apenas. O `cron` mensal está
implementado e documentado no próprio yaml, comentado para não consumir
crédito Anthropic em artefato pessoal de estudo — descomenta duas linhas
para reativar.

## Como reproduzir

Setup local uma vez:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:ANTHROPIC_API_KEY = "sk-ant-..."   # ou via arquivo .env
```

Pipeline completo (três comandos espelhando o que o GitHub Action roda):

```powershell
papermill analise/elasticidade_varejo.ipynb analise/_executed.ipynb
python classificador/classificador.py
python -m scripts.run_drift_pipeline
```

Para inspecionar drift sem efeitos colaterais (não abre issue, não
appenda snapshot), invoque o detector puro: `python -m scripts.compare_drift`.

Testes: `python -m pytest tests/` (13 testes — parser do classificador
e fixtures de drift, incl. caso *cold-start*).

## Limitações

- A PMC mede volume de vendas do varejo amplo, **não** transações com
  cartão. É usada como proxy aceitável para elasticidade-preço da
  demanda do consumidor final, que por sua vez é o **limite superior do
  pass-through possível** — e é nessa qualidade, como insumo de
  pass-through e não como medida direta de reação a MDR, que ela
  alimenta as recomendações.
- Janela limitada a jan/2020 em diante pela cobertura da IPCA 7060.
  Estender para 2012 exigiria concatenar com a tabela 1419 (encerrada
  em dez/2019); fora do escopo deste artefato.
- A elasticidade reportada é **agregada por categoria** (PMC nacional),
  não por região nem por porte de lojista. Aplicações por filial ou
  por segmento de TPV exigiriam micro-dados que não são públicos.
