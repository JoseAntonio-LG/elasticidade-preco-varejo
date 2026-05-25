# Drift detectado — {{categoria}}

**Run**: `{{run_id}}` &nbsp;·&nbsp; **Workflow run**: {{workflow_run_url}}

| Métrica | Valor anterior | Valor atual | Δ relativo |
|---|---:|---:|---:|
| β (elasticidade-preço) | {{beta_anterior}} | {{beta_atual}} | {{delta_relativo_pct}} |

Threshold de alerta: `|Δβ / β_prev| > 15%`. Esta categoria ultrapassou o limite na execução `{{run_id}}`.

## Hipótese (output estruturado de Haiku 4.5)

> Confiança qualitativa: **{{confianca_qualitativa}}** &nbsp;·&nbsp; Fatores considerados: {{fatores_considerados_badges}}

{{hipotese}}

---

*Issue aberta automaticamente pelo workflow `retreina.yml`. Output gerado via `explain_drift` tool — ver `contracts/drift_hypothesis_tool.schema.json`. Para reexecutar localmente, consulte o `README.md` do repositório.*
