"""Camada 3 — orquestrador do retreino mensal.

Roda como passo único do workflow `.github/workflows/retreina.yml` após
Camada 1 (papermill do notebook) e Camada 2 (classificador.py). Faz:

1. compare(): detecta categorias com |Δβ / β_prev| > 15%
2. explain(): para cada drift, hipótese estruturada via Haiku 4.5 (forced tool use)
3. Renderiza `contracts/drift_issue_body.template.md` e abre issue via `gh`
4. Appenda novo snapshot ao `historico.json` (mesmo run_id reescreve o último)

Variáveis de ambiente esperadas no runner do GitHub Actions:
    ANTHROPIC_API_KEY  — para a chamada explain_drift
    GITHUB_TOKEN       — para `gh issue create` (já implícito no Actions)
    GITHUB_REPOSITORY  — `owner/repo` (definido pelo Actions)
    GITHUB_RUN_ID      — id do workflow run (definido pelo Actions)
    GITHUB_SERVER_URL  — base url (default https://github.com)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import anthropic
import jsonschema
from dotenv import load_dotenv

from scripts.compare_drift import (
    DEFAULT_ELASTICIDADES,
    DEFAULT_HISTORICO,
    HISTORICO_SCHEMA_PATH,
    DriftRow,
    compare,
)
from scripts.explain_drift import explain, load_explain_drift_tool


REPO_ROOT = Path(__file__).resolve().parent.parent
ISSUE_BODY_TEMPLATE_PATH = REPO_ROOT / "contracts" / "drift_issue_body.template.md"


def _format_pct(x: float) -> str:
    return f"{x * 100:+.2f}%".replace(".", ",")


def _format_beta(x: float) -> str:
    return f"{x:+.4f}".replace(".", ",")


def _workflow_run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return "(execução local)"


def _render_issue_body(row: DriftRow, hypothesis: dict, run_id: str) -> str:
    template = ISSUE_BODY_TEMPLATE_PATH.read_text(encoding="utf-8")
    badges = " ".join(f"`{f}`" for f in hypothesis["fatores_considerados"])
    return (
        template.replace("{{categoria}}", row.categoria)
        .replace("{{run_id}}", run_id)
        .replace("{{workflow_run_url}}", _workflow_run_url())
        .replace("{{beta_anterior}}", _format_beta(row.beta_old))
        .replace("{{beta_atual}}", _format_beta(row.beta_new))
        .replace("{{delta_relativo_pct}}", _format_pct(row.delta_rel))
        .replace("{{confianca_qualitativa}}", hypothesis["confianca_qualitativa"])
        .replace("{{fatores_considerados_badges}}", badges)
        .replace("{{hipotese}}", hypothesis["hipotese"])
    )


def _open_issue(title: str, body: str, label: str = "drift") -> None:
    """Open a GitHub issue via the `gh` CLI. No-op (warn) if `gh` is absent."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", delete=False, encoding="utf-8"
    ) as f:
        f.write(body)
        body_path = f.name
    try:
        subprocess.run(
            ["gh", "issue", "create", "--label", label, "--title", title, "--body-file", body_path],
            check=True,
        )
    except FileNotFoundError:
        print(
            f"WARN: `gh` não está disponível; issue NÃO foi aberta.\n"
            f"Corpo persistido em {body_path}\nTítulo: {title}",
            file=sys.stderr,
        )
    finally:
        try:
            Path(body_path).unlink()
        except FileNotFoundError:
            pass


def _build_snapshot(elasticidades: dict, run_id: str) -> dict:
    return {
        "run_id": run_id,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "betas": {row["categoria"]: row["beta"] for row in elasticidades["categorias"]},
    }


def _append_snapshot(historico_path: Path, snapshot: dict) -> None:
    """Append snapshot to historico.json. Same run_id replaces the last entry."""
    historico = json.loads(historico_path.read_text(encoding="utf-8"))
    snapshots = historico["snapshots"]
    if snapshots and snapshots[-1]["run_id"] == snapshot["run_id"]:
        snapshots[-1] = snapshot
    else:
        snapshots.append(snapshot)
    schema = json.loads(HISTORICO_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=historico, schema=schema)
    historico_path.write_text(
        json.dumps(historico, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")

    drifted = compare(DEFAULT_HISTORICO, DEFAULT_ELASTICIDADES)
    print(f"Drift detection: {len(drifted)} categoria(s) acima do threshold de 15%.")

    elasticidades = json.loads(DEFAULT_ELASTICIDADES.read_text(encoding="utf-8"))
    run_id = dt.date.today().isoformat()

    if drifted:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "ANTHROPIC_API_KEY ausente — não foi possível gerar hipóteses "
                "estruturadas; nenhuma issue será aberta (Principle II: sem "
                "fallback para texto livre).",
                file=sys.stderr,
            )
            return 1
        client = anthropic.Anthropic()
        tool = load_explain_drift_tool()
        for row in drifted:
            print(f"  -> explicando drift em {row.categoria}...")
            hypothesis = explain(client, row.categoria, row.beta_old, row.beta_new, row.delta_rel, tool=tool)
            body = _render_issue_body(row, hypothesis, run_id)
            title = (
                f"Drift detectado em {row.categoria} ({_format_pct(row.delta_rel)})"
            )
            _open_issue(title, body)
    else:
        print("Nenhum drift; nenhuma issue será aberta.")

    snapshot = _build_snapshot(elasticidades, run_id)
    _append_snapshot(DEFAULT_HISTORICO, snapshot)
    print(f"Snapshot {run_id} anexado a {DEFAULT_HISTORICO}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
