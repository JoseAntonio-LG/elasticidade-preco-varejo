"""Camada 3 — comparação de drift entre snapshots consecutivos.

Função pura `compare(historico_path, elasticidades_path)` retorna a lista
de categorias cuja `|Δβ / β_prev| > 0.15` entre o snapshot anterior
(historico.json[-1]) e o atual (elasticidades.json recém-emitido).

CLI:
    python -m scripts.compare_drift
    python -m scripts.compare_drift historico.json classificador/elasticidades.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import jsonschema


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HISTORICO = REPO_ROOT / "historico.json"
DEFAULT_ELASTICIDADES = REPO_ROOT / "classificador" / "elasticidades.json"
HISTORICO_SCHEMA_PATH = REPO_ROOT / "contracts" / "historico.schema.json"
ELASTICIDADES_SCHEMA_PATH = REPO_ROOT / "contracts" / "elasticidades.schema.json"

DRIFT_THRESHOLD = 0.15


class DriftRow(NamedTuple):
    categoria: str
    beta_old: float
    beta_new: float
    delta_rel: float


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate(instance: dict, schema_path: Path) -> None:
    schema = _load_json(schema_path)
    jsonschema.validate(instance=instance, schema=schema)


def _current_betas(elasticidades: dict) -> dict[str, float]:
    return {row["categoria"]: row["beta"] for row in elasticidades["categorias"]}


def _previous_betas(historico: dict) -> dict[str, float]:
    """Return betas of the latest snapshot, or {} if no snapshots yet."""
    snapshots = historico.get("snapshots", [])
    if not snapshots:
        return {}
    return dict(snapshots[-1]["betas"])


def compare(
    historico_path: Path = DEFAULT_HISTORICO,
    elasticidades_path: Path = DEFAULT_ELASTICIDADES,
) -> list[DriftRow]:
    """Return the list of categories that drifted by more than the threshold.

    Raises jsonschema.ValidationError if either input fails its schema.
    Categories present in only one of the snapshots are silently ignored
    (graceful handling per spec FR-008).
    """
    historico = _load_json(historico_path)
    elasticidades = _load_json(elasticidades_path)
    _validate(historico, HISTORICO_SCHEMA_PATH)
    _validate(elasticidades, ELASTICIDADES_SCHEMA_PATH)

    previous = _previous_betas(historico)
    current = _current_betas(elasticidades)

    drifted: list[DriftRow] = []
    for categoria in sorted(set(previous) & set(current)):
        beta_old = previous[categoria]
        beta_new = current[categoria]
        if beta_old == 0:
            continue  # avoid division by zero; would only happen on synthetic data
        delta_rel = (beta_new - beta_old) / abs(beta_old)
        if abs(delta_rel) > DRIFT_THRESHOLD:
            drifted.append(DriftRow(categoria, beta_old, beta_new, delta_rel))
    return drifted


def _format_row(row: DriftRow) -> str:
    return f"{row.categoria}\t{row.beta_old:.6f}\t{row.beta_new:.6f}\t{row.delta_rel:+.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detecta drift entre o último snapshot e a execução atual.",
    )
    parser.add_argument(
        "historico",
        nargs="?",
        default=str(DEFAULT_HISTORICO),
        help="Caminho para historico.json (default: %(default)s).",
    )
    parser.add_argument(
        "elasticidades",
        nargs="?",
        default=str(DEFAULT_ELASTICIDADES),
        help="Caminho para classificador/elasticidades.json (default: %(default)s).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprimir as linhas como objetos JSON (uma por linha), para o workflow.",
    )
    args = parser.parse_args(argv)

    try:
        drifted = compare(Path(args.historico), Path(args.elasticidades))
    except jsonschema.ValidationError as exc:
        print(f"Schema validation failed: {exc.message}", file=sys.stderr)
        return 2

    for row in drifted:
        if args.json:
            print(json.dumps(row._asdict(), ensure_ascii=False))
        else:
            print(_format_row(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
