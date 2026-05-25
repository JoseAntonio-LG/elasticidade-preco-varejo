"""Camada 3 — geração estruturada de hipótese para drift de β.

Para cada categoria que disparou alerta (|Δβ / β_prev| > 15%), faz uma
chamada única a Claude Haiku 4.5 com *forced tool use* contra o schema
em `contracts/drift_hypothesis_tool.schema.json`. Output sempre
estruturado, nunca texto livre (Principle II do constitution).

CLI (uma chamada):
    python -m scripts.explain_drift alimentacao_bebidas -0.48 -0.60 -0.25
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import anthropic
import jsonschema
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent.parent
DRIFT_TOOL_SCHEMA_PATH = REPO_ROOT / "contracts" / "drift_hypothesis_tool.schema.json"

MODEL_ID = "claude-haiku-4-5-20251001"
TOOL_NAME = "explain_drift"
TEMPERATURE = 0.2

SYSTEM_PROMPT = (
    "Você é analista de varejo brasileiro. Dada uma variação relativa do "
    "coeficiente de elasticidade-preço da demanda (β, OLS log-log mensal) de "
    "uma categoria PMC do IBGE entre dois snapshots consecutivos, produza UMA "
    "hipótese plausível para a causa da variação. "
    "Restrições rígidas: parágrafo único em pt-BR, no máximo 800 caracteres, "
    "sem listas, sem markdown, sem emojis. Considere causas usuais do varejo "
    "brasileiro: sazonalidade calendário (Dia das Mães, Black Friday, Natal, "
    "volta às aulas), eventos econômicos (juros, câmbio, renda real), mudanças "
    "estruturais (digitalização, consolidação), outliers de dado (revisão IBGE, "
    "greve, ruptura logística), regulação (ICMS combustíveis, RDC ANVISA), e "
    "concorrência (entrada de player, mudança de mix). "
    "Responda EXCLUSIVAMENTE via a tool 'explain_drift'."
)


def load_explain_drift_tool() -> dict:
    """Build the Anthropic tool spec from contracts/drift_hypothesis_tool.schema.json."""
    raw = json.loads(DRIFT_TOOL_SCHEMA_PATH.read_text(encoding="utf-8"))
    meta = raw["x_anthropic_tool"]
    return {
        "name": meta["name"],
        "description": meta["description"],
        "input_schema": {
            "type": raw["type"],
            "required": raw["required"],
            "additionalProperties": raw["additionalProperties"],
            "properties": raw["properties"],
        },
    }


def parse_tool_response(message: anthropic.types.Message) -> dict:
    """Extract the explain_drift tool_use input from the Anthropic message."""
    for block in message.content:
        if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
            return dict(block.input)
    raise ValueError(
        f"No tool_use block named {TOOL_NAME!r} in message; got "
        f"{[getattr(b, 'type', None) for b in message.content]}"
    )


def _build_user_message(
    categoria: str, beta_old: float, beta_new: float, delta_rel: float
) -> str:
    direction = "aumentou (menos elástica)" if delta_rel > 0 else "caiu (mais elástica)"
    return (
        f"Categoria: {categoria}\n"
        f"β anterior: {beta_old:+.4f}\n"
        f"β atual:    {beta_new:+.4f}\n"
        f"Δ relativo: {delta_rel:+.2%} ({direction})\n\n"
        "Gere a hipótese estruturada via a tool."
    )


def explain(
    client: anthropic.Anthropic,
    categoria: str,
    beta_old: float,
    beta_new: float,
    delta_rel: float,
    tool: dict | None = None,
) -> dict:
    """Call Haiku 4.5 once for one drifted category; return parsed + validated dict."""
    if tool is None:
        tool = load_explain_drift_tool()
    message = client.messages.create(
        model=MODEL_ID,
        max_tokens=1024,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": TOOL_NAME},
        messages=[
            {
                "role": "user",
                "content": _build_user_message(categoria, beta_old, beta_new, delta_rel),
            }
        ],
    )
    parsed = parse_tool_response(message)
    schema = json.loads(DRIFT_TOOL_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=parsed, schema=schema)
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera hipótese estruturada para drift de β.")
    parser.add_argument("categoria")
    parser.add_argument("beta_old", type=float)
    parser.add_argument("beta_new", type=float)
    parser.add_argument("delta_rel", type=float)
    args = parser.parse_args(argv)

    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY ausente.", file=sys.stderr)
        return 1

    client = anthropic.Anthropic()
    out = explain(client, args.categoria, args.beta_old, args.beta_new, args.delta_rel)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
