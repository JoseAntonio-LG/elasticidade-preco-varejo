"""Camada 2 — classificador de lojista + recomendação de MDR.

Pipeline:
    lojistas_amostra.csv → Claude Haiku 4.5 (forced tool use, structured) →
    join with elasticidades.json → recomendacoes.csv

Run from repo root:
    python classificador/classificador.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = REPO_ROOT / "contracts"
CLASSIFICADOR_DIR = REPO_ROOT / "classificador"

CLASSIFIER_TOOL_SCHEMA_PATH = CONTRACTS_DIR / "classifier_tool.schema.json"
ELASTICIDADES_PATH = CLASSIFICADOR_DIR / "elasticidades.json"
LOJISTAS_PATH = CLASSIFICADOR_DIR / "lojistas_amostra.csv"
RECOMENDACOES_PATH = CLASSIFICADOR_DIR / "recomendacoes.csv"

MODEL_ID = "claude-haiku-4-5-20251001"
TOOL_NAME = "classify_merchant"

SYSTEM_PROMPT = (
    "Você classifica nomes comerciais de lojistas brasileiros em uma das seis "
    "categorias da PMC ampliada do IBGE. Use apenas o enum fornecido pela tool. "
    "Se o nome não permitir inferência confiável, devolva 'outro' — nunca chute. "
    "Responda exclusivamente via a tool 'classify_merchant'."
)

MDR_TEMPLATES = {
    "tolerante": (
        "Categoria tolerante (|β|<0,5): espaço para reajuste de MDR — "
        "recomendação para Pricing avaliar reprecificação no segmento."
    ),
    "neutra": (
        "Categoria neutra: sem sinal claro a favor ou contra reajuste — "
        "manter MDR atual; monitorar próximas execuções."
    ),
    "resistente": (
        "Categoria resistente (|β|>1,5): aumento de MDR contrai volume; "
        "recomendação para Pricing manter ou recuar."
    ),
    "outro": (
        "Sem base econométrica nesta categoria — não recomendar reajuste "
        "sem análise dedicada."
    ),
}


def load_classifier_tool() -> dict:
    """Build the Anthropic tool spec from contracts/classifier_tool.schema.json."""
    raw = json.loads(CLASSIFIER_TOOL_SCHEMA_PATH.read_text(encoding="utf-8"))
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


def load_elasticities(path: Path = ELASTICIDADES_PATH) -> dict[str, dict]:
    """Return {categoria: {'beta': float, 'classificacao': str}}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        row["categoria"]: {
            "beta": row["beta"],
            "classificacao": row["classificacao"],
        }
        for row in data["categorias"]
    }


def parse_tool_response(message: anthropic.types.Message) -> dict:
    """Extract the classify_merchant tool_use input from the Anthropic message.

    Raises ValueError if no tool_use block matching TOOL_NAME is present.
    """
    for block in message.content:
        if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
            return dict(block.input)
    raise ValueError(
        f"No tool_use block named {TOOL_NAME!r} in message; got "
        f"{[getattr(b, 'type', None) for b in message.content]}"
    )


def build_recommendation(
    merchant_id: int,
    merchant_nome: str,
    classification: dict,
    elasticities: dict[str, dict],
) -> dict:
    """Join classification with elasticities and render recomendacao_mdr.

    Returns one dict matching contracts/recomendacoes.schema.json.
    """
    categoria = classification["categoria"]
    if categoria == "outro" or categoria not in elasticities:
        return {
            "id": merchant_id,
            "nome": merchant_nome,
            "categoria_inferida": categoria,
            "confianca": classification["confianca"],
            "justificativa_curta": classification["justificativa_curta"],
            "beta": None,
            "classificacao_categoria": None,
            "recomendacao_mdr": MDR_TEMPLATES["outro"],
        }
    elast = elasticities[categoria]
    classificacao = elast["classificacao"]
    return {
        "id": merchant_id,
        "nome": merchant_nome,
        "categoria_inferida": categoria,
        "confianca": classification["confianca"],
        "justificativa_curta": classification["justificativa_curta"],
        "beta": elast["beta"],
        "classificacao_categoria": classificacao,
        "recomendacao_mdr": MDR_TEMPLATES[classificacao],
    }


def classify_one(client: anthropic.Anthropic, merchant_nome: str, tool: dict) -> dict:
    """Call Haiku 4.5 once for a single merchant; return the parsed tool_use input."""
    message = client.messages.create(
        model=MODEL_ID,
        max_tokens=512,
        temperature=0,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": TOOL_NAME},
        messages=[
            {
                "role": "user",
                "content": f"Classifique o lojista: {merchant_nome}",
            }
        ],
    )
    return parse_tool_response(message)


def write_recomendacoes(rows: list[dict], path: Path = RECOMENDACOES_PATH) -> None:
    """Write CSV in BR format: sep=';', decimal=','."""
    fieldnames = [
        "id",
        "nome",
        "categoria_inferida",
        "confianca",
        "justificativa_curta",
        "beta",
        "classificacao_categoria",
        "recomendacao_mdr",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "nome": row["nome"],
                    "categoria_inferida": row["categoria_inferida"],
                    "confianca": f"{row['confianca']:.2f}".replace(".", ","),
                    "justificativa_curta": row["justificativa_curta"],
                    "beta": (
                        f"{row['beta']:.4f}".replace(".", ",")
                        if row["beta"] is not None
                        else ""
                    ),
                    "classificacao_categoria": row["classificacao_categoria"] or "",
                    "recomendacao_mdr": row["recomendacao_mdr"],
                }
            )


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY ausente. Configure via .env (local) ou "
            "GitHub Secrets (CI).",
            file=sys.stderr,
        )
        return 1

    elasticities = load_elasticities()
    tool = load_classifier_tool()
    client = anthropic.Anthropic()

    merchants: list[tuple[int, str]] = []
    with LOJISTAS_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            merchants.append((int(row["id"]), row["nome"]))

    rows: list[dict] = []
    for mid, nome in merchants:
        classification = classify_one(client, nome, tool)
        rows.append(build_recommendation(mid, nome, classification, elasticities))
        print(
            f"  [{mid:>2}] {nome:<40} -> {classification['categoria']:<28} "
            f"({classification['confianca']:.2f})"
        )

    write_recomendacoes(rows)
    print(f"OK: {len(rows)} recomendações escritas em {RECOMENDACOES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
