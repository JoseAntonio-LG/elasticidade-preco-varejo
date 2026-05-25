"""Tests for the Camada 2 parser + recommendation join.

Covers T020: parser returns a dict that validates against
contracts/classifier_tool.schema.json, and the join with a stub
elasticidades table yields the expected recomendacao_mdr for each of the
four branches (tolerante / neutra / resistente / outro).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

from classificador.classificador import (
    MDR_TEMPLATES,
    TOOL_NAME,
    build_recommendation,
    parse_tool_response,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_SCHEMA = json.loads(
    (REPO_ROOT / "contracts" / "classifier_tool.schema.json").read_text(encoding="utf-8")
)


# A stub elasticities table covering one category in each classificacao bucket.
# Matches the shape returned by classificador.load_elasticities.
STUB_ELASTICITIES = {
    "alimentacao_bebidas":          {"beta": -0.48, "classificacao": "tolerante"},
    "moveis_eletrodomesticos":      {"beta": -1.08, "classificacao": "neutra"},
    "vestuario":                    {"beta": -2.13, "classificacao": "resistente"},
}


def _fake_message(tool_input: dict, *, name: str = TOOL_NAME):
    """Build the minimum SimpleNamespace shape parse_tool_response inspects.

    The real anthropic.types.Message has .content as a list of blocks; each
    tool_use block has .type, .name, .input. parse_tool_response only reads
    those three attributes, so SimpleNamespace is enough.
    """
    block = SimpleNamespace(type="tool_use", name=name, input=tool_input)
    return SimpleNamespace(content=[block])


# ---- parse_tool_response -----------------------------------------------------

def test_parse_tool_response_returns_validated_dict():
    payload = {
        "categoria": "alimentacao_bebidas",
        "confianca": 0.92,
        "justificativa_curta": "Padaria do bairro: alimentação no domicílio.",
    }
    parsed = parse_tool_response(_fake_message(payload))
    # Validate the parsed dict against the contract.
    jsonschema.validate(instance=parsed, schema=TOOL_SCHEMA)
    assert parsed == payload


def test_parse_tool_response_raises_when_no_tool_use_block():
    msg = SimpleNamespace(content=[SimpleNamespace(type="text", text="oi")])
    with pytest.raises(ValueError, match="No tool_use block"):
        parse_tool_response(msg)


def test_parse_tool_response_raises_when_tool_name_mismatch():
    msg = _fake_message(
        {
            "categoria": "outro",
            "confianca": 0.1,
            "justificativa_curta": "x",
        },
        name="some_other_tool",
    )
    with pytest.raises(ValueError, match="No tool_use block"):
        parse_tool_response(msg)


# ---- build_recommendation: the four branches ---------------------------------

def test_build_recommendation_tolerante_branch():
    classification = {
        "categoria": "alimentacao_bebidas",
        "confianca": 0.95,
        "justificativa_curta": "Padaria: alimentação no domicílio.",
    }
    row = build_recommendation(1, "Padaria do Zé", classification, STUB_ELASTICITIES)
    assert row["categoria_inferida"] == "alimentacao_bebidas"
    assert row["classificacao_categoria"] == "tolerante"
    assert row["beta"] == -0.48
    assert row["recomendacao_mdr"] == MDR_TEMPLATES["tolerante"]


def test_build_recommendation_neutra_branch():
    classification = {
        "categoria": "moveis_eletrodomesticos",
        "confianca": 0.88,
        "justificativa_curta": "Loja de eletro.",
    }
    row = build_recommendation(2, "Eletro Magazine", classification, STUB_ELASTICITIES)
    assert row["classificacao_categoria"] == "neutra"
    assert row["recomendacao_mdr"] == MDR_TEMPLATES["neutra"]


def test_build_recommendation_resistente_branch():
    classification = {
        "categoria": "vestuario",
        "confianca": 0.81,
        "justificativa_curta": "Boutique de roupas.",
    }
    row = build_recommendation(3, "Boutique Estilo Único", classification, STUB_ELASTICITIES)
    assert row["classificacao_categoria"] == "resistente"
    assert row["recomendacao_mdr"] == MDR_TEMPLATES["resistente"]


def test_build_recommendation_outro_branch_blanks_beta_and_classificacao():
    classification = {
        "categoria": "outro",
        "confianca": 0.20,
        "justificativa_curta": "Nome ambíguo, sem inferência confiável.",
    }
    row = build_recommendation(4, "Estabelecimento XYZ", classification, STUB_ELASTICITIES)
    assert row["categoria_inferida"] == "outro"
    assert row["beta"] is None
    assert row["classificacao_categoria"] is None
    assert row["recomendacao_mdr"] == MDR_TEMPLATES["outro"]


def test_build_recommendation_unknown_category_falls_through_to_outro_template():
    # If the LLM somehow returns a category absent from elasticities (e.g., the
    # category was removed upstream), the join must still yield a safe row.
    classification = {
        "categoria": "farmacia",  # valid enum but absent from STUB_ELASTICITIES
        "confianca": 0.9,
        "justificativa_curta": "Drogaria.",
    }
    row = build_recommendation(5, "Drogaria Saúde", classification, STUB_ELASTICITIES)
    assert row["beta"] is None
    assert row["classificacao_categoria"] is None
    assert row["recomendacao_mdr"] == MDR_TEMPLATES["outro"]
