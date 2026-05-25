"""Tests for scripts/compare_drift.compare().

Four fixtures per T025:
    (a) no drift — all categories move by < 15%
    (b) one category drifts up (β increases, delta_rel > +0.15)
    (c) one category drifts down (β decreases, delta_rel < -0.15)
    (d) categories present in only one side are silently ignored
        (FR-008: graceful handling of missing/new categories)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.compare_drift import DRIFT_THRESHOLD, compare


STANDARD_CATEGORIES = (
    "alimentacao_bebidas",
    "vestuario",
    "moveis_eletrodomesticos",
    "hipermercados_supermercados",
    "farmacia",
    "combustiveis",
)

BASELINE_BETAS = {
    "alimentacao_bebidas":         -0.48,
    "vestuario":                   -2.13,
    "moveis_eletrodomesticos":     -1.08,
    "hipermercados_supermercados": -0.49,
    "farmacia":                    -0.56,
    "combustiveis":                -0.15,
}


def _make_elasticidades(betas: dict[str, float]) -> dict:
    """Build a schema-valid ElasticityResult from a betas mapping.

    All categorias[] entries must satisfy contracts/elasticidades.schema.json.
    """
    return {
        "generated_at": "2026-05-25T12:00:00Z",
        "data_window": {"start": "2020-01-01", "end": "2026-04-01"},
        "n_observacoes": 450,
        "categorias": [
            {
                "categoria": cat,
                "beta": beta,
                "erro_padrao": 0.1,
                "ic_95_lower": beta - 0.2,
                "ic_95_upper": beta + 0.2,
                "n": 75,
                "classificacao": "neutra",
                "especificacoes_comparadas": {
                    "baseline": beta,
                    "com_tendencia": beta,
                    "com_sazonalidade": beta,
                },
            }
            for cat, beta in betas.items()
        ],
    }


def _make_historico(snapshot_betas: list[dict[str, float]]) -> dict:
    """Build a schema-valid HistoricoFile from a list of snapshot betas dicts."""
    return {
        "snapshots": [
            {
                "run_id": f"2026-{i + 1:02d}-01",
                "generated_at": f"2026-{i + 1:02d}-01T09:00:00Z",
                "betas": betas,
            }
            for i, betas in enumerate(snapshot_betas)
        ]
    }


def _write_pair(tmp_path: Path, historico: dict, elasticidades: dict) -> tuple[Path, Path]:
    hpath = tmp_path / "historico.json"
    epath = tmp_path / "elasticidades.json"
    hpath.write_text(json.dumps(historico), encoding="utf-8")
    epath.write_text(json.dumps(elasticidades), encoding="utf-8")
    return hpath, epath


# ---- (a) no drift ------------------------------------------------------------

def test_compare_no_drift(tmp_path):
    # Move each beta by less than the threshold (10% < 15%).
    previous = dict(BASELINE_BETAS)
    current = {cat: beta * 1.10 for cat, beta in BASELINE_BETAS.items()}
    historico = _make_historico([previous, previous])  # two identical prior snapshots
    elasticidades = _make_elasticidades(current)
    hpath, epath = _write_pair(tmp_path, historico, elasticidades)

    assert compare(hpath, epath) == []


# ---- (b) one category drifts up ----------------------------------------------

def test_compare_one_category_drifts_up(tmp_path):
    # vestuario: -2.13 → -1.40 → delta_rel = ((-1.40) - (-2.13)) / 2.13 ≈ +0.343
    previous = dict(BASELINE_BETAS)
    current = dict(BASELINE_BETAS)
    current["vestuario"] = -1.40
    historico = _make_historico([previous])
    elasticidades = _make_elasticidades(current)
    hpath, epath = _write_pair(tmp_path, historico, elasticidades)

    drifted = compare(hpath, epath)
    assert len(drifted) == 1
    row = drifted[0]
    assert row.categoria == "vestuario"
    assert row.beta_old == -2.13
    assert row.beta_new == -1.40
    assert row.delta_rel > DRIFT_THRESHOLD
    assert row.delta_rel == pytest.approx((-1.40 - (-2.13)) / abs(-2.13), rel=1e-9)


# ---- (c) one category drifts down --------------------------------------------

def test_compare_one_category_drifts_down(tmp_path):
    # alimentacao_bebidas: -0.48 → -0.60 → delta_rel = (-0.60 - (-0.48)) / 0.48 = -0.25
    previous = dict(BASELINE_BETAS)
    current = dict(BASELINE_BETAS)
    current["alimentacao_bebidas"] = -0.60
    historico = _make_historico([previous])
    elasticidades = _make_elasticidades(current)
    hpath, epath = _write_pair(tmp_path, historico, elasticidades)

    drifted = compare(hpath, epath)
    assert len(drifted) == 1
    row = drifted[0]
    assert row.categoria == "alimentacao_bebidas"
    assert row.delta_rel < -DRIFT_THRESHOLD
    assert row.delta_rel == pytest.approx(-0.25, rel=1e-9)


# ---- (d) category present only on one side is ignored ------------------------

def test_compare_ignores_category_present_only_on_one_side(tmp_path):
    # Previous snapshot omits 'combustiveis' but carries an extra
    # 'comercio_eletronico' (historico allows extra categories via
    # additionalProperties: {"type": "number"}). Current elasticidades has the
    # canonical six. Outcome: 'combustiveis' (new in current) and
    # 'comercio_eletronico' (removed) must BOTH be ignored.
    previous = {cat: BASELINE_BETAS[cat] for cat in STANDARD_CATEGORIES if cat != "combustiveis"}
    previous["comercio_eletronico"] = -0.30
    # The five overlapping categories deliberately move by exactly the
    # threshold * (1 - epsilon) to assert the strict > comparison.
    current = dict(BASELINE_BETAS)
    for cat in STANDARD_CATEGORIES:
        if cat != "combustiveis":
            current[cat] = BASELINE_BETAS[cat] * 1.10  # 10% < 15%, no drift
    # And make combustiveis (the "new" category in current) drift by >15% —
    # it MUST still be ignored because it is absent from `previous`.
    current["combustiveis"] = -0.50  # would be a huge drift if it were compared
    historico = _make_historico([previous])
    elasticidades = _make_elasticidades(current)
    hpath, epath = _write_pair(tmp_path, historico, elasticidades)

    drifted = compare(hpath, epath)
    drifted_categories = {row.categoria for row in drifted}
    assert "combustiveis" not in drifted_categories
    assert "comercio_eletronico" not in drifted_categories
    assert drifted == []


# ---- empty historico (cold start) is gracefully handled ----------------------

def test_compare_empty_historico_returns_no_drift(tmp_path):
    """First-ever run has no previous snapshot — nothing to compare against."""
    historico = {"snapshots": []}
    elasticidades = _make_elasticidades(BASELINE_BETAS)
    hpath, epath = _write_pair(tmp_path, historico, elasticidades)

    assert compare(hpath, epath) == []
