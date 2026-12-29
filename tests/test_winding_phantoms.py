"""Winding defect detection against the phantoms' closed-form topology.

Each phantom's construction fixes the number of defects, their charges and
their positions, so these assertions are exact rather than pinned. The
comparison with `_native.detect_defects` on the same fields is recorded in the
topology section of README.md.

Nothing here needs the corpus volume or the compiled extension: the winding
route is pure numpy, and the phantoms generate in process.
"""

import numpy as np
import pytest

from mermin.winding import (
    detect_defects_winding,
    dual_angle,
    poincare_hopf_residual,
    winding_field,
    wrap_to_period,
)
from mermin_corpus.phantoms import GENERATORS

SEED = 1
POSITION_TOLERANCE_PX = 1.0


def _phantom(name):
    result = GENERATORS[name](SEED)
    return result, int(result.truth.get("k", 2))


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_defect_count_and_total_charge_match_the_construction(name):
    result, k = _phantom(name)
    defects = detect_defects_winding(result.theta, k=k)

    assert len(defects) == result.truth["n_defects"]
    assert sum(d.charge for d in defects) == pytest.approx(
        result.truth["total_charge"], abs=1e-12
    )


@pytest.mark.parametrize("name", ["defect_pair", "radial_defect"])
def test_charges_and_positions_match_the_construction(name):
    result, k = _phantom(name)
    defects = detect_defects_winding(result.theta, k=k)

    expected = sorted(
        zip(result.truth["charges"], result.truth["positions_px"]),
        key=lambda pair: pair[1][0],
    )
    found = sorted(defects, key=lambda d: d.position[0])

    for (charge, position), defect in zip(expected, found):
        assert defect.charge == pytest.approx(charge, abs=1e-12)
        assert defect.position[0] == pytest.approx(position[0], abs=POSITION_TOLERANCE_PX)
        assert defect.position[1] == pytest.approx(position[1], abs=POSITION_TOLERANCE_PX)


def test_charge_is_quantised_to_one_over_k():
    result, k = _phantom("defect_pair")
    for defect in detect_defects_winding(result.theta, k=k, merge_radius=0.0):
        assert defect.charge * k == pytest.approx(round(defect.charge * k), abs=1e-12)


def test_wrap_folds_into_the_half_open_period():
    period = np.pi
    values = np.array([-2 * np.pi, -np.pi, -0.1, 0.0, 0.1, np.pi, 2 * np.pi])
    folded = wrap_to_period(values, period)
    assert np.all(folded >= -period / 2.0)
    assert np.all(folded < period / 2.0)


def test_dual_angle_preserves_a_uniform_field():
    theta = np.full((16, 16), 0.7)
    dual = dual_angle(theta, k=2)
    assert dual.shape == (15, 15)
    assert np.allclose(dual, 0.7)


def test_a_periodic_winding_field_sums_to_zero():
    """Poincare-Hopf on a torus: the charges of any smooth field cancel."""
    rng = np.random.default_rng(0)
    theta = np.angle(
        np.exp(
            1j
            * 2.0
            * np.cumsum(rng.normal(0.0, 0.2, (64, 64)), axis=0).cumsum(axis=1)
            / 64.0
        )
    ) / 2.0
    winding = winding_field(dual_angle(theta), k=2, periodic=True)
    assert winding.sum() == 0


def test_poincare_hopf_residual_reports_the_gap():
    result, k = _phantom("radial_defect")
    defects = detect_defects_winding(result.theta, k=k)
    assert poincare_hopf_residual(defects, euler_characteristic=1) == pytest.approx(0.0)
    assert poincare_hopf_residual(defects, euler_characteristic=0) == pytest.approx(1.0)


def test_boundary_plaquettes_are_excluded_when_the_field_is_not_periodic():
    rng = np.random.default_rng(1)
    theta = rng.uniform(0.0, np.pi, (8, 8))
    winding = winding_field(theta, k=2, periodic=False)
    assert not winding[-1, :].any()
    assert not winding[:, -1].any()
