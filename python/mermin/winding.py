"""Disclination charge by plaquette winding on a k-atic angle field.

A k-atic angle is defined modulo `2 pi / k`, so the sum of the four wrapped
bond differences around a lattice plaquette is an integer multiple of that
period. The multiple is the winding number, and the topological charge is the
winding over k. Both the quantisation and the sign come out of the same sum, so
a `+1` core is reported as `+1` rather than as two detections of `+1/2`.

This route is independent of `mermin_topo::detect_defects`, which reads the
charge sign from a holonomy off-diagonal and assigns every detection the same
magnitude `1/k`. See the topology section of the README for what each recovers
on the phantoms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PlaquetteDefect",
    "WindingDiagnostics",
    "diagnose_winding",
    "smooth_angle",
    "dual_angle",
    "wrap_to_period",
    "winding_field",
    "detect_defects_winding",
    "poincare_hopf_residual",
]


@dataclass(frozen=True)
class PlaquetteDefect:
    """One defect core, positioned at the centre of its plaquette."""

    position: tuple[float, float]
    charge: float
    winding: int

    def as_dict(self) -> dict:
        """The record shape `_native.detect_defects` returns."""
        return {
            "position": [self.position[0], self.position[1]],
            "charge": self.charge,
            "winding": self.winding,
        }


def smooth_angle(theta: np.ndarray, sigma: float, *, k: int = 2, periodic: bool = False) -> np.ndarray:
    """Smooth a k-atic angle field through its order-parameter components.

    An angle defined modulo `2 pi / k` cannot be averaged directly, since the
    branch cut is arbitrary. `exp(i k theta)` is single-valued, so the average
    is taken there and the angle read back from it.

    A core that sits on a lattice node makes several bond differences equal to
    exactly half the period, where the sense of the turn is undefined and the
    winding sum cancels. Smoothing moves the singularity off the node and the
    winding becomes readable, which is why `detect_defects_winding` on a raw
    analytic field can miss a core that is plainly there.
    """
    from scipy.ndimage import gaussian_filter

    theta, _ = _field(theta, k)
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and nonnegative")
    z = np.exp(1j * k * theta)
    mode = "wrap" if periodic else "nearest"
    real = gaussian_filter(z.real, sigma, mode=mode)
    imag = gaussian_filter(z.imag, sigma, mode=mode)
    averaged = real + 1j * imag
    if np.any(np.abs(averaged) <= 64.0 * np.finfo(float).eps):
        raise ValueError("ambiguous smoothed angle: vanishing order parameter")
    return np.angle(averaged) / k


def wrap_to_period(delta: np.ndarray, period: float) -> np.ndarray:
    """Fold an angle difference into `[-period/2, period/2)`.

    A difference of exactly `period/2` is a genuine ambiguity: the two
    directors are as far apart as the symmetry allows and the sense of the
    turn is undefined. It folds to `-period/2`, and a field with such a bond
    is undersampled at that point whichever way the tie is broken.
    """
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError("angle period must be finite and positive")
    delta = np.asarray(delta, dtype=np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite angle difference")
    return (delta + period / 2.0) % period - period / 2.0


@dataclass(frozen=True)
class WindingDiagnostics:
    """Integer winding where valid, plus active and ambiguity masks.

    Zero winding on an ambiguous plaquette is a placeholder, not evidence
    of zero charge. Boundary plaquettes outside an open grid are inactive.
    """

    winding: np.ndarray
    active: np.ndarray
    ambiguous: np.ndarray


def _field(theta: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 2 or min(theta.shape) < 2:
        raise ValueError("theta must be a two-dimensional field with both axes >= 2")
    if not np.isfinite(theta).all():
        raise ValueError("theta contains nonfinite angles")
    period = 2.0 * np.pi / k
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError("invalid angle period")
    return np.remainder(theta, period), period


def _dual(theta: np.ndarray, *, k: int, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    theta, _ = _field(theta, k)
    z = np.exp(1j * k * theta)
    if periodic:
        b = np.roll(z, -1, axis=1)
        d = np.roll(z, -1, axis=0)
        c = np.roll(b, -1, axis=0)
        block = (z + b + c + d) / 4.0
    else:
        block = (z[:-1, :-1] + z[:-1, 1:] + z[1:, :-1] + z[1:, 1:]) / 4.0
    valid = np.abs(block) > 64.0 * np.finfo(np.float64).eps
    return np.angle(block) / k, valid


def dual_angle(theta: np.ndarray, *, k: int = 2, periodic: bool = False) -> np.ndarray:
    """Average order parameters onto cell centres.

    An open (h,w) field has (h-1,w-1) dual vertices. A periodic field
    retains (h,w) vertices, including seam cells. A vanishing local average
    has no defined angle and is rejected rather than assigned an angle of zero.
    """
    angle, valid = _dual(theta, k=k, periodic=periodic)
    if not np.all(valid):
        raise ValueError("ambiguous dual angle: vanishing order parameter")
    return angle


def diagnose_winding(theta: np.ndarray, *, k: int = 2,
                     periodic: bool = False,
                     node_valid: np.ndarray | None = None) -> WindingDiagnostics:
    """Shared oriented edge cochain with explicit half-period ambiguity.

    Each horizontal/vertical edge is computed once. Opposite traversals
    negate that edge rather than independently re-wrapping it. A bond
    within floating-point tolerance of half a period is an ambiguous
    discretisation and invalidates both adjacent plaquettes.
    """
    theta, period = _field(theta, k)
    if node_valid is None:
        node_valid = np.ones(theta.shape, dtype=bool)
    else:
        node_valid = np.asarray(node_valid, dtype=bool)
        if node_valid.shape != theta.shape:
            raise ValueError("invalid node mask shape")
    h = wrap_to_period(np.roll(theta, -1, axis=1) - theta, period)
    v = wrap_to_period(np.roll(theta, -1, axis=0) - theta, period)
    tol = 64.0 * np.finfo(np.float64).eps * period
    bad_h = (np.abs(np.abs(h) - period / 2.0) <= tol) | ~node_valid | ~np.roll(node_valid, -1, axis=1)
    bad_v = (np.abs(np.abs(v) - period / 2.0) <= tol) | ~node_valid | ~np.roll(node_valid, -1, axis=0)
    circulation = h + np.roll(v, -1, axis=1) - np.roll(h, -1, axis=0) - v
    ambiguous = bad_h | np.roll(bad_v, -1, axis=1) | np.roll(bad_h, -1, axis=0) | bad_v
    active = np.ones(theta.shape, dtype=bool)
    if not periodic:
        active[-1, :] = False
        active[:, -1] = False
    ambiguous &= active
    winding = np.rint(circulation / period).astype(np.int64)
    winding[~active | ambiguous] = 0
    return WindingDiagnostics(winding, active, ambiguous)


def winding_field(theta: np.ndarray, *, k: int = 2, periodic: bool = False) -> np.ndarray:
    """Winding number per oriented plaquette; reject ambiguous bonds.

    Use diagnose_winding for a partial field with an explicit mask.
    """
    result = diagnose_winding(theta, k=k, periodic=periodic)
    if np.any(result.ambiguous):
        raise ValueError("ambiguous winding: half-period bond or undefined angle")
    return result.winding


def _merge(defects: list["PlaquetteDefect"], radius: float, k: int,
           torus: tuple[int, int] | None = None) -> list["PlaquetteDefect"]:
    """Sum same-sign windings of neighboring plaquettes within radius.

    A core of charge above `1/k` spreads over neighbouring plaquettes, since a
    single plaquette can only report the winding its own contour encloses.
    Summing a like-sign cluster estimates its charge; the position is the centroid
    weighted by the magnitude of the winding.
    """
    remaining = list(defects)
    merged: list[PlaquetteDefect] = []
    while remaining:
        seed = remaining.pop()
        cluster = [seed]
        changed = True
        while changed:
            changed = False
            for other in list(remaining):
                for member in cluster:
                    if other.winding * member.winding <= 0:
                        continue
                    dx = abs(other.position[0] - member.position[0])
                    dy = abs(other.position[1] - member.position[1])
                    if torus is not None:
                        dx = min(dx, torus[0] - dx)
                        dy = min(dy, torus[1] - dy)
                    if dx * dx + dy * dy <= radius * radius:
                        cluster.append(other)
                        remaining.remove(other)
                        changed = True
                        break
        weight = sum(abs(c.winding) for c in cluster)
        if torus is None:
            x = sum(c.position[0] * abs(c.winding) for c in cluster) / weight
            y = sum(c.position[1] * abs(c.winding) for c in cluster) / weight
        else:
            coords = []
            for axis, period in enumerate(torus):
                z = sum(abs(c.winding) * np.exp(2j * np.pi * c.position[axis] / period) for c in cluster)
                if abs(z) <= 64 * np.finfo(float).eps * weight:
                    raise ValueError("ambiguous periodic defect centroid")
                coords.append(float(np.angle(z) * period / (2 * np.pi) % period))
            x, y = coords
        winding = sum(c.winding for c in cluster)
        if winding != 0:
            merged.append(
                PlaquetteDefect(position=(x, y), charge=winding / k, winding=winding)
            )
    return sorted(merged, key=lambda c: (c.position[1], c.position[0]))


def detect_defects_winding(
    theta: np.ndarray,
    *,
    k: int = 2,
    periodic: bool = False,
    merge_radius: float = 2.5,
) -> list[PlaquetteDefect]:
    """Defect cores of a k-atic angle field, with charges quantised to `1/k`.

    `theta` is indexed `[row, column]`; the positions returned are `(x, y)` in
    that frame. Set `merge_radius` to zero to see one record per plaquette.
    """
    angle, valid = _dual(theta, k=k, periodic=periodic)
    if not np.isfinite(merge_radius) or merge_radius < 0.0:
        raise ValueError("merge_radius must be finite and nonnegative")
    diagnostics = diagnose_winding(angle, k=k, periodic=periodic, node_valid=valid)
    if np.any(diagnostics.ambiguous):
        raise ValueError("ambiguous winding: half-period bond or undefined dual angle")
    winding = diagnostics.winding
    ys, xs = np.nonzero(winding)
    width, height = winding.shape[1], winding.shape[0]
    cores = [
        PlaquetteDefect(
            position=((float(x) + 1.0) % width, (float(y) + 1.0) % height) if periodic else (float(x) + 1.0, float(y) + 1.0),
            charge=float(winding[y, x]) / k,
            winding=int(winding[y, x]),
        )
        for y, x in zip(ys, xs)
    ]
    if merge_radius <= 0.0:
        return cores
    return _merge(cores, merge_radius, k, (width, height) if periodic else None)


def poincare_hopf_residual(
    defects: list[PlaquetteDefect], euler_characteristic: int
) -> float:
    """Total charge less the Euler characteristic.

    Zero on a periodic lattice, whose Euler characteristic is zero, whenever
    the detector is consistent. A field sampled on a plane has boundary
    contributions and only satisfies this once those are counted.
    """
    return float(sum(d.charge for d in defects)) - float(euler_characteristic)
