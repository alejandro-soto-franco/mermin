// mermin-topo/src/disclination_density.rs

//! Defect detection from the disclination density tensor.
//!
//! [`detect_defects`](crate::detect_defects) finds a defect by transporting a
//! frame round a plaquette and asking what rotation comes back. That holonomy is
//! a contour integral, so it needs a loop, and on a grid the loop is a single
//! plaquette whose size is fixed by the sampling rather than by the physics. Its
//! density is a delta function at the core, which no grid represents: a core
//! sitting on a node splits its winding across four touching plaquettes, and a
//! core spread by smoothing shares itself with its neighbours, so both cases
//! need an accumulation window and a threshold before anything is counted.
//!
//! Schimming and Vinals give the alternative (arXiv:2308.04496). The same charge
//! written through the tensor order parameter,
//!
//! ```text
//! q = 1/(2 pi S_N^2) * contour integral of eps_uv Q_ua d_k Q_va dl_k
//! ```
//!
//! has, after Stokes, a density that stays finite. In their words, for the
//! director the density is a Dirac delta at the core, while for the Q form "this
//! density is a diffuse scalar field with maxima or minima located at defect
//! cores". A diffuse field is what a grid can hold.
//!
//! In two dimensions the reduction is exact and cheap. Writing the traceless
//! symmetric part as `Qxx = (S/2) cos 2t` and `Qxy = (S/2) sin 2t`, the density
//! collapses to a Jacobian,
//!
//! ```text
//! rho = 2 (dx Qxx dy Qxy - dy Qxx dx Qxy) / (pi S_N^2)
//! ```
//!
//! which is the Jacobian of the map from the plane into order parameter space,
//! A boundary of asymptotically constant nonzero magnitude gives the
//! topological charge after normalization; a general finite region need not
//! have quantized integral. Synthetic nematic cores reproduce +-1/2 and +-1
//! within the stated numerical test tolerances.
//!
//! # What the order parameter magnitude buys
//!
//! Away from a core, a constant `S` sends `(Qxx, Qxy)` round a circle, which
//! sweeps no area in order parameter space, so the Jacobian vanishes. At the
//! core the director is singular and the map loses its smoothness, so that
//! argument lapses and the charge survives either way. Measured on a synthetic
//! `+1/2` core the integral is `+0.5` to four decimals for either magnitude.
//!
//! What changes is where the density lives:
//!
//! | order parameter | integral | cells holding 90% of `|rho|` |
//! |-|-|-|
//! | dips to zero at the core | `+0.5000` | 4162 |
//! | held constant | `+0.5000` | 8 |
//!
//! With a constant `S` the density collapses back onto the core cells, which is
//! the delta function the director route already gives, and the advantage over
//! holonomy is lost. Passing a real coherence or k-atic magnitude is what makes
//! the density diffuse enough for a grid to integrate comfortably, and it is
//! what lets the centroid place a core between samples. Supply the magnitude
//! where there is one; its absence degrades the method rather than breaking it.
//!
//! # It can also fire where there is no defect
//!
//! Schimming and Vinals are explicit that the density "could point to a spurious
//! topological singularity where there is none", and give double-splay and
//! double-twist as configurations where it is nonzero without a disclination.
//! The contour integral round such a region still returns zero, so the integral
//! is the arbiter. The charge reported is therefore the integral over the
//! region rather than the height of the extremum, and
//! [`validate_poincare_hopf`](crate::validate_poincare_hopf) still applies: it
//! checks that the interior sum matches the boundary winding.

use crate::defects::Defect;
use mermin_core::Real;
use std::f64::consts::PI;

/// Invalid density inputs or an unrepresentable floating-point result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DensityError {
    /// Grid dimensions or array lengths do not agree.
    #[error("invalid density grid shape")]
    Shape,
    /// A normalization, magnitude, symmetry order, or threshold is invalid.
    #[error("invalid density parameter")]
    Parameter,
    /// Non-finite input or output.
    #[error("nonfinite density value")]
    NonFinite,
}

/// Checked nematic (degree/2) density; see disclination_density.
pub fn try_disclination_density(
    qxx: &[Real],
    qxy: &[Real],
    nx: usize,
    ny: usize,
    s_ref: Real,
) -> Result<Vec<Real>, DensityError> {
    let n = nx.checked_mul(ny).ok_or(DensityError::Shape)?;
    if nx < 3 || ny < 3 || qxx.len() != n || qxy.len() != n {
        return Err(DensityError::Shape);
    }
    let squared = s_ref * s_ref;
    if !s_ref.is_finite() || s_ref <= 0.0 || squared == 0.0 || !squared.is_finite() {
        return Err(DensityError::Parameter);
    }
    if qxx.iter().chain(qxy).any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    let out = compute_disclination_density(qxx, qxy, nx, ny, s_ref);
    if out.iter().any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    Ok(out)
}

/// Density of nematic topological charge (degree divided by two), one value
/// per grid node. For symmetry order k use density_from_director.
/// Use try_disclination_density to reject invalid numerical inputs.
///
/// `qxx` and `qxy` are row-major, shaped `(ny, nx)`. `s_ref` is the order
/// parameter far from any core, the `S_N` of the normalisation; pass the
/// asymptotic or median magnitude of the field, not its value at a core.
///
/// The cell area is taken as one, so the sum over any region is the charge
/// enclosed by it directly.
pub fn disclination_density(
    qxx: &[Real],
    qxy: &[Real],
    nx: usize,
    ny: usize,
    s_ref: Real,
) -> Vec<Real> {
    try_disclination_density(qxx, qxy, nx, ny, s_ref).expect("invalid nematic density input")
}

fn compute_disclination_density(
    qxx: &[Real],
    qxy: &[Real],
    nx: usize,
    ny: usize,
    s_ref: Real,
) -> Vec<Real> {
    let mut rho = vec![0.0; nx * ny];
    let scale = 2.0 / (PI * s_ref * s_ref);

    // Central differences inside, one sided on the border, which is the same
    // convention as a gradient taken with a spacing of one.
    let at = |f: &[Real], r: usize, c: usize| f[r * nx + c];
    let ddx = |f: &[Real], r: usize, c: usize| {
        if c == 0 {
            at(f, r, 1) - at(f, r, 0)
        } else if c == nx - 1 {
            at(f, r, nx - 1) - at(f, r, nx - 2)
        } else {
            0.5 * (at(f, r, c + 1) - at(f, r, c - 1))
        }
    };
    let ddy = |f: &[Real], r: usize, c: usize| {
        if r == 0 {
            at(f, 1, c) - at(f, 0, c)
        } else if r == ny - 1 {
            at(f, ny - 1, c) - at(f, ny - 2, c)
        } else {
            0.5 * (at(f, r + 1, c) - at(f, r - 1, c))
        }
    };

    for r in 0..ny {
        for c in 0..nx {
            let jac = ddx(qxx, r, c) * ddy(qxy, r, c) - ddy(qxx, r, c) * ddx(qxy, r, c);
            rho[r * nx + c] = scale * jac;
        }
    }
    rho
}

/// Density from an angle field and its order parameter magnitude.
///
/// `thetas` are director angles and `s` the magnitude of the k-atic order at the
/// same points, which for an image is the structure tensor coherence. `k` is the
/// symmetry order, 2 for a nematic.
///
/// A constant `s` still returns the right charge, but concentrated onto the core
/// cells rather than spread over them. See the module documentation.
pub fn density_from_director(
    thetas: &[Real],
    s: &[Real],
    nx: usize,
    ny: usize,
    k: u32,
    s_ref: Real,
) -> Vec<Real> {
    try_density_from_director(thetas, s, nx, ny, k, s_ref).expect("invalid k-atic density input")
}

/// Checked k-atic density. The lifted phase is k*theta; a degree-n
/// map has charge n/k. The nematic Jacobian normalization must therefore
/// be multiplied by 2/k when reused for an arbitrary symmetry order.
pub fn try_density_from_director(
    thetas: &[Real],
    s: &[Real],
    nx: usize,
    ny: usize,
    k: u32,
    s_ref: Real,
) -> Result<Vec<Real>, DensityError> {
    let n = nx.checked_mul(ny).ok_or(DensityError::Shape)?;
    if nx < 3 || ny < 3 || thetas.len() != n || s.len() != n {
        return Err(DensityError::Shape);
    }
    if k == 0 || s.iter().any(|m| *m < 0.0) {
        return Err(DensityError::Parameter);
    }
    if thetas.iter().chain(s).any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    let k = k as Real;
    let period = 2.0 * PI / k;
    let qxx: Vec<Real> = thetas
        .iter()
        .zip(s)
        .map(|(&t, &m)| 0.5 * m * (k * t.rem_euclid(period)).cos())
        .collect();
    let qxy: Vec<Real> = thetas
        .iter()
        .zip(s)
        .map(|(&t, &m)| 0.5 * m * (k * t.rem_euclid(period)).sin())
        .collect();
    let mut rho = try_disclination_density(&qxx, &qxy, nx, ny, s_ref)?;
    for value in &mut rho {
        *value *= 2.0 / k;
    }
    if rho.iter().any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    Ok(rho)
}

/// Cores located as regions of the density, with sub-pixel centres.
///
/// A region is grown from cells whose density exceeds `rel` of the largest
/// magnitude on the grid, split by sign so that a nearby pair stays two regions.
/// Its
/// charge is the integral over the region and its position the centroid weighted
/// by density, which places the core between grid points rather than on one.
///
/// `min_charge` rejects a region whose integrated charge is too small to be a
/// defect. It is a threshold on a physical quantity that is quantised, unlike a
/// threshold on accumulated holonomy, so 0.2 keeps half-integer cores and
/// discards the rest.
pub fn locate_defects_from_density(
    rho: &[Real],
    nx: usize,
    ny: usize,
    rel: Real,
    min_charge: Real,
) -> Vec<Defect> {
    try_locate_defects_from_density(rho, nx, ny, rel, min_charge)
        .expect("invalid density localization input")
}

/// Checked localization of above-threshold connected density regions.
/// Charge is an approximate integral over the retained region only.
pub fn try_locate_defects_from_density(
    rho: &[Real],
    nx: usize,
    ny: usize,
    rel: Real,
    min_charge: Real,
) -> Result<Vec<Defect>, DensityError> {
    let n = nx.checked_mul(ny).ok_or(DensityError::Shape)?;
    if nx == 0 || ny == 0 || rho.len() != n {
        return Err(DensityError::Shape);
    }
    if !rel.is_finite() || rel <= 0.0 || rel > 1.0 || !min_charge.is_finite() || min_charge < 0.0 {
        return Err(DensityError::Parameter);
    }
    if rho.iter().any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    let out = compute_locate_defects_from_density(rho, nx, ny, rel, min_charge);
    if out.iter().any(|d| {
        !d.charge.is_finite() || !d.angle.is_finite() || d.position.iter().any(|x| !x.is_finite())
    }) {
        return Err(DensityError::NonFinite);
    }
    Ok(out)
}

fn compute_locate_defects_from_density(
    rho: &[Real],
    nx: usize,
    ny: usize,
    rel: Real,
    min_charge: Real,
) -> Vec<Defect> {
    let peak = rho.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if peak <= 0.0 {
        return Vec::new();
    }
    let cut = rel * peak;
    let mut seen = vec![false; nx * ny];
    let mut out = Vec::new();

    for start in 0..nx * ny {
        if seen[start] || rho[start].abs() < cut {
            continue;
        }
        let sign = rho[start].signum();
        let mut stack = vec![start];
        let mut cells = Vec::new();
        seen[start] = true;
        while let Some(i) = stack.pop() {
            cells.push(i);
            let (r, c) = (i / nx, i % nx);
            let push = |rr: usize, cc: usize, stack: &mut Vec<usize>, seen: &mut Vec<bool>| {
                let j = rr * nx + cc;
                if !seen[j] && rho[j].abs() >= cut && rho[j].signum() == sign {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if r > 0 {
                push(r - 1, c, &mut stack, &mut seen);
            }
            if r + 1 < ny {
                push(r + 1, c, &mut stack, &mut seen);
            }
            if c > 0 {
                push(r, c - 1, &mut stack, &mut seen);
            }
            if c + 1 < nx {
                push(r, c + 1, &mut stack, &mut seen);
            }
        }

        // Integrate only the connected above-threshold region. The excluded
        // tail may bias the estimated charge; it is not exact quantisation.
        let charge: Real = cells.iter().map(|&i| rho[i]).sum();
        if charge.abs() < min_charge {
            continue;
        }
        let wsum: Real = cells.iter().map(|&i| rho[i].abs()).sum();
        let cy: Real = cells
            .iter()
            .map(|&i| (i / nx) as Real * rho[i].abs())
            .sum::<Real>()
            / wsum;
        let cx: Real = cells
            .iter()
            .map(|&i| (i % nx) as Real * rho[i].abs())
            .sum::<Real>()
            / wsum;
        out.push(Defect {
            position: [cy, cx],
            charge,
            // The holonomy a loop round this core would return, so that a defect
            // from either route carries the same field.
            angle: 2.0 * PI * charge,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A core of charge `q` on a grid with an even count, so that no sample
    /// lands on the singularity, with an order parameter that dips to zero at
    /// the core as a real one does.
    fn core(q: Real, n: usize, half_width: Real, a: Real) -> (Vec<Real>, Vec<Real>) {
        let mut thetas = vec![0.0; n * n];
        let mut s = vec![0.0; n * n];
        let step = 2.0 * half_width / (n as Real - 1.0);
        for r in 0..n {
            for c in 0..n {
                let y = -half_width + step * r as Real;
                let x = -half_width + step * c as Real;
                let rad = y.hypot(x);
                thetas[r * n + c] = q * y.atan2(x);
                s[r * n + c] = (rad / a).tanh();
            }
        }
        (thetas, s)
    }

    #[test]
    fn half_integer_cores_integrate_to_their_charge() {
        for q in [0.5, -0.5, 1.0, -1.0] {
            let (thetas, s) = core(q, 240, 10.0, 1.0);
            let rho = density_from_director(&thetas, &s, 240, 240, 2, 1.0);
            let total: Real = rho.iter().sum();
            assert!((total - q).abs() < 0.02, "charge {q} integrated to {total}");
        }
    }

    #[test]
    fn uniform_field_has_no_density() {
        let n = 60;
        let thetas = vec![0.7; n * n];
        let s = vec![1.0; n * n];
        let rho = density_from_director(&thetas, &s, n, n, 2, 1.0);
        let total: Real = rho.iter().map(|v| v.abs()).sum();
        assert!(total < 1e-9, "uniform field gave density {total}");
    }

    /// Number of cells holding nine tenths of the total magnitude.
    fn support(rho: &[Real]) -> usize {
        let mut v: Vec<Real> = rho.iter().map(|x| x.abs()).collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let target = 0.9 * v.iter().sum::<Real>();
        let mut acc = 0.0;
        for (i, x) in v.iter().enumerate() {
            acc += x;
            if acc >= target {
                return i + 1;
            }
        }
        v.len()
    }

    #[test]
    fn constant_order_parameter_keeps_the_charge_but_loses_the_spread() {
        // The charge survives a constant S, because the core is singular however
        // the magnitude behaves. What is lost is the diffuseness: the density
        // falls back onto a handful of cells, which is the delta function the
        // holonomy route already had.
        let n = 240;
        let (thetas, s_var) = core(0.5, n, 10.0, 1.0);
        let flat = vec![1.0; n * n];

        let rho_flat = density_from_director(&thetas, &flat, n, n, 2, 1.0);
        let rho_var = density_from_director(&thetas, &s_var, n, n, 2, 1.0);

        let q_flat: Real = rho_flat.iter().sum();
        let q_var: Real = rho_var.iter().sum();
        assert!(
            (q_flat - 0.5).abs() < 0.02,
            "constant S gave charge {q_flat}"
        );
        assert!((q_var - 0.5).abs() < 0.02, "varying S gave charge {q_var}");

        let (n_flat, n_var) = (support(&rho_flat), support(&rho_var));
        assert!(
            n_var > 20 * n_flat,
            "expected the varying-S density to be far more spread, got \
             {n_var} cells against {n_flat}"
        );
    }

    #[test]
    fn a_core_is_located_between_grid_points() {
        let n = 240;
        let (thetas, s) = core(0.5, n, 10.0, 1.0);
        let rho = density_from_director(&thetas, &s, n, n, 2, 1.0);
        let found = locate_defects_from_density(&rho, n, n, 0.05, 0.2);
        assert_eq!(found.len(), 1, "expected one core, got {}", found.len());
        let d = &found[0];
        assert!((d.charge - 0.5).abs() < 0.05, "charge was {}", d.charge);
        // The core sits at the centre of the grid, which for an even count lies
        // halfway between the two middle samples.
        let mid = (n as Real - 1.0) / 2.0;
        assert!(
            (d.position[0] - mid).abs() < 1.0 && (d.position[1] - mid).abs() < 1.0,
            "core placed at {:?}, expected near {mid}",
            d.position
        );
    }

    #[test]
    fn a_pair_is_not_merged() {
        // One core of each sign, far enough apart to be separate regions.
        let n = 240;
        let half = 10.0;
        let step = 2.0 * half / (n as Real - 1.0);
        let mut thetas = vec![0.0; n * n];
        let mut s = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let y = -half + step * r as Real;
                let x = -half + step * c as Real;
                let (r1, r2) = ((y).hypot(x + 5.0), (y).hypot(x - 5.0));
                thetas[r * n + c] = 0.5 * (y).atan2(x + 5.0) - 0.5 * (y).atan2(x - 5.0);
                s[r * n + c] = (r1 / 1.0).tanh() * (r2 / 1.0).tanh();
            }
        }
        let rho = density_from_director(&thetas, &s, n, n, 2, 1.0);
        let found = locate_defects_from_density(&rho, n, n, 0.05, 0.2);
        assert_eq!(found.len(), 2, "expected two cores, got {}", found.len());
        let total: Real = found.iter().map(|d| d.charge).sum();
        assert!(
            total.abs() < 0.1,
            "pair should be neutral, summed to {total}"
        );
        assert!(
            found.iter().any(|d| d.charge > 0.0) && found.iter().any(|d| d.charge < 0.0),
            "expected one core of each sign"
        );
    }
}
