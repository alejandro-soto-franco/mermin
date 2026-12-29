//! Cell-integrated order-parameter charge via oriented bond integrals.
//!
//! For z=(Qxx,Qxy)/S_ref, the linear interpolation on an oriented edge
//! gives the exact integral of z_x dz_y-z_y dz_x along that edge.
//! The signed shoelace sum around a cell, normalized by 2/(pi*k),
//! estimates n/k when its boundary resolves a constant-magnitude degree-n
//! lifted field. A finite region with variable boundary magnitude need not
//! have a quantized integral. Interior shared edge contributions cancel
//! algebraically; on a periodic grid the entire sum vanishes up to roundoff.

use crate::disclination_density::DensityError;
use mermin_core::Real;
use std::f64::consts::PI;

/// Row-major cell integrals, with explicit cell dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaquetteCharge {
    /// Number of cell columns.
    pub nx: usize,
    /// Number of cell rows.
    pub ny: usize,
    /// Whether the grid wraps at both seams.
    pub periodic: bool,
    /// The normalized signed integral for each cell.
    pub charge: Vec<Real>,
}

/// Compute normalized polygon integrals on shared oriented Q-space edges.
///
/// Inputs are row-major vertex fields. An open (nx,ny) grid has
/// (nx-1,ny-1) cells; a periodic one has (nx,ny). This is a geometric
/// integral, not a thresholded detector or an exactly quantized winding.
pub fn try_plaquette_charge(
    qxx: &[Real],
    qxy: &[Real],
    nx: usize,
    ny: usize,
    k: u32,
    s_ref: Real,
    periodic: bool,
) -> Result<PlaquetteCharge, DensityError> {
    let n = nx.checked_mul(ny).ok_or(DensityError::Shape)?;
    if nx < 2 || ny < 2 || qxx.len() != n || qxy.len() != n {
        return Err(DensityError::Shape);
    }
    if k == 0 || !s_ref.is_finite() || s_ref <= 0.0 {
        return Err(DensityError::Parameter);
    }
    if qxx.iter().chain(qxy).any(|v| !v.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    let q: Vec<_> = qxx
        .iter()
        .zip(qxy)
        .map(|(&x, &y)| (x / s_ref, y / s_ref))
        .collect();
    let cross = |i: usize, j: usize| q[i].0 * q[j].1 - q[i].1 * q[j].0;
    let mut h = vec![0.; n];
    let mut v = vec![0.; n];
    for r in 0..ny {
        for c in 0..nx {
            let i = r * nx + c;
            if periodic || c + 1 < nx {
                h[i] = cross(i, r * nx + (c + 1) % nx);
            }
            if periodic || r + 1 < ny {
                v[i] = cross(i, ((r + 1) % ny) * nx + c);
            }
        }
    }
    if h.iter().chain(&v).any(|x| !x.is_finite()) {
        return Err(DensityError::NonFinite);
    }
    let (cx, cy) = if periodic { (nx, ny) } else { (nx - 1, ny - 1) };
    let mut charge = Vec::with_capacity(cx * cy);
    let scale = 2.0 / (PI * f64::from(k));
    for r in 0..cy {
        for c in 0..cx {
            let i = r * nx + c;
            let right = r * nx + (c + 1) % nx;
            let bottom = ((r + 1) % ny) * nx + c;
            let value = scale * (h[i] + v[right] - h[bottom] - v[i]);
            if !value.is_finite() {
                return Err(DensityError::NonFinite);
            }
            charge.push(value);
        }
    }
    Ok(PlaquetteCharge {
        nx: cx,
        ny: cy,
        periodic,
        charge,
    })
}
