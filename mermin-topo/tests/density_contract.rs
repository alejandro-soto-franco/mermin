//! Independent analytic k-atic charge normalization controls.
use mermin_topo::density_from_director;

#[test]
fn kth_order_has_charge_one_over_k() {
    let n = 160;
    for k in [1_u32, 2, 4, 6] {
        for sign in [-1., 1.] {
            for winding in [1., 2.] {
                let expected = sign * winding / f64::from(k);
                let mut theta = Vec::new();
                let mut order = Vec::new();
                for r in 0..n {
                    for c in 0..n {
                        let x = -8. + 16. * c as f64 / (n - 1) as f64;
                        let y = -8. + 16. * r as f64 / (n - 1) as f64;
                        theta.push(expected * y.atan2(x));
                        order.push(x.hypot(y).tanh());
                    }
                }
                let q = density_from_director(&theta, &order, n, n, k, 1.)
                    .iter()
                    .sum::<f64>();
                assert!(
                    (q - expected).abs() < 0.025,
                    "k={k} winding={winding} expected={expected}, got={q}"
                );
            }
        }
    }
}

#[test]
fn checked_density_rejects_bad_inputs() {
    use mermin_topo::{DensityError, try_density_from_director, try_disclination_density};
    let t = [0.; 9];
    let s = [1.; 9];
    assert_eq!(
        try_density_from_director(&t, &s, 3, 3, 0, 1.).unwrap_err(),
        DensityError::Parameter
    );
    assert_eq!(
        try_density_from_director(&t[..8], &s, 3, 3, 2, 1.).unwrap_err(),
        DensityError::Shape
    );
    assert_eq!(
        try_density_from_director(&t, &s, 3, 3, 2, f64::NAN).unwrap_err(),
        DensityError::Parameter
    );
    assert_eq!(
        try_density_from_director(&[f64::NAN; 9], &s, 3, 3, 2, 1.).unwrap_err(),
        DensityError::NonFinite
    );
    assert_eq!(
        try_disclination_density(&t, &s, usize::MAX, usize::MAX, 1.).unwrap_err(),
        DensityError::Shape
    );
}

#[test]
fn shared_plaquette_integrals_match_independent_boundary() {
    use mermin_topo::try_plaquette_charge;
    let (nx, ny) = (9, 7);
    let x: Vec<_> = (0..nx * ny)
        .map(|i| ((i * 13 + 2) % 17) as f64 - 8.)
        .collect();
    let y: Vec<_> = (0..nx * ny)
        .map(|i| ((i * 7 + 5) % 19) as f64 - 9.)
        .collect();
    let cross = |i: usize, j: usize| x[i] * y[j] - y[i] * x[j];
    let mut boundary = 0.;
    for c in 0..nx - 1 {
        boundary += cross(c, c + 1);
        boundary += cross((ny - 1) * nx + c + 1, (ny - 1) * nx + c);
    }
    for r in 0..ny - 1 {
        boundary += cross(r * nx + nx - 1, (r + 1) * nx + nx - 1);
        boundary += cross((r + 1) * nx, r * nx);
    }
    for k in [1, 2, 4, 6] {
        let open = try_plaquette_charge(&x, &y, nx, ny, k, 2., false).unwrap();
        assert_eq!((open.nx, open.ny), (nx - 1, ny - 1));
        let expected = boundary * 2. / (std::f64::consts::PI * f64::from(k) * 4.);
        assert!((open.charge.iter().sum::<f64>() - expected).abs() < 1e-10);
        let periodic = try_plaquette_charge(&x, &y, nx, ny, k, 2., true).unwrap();
        assert_eq!((periodic.nx, periodic.ny), (nx, ny));
        assert!(periodic.charge.iter().sum::<f64>().abs() < 1e-10);
        assert!(periodic.charge.iter().any(|a| a.abs() > 0.1));
    }
}
