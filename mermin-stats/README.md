# mermin-stats

Spatial statistics, correlation functions and hypothesis testing for orientational order. Part of the [mermin](https://crates.io/crates/mermin) library.

## Features

- Orientational correlation function: G_k(r) = <cos(k * (theta_i - theta_j))> binned by pairwise centroid distance, with exponential fit for correlation length xi_k
- Ripley's K-function: spatial clustering analysis for defect point patterns, with Besag's L(r) = sqrt(K(r)/pi) - r transformation and isotropic edge correction
- Spatial block bootstrap: confidence intervals under spatial autocorrelation (block size matched to the correlation length; the ordinary bootstrap assumes independence)
- Permutation tests: two-sample comparison of conditions against a null distribution built by shuffling condition labels, with individual cells left in place

## Spatial block bootstrap

Cells in a tissue are spatially correlated. The ordinary bootstrap treats each cell as independent and underestimates uncertainty. The spatial block bootstrap divides the domain into blocks comparable in size to the correlation length and resamples blocks with replacement, which keeps within-block correlations.

## Usage

```rust
use mermin::stats::{orientational_correlation, permutation_test};

let corr = orientational_correlation(&centroids, &thetas, 2, 500.0, 20);
println!("correlation length: {:.1} um", corr.correlation_length);

let result = permutation_test(&ctrl_values, &treated_values, |a, b| {
    let ma: f64 = a.iter().sum::<f64>() / a.len() as f64;
    let mb: f64 = b.iter().sum::<f64>() / b.len() as f64;
    ma - mb
}, 9999, 42);
println!("p = {:.4}", result.p_value);
```

## License

MIT
