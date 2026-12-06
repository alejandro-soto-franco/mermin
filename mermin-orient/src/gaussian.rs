// mermin-orient/src/gaussian.rs

// Performance-critical inner loops use explicit indexing for clarity.
#![allow(clippy::needless_range_loop)]

use mermin_core::{ImageField, Real};
use rayon::prelude::*;

/// 1D Gaussian kernel, truncated at 4*sigma.
fn gaussian_kernel(sigma: Real) -> Vec<Real> {
    let radius = (4.0 * sigma).ceil() as usize;
    let size = 2 * radius + 1;
    let mut kernel = vec![0.0; size];
    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut sum = 0.0;

    for (i, k) in kernel.iter_mut().enumerate().take(size) {
        let x = i as Real - radius as Real;
        *k = (-x * x / two_sigma_sq).exp();
        sum += *k;
    }

    for v in &mut kernel {
        *v /= sum;
    }
    kernel
}

/// Horizontal pass over the interior columns of one row: every column whose
/// whole kernel window lies inside `src`. Columns within `kernel.len() / 2` of
/// either end are left to the caller.
fn convolve_row_interior(src: &[Real], kernel: &[Real], out: &mut [Real]) {
    let radius = kernel.len() / 2;
    let w = src.len();
    assert!(out.len() >= w);
    for col in radius..w.saturating_sub(radius) {
        let mut val = 0.0;
        for (ki, &kv) in kernel.iter().enumerate() {
            // SAFETY: radius <= col < w - radius and ki <= 2 * radius, so
            // col + ki - radius lies in [0, w).
            val += unsafe { *src.get_unchecked(col + ki - radius) } * kv;
        }
        out[col] = val;
    }
}

/// [`convolve_row_interior`] on three rows of one width at once.
fn convolve_row_interior3(src: [&[Real]; 3], kernel: &[Real], out: [&mut [Real]; 3]) {
    let radius = kernel.len() / 2;
    let w = src[0].len();
    assert!(src[1].len() == w && src[2].len() == w);
    let [o1, o2, o3] = out;
    assert!(o1.len() >= w && o2.len() >= w && o3.len() >= w);
    for col in radius..w.saturating_sub(radius) {
        let mut v1 = 0.0;
        let mut v2 = 0.0;
        let mut v3 = 0.0;
        for (ki, &kv) in kernel.iter().enumerate() {
            let idx = col + ki - radius;
            // SAFETY: idx < w as in convolve_row_interior, and all three rows
            // have length w.
            unsafe {
                v1 += *src[0].get_unchecked(idx) * kv;
                v2 += *src[1].get_unchecked(idx) * kv;
                v3 += *src[2].get_unchecked(idx) * kv;
            }
        }
        o1[col] = v1;
        o2[col] = v2;
        o3[col] = v3;
    }
}

/// True when output row `row` of a `w`-wide grid stored in `len` values has
/// its whole vertical kernel window inside the grid.
fn is_interior_row(row: usize, radius: usize, w: usize, len: usize) -> bool {
    w > 0 && row >= radius && row.checked_add(radius).is_some_and(|end| end < len / w)
}

/// Vertical pass for an interior output row of the `w`-wide grid `temp`.
/// Panics unless [`is_interior_row`] holds.
fn convolve_col_interior(temp: &[Real], w: usize, row: usize, kernel: &[Real], out: &mut [Real]) {
    let radius = kernel.len() / 2;
    assert!(is_interior_row(row, radius, w, temp.len()) && out.len() >= w);
    for col in 0..w {
        let mut val = 0.0;
        for (ki, &kv) in kernel.iter().enumerate() {
            // SAFETY: row - radius <= src_row <= row + radius < temp.len() / w
            // and col < w, so src_row * w + col < temp.len().
            let src_row = row + ki - radius;
            val += unsafe { *temp.get_unchecked(src_row * w + col) } * kv;
        }
        out[col] = val;
    }
}

/// [`convolve_col_interior`] on three grids of one size at once.
fn convolve_col_interior3(
    temp: [&[Real]; 3],
    w: usize,
    row: usize,
    kernel: &[Real],
    out: [&mut [Real]; 3],
) {
    let radius = kernel.len() / 2;
    let len = temp[0].len();
    assert!(temp[1].len() == len && temp[2].len() == len);
    assert!(is_interior_row(row, radius, w, len));
    let [r1, r2, r3] = out;
    assert!(r1.len() >= w && r2.len() >= w && r3.len() >= w);
    for col in 0..w {
        let mut v1 = 0.0;
        let mut v2 = 0.0;
        let mut v3 = 0.0;
        for (ki, &kv) in kernel.iter().enumerate() {
            let sr = (row + ki - radius) * w + col;
            // SAFETY: sr < len as in convolve_col_interior, and all three
            // grids have length len.
            unsafe {
                v1 += *temp[0].get_unchecked(sr) * kv;
                v2 += *temp[1].get_unchecked(sr) * kv;
                v3 += *temp[2].get_unchecked(sr) * kv;
            }
        }
        r1[col] = v1;
        r2[col] = v2;
        r3[col] = v3;
    }
}

/// Apply separable Gaussian blur to an ImageField.
/// Parallelised with rayon. Uses zero-padding at boundaries.
pub fn gaussian_blur(field: &ImageField, sigma: Real) -> ImageField {
    if sigma < 0.5 {
        return field.clone();
    }

    let kernel = gaussian_kernel(sigma);
    let radius = kernel.len() / 2;
    let (w, h) = (field.width, field.height);

    // Horizontal pass: each row is independent, parallelise over rows
    let mut temp_data = vec![0.0_f64; w * h];
    temp_data
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, out_row)| {
            let src = &field.data[row * w..(row + 1) * w];

            convolve_row_interior(src, &kernel, out_row);

            // Left boundary
            for col in 0..radius.min(w) {
                let mut val = 0.0;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let src_col = col + ki;
                    if src_col >= radius && src_col - radius < w {
                        val += src[src_col - radius] * kv;
                    }
                }
                out_row[col] = val;
            }

            // Right boundary
            for col in w.saturating_sub(radius)..w {
                let mut val = 0.0;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let src_col = col + ki;
                    if src_col >= radius && src_col - radius < w {
                        val += src[src_col - radius] * kv;
                    }
                }
                out_row[col] = val;
            }
        });

    // Vertical pass: parallelise over columns
    // For cache efficiency, process in column strips
    let mut out_data = vec![0.0_f64; w * h];
    out_data
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, out_row)| {
            if is_interior_row(row, radius, w, temp_data.len()) {
                convolve_col_interior(&temp_data, w, row, &kernel, out_row);
            } else {
                // Boundary rows
                for col in 0..w {
                    let mut val = 0.0;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let src_row_offset = row + ki;
                        if src_row_offset >= radius && src_row_offset - radius < h {
                            val += temp_data[(src_row_offset - radius) * w + col] * kv;
                        }
                    }
                    out_row[col] = val;
                }
            }
        });

    ImageField::new(out_data, w, h)
}

/// Apply Gaussian blur to three fields simultaneously, sharing the kernel computation.
/// This is more efficient than calling gaussian_blur three times because
/// the kernel is computed once and cache pressure is reduced.
pub fn gaussian_blur_triple(
    f1: &ImageField,
    f2: &ImageField,
    f3: &ImageField,
    sigma: Real,
) -> (ImageField, ImageField, ImageField) {
    if sigma < 0.5 {
        return (f1.clone(), f2.clone(), f3.clone());
    }

    let kernel = gaussian_kernel(sigma);
    let radius = kernel.len() / 2;
    let (w, h) = (f1.width, f1.height);
    let n = w * h;

    // Interleave the three fields for better cache usage during vertical pass
    // Horizontal pass for all three
    let mut t1 = vec![0.0_f64; n];
    let mut t2 = vec![0.0_f64; n];
    let mut t3 = vec![0.0_f64; n];

    // Horizontal pass: parallel over rows
    let chunk_size = w;
    t1.par_chunks_mut(chunk_size)
        .zip(t2.par_chunks_mut(chunk_size))
        .zip(t3.par_chunks_mut(chunk_size))
        .enumerate()
        .for_each(|(row, ((o1, o2), o3))| {
            let s1 = &f1.data[row * w..(row + 1) * w];
            let s2 = &f2.data[row * w..(row + 1) * w];
            let s3 = &f3.data[row * w..(row + 1) * w];

            convolve_row_interior3([s1, s2, s3], &kernel, [&mut *o1, &mut *o2, &mut *o3]);

            // Boundaries
            for col in (0..radius.min(w)).chain(w.saturating_sub(radius)..w) {
                let mut v1 = 0.0;
                let mut v2 = 0.0;
                let mut v3 = 0.0;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sc = col + ki;
                    if sc >= radius && sc - radius < w {
                        let idx = sc - radius;
                        v1 += s1[idx] * kv;
                        v2 += s2[idx] * kv;
                        v3 += s3[idx] * kv;
                    }
                }
                o1[col] = v1;
                o2[col] = v2;
                o3[col] = v3;
            }
        });

    // Vertical pass: parallel over rows
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];

    o1.par_chunks_mut(w)
        .zip(o2.par_chunks_mut(w))
        .zip(o3.par_chunks_mut(w))
        .enumerate()
        .for_each(|(row, ((r1, r2), r3))| {
            if is_interior_row(row, radius, w, n) {
                convolve_col_interior3(
                    [&t1, &t2, &t3],
                    w,
                    row,
                    &kernel,
                    [&mut *r1, &mut *r2, &mut *r3],
                );
            } else {
                for col in 0..w {
                    let mut v1 = 0.0;
                    let mut v2 = 0.0;
                    let mut v3 = 0.0;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let sro = row + ki;
                        if sro >= radius && sro - radius < h {
                            let sr = (sro - radius) * w + col;
                            v1 += t1[sr] * kv;
                            v2 += t2[sr] * kv;
                            v3 += t3[sr] * kv;
                        }
                    }
                    r1[col] = v1;
                    r2[col] = v2;
                    r3[col] = v3;
                }
            }
        });

    (
        ImageField::new(o1, w, h),
        ImageField::new(o2, w, h),
        ImageField::new(o3, w, h),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_preserves_constant() {
        let size = 30;
        let field = ImageField::new(vec![5.0; size * size], size, size);
        let blurred = gaussian_blur(&field, 2.0);
        for row in 10..20 {
            for col in 10..20 {
                assert!(
                    (blurred.get(row, col) - 5.0).abs() < 1e-6,
                    "constant field should be unchanged after blur at ({row},{col}), got {}",
                    blurred.get(row, col)
                );
            }
        }
    }

    #[test]
    fn blur_smooths_delta() {
        let mut field = ImageField::zeros(21, 21);
        *field.get_mut(10, 10) = 1.0;
        let blurred = gaussian_blur(&field, 2.0);
        assert!(blurred.get(10, 10) < 0.5, "delta peak should be smoothed");
        assert!(
            blurred.get(10, 11) > 0.0,
            "neighbors should get some signal"
        );
    }

    #[test]
    fn triple_matches_individual() {
        let w = 50;
        let h = 50;
        let f1 = ImageField::new((0..w * h).map(|i| (i as f64) * 0.01).collect(), w, h);
        let f2 = ImageField::new((0..w * h).map(|i| (i as f64) * 0.02).collect(), w, h);
        let f3 = ImageField::new((0..w * h).map(|i| (i as f64) * 0.03).collect(), w, h);

        let (t1, t2, t3) = gaussian_blur_triple(&f1, &f2, &f3, 3.0);
        let s1 = gaussian_blur(&f1, 3.0);
        let s2 = gaussian_blur(&f2, 3.0);
        let s3 = gaussian_blur(&f3, 3.0);

        for i in 0..w * h {
            assert!(
                (t1.data[i] - s1.data[i]).abs() < 1e-12,
                "triple f1 mismatch at {i}"
            );
            assert!(
                (t2.data[i] - s2.data[i]).abs() < 1e-12,
                "triple f2 mismatch at {i}"
            );
            assert!(
                (t3.data[i] - s3.data[i]).abs() < 1e-12,
                "triple f3 mismatch at {i}"
            );
        }
    }
}

/// Bounded model-checking proofs that the unchecked reads stay in bounds
/// (`cargo kani -p mermin-orient`). Kani checks every `get_unchecked` read,
/// every slice index and every arithmetic overflow for all sizes up to the
/// bounds below. The data are zeros: only the indices matter.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Largest row width, grid height and kernel length covered.
    const MAX_W: usize = 6;
    const MAX_H: usize = 6;
    const MAX_K: usize = 5;

    fn any_len(max: usize) -> usize {
        let n: usize = kani::any();
        kani::assume(n <= max);
        n
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn row_interior_reads_in_bounds() {
        let (w, k) = (any_len(MAX_W), any_len(MAX_K));
        let src = vec![0.0; w];
        let kernel = vec![0.0; k];
        let mut out = vec![0.0; w];
        convolve_row_interior(&src, &kernel, &mut out);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn row_interior3_reads_in_bounds() {
        let (w, k) = (any_len(MAX_W), any_len(MAX_K));
        let (a, b, c) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
        let kernel = vec![0.0; k];
        let (mut o1, mut o2, mut o3) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
        convolve_row_interior3([&a, &b, &c], &kernel, [&mut o1, &mut o2, &mut o3]);
    }

    /// Every row the blur sends to the interior path, for any grid, kernel
    /// and row index, including rows past the grid.
    #[kani::proof]
    #[kani::unwind(8)]
    fn col_interior_reads_in_bounds() {
        let (w, h, k) = (any_len(MAX_W), any_len(MAX_H), any_len(MAX_K));
        let row: usize = kani::any();
        let temp = vec![0.0; w * h];
        let kernel = vec![0.0; k];
        kani::assume(is_interior_row(row, k / 2, w, temp.len()));
        let mut out = vec![0.0; w];
        convolve_col_interior(&temp, w, row, &kernel, &mut out);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn col_interior3_reads_in_bounds() {
        let (w, h, k) = (any_len(MAX_W), any_len(MAX_H), any_len(MAX_K));
        let row: usize = kani::any();
        let n = w * h;
        let (a, b, c) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let kernel = vec![0.0; k];
        kani::assume(is_interior_row(row, k / 2, w, n));
        let (mut o1, mut o2, mut o3) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
        convolve_col_interior3([&a, &b, &c], w, row, &kernel, [&mut o1, &mut o2, &mut o3]);
    }

    /// `is_interior_row` never overflows, for any arguments at all.
    #[kani::proof]
    fn interior_row_test_never_overflows() {
        let _ = is_interior_row(kani::any(), kani::any(), kani::any(), kani::any());
    }
}
