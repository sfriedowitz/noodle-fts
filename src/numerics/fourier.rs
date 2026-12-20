//! Fourier frequencies and wavevector grids for real-valued fields.
use itertools::{Itertools, iproduct};
use ndarray::Array2;

use super::math::TWO_PI;

pub fn fftshift_index(idx: usize, n: usize) -> f64 {
    if idx < n.div_ceil(2) {
        idx as f64
    } else {
        idx as f64 - n as f64
    }
}

pub fn fftfreq(n: usize, d: Option<f64>) -> impl Iterator<Item = f64> + Clone {
    let d = d.unwrap_or(1.0);
    let norm = d * n as f64;
    (0..n).map(move |i| fftshift_index(i, n) / norm)
}

pub fn rfftfreq(n: usize, d: Option<f64>) -> impl Iterator<Item = f64> + Clone {
    let d = d.unwrap_or(1.0);
    let norm = d * n as f64;
    (0..n / 2 + 1).map(move |i| i as f64 / norm)
}

pub fn kvecs_1d(nx: usize) -> Array2<f64> {
    let dx = 1.0 / (TWO_PI * nx as f64);
    let freq_x = rfftfreq(nx, Some(dx));
    iproduct!(freq_x).map(|(kx,)| [kx]).collect_vec().into()
}

pub fn kvecs_2d(nx: usize, ny: usize) -> Array2<f64> {
    let dx = 1.0 / (TWO_PI * nx as f64);
    let dy = 1.0 / (TWO_PI * ny as f64);

    let freq_x = fftfreq(nx, Some(dx));
    let freq_y = rfftfreq(ny, Some(dy));

    iproduct!(freq_x, freq_y)
        .map(|(kx, ky)| [kx, ky])
        .collect_vec()
        .into()
}

pub fn kvecs_3d(nx: usize, ny: usize, nz: usize) -> Array2<f64> {
    let dx = 1.0 / (TWO_PI * nx as f64);
    let dy = 1.0 / (TWO_PI * ny as f64);
    let dz = 1.0 / (TWO_PI * nz as f64);

    let freq_x = fftfreq(nx, Some(dx));
    let freq_y = fftfreq(ny, Some(dy));
    let freq_z = rfftfreq(nz, Some(dz));

    iproduct!(freq_x, freq_y, freq_z)
        .map(|(kx, ky, kz)| [kx, ky, kz])
        .collect_vec()
        .into()
}

#[cfg(test)]
mod tests {

    use ndarray::Array1;

    use super::*;

    #[test]
    fn test_fftfreq() {
        let got = Array1::from_iter(fftfreq(4, Some(0.25)));
        let expected = Array1::from_vec(vec![0.0, 1.0, -2.0, -1.0]);
        assert!(got.abs_diff_eq(&expected, 1e-8));
    }

    #[test]
    fn test_rfftfreq() {
        let got = Array1::from_iter(rfftfreq(4, Some(0.25)));
        let expected = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        assert!(got.abs_diff_eq(&expected, 1e-8));
    }
}
