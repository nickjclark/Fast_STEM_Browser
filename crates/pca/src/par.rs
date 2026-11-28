//! How many cores a piece of linear algebra is given.
//!
//! faer spreads every call over all of the pool's threads unless told otherwise. A small call
//! then spends its time waiting for every core, and when any core is busy with another program
//! that wait is a whole scheduler time slice (about 15 ms on Windows) at each of the call's
//! steps. Measured on a 4D-STEM scan binned 4 x 4 (64770 x 16384), with a quarter of a 32-thread
//! PC busy elsewhere: NMF took 27 s with every product and QR on every core, 2.4 s sized by this
//! rule; PCA's four QRs of 64770 x 18 took 3 s, against milliseconds on one core.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::{householder, qr::no_pivoting::factor};
use faer::traits::ComplexField;
use faer::{Conj, Mat, Par};

/// The cores worth giving `macs` multiply-adds: one for each 8 million (a few milliseconds of
/// work), so small products run on one core and large ones on the whole pool.
pub fn par_for(macs: usize) -> Par {
    let t = (macs >> 23).min(rayon::current_num_threads());
    if t <= 1 { Par::Seq } else { Par::rayon(t) }
}

/// An orthonormal basis of the columns of `z` (the thin Q of its QR), on the cores its size is
/// worth. The same result as `z.qr().compute_thin_Q()`, which uses every core.
pub fn thin_q<T: ComplexField + From<f32>>(z: &Mat<T>) -> Mat<T> {
    let (m, n) = z.shape();
    if m < n || n == 0 {
        return z.qr().compute_thin_Q();
    }
    let par = par_for(m * n * n);
    let bs = factor::recommended_block_size::<T>(m, n);
    let mut qr = z.to_owned();
    let mut coeff = Mat::<T>::zeros(bs, n);
    factor::qr_in_place(
        qr.as_mut(),
        coeff.as_mut(),
        par,
        MemStack::new(&mut MemBuffer::new(factor::qr_in_place_scratch::<T>(m, n, bs, par, Default::default()))),
        Default::default(),
    );
    // The Householder basis: below the diagonal as factored, ones on it, zeros above.
    for j in 0..n {
        for i in 0..j {
            qr[(i, j)] = T::from(0.0);
        }
        qr[(j, j)] = T::from(1.0);
    }
    let mut q = Mat::<T>::identity(m, n);
    householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr.as_ref(),
        coeff.as_ref(),
        Conj::No,
        q.as_mut(),
        par,
        MemStack::new(&mut MemBuffer::new(householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(m, bs, n))),
    );
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_q_matches_faers_own_and_is_orthonormal() {
        let z = Mat::<f64>::from_fn(5000, 12, |i, j| (((i * 31 + j * 17) % 97) as f64).sin() + if i == j { 3.0 } else { 0.0 });
        let a = thin_q(&z);
        let b = z.qr().compute_thin_Q();
        let mut worst = 0.0f64;
        for i in 0..z.nrows() {
            for j in 0..z.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        assert!(worst < 1e-12, "differs from faer's QR by {worst}");
        let g = a.transpose() * &a;
        for i in 0..12 {
            for j in 0..12 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((g[(i, j)] - want).abs() < 1e-12);
            }
        }
        let z32 = Mat::<f32>::from_fn(300, 4, |i, j| ((i + 3 * j) % 7) as f32 + if i == j { 2.0 } else { 0.0 });
        let q32 = thin_q(&z32);
        let g32 = q32.transpose() * &q32;
        assert!((g32[(2, 2)] - 1.0).abs() < 1e-5 && g32[(1, 3)].abs() < 1e-5);
    }

    #[test]
    fn small_products_run_on_one_core() {
        assert!(matches!(par_for(1000), Par::Seq));
        assert!(matches!(par_for(15 << 20), Par::Seq));
        if rayon::current_num_threads() > 1 {
            assert!(matches!(par_for(1 << 40), Par::Rayon(_)));
        }
    }
}
