//! Optional acceleration for moments.py. Keep the block order identical.

/// # Safety
/// `input` contains two contiguous rows of n doubles. `out` holds three doubles.
#[no_mangle]
pub unsafe extern "C" fn l2_products_v1(input: *const f64, n: usize, out: *mut f64) {
    let (x, y) = unsafe { std::slice::from_raw_parts(input, 2 * n) }.split_at(n);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    let mut i = 0;
    while i < n {
        let size = match n - i {
            1024.. => 512,
            k @ 513.. => k.div_ceil(2),
            k => k,
        };
        let (mut sx, mut sxy, mut sy) = (0.0, 0.0, 0.0);
        for j in i..i + size {
            sx = x[j].mul_add(x[j], sx);
            sxy = x[j].mul_add(y[j], sxy);
            sy = y[j].mul_add(y[j], sy);
        }
        xx += sx;
        xy += sxy;
        yy += sy;
        i += size;
    }
    unsafe { std::ptr::copy_nonoverlapping([xx, xy, yy].as_ptr(), out, 3) };
}
