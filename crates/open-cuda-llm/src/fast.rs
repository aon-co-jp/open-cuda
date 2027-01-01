//! 省メモリー CPU 推論の高速経路(INT8、1トークンずつ)。
//! x86 では実行時に AVX2+FMA を調べ、あれば同じコードをその命令で動かす。
//! Fast INT8 paths for one-token-at-a-time CPU decoding (AVX2+FMA when available).
use rayon::prelude::*;

macro_rules! simd {
    ($name:ident, $imp:ident, ($($a:ident: $t:ty),*) -> $r:ty) => {
        pub(crate) fn $name($($a: $t),*) -> $r {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide($($a: $t),*) -> $r { $imp($($a),*) }
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: the CPU features were just checked.
                    return unsafe { wide($($a),*) };
                }
            }
            $imp($($a),*)
        }
    };
}

#[inline(always)]
fn axpy_i8_imp(out: &mut [f32], row: &[i8], s: f32) -> () {
    for (o, &w) in out.iter_mut().zip(row) {
        *o += s * w as f32;
    }
}
simd!(axpy_i8, axpy_i8_imp, (out: &mut [f32], row: &[i8], s: f32) -> ());

#[inline(always)]
fn dot_i8_imp(x: &[f32], row: &[i8]) -> f32 {
    let n = x.len().min(row.len());
    let (x, row) = (&x[..n], &row[..n]);
    let mut acc = [0f32; 16];
    for (a, b) in x.chunks_exact(16).zip(row.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += a[i] * b[i] as f32;
        }
    }
    let tail: f32 = x.chunks_exact(16).remainder().iter().zip(row.chunks_exact(16).remainder()).map(|(a, &b)| a * b as f32).sum();
    acc.iter().sum::<f32>() + tail
}
simd!(dot_i8, dot_i8_imp, (x: &[f32], row: &[i8]) -> f32);

/// `x (k)` × INT8 weights (`k × n`, one scale per row of `n`).
pub(crate) fn matvec_i8(x: &[f32], data: &[i8], scales: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    // Small products are not worth waking the thread pool for.
    let chunk = if x.len() * n < 200_000 { n.max(1) } else { n.div_ceil(rayon::current_num_threads().max(1)).max(64) };
    out.par_chunks_mut(chunk).enumerate().for_each(|(c, part)| {
        let j0 = c * chunk;
        for (i, (&xi, &s)) in x.iter().zip(scales).enumerate() {
            if xi != 0.0 {
                axpy_i8(part, &data[i * n + j0..i * n + j0 + part.len()], xi * s);
            }
        }
    });
    out
}

/// Embedding table kept as INT8 with one scale per token (about a quarter of f32).
pub(crate) struct EmbedQ {
    data: Vec<i8>,
    scales: Vec<f32>,
    hidden: usize,
}

impl EmbedQ {
    pub(crate) fn new(table: &[f32], hidden: usize) -> Self {
        let mut data = Vec::with_capacity(table.len());
        let mut scales = Vec::with_capacity(table.len() / hidden);
        for row in table.chunks_exact(hidden) {
            let m = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if m == 0.0 { 1.0 } else { m / 127.0 };
            scales.push(s);
            data.extend(row.iter().map(|&v| (v / s).round().clamp(-127.0, 127.0) as i8));
        }
        Self { data, scales, hidden }
    }

    pub(crate) fn row(&self, token: usize) -> Vec<f32> {
        let s = self.scales[token];
        self.data[token * self.hidden..(token + 1) * self.hidden].iter().map(|&v| v as f32 * s).collect()
    }

    /// Tied output head: one logit per token.
    pub(crate) fn logits(&self, x: &[f32]) -> Vec<f32> {
        self.data.par_chunks(self.hidden).zip(self.scales.par_iter()).with_min_len(1024).map(|(row, &s)| dot_i8(x, row) * s).collect()
    }
}

/// softmax(scores) in place.
pub(crate) fn softmax(s: &mut [f32]) {
    let m = s.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
    let mut sum = 0.0;
    for v in s.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in s.iter_mut() {
        *v /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_and_dot_match_plain_loops() {
        let (k, n) = (37, 5003);
        let data: Vec<i8> = (0..k * n).map(|i| (i * 7 % 255) as i32 as i8).collect();
        let scales: Vec<f32> = (0..k).map(|i| 0.001 * (i + 1) as f32).collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.31).sin()).collect();
        let got = matvec_i8(&x, &data, &scales, n);
        for j in [0, 1, n / 2, n - 1] {
            let want: f32 = (0..k).map(|i| x[i] * scales[i] * data[i * n + j] as f32).sum();
            assert!((got[j] - want).abs() < 1e-2, "{j}: {} {want}", got[j]);
        }
        let want: f32 = x.iter().zip(&data[..k]).map(|(a, &b)| a * b as f32).sum();
        assert!((dot_i8(&x, &data[..k]) - want).abs() < 1e-2);
    }
}
