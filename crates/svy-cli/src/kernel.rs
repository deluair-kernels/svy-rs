use std::{hint::black_box, time::Instant};
use svy_core::sdr_mean;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let threads = args[2].parse().unwrap();
    let a: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let n = a.len() / 82;
    let mut times = vec![];
    for i in 0..13 {
        let start = Instant::now();
        let e = black_box(sdr_mean(&a[..n], &a[n..2 * n], &a[2 * n..], threads).unwrap());
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if i >= 2 {
            times.push(ms);
        }
        if i == 12 {
            println!(
                "{{\"ms\":{:?},\"checksum\":[{:?},{:?}]}}",
                times, e.point[0], e.covariance[0]
            );
        }
    }
}
