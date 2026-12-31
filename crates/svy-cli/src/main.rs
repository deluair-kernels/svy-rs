use std::io::{self, BufRead};
use svy_core::*;
fn main() {
    if let Err(e) = run() {
        eprintln!("svy: {e}");
        std::process::exit(2)
    }
}
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "usage: svy mean|total|ols|logit|poisson|quantile [taylor|brr|fay|jkn|bootstrap|sdr] [tau bandwidth]\nstdin numeric CSV, no header: stratum,psu,fraction,weight,domain,y[,x...] (sdr mean: trailing replicate weights)";
    if args.first().is_none_or(|x| x == "--help") {
        println!("{usage}");
        return Ok(());
    }
    let method = args.get(1).map_or("taylor", String::as_str);
    let (mut h, mut u, mut f, mut w, mut d, mut y, mut x) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut cols = None;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split(',').map(str::trim).collect();
        if fields.len() < 6 || cols.is_some_and(|p| p != fields.len()) {
            return Err(usage.into());
        }
        cols = Some(fields.len());
        h.push(fields[0].parse()?);
        u.push(fields[1].parse()?);
        f.push(fields[2].parse()?);
        w.push(fields[3].parse()?);
        d.push(match fields[4] {
            "0" => false,
            "1" => true,
            _ => return Err("expected domain 0/1".into()),
        });
        y.push(fields[5].parse()?);
        for v in &fields[6..] {
            x.push(v.parse()?);
        }
    }
    let design = Design::new(
        &w,
        &[Stage {
            strata: &h,
            units: &u,
            fractions: Some(&f),
        }],
        Lonely::Error,
    )?;
    let p = cols.ok_or(usage)? - 6;
    let threads = std::thread::available_parallelism()?.get();
    fn fit(
        m: &impl Model,
        design: &Design,
        d: &[bool],
        method: &str,
        threads: usize,
    ) -> Result<Estimate> {
        let rep = match method {
            "taylor" => return design.taylor(m, Some(d)),
            "brr" => Method::Brr { fay: 0. },
            "fay" => Method::Brr { fay: 0.5 },
            "jkn" => Method::JKn,
            "bootstrap" => Method::Bootstrap {
                runs: 500,
                seed: 42,
            },
            _ => return Err("unknown replication method"),
        };
        design
            .replicates(rep)?
            .estimate(m, Some(d), threads, Center::Full)
    }
    let e = match args[0].as_str() {
        "mean" if method == "sdr" => {
            let mut a = vec![0.; x.len()];
            for i in 0..w.len() {
                for j in 0..p {
                    a[j * w.len() + i] = x[i * p + j];
                }
            }
            Supplied {
                base: &w,
                weights: &a,
                scales: &vec![4. / p as f64; p],
                df: p,
            }
            .estimate(&Mean(&y), Some(&d), threads, Center::Full)?
        }
        "mean" => fit(&Mean(&y), &design, &d, method, threads)?,
        "total" => fit(&Total(&y), &design, &d, method, threads)?,
        "quantile" => fit(
            &Quantile {
                y: &y,
                tau: args.get(2).ok_or(usage)?.parse()?,
                bandwidth: args.get(3).ok_or(usage)?.parse()?,
            },
            &design,
            &d,
            method,
            threads,
        )?,
        "ols" | "logit" | "poisson" => fit(
            &Glm {
                x: &x,
                y: &y,
                p,
                family: match args[0].as_str() {
                    "ols" => Family::Gaussian,
                    "logit" => Family::Binomial,
                    _ => Family::Poisson,
                },
            },
            &design,
            &d,
            method,
            threads,
        )?,
        _ => return Err(usage.into()),
    };
    println!(
        "{{\"point\":{:?},\"se\":{:?},\"covariance\":{:?},\"df\":{}}}",
        e.point,
        e.se(),
        e.covariance,
        e.df
    );
    Ok(())
}
