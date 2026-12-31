use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};
use svy_core::*;
type CliResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Columns {
    h: Vec<u64>,
    u: Vec<u64>,
    w: Vec<f64>,
    y: Vec<f64>,
    f: Vec<f64>,
    d: Vec<bool>,
    x: Vec<f64>,
}

// Plain unsigned four-column files can skip record decoding. On any
// other syntax, including quoting, restart with the full CSV reader.
fn integer_columns(path: &str, names: &str) -> Option<Columns> {
    let labels: Vec<_> = names.split(',').collect();
    if labels.len() != 4
        || labels
            .iter()
            .enumerate()
            .any(|(i, k)| k.is_empty() || labels[..i].contains(k) || k.contains(['"', '\n', '\r']))
    {
        return None;
    }
    if !std::path::Path::new(path).is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let mut data = bytes.strip_prefix(names.as_bytes())?.strip_prefix(b"\n")?;
    fn field(data: &mut &[u8], delimiter: u8) -> Option<u32> {
        let mut n = 0;
        for (i, &c) in data.iter().enumerate() {
            if c == delimiter && i > 0 {
                *data = &data[i + 1..];
                return Some(n);
            }
            if i >= 9 || !c.is_ascii_digit() {
                return None;
            }
            n = 10 * n + u32::from(c - b'0');
        }
        None
    }
    // Four digits and four delimiters are the shortest possible row.
    let capacity = data.len() / 8;
    let mut cols = Columns {
        h: Vec::with_capacity(capacity),
        u: Vec::with_capacity(capacity),
        w: Vec::with_capacity(capacity),
        y: Vec::with_capacity(capacity),
        ..Columns::default()
    };
    while !data.is_empty() {
        cols.h.push(field(&mut data, b',')? as u64);
        cols.u.push(field(&mut data, b',')? as u64);
        cols.w.push(field(&mut data, b',')? as f64);
        cols.y.push(field(&mut data, b'\n')? as f64);
    }
    Some(cols)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("svy: {e}");
        std::process::exit(2)
    }
}
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "usage: svy mean|total|ratio|ols|logit|poisson|quantile [taylor|brr|fay|jkn|bootstrap|sdr] [tau bandwidth]
stdin: stratum,psu,fraction,weight,domain,y[,x...]
named: --csv FILE --columns stratum,psu,weight,y[,x...] [--domain NAME] [--fraction NAME]
options: --lonely error|centered|scaled|certainty --workers N";
    if args.first().is_none_or(|x| x == "--help") {
        println!("{usage}");
        return Ok(());
    }
    let mut option = |key: &str| -> CliResult<Option<String>> {
        if let Some(i) = args.iter().position(|a| a == key) {
            args.remove(i);
            if i == args.len() {
                return Err("missing option value".into());
            }
            Ok(Some(args.remove(i)))
        } else {
            Ok(None)
        }
    };
    let file = option("--csv")?;
    let columns = option("--columns")?;
    let domain = option("--domain")?;
    let fraction = option("--fraction")?;
    let lonely = match option("--lonely")?.as_deref().unwrap_or("error") {
        "error" => Lonely::Error,
        "centered" => Lonely::Centered,
        "scaled" => Lonely::Scaled,
        "certainty" => Lonely::Certainty,
        _ => return Err(usage.into()),
    };
    let workers = option("--workers")?
        .map(|v| v.parse::<usize>())
        .transpose()?;
    let batch = option("--batch")?.map(|v| v.parse::<usize>()).transpose()?;
    if workers == Some(0)
        || batch == Some(0)
        || args.is_empty()
        || args.len() > if args[0] == "quantile" { 4 } else { 2 }
        || (columns.is_none() && (fraction.is_some() || domain.is_some()))
    {
        return Err(usage.into());
    }
    let headerless = columns.is_none();
    let method = args.get(1).map_or("taylor", String::as_str);
    let (
        Columns {
            h,
            u,
            f,
            w,
            mut d,
            y,
            x,
        },
        p,
    ) = read_columns(file, columns, domain.as_deref(), fraction.as_deref())?;
    if args[0] == "mean"
        && method == "taylor"
        && !headerless
        && domain.is_none()
        && fraction.is_none()
        && let Some(mut plan) = PairedMean::new(&h, &u, &w, &y)
    {
        let threads = workers.unwrap_or(if y.len() < 100000 { 1 } else { 2 });
        let (point, var) = plan.estimate(threads)?;
        if let Some(count) = batch {
            let mut times = [0.; 7];
            for time in &mut times {
                let start = Instant::now();
                for _ in 0..count {
                    black_box(plan.estimate(threads)?);
                }
                *time = start.elapsed().as_secs_f64() * 1000. / count as f64;
            }
            print!("{{\"ms\":{times:?},");
        } else {
            print!("{{");
        }
        println!(
            "\"point\":[{point:?}],\"se\":[{:?}],\"covariance\":[{var:?}],\"df\":{}}}",
            var.sqrt(),
            plan.df()
        );
        return Ok(());
    }
    if batch.is_some() {
        return Err("batch requires an ordered paired WR mean".into());
    }
    if !headerless && domain.is_none() {
        d.resize(y.len(), true);
    }
    let design = Design::new(
        &w,
        &[Stage {
            strata: &h,
            units: &u,
            fractions: (!f.is_empty()).then_some(f.as_slice()),
        }],
        lonely,
    )?;

    let threads = workers.unwrap_or(std::thread::available_parallelism()?.get());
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
        "ratio" if p == 1 => fit(
            &Ratio {
                numerator: &y,
                denominator: &x,
            },
            &design,
            &d,
            method,
            threads,
        )?,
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

fn read_columns(
    file: Option<String>,
    columns: Option<String>,
    domain: Option<&str>,
    fraction: Option<&str>,
) -> CliResult<(Columns, usize)> {
    if domain.is_none()
        && fraction.is_none()
        && let (Some(path), Some(names)) = (&file, &columns)
        && let Some(data) = integer_columns(path, names)
    {
        return Ok((data, 0));
    }
    let input: Box<dyn Read> = match file {
        Some(path) => Box::new(std::fs::File::open(path)?),
        None => Box::new(io::stdin().lock()),
    };
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(columns.is_some())
        .trim(csv::Trim::Headers)
        .from_reader(input);
    let (ids, fi, di) = if let Some(names) = columns {
        let header = reader.headers()?;
        let find = |key: &str| -> CliResult<usize> {
            let mut matches = header.iter().enumerate().filter(|(_, v)| *v == key);
            let (i, _) = matches
                .next()
                .ok_or_else(|| format!("unknown column {key}"))?;
            if matches.next().is_some() {
                return Err(format!("ambiguous column {key}").into());
            }
            Ok(i)
        };
        let ids = names
            .split(',')
            .enumerate()
            .map(|(j, name)| {
                if j >= 4 && name == "1" {
                    Ok(usize::MAX)
                } else {
                    find(name)
                }
            })
            .collect::<CliResult<Vec<_>>>()?;
        (
            ids,
            fraction.map(find).transpose()?,
            domain.map(find).transpose()?,
        )
    } else {
        let n = reader.byte_headers()?.len();
        (
            vec![0, 1, 3].into_iter().chain(5..n).collect(),
            Some(2),
            Some(4),
        )
    };
    if ids.len() < 4 {
        return Err("missing input columns".into());
    }
    let p = ids.len() - 4;
    let (mut h, mut u, mut f, mut w, mut d, mut y, mut x) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut row = csv::StringRecord::new();
    while reader.read_record(&mut row)? {
        h.push(row[ids[0]].trim().parse()?);
        u.push(row[ids[1]].trim().parse()?);
        w.push(row[ids[2]].trim().parse()?);
        y.push(row[ids[3]].trim().parse()?);
        if let Some(i) = fi {
            f.push(row[i].trim().parse()?);
        }
        if let Some(i) = di {
            d.push(match row[i].trim() {
                "1" => true,
                "0" => false,
                _ => return Err("expected domain 0/1".into()),
            });
        }
        for &i in &ids[4..] {
            x.push(if i == usize::MAX {
                1.
            } else {
                row[i].trim().parse()?
            });
        }
    }

    Ok((
        Columns {
            h,
            u,
            f,
            w,
            d,
            y,
            x,
        },
        p,
    ))
}
