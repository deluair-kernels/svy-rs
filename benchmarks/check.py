"""Public ACS PUMS parity, in-process medians and independent inference checks."""

import csv, hashlib, io, json, os, platform, statistics, subprocess, time, urllib.request, zipfile
from pathlib import Path
from datetime import datetime, timezone

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
import pandas as pd
from empirical import benchmark, parity
from render import publish
import numpy as np
import scipy
from scipy import optimize

url = "https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_poh.zip"
sha = "bd2935864da7638ef013f76bb7264b43776385508e76cc82837777cf6dc8c9ba"
archive = Path("target/oh.zip")
binary = Path("target/ages.bin")
if not archive.exists():
    urllib.request.urlretrieve(url, archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
    raise ValueError("unexpected Census archive digest")
with zipfile.ZipFile(archive) as z, z.open("psam_p39.csv") as f:
    reader = csv.reader(io.TextIOWrapper(f))
    header = next(reader)
    indices = [
        header.index(k) for k in ["AGEP", "PWGTP"] + [f"PWGTP{i}" for i in range(1, 81)]
    ]
    data = (
        np.fromiter((float(row[i]) for row in reader for i in indices), dtype="<f8")
        .reshape(-1, 82)
        .T.copy()
    )
data.tofile(binary)
y, w = data[0], data[1:]
threads = min(8, os.cpu_count() or 1)


def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def bench(path):
    return json.loads(run(path, str(binary), str(threads)))


def numpy_mean():
    if np.any(w[0] < 0):
        raise ValueError("negative weight")
    totals = w.sum(axis=1)
    means = (w @ y) / totals
    if not np.isfinite(means).all() or not np.isfinite(totals).all():
        raise ValueError("nonfinite")
    m, *rep = means.tolist()
    variance = 0.0
    for value in rep:
        variance += (value - m) * (value - m)
    return [m, variance * (4 / 80)]


rust = bench("target/release/kernel")
clang = bench("target/reference")
times = []
for _ in range(13):
    start = time.perf_counter_ns()
    checksum = numpy_mean()
    times.append((time.perf_counter_ns() - start) / 1e6)
if not checksum == rust["checksum"] == clang["checksum"]:
    raise ArithmeticError((checksum, rust, clang))
results = dict(rust=rust, clang=clang, numpy=dict(ms=times[2:], checksum=checksum))
for entry in results.values():
    entry["median_ms"] = statistics.median(entry["ms"])
    entry["rust_speedup"] = entry["median_ms"] / rust["median_ms"]
# Household clustering is an independent numerical check, not the ACS design.
with zipfile.ZipFile(archive) as z, z.open("psam_p39.csv") as f:
    import itertools

    rows = list(itertools.islice(csv.DictReader(io.TextIOWrapper(f)), 1000))
households, psu = np.unique([r["SERIALNO"] for r in rows], return_inverse=True)
female = np.array([int(r["SEX"]) - 1 for r in rows], float)


def cli(model, y, x, weights):
    lines = "".join(
        ",".join(map(str, [0, unit, 0, v, 1, t, *row])) + "\n"
        for unit, t, row, v in zip(psu, y, x, weights)
    )
    return json.loads(
        subprocess.check_output(
            ["target/release/svy", model, "taylor"], input=lines, text=True
        )
    )


a = y[:1000]
v = w[0, :1000]
for model, outcome, predictor in [
    ("ols", a, female),
    ("logit", female, a / 100),
    ("poisson", a, female),
]:
    x = np.column_stack((np.ones(len(a)), predictor))
    fun = {"ols": lambda t: t, "logit": scipy.special.expit, "poisson": np.exp}[model]
    if model == "ols":
        b = scipy.linalg.lstsq(x * np.sqrt(v)[:, None], outcome * np.sqrt(v))[0]
    else:
        root = optimize.root(
            lambda b: x.T @ (v * (outcome - fun(x @ b))) / v.sum(),
            [np.log(np.average(a, weights=v)) if model == "poisson" else 0.0, 0.0],
            tol=1e-11,
        )
        if not root.success:
            raise ArithmeticError(root.message)
        b = root.x
    mu = fun(x @ b)
    deriv = {"ols": np.ones_like(a), "logit": mu * (1 - mu), "poisson": mu}[model]
    z = (x * (v * (outcome - mu))[:, None]) @ np.linalg.inv(
        x.T @ ((v * deriv)[:, None] * x)
    )
    totals = np.zeros((len(households), 2))
    np.add.at(totals, psu, z)
    cov = np.cov(totals.T) * len(households)
    got = cli(model, outcome, x, v)
    np.testing.assert_allclose(got["point"], b, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(got["covariance"], cov.ravel(), rtol=1e-8, atol=1e-10)
host = dict(
    os=platform.platform(),
    cpu=run("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Darwin"
    else platform.processor() or platform.machine(),
    logical_cpus=os.cpu_count(),
    rustc=run("rustc", "-V"),
    clang=run("clang", "--version").splitlines()[0],
    python=platform.python_version(),
    numpy=np.__version__,
    scipy=scipy.__version__,
)
report = dict(
    kernel="AGEP mean and SDR variance, PWGTP and PWGTP1..80",
    c_flags="-O3 -mcpu=native -ffp-contract=off -pthread",
    source=url,
    sha256=sha,
    rows=len(y),
    replicates=80,
    workers=threads,
    numpy_blas_threads=1,
    warmup=2,
    runs=11,
    results=results,
)


print("ACS SDR and household model checks passed", flush=True)
empirical = parity()
print("Live Stata and R parity passed", flush=True)
host.update(empirical.pop("versions"), pandas=pd.__version__)
receipt = dict(
    timestamp=datetime.now(timezone.utc).isoformat(),
    host=host,
    empirical=empirical,
    taylor=dict(
        kernel="Weighted mean age and Taylor variance on ordered PSU pairs",
        rust_flags=os.environ["RUSTFLAGS"],
        clang_flags="-O3 -mcpu=native -pthread",
        runs=7,
        warmup=1,
        panels=benchmark(),
    ),
    acs=report,
)
publish(receipt)
