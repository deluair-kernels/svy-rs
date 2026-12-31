"""Run live design-based inference checks against the committed microdata."""

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from contextlib import chdir
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import hadamard

STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
SVY = Path("target/release/svy").resolve()
WORK = Path("target").resolve()
TOL = 1e-10


def read_data():
    sources = {}
    frames = {}
    for name in ("nhanes2", "sipp1991_401k"):
        path = Path(f"data/{name}.csv")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            digest not in Path("data/MANIFEST.md").read_text()
            or path.stat().st_size > 3000000
        ):
            raise ValueError(path)
        frames[name] = frame = pd.read_csv(path)
        sources[name] = dict(rows=len(frame), columns=len(frame.columns), sha256=digest)
    d = frames["nhanes2"]
    s = frames["sipp1991_401k"]
    s["strata"] = s.age // 10
    s["psu"] = s.groupby("strata").cumcount() // 30
    s["w"] = 1
    s.to_csv(WORK / "sipp.csv", index=False)
    return sources, d, s


def draws():
    # Reproduce the core's SplitMix64 stream independently with Python integers.
    mask = (1 << 64) - 1
    state = 42
    while True:
        state = (state + 0x9E3779B97F4A7C15) & mask
        x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        yield (x ^ (x >> 31)) >> 63


def replicate_weights(d):
    h, levels = pd.factorize(d.strata)
    if (
        len(levels) != 31
        or not (
            d.groupby("strata").psu.unique().apply(list).map(lambda v: v == [1, 2])
        ).all()
    ):
        raise ValueError("expected 31 ordered PSU pairs")
    signs = hadamard(32)[:, 1:]
    stream = draws()
    boot = 1 - 2 * np.fromiter(stream, dtype=int, count=500 * 31).reshape(500, 31)
    columns = {"rowid": np.arange(1, len(d) + 1)}
    for prefix, matrix in (("brr", signs), ("fay", signs * 0.5), ("boot", boot)):
        for i, row in enumerate(matrix):
            columns[f"{prefix}{i + 1}"] = (
                1 + row[h] * (3 - 2 * d.psu.to_numpy())
            ) * d.finalwgt.to_numpy()
    pd.DataFrame(columns).to_csv(
        WORK / "weights.csv", index=False, float_format="%.17g"
    )


def stata(script, output, *args):
    # Batch Stata may exit successfully on a do-file error.
    path = WORK / output
    path.unlink(missing_ok=True)
    log = WORK / (Path(script).stem + ".log")
    log.unlink(missing_ok=True)
    # Let macOS use posix_spawn for every timed engine. Forking the
    # scientific Python driver otherwise adds variable memory-copy costs.
    with chdir(WORK):
        start = time.perf_counter_ns()
        subprocess.run([STATA, "-b", "do", script, *args], close_fds=False, check=True)
        elapsed = (time.perf_counter_ns() - start) / 1e6
    if (
        not path.exists()
        or "end of do-file" not in log.read_text(errors="replace").splitlines()[-4:]
    ):
        raise RuntimeError(f"check {log}")
    return elapsed


def live():
    (WORK / "r.txt").unlink(missing_ok=True)
    subprocess.run(
        ["Rscript", "--vanilla", "../benchmarks/parity.R"], cwd=WORK, check=True
    )
    stata("../benchmarks/parity.do", "stata.txt")
    versions, references = {}, {}
    for engine in ("stata", "r"):
        version, *lines = (WORK / f"{engine}.txt").read_text().splitlines()
        versions[engine] = version
        references[engine] = {
            k: list(map(float, vals)) for k, *vals in map(str.split, lines)
        }
    return versions, references


def compare(refs):
    checks = {}

    def check(name, model, cols, *options, method="taylor"):
        sipp = name.startswith("sipp_")
        file = WORK / "sipp.csv" if sipp else Path("data/nhanes2.csv")
        prefix = "strata,psu,w," if sipp else "strata,psu,finalwgt,"
        if name in ("centered", "scaled", "certainty", "fpc"):
            file = WORK / "variants.csv"
            if name != "fpc":
                prefix = "strata,unit,finalwgt,"
        cmd = [SVY, model, method, "--csv", file, "--columns", prefix + cols, *options]
        result = json.loads(subprocess.check_output(cmd))
        values = result["point"] + result["se"] + result["covariance"]
        errors = {}
        for engine, ref in refs.items():
            expected = ref[name]
            np.testing.assert_allclose(
                values,
                expected,
                rtol=0,
                atol=TOL,
                equal_nan=False,
                err_msg=name + " " + engine,
            )
            errors[engine] = max(
                abs(a - b) for a, b in zip(values, expected, strict=True)
            )
        checks[name] = dict(
            rust=result, max_abs_error=errors, **{k: v[name] for k, v in refs.items()}
        )

    check("mean", "mean", "age")
    check("total", "total", "female")
    check("ratio", "ratio", "bpsystol,bpdiast")
    check("ols", "ols", "bpsystol,age,female,1")
    check("logit", "logit", "highbp,age,female,1")
    check("domain", "ols", "bpsystol,age,1", "--domain", "female")
    check("fpc", "mean", "age", "--fraction", "fraction")
    for key in ("centered", "scaled", "certainty"):
        check(key, "mean", "age", "--lonely", key)
    for key in ("jkn", "brr", "fay", "bootstrap"):
        check(key, "mean", "age", method=key)
    for key in ("p401", "e401", "age"):
        check("sipp_" + key, "mean", key)
    return checks


def parity():
    sources, d, s = read_data()
    d.assign(unit=np.where(d.strata == 1, 1, d.psu), fraction=0.25).to_csv(
        WORK / "variants.csv", index=False
    )
    replicate_weights(d)
    versions, refs = live()
    checks = compare(refs)
    return dict(
        versions=versions,
        sources=sources,
        tolerance=TOL,
        checks=checks,
        sipp_strata=s.strata.nunique(),
        sipp_psus=s.groupby(["strata", "psu"]).ngroups,
    )


def timed(engine, filename, workers, batch, expected):
    count = str(batch)
    if engine == "stata":
        elapsed = stata("../benchmarks/mean.do", "timing.txt", filename, count)
        output = (WORK / "timing.txt").read_text()
    else:
        filename = WORK / filename
        commands = {
            "rust": [
                SVY,
                "mean",
                "--csv",
                filename,
                "--columns",
                "strata,psu,finalwgt,age",
                "--workers",
                str(workers),
            ]
            + (["--batch", count] if batch else []),
            "clang": [WORK / "paired", filename, str(workers), count],
            "python": [sys.executable, "benchmarks/mean.py", filename, count],
            "r": [
                shutil.which("Rscript"),
                "--vanilla",
                "benchmarks/mean.R",
                filename,
                count,
            ],
        }
        start = time.perf_counter_ns()
        output = subprocess.check_output(commands[engine], text=True, close_fds=False)
        elapsed = (time.perf_counter_ns() - start) / 1e6
    if engine in ("rust", "clang"):
        result = json.loads(output)
        values = [result["point"][0], result["covariance"][0]]
        samples = result.get("ms", [])
    else:
        m, v, *samples = map(float, output.split())
        values = [m, v]
    np.testing.assert_allclose(
        values, expected, rtol=0, atol=TOL, equal_nan=False, err_msg=engine
    )
    if len(samples) != (7 if batch else 0) or not all(
        t > 0 and np.isfinite(t) for t in samples
    ):
        raise ValueError((engine, samples))
    return values, samples, elapsed


def panel(d, large):
    name = "large.csv" if large else "small.csv"
    n = 500000 if large else len(d)
    workers = 2 if large else 1
    frame = (
        d[["strata", "psu", "finalwgt", "age"]]
        .iloc[np.arange(n) % len(d)]
        .sort_values(["strata", "psu"], kind="stable")
    )
    frame.to_csv(WORK / name, index=False)
    # Independent residual-based Taylor calculation, including the partial copy.
    w = frame.finalwgt.to_numpy()
    mean = float(w @ frame.age.to_numpy() / w.sum())
    residual = frame.assign(z=w * (frame.age - mean) / w.sum())
    psus = residual.groupby(["strata", "psu"]).z.sum().unstack()
    expected = [mean, float((2 * psus.var(axis=1)).sum())]
    batches = {
        "rust": 500 if large else 10000,
        "clang": 500 if large else 10000,
        "python": 30 if large else 1000,
        "r": 1 if large else 50,
        "stata": 1 if large else 10,
    }
    results = {}
    # Keep the two sub-millisecond kernels back-to-back on the same
    # host. Reverse launch order each round to balance startup effects.
    for group in (("rust", "clang"), ("python", "r", "stata")):
        for engine in group:
            batch = batches[engine]
            values, samples, _ = timed(engine, name, workers, batch, expected)
            results[engine] = dict(
                checksum=values, compute=dict(ms=samples, batch=batch), wall=dict(ms=[])
            )
        for i in range(7):
            for engine in group if i % 2 == 0 else reversed(group):
                _, _, elapsed = timed(engine, name, workers, 0, expected)
                results[engine]["wall"]["ms"].append(elapsed)
    for mode in ("compute", "wall"):
        rust = statistics.median(results["rust"][mode]["ms"])
        for engine, entry in results.items():
            m = statistics.median(entry[mode]["ms"])
            entry[mode].update(median_ms=m, rust_speedup=m / rust)
            print(n, mode, engine, m, m / rust, flush=True)
    return dict(
        rows=n,
        workers=workers,
        sha256=hashlib.sha256((WORK / name).read_bytes()).hexdigest(),
        expected=expected,
        results=results,
    )


def benchmark():
    d = pd.read_csv("data/nhanes2.csv")
    return {
        key: panel(d, large) for key, large in (("nhanes2", False), ("stress", True))
    }
