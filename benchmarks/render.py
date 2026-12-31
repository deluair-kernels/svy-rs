"""Render the publication tables directly from the validated benchmark receipt."""

import json
from pathlib import Path


def tables(report):
    host = report["host"]
    checks = report["empirical"]["checks"]
    err = {
        engine: max(v["max_abs_error"][engine] for v in checks.values())
        for engine in ("stata", "r")
    }
    summary = (
        f"Across {len(checks)} cases, the largest absolute difference from Rust was "
        f"`{err['stata']:.4g}` for Stata and `{err['r']:.4g}` for R. "
        "Comparisons cover every point estimate, standard error and covariance entry."
    )
    rows = [
        ("NHANES II", "Mean age (years)", "mean", 0),
        ("NHANES II", "Weighted count of women", "total", 0),
        ("NHANES II", "Systolic / diastolic pressure, ratio of totals", "ratio", 0),
        ("NHANES II", "Systolic pressure per year of age, adjusted for sex", "ols", 0),
        ("NHANES II", "High BP log odds per year of age, adjusted for sex", "logit", 0),
        ("NHANES II", "Systolic pressure per year of age among women", "domain", 0),
        ("SIPP", "401(k) participation share", "sipp_p401", 0),
        ("SIPP", "401(k) eligibility share", "sipp_e401", 0),
        ("SIPP", "Mean age (years)", "sipp_age", 0),
    ]
    lines = [
        summary,
        "",
        "| Extract | Statistic | Estimate | SE |",
        "|---|---|---:|---:|",
    ]
    for source, label, key, i in rows:
        r = checks[key]["rust"]
        digits = 0 if key == "total" else 6
        lines.append(
            f"| {source} | {label} | {r['point'][i]:,.{digits}f} | {r['se'][i]:,.{digits}f} |"
        )
    lines += [
        "",
        "### Weighted mean age and Taylor variance",
        "",
        f"{host['cpu']}, {host['os']}. {host['rustc']}, {host['clang']}, "
        f"{host['stata']}, {host['r']}, Python {host['python']} with NumPy {host['numpy']}.",
        "",
        "| Rows | Engine | Compute ms | Speedup | Wall ms | Speedup |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    ledger = [
        summary,
        "",
        "| Rows | Mode | Rust ms | Clang ms | NumPy ms | R ms | Stata ms |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for panel in report["taylor"]["panels"].values():
        n = panel["rows"]
        results = panel["results"]
        for engine, label in (
            ("rust", "Rust"),
            ("clang", "Clang"),
            ("python", "Python / NumPy"),
            ("r", "R survey"),
            ("stata", "StataNow SE"),
        ):
            c, w = results[engine]["compute"], results[engine]["wall"]
            lines.append(
                f"| {n:,} | {label} | {c['median_ms']:.7g} | {c['rust_speedup']:,.3f}× | {w['median_ms']:.7g} | {w['rust_speedup']:,.3f}× |"
            )
        for mode in ("compute", "wall"):
            medians = " | ".join(
                f"{results[k][mode]['median_ms']:.7g}"
                for k in ("rust", "clang", "python", "r", "stata")
            )
            ledger.append(f"| {n:,} | {mode} | {medians} |")
    a = report["acs"]
    mean, var = a["results"]["rust"]["checksum"]
    lines += [
        "",
        "### ACS regression check",
        "",
        f"Ohio ACS, {a['rows']:,} people and {a['replicates']} replicate weights. "
        f"Rust, Clang and NumPy returned mean age `{mean}` and SDR variance `{var}`. "
        f"Medians over {a['runs']} in-memory calls were "
        + ", ".join(
            f"{a['results'][k]['median_ms']:.5g} ms" for k in ("rust", "clang", "numpy")
        )
        + " respectively.",
    ]
    return lines, ledger


def publish(receipt):
    for panel in receipt["taylor"]["panels"].values():
        for mode in ("compute", "wall"):
            result = panel["results"]
            if result["clang"][mode]["median_ms"] < result["rust"][mode]["median_ms"]:
                raise RuntimeError(
                    f"Rust slower than Clang, {panel['rows']} rows, {mode}"
                )
    raw = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    updates = {}
    for path, lines in zip(
        (Path("README.md"), Path("docs/CODEBASE_LEDGER.md")),
        tables(json.loads(raw)),
        strict=True,
    ):
        first, rest = path.read_text().split("<!-- results:start -->")
        _, last = rest.split("<!-- results:end -->")
        updates[path] = (
            first
            + "<!-- results:start -->\n"
            + "\n".join(lines)
            + "\n<!-- results:end -->"
            + last
        )
    Path("benchmarks/results.json").write_text(raw)
    for path, content in updates.items():
        path.write_text(content)
