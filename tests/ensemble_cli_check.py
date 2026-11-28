#!/usr/bin/env python3
"""`rvegen ensemble` and scripts/plot_ensemble.py (#116)."""
import argparse
import csv
import io
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import plot_ensemble  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rvegen", required=True)
    p.add_argument("--examples", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    config = os.path.join(a.examples, "ensemble_discs.json")
    table = os.path.join(a.work, "ensemble.csv")

    def run(*args):
        return subprocess.run([a.rvegen, "ensemble", *args], cwd=a.work,
                              capture_output=True, text=True)

    # The acceptance command of the issue.
    r = run(config, "--seeds", "10", "--sizes", "1,2,4")
    check(r.returncode == 0, f"ensemble exits 0: {r.stderr}")
    check("wrote ensemble.csv" in r.stdout, "the default output is ensemble.csv")
    check(r.stdout.count("rvegen: ensemble ") == 30, "one progress line per run")
    check(not os.path.exists(os.path.join(a.work, "ensemble_discs.svg")),
          "the config's post-processes do not run")
    with open(table, newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 30, "10 seeds times 3 sizes")
    check([r_["size"] for r_ in rows[::10]] == ["1", "2", "4"], "sizes in order")
    check([r_["seed"] for r_ in rows[:10]] == [str(k) for k in range(1, 11)],
          "seeds 1 to 10")
    check(all(int(r_["n_inclusions"]) == 25 * int(r_["size"]) ** 2 for r_ in rows),
          "25 inclusions per unit area")
    check(all(r_["reached"] == "1" for r_ in rows), "targets reached")
    check(all(r_["a_xx"] == "" for r_ in rows) and all(r_["gap_mean"] for r_ in rows),
          "no orientation for discs, a gap for every run")

    # The helper: scatter per size and the integral range.
    sizes = plot_ensemble.read(table)
    out = io.StringIO()
    fit = plot_ensemble.report(sizes, 0.01, out)
    text = out.getvalue()
    check(fit is not None and 0.6 < fit["alpha"] < 1.4,
          f"the variance falls about as 1 / V: {fit}")
    # 25 discs per unit area, radius uniform on [0.02, 0.05]:
    # D^2 = 25 var(area) / V, so A = 25 var(area) / (f (1 - f)).
    lo, hi = 0.02, 0.05
    m2 = (hi ** 3 - lo ** 3) / (3 * (hi - lo))
    m4 = (hi ** 5 - lo ** 5) / (5 * (hi - lo))
    f = 25 * math.pi * m2
    expected = 25 * math.pi ** 2 * (m4 - m2 * m2) / (f * (1 - f))
    # Three variances from 10 runs each: their mean is within a factor 2.
    check(fit is not None and expected / 2 < fit["A1"] < expected * 2,
          f"integral range {fit and fit['A1']} against {expected}")
    check("integral range of the volume fraction" in text and
          text.count("edge") == 2 and "alpha = 1:" in text,
          "the report names the integral range and the box needed")
    one = plot_ensemble.integral_range({1.0: sizes[1.0]})
    check(one is None, "one size gives no fit")
    try:
        import matplotlib  # noqa: F401
        figure = os.path.join(a.work, "ensemble.png")
        rc = plot_ensemble.main([table, "--plot", figure])
        check(rc == 0 and os.path.getsize(figure) > 10000, "the figure is written")
    except ImportError:
        print("matplotlib not found: figure not checked")

    # Options.
    r = run(config, "--seeds", "2", "--first-seed", "5", "--sizes", "0.5",
            "--no-gaps", "--grid", "64", "--output", "-", "--quiet")
    lines = r.stdout.strip().splitlines()
    check(r.returncode == 0 and len(lines) == 3 and lines[0].startswith("seed,size"),
          f"--output - writes only the table to stdout: {r.stdout!r}")
    if len(lines) == 3:
        first = lines[1].split(",")
        check(first[0] == "5" and first[1] == "0.5" and first[5] == "6" and
              first[14] == "", "first seed, size, scaled count, no gap column")
    again = run(config, "--seeds", "2", "--first-seed", "5", "--sizes", "0.5",
                "--no-gaps", "--grid", "64", "--output", "-", "--quiet")
    check(again.stdout == r.stdout, "a repeated ensemble writes the same table")

    # Errors.
    for args, part in (
            ((config, "--sizes", "1"), "needs --seeds"),
            ((config, "--seeds", "2"), "needs --sizes"),
            ((config, "--seeds", "0", "--sizes", "1"), "--seeds needs"),
            ((config, "--seeds", "2", "--sizes", "1,,2"), "not a positive number"),
            ((config, "--seeds", "2", "--sizes", "1,-2"), "not a positive number"),
            ((config, "--seeds", "2", "--sizes", "1", "--bogus"), "unknown option"),
            (("--seeds", "2", "--sizes", "1"), "needs a config file")):
        r = run(*args)
        check(r.returncode == 64 and part in r.stderr, f"usage error for {args[1:]}: "
              f"{r.returncode} {r.stderr[:80]!r}")
    r = run(os.path.join(a.work, "missing.json"), "--seeds", "1", "--sizes", "1")
    check(r.returncode == 66, "a missing config is exit 66")
    r = run(os.path.join(a.examples, "plain_weave.json"), "--seeds", "1", "--sizes", "1")
    check(r.returncode == 78 and "nothing to study" in r.stderr,
          f"a weave is refused with a reason: {r.returncode} {r.stderr[:80]!r}")

    if failures:
        print(f"{failures} failure(s)", file=sys.stderr)
        return 1
    print("ensemble_cli_check: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
