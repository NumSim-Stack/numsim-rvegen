#!/usr/bin/env python3
"""`rvegen ensemble` and scripts/plot_ensemble.py (#116)."""
import argparse
import csv
import enum
import io
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import plot_ensemble  # noqa: E402


class Exit(enum.IntEnum):
    SUCCESS = 0
    FAILURE = 1
    USAGE = 2


failures = 0


def succeeded(r):
    return r.returncode == Exit.SUCCESS


def failed(r):
    return r.returncode == Exit.FAILURE


def usage_error(r):
    return r.returncode == Exit.USAGE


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
    check(succeeded(r), f"ensemble succeeds: {r.stderr}")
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
    check("scatter of the volume fraction under this protocol" in text and
          text.count("edge") == 3 and "alpha = 1:" in text,
          "the report names the scatter fit and the box needed")
    # The window estimate comes from the covariance: of the order of a
    # disc's area, and larger than what a fixed count gives.
    window = plot_ensemble.covariance_range(sizes)
    check("window cut from the material" in text and window is not None and
          0.002 < window[1] < 0.008 and fit is not None and window[1] > fit["A1"],
          f"window estimate from s2_integral_range: {window}")
    # Equal inclusions, fixed count: no scatter to fit, and said so.
    flat = {s: dict(e, volume_fraction=[0.1] * 10) for s, e in sizes.items()}
    out = io.StringIO()
    check(plot_ensemble.report(flat, 0.01, out) is None and
          "nothing to fit" in out.getvalue(), "no scatter is reported as such")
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
    check(succeeded(r) and len(lines) == 3 and lines[0].startswith("seed,size"),
          f"--output - writes only the table to stdout: {r.stdout!r}")
    if len(lines) == 3:
        first = lines[1].split(",")
        check(first[0] == "5" and first[1] == "0.5" and first[5] == "6" and
              first[14] == "", "first seed, size, scaled count, no gap column")
    again = run(config, "--seeds", "2", "--first-seed", "5", "--sizes", "0.5",
                "--no-gaps", "--grid", "64", "--output", "-", "--quiet")
    check(again.stdout == r.stdout, "a repeated ensemble writes the same table")

    # Random generators can place primaries with centres outside the box.
    # Use one disc on each side so summing all primaries gives twice the fraction.
    with open(config) as f:
        random_config = json.load(f)
    random_config["generator"]["type"] = "random"
    random_config["termination"]["target"] = 2
    random_config["distributions"].update({
        "inside": {"type": "uniform_real", "a": 0.49, "b": 0.51},
        "outside": {"type": "uniform_real", "a": -0.03, "b": -0.02},
        "radius": {"type": "constant", "value": 0.05},
    })
    circle = random_config["shapes"][0]
    random_config["shapes"] = [dict(circle, pos_x_dist=p) for p in ("inside", "outside")]
    random_config["postprocess"] = [{"type": "run_summary", "output_path": "run_summary.json"}]
    random_path = os.path.join(a.work, "random_discs.json")
    with open(random_path, "w") as f:
        json.dump(random_config, f)
    summary_run = subprocess.run([a.rvegen, random_path], cwd=a.work,
                                 capture_output=True, text=True)
    check(succeeded(summary_run), f"random run succeeds: {summary_run.stderr}")
    r = run(random_path, "--seeds", "1", "--sizes", "1", "--grid", "32",
            "--no-gaps", "--output", "-", "--quiet")
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    check(succeeded(r) and len(rows) == 1, f"random ensemble writes one row: {r.stderr}")
    if succeeded(summary_run) and len(rows) == 1:
        with open(os.path.join(a.work, "run_summary.json")) as f:
            summary = json.load(f)
        check(summary["n_inclusions"] == int(rows[0]["n_inclusions"]) == 2,
              "both random discs were placed")
        check(math.isclose(float(rows[0]["volume_fraction"]), summary["volume_fraction"],
                           rel_tol=1e-11),
              "random ensemble fraction matches the run summary")

    # Errors.
    for args, part in (
            ((config, "--sizes", "1"), "--seeds is required"),
            ((config, "--seeds", "2"), "--sizes is required"),
            ((config, "--seeds", "0", "--sizes", "1"), "--seeds"),
            ((config, "--seeds", "2", "--sizes", "1,,2"), "not a positive number"),
            ((config, "--seeds", "2", "--sizes", "1,-2"), "not a positive number"),
            ((config, "--seeds", "2", "--sizes", "1", "--bogus"), "not expected"),
            (("--seeds", "2", "--sizes", "1"), "config.json is required")):
        r = run(*args)
        check(usage_error(r) and part in r.stderr, f"usage error for {args[1:]}: "
              f"{r.returncode} {r.stderr[:80]!r}")
    r = run(os.path.join(a.work, "missing.json"), "--seeds", "1", "--sizes", "1")
    check(failed(r) and "cannot open" in r.stderr, "a missing config is a failure")
    r = run(os.path.join(a.examples, "plain_weave.json"), "--seeds", "1", "--sizes", "1")
    check(failed(r) and "nothing to study" in r.stderr,
          f"a weave is refused with a reason: {r.returncode} {r.stderr[:80]!r}")

    # Nothing is written for a study that cannot run: an existing table stays.
    keep = os.path.join(a.work, "keep.csv")
    with open(keep, "w") as f:
        f.write("earlier\n")
    r = run(os.path.join(a.examples, "plain_weave.json"), "--seeds", "1",
            "--sizes", "1", "--output", keep)
    check(failed(r) and open(keep).read() == "earlier\n",
          "a refused study leaves the output file alone")
    r = run(config, "--seeds", "2", "--sizes", "1,0.01", "--output", keep)
    check(failed(r) and "falls below one" in r.stderr and
          open(keep).read() == "earlier\n",
          f"a size too small for one inclusion: {r.returncode} {r.stderr[:80]!r}")
    r = run(config, "--seeds", "2", "--first-seed", "4294967295", "--sizes", "1")
    check(usage_error(r) and "4294967295" in r.stderr, "seeds beyond the range")

    # A Voronoi example with a seed of its own still differs from run to run.
    r = run(os.path.join(a.examples, "voronoi_2d.json"), "--seeds", "3", "--sizes",
            "1,2", "--grid", "32", "--no-gaps", "--output", "-", "--quiet")
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    check(succeeded(r) and len(rows) == 6 and
          len({r_["diameter_std"] for r_ in rows}) == 6,
          f"Voronoi runs differ: {r.stderr[:80]!r}")
    check(len(rows) == 6 and int(rows[3]["n_inclusions"]) == 4 * int(rows[0]["n_inclusions"]),
          "four times the grains in twice the box")
    # Tubes: start and end ranges follow the faces, the target is met.
    r = run(os.path.join(a.examples, "fibres_3d.json"), "--seeds", "1", "--sizes",
            "1,2", "--grid", "16", "--no-gaps", "--output", "-", "--quiet")
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    check(succeeded(r) and len(rows) == 2 and all(r_["reached"] == "1" for r_ in rows),
          f"fibres in a larger box reach their count: {r.stdout!r} {r.stderr[:200]!r}")
    if len(rows) == 2:
        check(int(rows[1]["n_inclusions"]) == 8 * int(rows[0]["n_inclusions"]),
              "eight times the fibres in twice the box")
        check(float(rows[1]["a_zz"]) > 0.8, "fibres still run from bottom to top")

    if failures:
        print(f"{failures} failure(s)", file=sys.stderr)
        return Exit.FAILURE
    print("ensemble_cli_check: all passed")
    return Exit.SUCCESS


if __name__ == "__main__":
    sys.exit(main())
