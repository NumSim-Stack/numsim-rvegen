#!/usr/bin/env python3
"""Read the table of `rvegen ensemble` and show how the descriptors settle.

    rvegen ensemble config.json --seeds 20 --sizes 1,2,4 --output ensemble.csv
    python3 scripts/plot_ensemble.py ensemble.csv --plot ensemble.png

For every box size: mean and scatter (standard deviation over the seeds)
of every descriptor. For the volume fraction the scatter is fitted with

    D^2(V) = f (1 - f) (A / V)^alpha          (Kanit et al. 2003)

V the box area or volume, f the mean fraction: A is the integral range
(alpha = 1 for a material without long-range order) and

    V = A (f (1 - f) / D^2)^(1 / alpha)

is the box needed for a standard deviation D of the fraction in one
realisation. `--precision` gives the wanted D relative to f (default 1 %).

Two estimates are printed. With alpha fixed to 1, A is the mean of
D^2 V / (f (1 - f)) over the sizes: robust, and right when the scatter
does fall as 1 / V. With alpha fitted, A and alpha come from a straight
line through log D^2 against log V: it shows whether 1 / V holds, but A
is an extrapolation and needs many seeds (the variance from n runs is
itself uncertain by a factor of about 1 +- sqrt(2 / (n - 1))).

The fit needs at least two sizes and a few seeds each, and it describes
the protocol that was run, not more:

- with a `volume_fraction` termination the generator steers the fraction
  to its target, so its scatter says nothing;
- with a fixed number of inclusions (`number_of_inclusions`) the scatter
  is that of the inclusion sizes alone. It is what a study with that
  protocol will see, but smaller than in a window cut from a larger piece
  of the material, where the number of inclusions varies too (none at all
  for inclusions of one size).

For the window, the table has `s2_integral_range`: the integral of the
covariance, which is A in the formula above with alpha = 1. The box size
from it is printed as well (median over all runs).

Only the standard library is needed; `--plot` needs matplotlib.
"""
import argparse
import csv
import math
import sys

COLUMNS = ["volume_fraction", "voxel_fraction", "n_inclusions", "diameter_mean",
           "diameter_std", "a_xx", "a_yy", "a_zz", "gap_mean",
           "s2_correlation_length", "s2_integral_range"]


def read(path):
    """{size: {"volume": V, column: [values]}} from the CSV."""
    sizes = {}
    with (sys.stdin if path == "-" else open(path, newline="")) as f:
        for row in csv.DictReader(f):
            size = float(row["size"])
            lz = float(row["lz"])
            volume = float(row["lx"]) * float(row["ly"]) * (lz if lz > 0 else 1.0)
            entry = sizes.setdefault(size, {"volume": volume, "dimension": 3 if lz > 0 else 2})
            for c in COLUMNS:
                text = row.get(c, "")
                if text != "":
                    entry.setdefault(c, []).append(float(text))
            entry.setdefault("reached", []).append(row.get("reached", "1") == "1")
    return dict(sorted(sizes.items()))


def mean_std(values):
    n = len(values)
    m = sum(values) / n
    if n < 2:
        return m, float("nan")
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def integral_range(sizes, column="volume_fraction"):
    """Fit log D^2 = log(f(1-f)) + alpha (log A - log V). None if it cannot be."""
    xs, ys = [], []
    fractions, scaled = [], []
    for entry in sizes.values():
        values = entry.get(column, [])
        if len(values) < 2:
            continue
        m, s = mean_std(values)
        fractions.append(m)
        if s > 1e-12 * abs(m) and 0 < m < 1:
            xs.append(math.log(entry["volume"]))
            ys.append(math.log(s * s))
            scaled.append(s * s * entry["volume"])
    if len(xs) < 2:
        return None
    f = sum(fractions) / len(fractions)
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    alpha = -slope
    # alpha = 1: D^2 V / (f (1 - f)) is A at every size.
    a1 = sum(scaled) / len(scaled) / (f * (1 - f))
    if not alpha > 0:
        return {"alpha": alpha, "fraction": f, "A": float("nan"), "A1": a1}
    intercept = my - slope * mx          # log(f(1-f)) + alpha log A
    log_a = (intercept - math.log(f * (1 - f))) / alpha
    return {"alpha": alpha, "fraction": f, "A": math.exp(log_a), "A1": a1}


def covariance_range(sizes):
    """(mean fraction, median s2_integral_range) over all runs, or None."""
    values, fractions = [], []
    for entry in sizes.values():
        values += entry.get("s2_integral_range", [])
        fractions += entry.get("voxel_fraction", [])
    if not values or not fractions:
        return None
    values.sort()
    n = len(values)
    median = values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])
    f = sum(fractions) / len(fractions)
    if not (0 < f < 1 and median > 0):
        return None
    return f, median


def needed_volume(fit, relative_precision, fitted=False):
    d = relative_precision * fit["fraction"]
    f = fit["fraction"]
    if fitted:
        return fit["A"] * (f * (1 - f) / (d * d)) ** (1.0 / fit["alpha"])
    return fit["A1"] * f * (1 - f) / (d * d)


def report(sizes, precision, out=sys.stdout):
    for c in COLUMNS:
        if not any(c in e for e in sizes.values()):
            continue
        out.write(f"{c}\n")
        for size, e in sizes.items():
            if c not in e:
                continue
            m, s = mean_std(e[c])
            out.write(f"  size {size:g} (V = {e['volume']:g}, {len(e[c])} runs): "
                      f"{m:.6g} +- {s:.3g}\n")
    missed = sum(1 for e in sizes.values() for r in e["reached"] if not r)
    if missed:
        out.write(f"{missed} run(s) did not reach their target\n")
    fit = integral_range(sizes)
    dimension = next(iter(sizes.values()))["dimension"]
    unit = "area" if dimension == 2 else "volume"
    window = covariance_range(sizes)
    if window is not None:
        f, a = window
        d = precision * f
        v = a * f * (1 - f) / (d * d)
        out.write(f"window cut from the material (from s2_integral_range, median "
                  f"{a:.4g}, f = {f:.4g}): box {unit} for a standard deviation of "
                  f"{100 * precision:g} % of f: {v:.4g} (edge {v ** (1.0 / dimension):.4g})\n")
    if fit is None:
        out.write("scatter of the volume fraction: nothing to fit (needs two or "
                  "more sizes with two or more runs each, and a fraction that "
                  "varies from run to run: it does not for a volume_fraction "
                  "target or a fixed number of equal inclusions)\n")
        return None
    if not fit["alpha"] > 0:
        out.write(f"integral range: the scatter of the volume fraction does "
                  f"not fall with the box size (alpha = {fit['alpha']:.3g})\n")
        return fit
    out.write(f"scatter of the volume fraction under this protocol "
              f"(f = {fit['fraction']:.4g}):\n")
    for label, a, fitted in ((f"alpha = 1", fit["A1"], False),
                             (f"alpha = {fit['alpha']:.3g} (fitted)", fit["A"], True)):
        v = needed_volume(fit, precision, fitted)
        out.write(f"  {label}: A = {a:.4g} ({unit}); box {unit} for a standard "
                  f"deviation of {100 * precision:g} % of f in one realisation: "
                  f"{v:.4g} (edge {v ** (1.0 / dimension):.4g})\n")
    return fit


def plot(sizes, fit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [c for c in COLUMNS if any(c in e for e in sizes.values())
             and c != "voxel_fraction"]
    cols = 3
    rows = (len(shown) + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows))
    axes = list(axes.flat)
    for ax, c in zip(axes, shown):
        for e in sizes.values():
            if c in e:
                ax.plot([e["volume"]] * len(e[c]), e[c], "o", ms=3, alpha=0.5,
                        color="tab:blue")
                ax.plot(e["volume"], mean_std(e[c])[0], "_", ms=18, color="black")
        ax.set_xscale("log")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("box area / volume")
    ax = axes[len(shown)]
    vs, ds = [], []
    for e in sizes.values():
        values = e.get("volume_fraction", [])
        if len(values) > 1 and mean_std(values)[1] > 0:
            vs.append(e["volume"])
            ds.append(mean_std(values)[1] ** 2)
    if vs:
        ax.loglog(vs, ds, "o", color="tab:red", label="variance over the seeds")
    if fit and fit["alpha"] > 0 and vs:
        f = fit["fraction"]
        ax.loglog(vs, [f * (1 - f) * (fit["A"] / v) ** fit["alpha"] for v in vs], "-",
                  color="black", label=f"A = {fit['A']:.3g}, alpha = {fit['alpha']:.2f}")
        ax.legend(fontsize=8)
    ax.set_title("variance of the volume fraction", fontsize=9)
    ax.set_xlabel("box area / volume")
    for ax in axes[len(shown) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("csv", help="table written by `rvegen ensemble` (- for stdin)")
    p.add_argument("--precision", type=float, default=0.01,
                   help="wanted standard deviation of the fraction, relative (default 0.01)")
    p.add_argument("--plot", metavar="FILE", help="write the figure (needs matplotlib)")
    args = p.parse_args(argv)
    if not args.precision > 0:
        p.error("--precision must be positive")
    sizes = read(args.csv)
    if not sizes:
        print("plot_ensemble: no rows in the table", file=sys.stderr)
        return 1
    fit = report(sizes, args.precision)
    if args.plot:
        plot(sizes, fit, args.plot)
        print(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
