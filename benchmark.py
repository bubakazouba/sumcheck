"""Benchmark the sum-check protocol: count operations, fit formulas, draw a chart.

For each number of variables n this runs the protocol and records how many
additions and multiplications the prover and the verifier each performed, and
their cost (by default 5 x multiplications + additions). It then finds the
formula that best fits each of those, such as 4*4^n - 4*2^n + 1, and draws one
chart with every line on it.

    python benchmark.py                    # measure n = 1..8, project to n = 20
    python benchmark.py --max-n 6          # quicker
    python benchmark.py --runs 3           # average over 3 runs per n
    python benchmark.py --mul-cost 10      # cost = 10 x multiplications + additions
    python benchmark.py --project-to 0     # no projection, measured sizes only
    python benchmark.py --field-order 17   # run in GF(17) instead of GF(2^8)
    python benchmark.py --label fast-prover  # keep results for a new version
    python benchmark.py --no-open          # save the chart without showing it
"""

# matplotlib leaves some of its own argument types unspecified, which strict
# type checking reports on every call. Everything else here is still checked.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import webbrowser
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import galois
import matplotlib

matplotlib.use("Agg")  # draw straight to files; no window needed

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from field_element import Field, FieldElement
from prover import Prover
from verifier import Verifier

# --- chart style: one colour per party --------------------------------------
PROVER_COLOR = "#257de0"
VERIFIER_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
SURFACE = "#ffffff"


# --- measuring --------------------------------------------------------------
@dataclass
class Measurement:
    """Average operation counts of one party at one n."""

    additions: float
    multiplications: float

    def cost(self, mul_cost: float) -> float:
        return mul_cost * self.multiplications + self.additions


@dataclass
class Result:
    n: int
    prover: Measurement
    verifier: Measurement


def run_once(F: Field, n: int) -> tuple[Measurement, Measurement]:
    """Run the protocol on 2^n random values; return (prover, verifier) counts."""
    values = [FieldElement(F, int(F.Random())) for _ in range(2**n)]
    verifier = Verifier(F, n, values)
    accepted_sum = verifier.execute_sum_check_protocol(Prover)

    prover = verifier.prover
    assert prover is not None
    assert accepted_sum is not None, "the honest prover was rejected"
    return (
        Measurement(prover.counter["add"], prover.counter["mul"]),
        Measurement(verifier.counter["add"], verifier.counter["mul"]),
    )


def measure(F: Field, n: int, runs: int) -> Result:
    """Average the counts over several runs at the same n."""
    samples = [run_once(F, n) for _ in range(runs)]
    return Result(
        n=n,
        prover=Measurement(
            sum(p.additions for p, _ in samples) / runs,
            sum(p.multiplications for p, _ in samples) / runs,
        ),
        verifier=Measurement(
            sum(v.additions for _, v in samples) / runs,
            sum(v.multiplications for _, v in samples) / runs,
        ),
    )


# --- best fit ---------------------------------------------------------------
# Every line is fitted as  a*4^n + b*2^n + c*n + d.  Those four shapes cover
# what a sum-check party can do: work per pair of values (4^n), per value
# (2^n), per round (n), and a fixed amount.
TERM_NAMES = ["4ⁿ", "2ⁿ", "n", ""]
TERM_NAMES_PLAIN = ["4^n", "2^n", "n", ""]


def term_values(n: int) -> list[Fraction]:
    return [Fraction(4**n), Fraction(2**n), Fraction(n), Fraction(1)]


@dataclass
class Fit:
    coefficients: list[float]  # one per entry of TERM_NAMES
    exact: bool  # True when the formula reproduces every measured point

    def at(self, n: int) -> float:
        return sum(c * float(t) for c, t in zip(self.coefficients, term_values(n)))

    def formula(self, plain: bool = False) -> str:
        """For example  4·4ⁿ − 4·2ⁿ + 1,  or with plain=True  4*4^n - 4*2^n + 1
        (plain uses only characters every terminal can print)."""
        names = TERM_NAMES_PLAIN if plain else TERM_NAMES
        times, minus = ("*", "-") if plain else ("·", "−")
        text = ""
        for coefficient, name in zip(self.coefficients, names):
            if coefficient == 0:
                continue
            size = f"{abs(coefficient):g}"
            if name and size == "1":
                term = name
            elif name:
                term = f"{size}{times}{name}" if name != "n" else f"{size}n"
            else:
                term = size
            if not text:
                text = term if coefficient > 0 else f"{minus}{term}"
            else:
                text += f" + {term}" if coefficient > 0 else f" {minus} {term}"
        return text or "0"


def best_fit(ns: list[int], ys: list[float]) -> Fit:
    """Least-squares fit of a*4^n + b*2^n + c*n + d, solved exactly."""
    rows = [term_values(n) for n in ns]
    targets = [Fraction(y) for y in ys]
    size = len(TERM_NAMES)

    # normal equations (A^T A) x = A^T y, as an augmented matrix
    zero = Fraction(0)
    matrix: list[list[Fraction]] = [
        [sum((row[i] * row[j] for row in rows), zero) for j in range(size)]
        + [sum((row[i] * y for row, y in zip(rows, targets)), zero)]
        for i in range(size)
    ]
    # Gauss-Jordan elimination with fractions, so there is no rounding error
    for column in range(size):
        pivot = next(r for r in range(column, size) if matrix[r][column] != 0)
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        matrix[column] = [x / matrix[column][column] for x in matrix[column]]
        for r in range(size):
            if r != column:
                factor = matrix[r][column]
                matrix[r] = [x - factor * p for x, p in zip(matrix[r], matrix[column])]

    # round to 2 decimals for display; tiny coefficients become 0 and drop out
    coefficients = [round(float(matrix[i][size]), 2) + 0.0 for i in range(size)]
    fit = Fit(coefficients, exact=False)
    fit.exact = all(abs(fit.at(n) - y) < 1e-6 * max(1.0, y) for n, y in zip(ns, ys))
    return fit


# --- the six lines ----------------------------------------------------------
@dataclass
class Series:
    name: str
    color: str
    marker: str  # "o" cost, "P" additions (a plus), "X" multiplications (a cross)
    width: float
    values: list[float]
    fit: Fit


def build_series(results: list[Result], mul_cost: float) -> list[Series]:
    ns = [r.n for r in results]

    def make(
        name: str, color: str, marker: str, width: float, ys: list[float]
    ) -> Series:
        return Series(name, color, marker, width, ys, best_fit(ns, ys))

    series: list[Series] = []
    for party, color, measurements in (
        ("Prover", PROVER_COLOR, [r.prover for r in results]),
        ("Verifier", VERIFIER_COLOR, [r.verifier for r in results]),
    ):
        series.append(
            make(
                f"{party} cost",
                color,
                "o",
                2.5,
                [m.cost(mul_cost) for m in measurements],
            )
        )
        series.append(
            make(
                f"{party} multiplications",
                color,
                "X",
                1.2,
                [m.multiplications for m in measurements],
            )
        )
        series.append(
            make(
                f"{party} additions",
                color,
                "P",
                1.2,
                [m.additions for m in measurements],
            )
        )
    return series


# --- table output -----------------------------------------------------------
def write_csv(results: list[Result], mul_cost: float, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "n",
                "values",
                "prover_additions",
                "prover_multiplications",
                "prover_cost",
                "verifier_additions",
                "verifier_multiplications",
                "verifier_cost",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.n,
                    2**r.n,
                    f"{r.prover.additions:g}",
                    f"{r.prover.multiplications:g}",
                    f"{r.prover.cost(mul_cost):g}",
                    f"{r.verifier.additions:g}",
                    f"{r.verifier.multiplications:g}",
                    f"{r.verifier.cost(mul_cost):g}",
                ]
            )


def print_table(results: list[Result], mul_cost: float) -> None:
    header = (
        f"{'n':>2} {'values':>6} | {'prover add':>10} {'prover mul':>10} "
        f"{'cost':>10} | {'verif. add':>10} {'verif. mul':>10} {'cost':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.n:>2} {2**r.n:>6} | {r.prover.additions:>10,.0f} "
            f"{r.prover.multiplications:>10,.0f} {r.prover.cost(mul_cost):>10,.0f} | "
            f"{r.verifier.additions:>10,.0f} {r.verifier.multiplications:>10,.0f} "
            f"{r.verifier.cost(mul_cost):>8,.0f}"
        )


def print_fits(series: list[Series], project_to: int) -> None:
    width = max(len(s.name) for s in series)
    print("Best fit for each line:")
    for s in series:
        note = "exact" if s.fit.exact else "approximate"
        line = f"  {s.name:<{width}} = {s.fit.formula(plain=True)}   ({note})"
        if project_to:
            line += f"   -> {compact(s.fit.at(project_to))} at n = {project_to}"
        print(line)


# --- chart ------------------------------------------------------------------
def compact(value: float, _position: float = 0) -> str:
    """1500 -> 1.5K, 521221 -> 521K, 2e6 -> 2M, 3e9 -> 3B, 4e12 -> 4T."""
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if value >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.3g}"


def draw_chart(
    series: list[Series],
    ns: list[int],
    mul_cost: float,
    project_to: int,
    path: Path,
) -> None:
    last_n = max(ns[-1], project_to)
    all_ns = list(range(ns[0], last_n + 1))
    projecting = last_n > ns[-1]

    figure, axes = plt.subplots(figsize=(13, 6.2), facecolor=SURFACE)
    figure.subplots_adjust(left=0.06, right=0.63, top=0.84, bottom=0.11)
    axes.set_facecolor(SURFACE)
    figure.text(
        0.06,
        0.945,
        "Sum-check operations and cost per run",
        fontsize=14,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    figure.text(
        0.06,
        0.895,
        f"Log scale. Cost = {mul_cost:g} × multiplications + additions. "
        "Marks are measured; lines are the best fit.",
        fontsize=10,
        color=TEXT_SECONDARY,
    )

    for s in series:
        # the fitted formula, drawn across the whole range
        axes.plot(
            all_ns,
            [s.fit.at(n) for n in all_ns],
            color=s.color,
            linewidth=s.width,
            solid_capstyle="round",
            zorder=3 if s.marker == "o" else 2,
        )
        # the measured points
        axes.plot(
            ns,
            s.values,
            linestyle="none",
            marker=s.marker,
            markersize=9 if s.marker == "o" else 8,
            color=s.color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5 if s.marker == "o" else 0.8,
            zorder=4,
        )
        # legend entry: line + mark, with the formula as the label
        axes.plot(
            [],
            [],
            color=s.color,
            linewidth=s.width,
            marker=s.marker,
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            label=f"{s.name}  =  {s.fit.formula()}",
        )

    axes.set_yscale("log")
    axes.yaxis.set_major_formatter(FuncFormatter(compact))
    axes.set_xticks(all_ns)
    axes.set_xlim(all_ns[0] - 0.4, all_ns[-1] + 0.4)
    axes.set_xlabel(
        "Number of variables n  (the input has 2ⁿ values)",
        color=TEXT_SECONDARY,
        fontsize=10,
    )
    axes.grid(True, which="major", axis="y", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    axes.minorticks_off()
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS_COLOR)
    axes.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=10)

    if projecting:
        # say plainly which part of the chart was not measured
        boundary = ns[-1] + 0.5
        axes.axvline(boundary, color=AXIS_COLOR, linewidth=1, zorder=1)
        for text, offset, align in (
            ("measured", -6, "right"),
            ("projected from the fit, not measured", 6, "left"),
        ):
            axes.annotate(
                text,
                xy=(boundary, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(offset, 4),
                textcoords="offset points",
                ha=align,
                va="bottom",
                fontsize=9,
                color=TEXT_SECONDARY,
            )

    legend = figure.legend(
        loc="upper left",
        bbox_to_anchor=(0.645, 0.84),
        frameon=False,
        fontsize=10,
        handlelength=2.2,
        labelspacing=0.9,
        title="Line  =  best-fit formula",
        title_fontsize=10,
        alignment="left",
    )
    legend.get_title().set_color(TEXT_SECONDARY)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    figure.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(figure)


def open_in_viewer(path: Path) -> None:
    """Pop the file up in the default image viewer."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        webbrowser.open(path.resolve().as_uri())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the sum-check protocol: count operations, fit "
        "formulas and draw a chart."
    )
    parser.add_argument("--min-n", type=int, default=1, help="smallest n (default 1)")
    parser.add_argument(
        "--max-n", type=int, default=8, help="largest n to measure (default 8)"
    )
    parser.add_argument(
        "--runs", type=int, default=1, help="runs to average per n (default 1)"
    )
    parser.add_argument(
        "--mul-cost",
        type=float,
        default=5,
        help="cost of one multiplication, in additions (default 5)",
    )
    parser.add_argument(
        "--project-to",
        type=int,
        default=20,
        help="extend the fitted lines to this n (default 20; 0 for none)",
    )
    parser.add_argument(
        "--label",
        default="current",
        help="name for this set of results, used in the file names",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "benchmark_results",
        help="folder to write the CSV and chart to",
    )
    parser.add_argument(
        "--field-order",
        type=int,
        default=2**8,
        help="size of the field to run in: a prime or a prime power (default 256)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="only save the chart; do not pop it up when finished",
    )
    args = parser.parse_args()
    min_n: int = args.min_n
    max_n: int = args.max_n
    runs: int = args.runs
    mul_cost: float = args.mul_cost
    project_to: int = args.project_to
    label: str = args.label
    out: Path = args.out
    no_open: bool = args.no_open
    field_order: int = args.field_order
    if min_n < 1 or runs < 1:
        parser.error("--min-n and --runs must be at least 1")
    if max_n - min_n + 1 < len(TERM_NAMES) + 1:
        parser.error(
            f"need at least {len(TERM_NAMES) + 1} sizes to fit a formula: "
            "raise --max-n or lower --min-n"
        )

    F = galois.GF(field_order)
    print(f"field: GF({field_order}), {runs} run(s) per n")

    results: list[Result] = []
    for n in range(min_n, max_n + 1):
        start = time.perf_counter()
        results.append(measure(F, n, runs))
        print(
            f"  n = {n:>2} ({2**n} values): {time.perf_counter() - start:.1f} s",
            flush=True,
        )

    series = build_series(results, mul_cost)
    print()
    print_table(results, mul_cost)
    print()
    print_fits(series, project_to if project_to > max_n else 0)

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    csv_path = out / f"{label}.csv"
    chart_path = out / f"{label}_chart.png"
    write_csv(results, mul_cost, csv_path)
    draw_chart(series, [r.n for r in results], mul_cost, project_to, chart_path)

    print()
    print(f"table: {csv_path}")
    print(f"chart: {chart_path}")
    if not no_open:
        open_in_viewer(chart_path)


if __name__ == "__main__":
    main()
