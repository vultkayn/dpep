"""Whether a chunk's pre-barrier latency z is bilinear in (cached context π, chunk tokens c): the analysis that
simulate.py (z from the simulator's cost model) and summarize.py (z measured on the node) share. numpy; matplotlib
for the plots only, imported by them.

z(c, π): a worker's own time before the iteration's barrier (the MoE dispatch), its batch holding one chunk of c new
tokens after π cached ones and nothing else. In the simulator, thunderagent-replay's CostModel.pre_barrier_latency;
on the node, the chunk rank's worker cost A_w from its kernel traces (analysis/traces.py worker_cost_ms).

The claim tested: at long enough π, z = a + b c + e π + f c π, so that
1. at a fixed π, the shift δz between two chunks is proportional to their δc, with slope b + f π;
2. at a fixed c, δz is proportional to δπ, with slope e + f c;
and the causal (new, new) attention, quadratic in c, adds little. A row is a grid point: pi, c, z_ms, and optionally
new_kernel_ms and prefix_kernel_ms, the new-token (causal, ragged) and cached-prefix (paged) attention kernels'.
"""
import csv
import math
import statistics
import textwrap
from collections import defaultdict
from itertools import combinations

import numpy as np

ALONG = {"c": ("pi", "c"), "pi": ("c", "pi")}   # along x: (the key held fixed, the key that varies)
# The iso-π lines: the validated blue ramp's ordinal steps 250-700 (light surface, lightest 2.06:1). The iso-c lines:
# matplotlib's Oranges from 0.45 (lightest ~2:1 on white), a second sequential context in its own hue.
BLUE_STEPS = ["#84b9f3", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def tokens_label(tokens: int) -> str:
    """2048 -> 2K, 131072 -> 128K, 768 -> 768."""
    return f"{tokens // 1024}K" if tokens >= 1024 and tokens % 1024 == 0 else str(tokens)


def pair_rows(rows: list[dict], along: str) -> list[dict]:
    """Every pair of rows sharing the fixed key, along x ("c": pairs of chunks at one π; "pi": pairs of contexts at
    one c): fixed, x1 < x2, dx = x2 - x1, z1, z2, dz = |z2 - z1|, dz_signed = z2 - z1 (< 0: the larger x faster)."""
    fixed_key, x_key = ALONG[along]
    by_fixed = defaultdict(list)
    for row in rows:
        by_fixed[row[fixed_key]].append(row)
    pairs = []
    for fixed, members in sorted(by_fixed.items()):
        for low, high in combinations(sorted(members, key=lambda row: row[x_key]), 2):
            pairs.append({"along": along, "fixed": fixed, "x1": low[x_key], "x2": high[x_key],
                          "dx": high[x_key] - low[x_key], "z1": low["z_ms"], "z2": high["z_ms"],
                          "dz": abs(high["z_ms"] - low["z_ms"]), "dz_signed": high["z_ms"] - low["z_ms"]})
    return pairs


def slice_fits(rows: list[dict], along: str) -> dict[int, dict]:
    """Per value of the fixed key, z = intercept + slope x by least squares over the slice: slope (ms per token),
    intercept, r2, and max_pair_deviation, the worst pair's |dz - slope dx| / (slope dx): how far a shift strays
    from proportional within the slice."""
    fixed_key, x_key = ALONG[along]
    by_fixed = defaultdict(list)
    for row in rows:
        by_fixed[row[fixed_key]].append(row)
    fits = {}
    for fixed, members in sorted(by_fixed.items()):
        x = np.array([row[x_key] for row in members], dtype=float)
        z = np.array([row["z_ms"] for row in members], dtype=float)
        if len(set(x)) < 2:
            continue
        slope, intercept = np.polyfit(x, z, 1)
        residual = z - (intercept + slope * x)
        total = float(((z - z.mean()) ** 2).sum())
        deviations = [abs(pair["dz"] - slope * pair["dx"]) / (slope * pair["dx"])
                      for pair in pair_rows(members, along) if slope > 0]
        fits[fixed] = {"slope": float(slope), "intercept": float(intercept),
                       "r2": 1 - float((residual ** 2).sum()) / total if total else 1.0,
                       "max_pair_deviation": max(deviations) if deviations else math.nan}
    return fits


SEGMENT_SIDE_SHIFTS = 2   # fit_two_segments: distinct |δx| on each side of the knee


def fit_two_segments(pairs: list[dict]) -> dict | None:
    """One level's pairs (pair_rows' at one value of the fixed key) fitted with two linear segments through the
    origin, continuous at the knee k: δz = s₁ min(δx, k) + s₂ max(δx - k, 0), by least squares on δz, k the best of
    the pairs' own δx with SEGMENT_SIDE_SHIFTS distinct δx on each side. δz proportional to δx gives s₂ = s₁; a
    convex z (a c² term, a step) s₂ > s₁. Fewer distinct δx: one segment, s₂ = s₁ and knee None. Returns n, knee,
    slope_1, slope_2 (ms per token), slope_ratio (s₂ / s₁), r2 and r2_one_segment (of δz, about its mean), or None
    without a pair."""
    if not pairs:
        return None
    dx = np.array([pair["dx"] for pair in pairs], dtype=float)
    dz = np.array([pair["dz"] for pair in pairs], dtype=float)
    total = float(((dz - dz.mean()) ** 2).sum())

    def r2(sse: float) -> float:
        return 1 - sse / total if total else 1.0

    one = float(dx @ dz / (dx @ dx))
    sse_one = float(((dz - one * dx) ** 2).sum())
    best = (sse_one, None, (one, one))
    distinct = sorted(set(dx.tolist()))
    for knee in distinct[SEGMENT_SIDE_SHIFTS - 1:len(distinct) - SEGMENT_SIDE_SHIFTS]:
        design = np.column_stack([np.minimum(dx, knee), np.maximum(dx - knee, 0)])
        coefficients, *_ = np.linalg.lstsq(design, dz, rcond=None)
        sse = float(((dz - design @ coefficients) ** 2).sum())
        if best[1] is None or sse < best[0]:
            best = (sse, knee, tuple(map(float, coefficients)))
    sse, knee, (slope_1, slope_2) = best
    return {"n": len(pairs), "knee": int(knee) if knee is not None else None, "slope_1": slope_1, "slope_2": slope_2,
            "slope_ratio": slope_2 / slope_1 if slope_1 else math.nan, "r2": r2(sse), "r2_one_segment": r2(sse_one)}


def two_segment_dz(fit: dict, dx: float) -> float:
    """fit_two_segments' δz at δx."""
    knee = fit["knee"] if fit["knee"] is not None else dx
    return fit["slope_1"] * min(dx, knee) + fit["slope_2"] * max(dx - knee, 0)


def level_segments(pairs: list[dict]) -> dict[int, dict]:
    """fit_two_segments of pairs (pair_rows') at each value of the fixed key."""
    by_fixed = defaultdict(list)
    for pair in pairs:
        by_fixed[pair["fixed"]].append(pair)
    return {fixed: fit_two_segments(members) for fixed, members in sorted(by_fixed.items())}


def fit_bilinear(rows: list[dict], pi_min: int = 0, quadratic: bool = False) -> dict:
    """z = a + b c + e π + f c π (+ q c² if quadratic) over the rows with π >= pi_min, by relative least squares
    (each residual over its z, as z spans decades): the coefficients (ms, ms per token, ms per token²), n, pi_min,
    r2 (of z itself), and the relative errors' median and max. Fails with fewer rows than coefficients."""
    used = [row for row in rows if row["pi"] >= pi_min and row["z_ms"] > 0]
    columns = ["a", "b", "e", "f"] + (["q"] if quadratic else [])
    assert len(used) >= len(columns), (len(used), "rows for", columns)
    c = np.array([row["c"] for row in used], dtype=float)
    pi = np.array([row["pi"] for row in used], dtype=float)
    z = np.array([row["z_ms"] for row in used], dtype=float)
    design = np.column_stack([np.ones_like(c), c, pi, c * pi] + ([c * c] if quadratic else []))
    coefficients, *_ = np.linalg.lstsq(design / z[:, None], np.ones_like(z), rcond=None)
    predicted = design @ coefficients
    relative = np.abs(predicted - z) / z
    total = float(((z - z.mean()) ** 2).sum())
    return {**dict(zip(columns, map(float, coefficients))), "n": len(used), "pi_min": pi_min,
            "r2": 1 - float(((predicted - z) ** 2).sum()) / total if total else 1.0,
            "rel_err_median": float(np.median(relative)), "rel_err_max": float(relative.max())}


def bilinear_z(fit: dict, c: float, pi: float) -> float:
    return fit["a"] + fit["b"] * c + fit["e"] * pi + fit["f"] * c * pi + fit.get("q", 0.0) * c * c


def bilinear_slope(fit: dict, along: str, fixed: float) -> float:
    """∂z/∂x of the bilinear law at the fixed key's value: b + f π along c (without the c² term), e + f c along π."""
    return fit["b"] + fit["f"] * fixed if along == "c" else fit["e"] + fit["f"] * fixed


def quadratic_share(row: dict) -> float:
    """The share of z in the new-token (causal) attention kernel, NaN without it."""
    return row["new_kernel_ms"] / row["z_ms"] if row.get("new_kernel_ms") is not None and row["z_ms"] > 0 else math.nan


def median_rows(samples: list[dict], keys: tuple[str, ...], values: tuple[str, ...]) -> list[dict]:
    """One row per distinct keys, each of values the median of its samples (None ignored), and n, the samples."""
    groups = defaultdict(list)
    for sample in samples:
        groups[tuple(sample[key] for key in keys)].append(sample)
    rows = []
    for key, members in sorted(groups.items()):
        row = dict(zip(keys, key)) | {"n": len(members)}
        for value in values:
            present = [member[value] for member in members if member.get(value) is not None]
            row[value] = statistics.median(present) if present else None
        rows.append(row)
    return rows


FIT_RANGES = (0, 8192, 32768)   # π >= each: the fits beside the headline range (zgrid.yaml fit_min_context_tokens)


BILINEAR_COEFFICIENTS = 4   # a, b, e, f


def fit_rows(rows: list[dict], pi_min: int) -> int:
    """How many of rows fit_bilinear would use over π >= pi_min."""
    return sum(row["pi"] >= pi_min and row["z_ms"] > 0 for row in rows)


def headline_range(rows: list[dict], fit_min: int) -> int | None:
    """The π range of a group's headline fit: π >= fit_min while it holds a cell per coefficient, else every π (a
    sparse grid: the smoke's, or one with cells left), else None: too few cells for any fit."""
    return next((pi_min for pi_min in (fit_min, 0) if fit_rows(rows, pi_min) >= BILINEAR_COEFFICIENTS), None)


def analyse(rows: list[dict], group_keys: tuple[str, ...], fit_min: int) -> dict:
    """The views above for each group of rows (by group_keys): {group: {rows, fits, headline, headline_min, slices,
    pairs}}. headline_min: headline_range's; headline: its fit, None without one. fits by π range ("pi>=N": the
    headline's, and FIT_RANGES' and fit_min's with twice the coefficients in cells) and "pi>=<headline_min>+c2", the
    headline range with a c² term, given a cell per coefficient. segments: {along: level_segments}. Sets each row's z_bilinear_ms and bilinear_rel_err
    (the headline fit's, NaN without one) and quadratic_share."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    analysis = {}
    for group, members in groups.items():
        headline_min = headline_range(members, fit_min)
        fits = {f"pi>={pi_min}": fit_bilinear(members, pi_min) for pi_min in sorted({*FIT_RANGES, fit_min, 0})
                if pi_min == headline_min or fit_rows(members, pi_min) >= 2 * BILINEAR_COEFFICIENTS}
        if headline_min is not None and fit_rows(members, headline_min) > BILINEAR_COEFFICIENTS:
            fits[f"pi>={headline_min}+c2"] = fit_bilinear(members, headline_min, quadratic=True)
        headline = fits[f"pi>={headline_min}"] if headline_min is not None else None
        for row in members:
            row["z_bilinear_ms"] = bilinear_z(headline, row["c"], row["pi"]) if headline else math.nan
            row["bilinear_rel_err"] = (row["z_bilinear_ms"] - row["z_ms"]) / row["z_ms"] if row["z_ms"] else math.nan
            row["quadratic_share"] = quadratic_share(row)
        pairs = {along: pair_rows(members, along) for along in ALONG}
        analysis[group] = {"rows": members, "fits": fits, "headline": headline, "headline_min": headline_min,
                           "slices": {along: slice_fits(members, along) for along in ALONG}, "pairs": pairs,
                           "segments": {along: level_segments(pairs[along]) for along in ALONG}}
    return analysis


def headline_note(result: dict) -> str:
    """A panel's note on its headline fit."""
    fit = result["headline"]
    if fit is None:
        return f"{len(result['rows'])} cells: too few for a bilinear fit"
    return (f"fit over π ≥ {tokens_label(result['headline_min'])}: R² {fit['r2']:.4f}, |rel err| median "
            f"{fit['rel_err_median']:.1%}, max {fit['rel_err_max']:.1%}")


def flat_tables(analysis: dict, group_keys: tuple[str, ...]) -> tuple[list, list, list, list]:
    """The pairs, slices, fits and two-segment fits (per level) of analyse's result as CSV rows, each led by its
    group's keys. A pair carries dz_bilinear, the headline fit's slope x dx (NaN without a fit), and its deviation
    from it."""
    pairs, slices, fits, segments = [], [], [], []
    for group, result in analysis.items():
        labels = dict(zip(group_keys, group))
        headline = result["headline"]
        for along, members in result["pairs"].items():
            for pair in members:
                predicted = bilinear_slope(headline, along, pair["fixed"]) * pair["dx"] if headline else math.nan
                pairs.append({**labels, **pair, "dz_bilinear": predicted,
                              "deviation": (pair["dz"] - predicted) / predicted if predicted > 0 else math.nan})
        for along, by_fixed in result["slices"].items():
            for fixed, fit in by_fixed.items():
                slices.append({**labels, "along": along, "fixed": fixed, **fit})
        for name, fit in result["fits"].items():
            fits.append({**labels, "fit": name, **fit})
        for along, by_fixed in result["segments"].items():
            for fixed, fit in by_fixed.items():
                segments.append({**labels, "along": along, "fixed": fixed, **fit})
    return pairs, slices, fits, segments


def write_csv(path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, columns)
        writer.writeheader()
        writer.writerows({key: (f"{value:.6g}" if isinstance(value, float) else value) for key, value in row.items()}
                         for row in rows)


def pair_deviations(result: dict, along: str, fixed_min: int = 0) -> list[float]:
    """|dz - slope dx| / (slope dx) of every pair of the slices along x whose fixed value is >= fixed_min, slope the
    slice's own (slice_fits'): how far each shift strays from proportional within its slice."""
    slices = result["slices"][along]
    return [abs(pair["dz"] - slices[pair["fixed"]]["slope"] * pair["dx"]) / (slices[pair["fixed"]]["slope"] * pair["dx"])
            for pair in result["pairs"][along]
            if pair["fixed"] >= fixed_min and pair["fixed"] in slices and slices[pair["fixed"]]["slope"] > 0]


def summary_lines(result: dict, fit_min: int) -> list[str]:
    """A group's summary: the headline bilinear fit; z linear in c at each π >= fit_min and in π at each c (the
    slices' worst R², the pairs' deviation from proportional, median and max); the new-token kernel's share of z;
    ∂z/∂c by π (each slice's slope)."""
    fit, headline_min = result["headline"], result["headline_min"]
    label = tokens_label(fit_min)
    if fit is None:
        lines = [f"  bilinear fit: {len(result['rows'])} cells, fewer than its {BILINEAR_COEFFICIENTS} coefficients"]
    else:
        shortfall = ("" if headline_min == fit_min else f"; π >= {label} holds {fit_rows(result['rows'], fit_min)}, "
                     f"fewer than its {BILINEAR_COEFFICIENTS} coefficients")
        lines = [f"  bilinear fit over π >= {tokens_label(headline_min)} ({fit['n']} cells{shortfall}): "
                 f"z = {fit['a']:.4g} + {fit['b']:.4g} c + {fit['e']:.4g} π + {fit['f']:.4g} cπ ms; R² {fit['r2']:.4f}, "
                 f"|rel err| median {fit['rel_err_median']:.1%}, max {fit['rel_err_max']:.1%}"]
    along_c = [s for pi, s in result["slices"]["c"].items() if pi >= fit_min]
    along_pi = list(result["slices"]["pi"].values())
    dev_c, dev_pi = pair_deviations(result, "c", fit_min), pair_deviations(result, "pi")

    def linearity(slices: list[dict], deviations: list[float], pairs_label: str) -> str:
        if not slices:
            return "no slice of 2 cells"
        text = f"R² >= {min(s['r2'] for s in slices):.4f}"
        if deviations:
            text += f", {pairs_label}median {statistics.median(deviations):.1%}, max {max(deviations):.1%}"
        return text

    lines.append(f"  linear in c at each π >= {label}: {linearity(along_c, dev_c, 'pairs off proportional ')}; "
                 f"in π at each c: {linearity(along_pi, dev_pi, '')}")
    shares = [(row["quadratic_share"], row) for row in result["rows"]
              if row["pi"] >= fit_min and not math.isnan(row.get("quadratic_share", math.nan))]
    if shares:
        worst, row = max(shares, key=lambda item: item[0])
        long = [share for share, row in shares if row["pi"] >= 4 * fit_min]
        lines.append(f"  new-token (causal) attention kernel / z at π >= {label}: max {worst:.1%} (c {row['c']}, "
                     f"π {row['pi']})" + (f"; at π >= {tokens_label(4 * fit_min)}: max {max(long):.1%}" if long else ""))
    lines.append("  ∂z/∂c by π (ms/token): " + " ".join(f"{tokens_label(pi)} {s['slope']:.3g}"
                                                       for pi, s in sorted(result["slices"]["c"].items())))

    def segments(along: str, fixed_min: int) -> str:
        fits = [fit for fixed, fit in result["segments"][along].items()
                if fixed >= fixed_min and fit and fit["knee"] is not None]
        if not fits:
            return f"fewer than {2 * SEGMENT_SIDE_SHIFTS} shifts per level"
        ratios, knees = [fit["slope_ratio"] for fit in fits], [fit["knee"] for fit in fits]
        return (f"{min(ratios):.2f}-{max(ratios):.2f}, knee δ{'c' if along == 'c' else 'π'} "
                f"{tokens_label(min(knees))}-{tokens_label(max(knees))}")

    lines.append(f"  two segments through 0, slope beyond the knee / before (1: proportional): δz on δc at each π >= "
                 f"{label} {segments('c', fit_min)}; δz on δπ at each c {segments('pi', 0)}")
    return lines


# ----------------------------------------------------------------------------------------------- plots


def level_markers(levels: list[int]) -> dict[int, str]:
    """A marker per level, dots and crosses alternating up the levels, so two neighbouring shades differ in shape."""
    return {level: "o" if index % 2 == 0 else "X" for index, level in enumerate(levels)}


def level_colors(levels: list[int], along: str) -> dict[int, str]:
    """A color per level: the blue ramp for iso-π lines (along c), Oranges for iso-c lines (along π), light to dark
    with the level."""
    import matplotlib
    if along == "c":
        steps = BLUE_STEPS if len(levels) <= len(BLUE_STEPS) else [
            matplotlib.colors.to_hex(matplotlib.colormaps["Blues"](x)) for x in np.linspace(0.45, 1.0, len(levels))]
        picks = np.linspace(0, len(steps) - 1, len(levels)).round().astype(int)
        return {level: steps[pick] for level, pick in zip(levels, picks)}
    return {level: matplotlib.colors.to_hex(matplotlib.colormaps["Oranges"](x))
            for level, x in zip(levels, np.linspace(0.45, 0.95, len(levels)))}


def style_axes(axes) -> None:
    axes.grid(True, which="major", color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(MUTED)
    axes.tick_params(colors=MUTED, labelsize=8)


ZOOM_MAX = {"c": 8192, "pi": 512}   # plot_pairs' second row: the levels up to this (π along c, c along π), whose
                                    # shifts, a few ms, the first row's scale squeezes against its y axis


def figure_margins(figure, caption: str, n_columns: int) -> tuple[str, float, float]:
    """The figure's caption wrapped to its width, and the bottom and top of tight_layout's rect for a figure-wide
    legend and that caption below the axes and a suptitle above, in inches as the figure's height varies."""
    caption = textwrap.fill(caption, 60 * n_columns) if caption else ""
    lines = caption.count("\n") + 1 if caption else 0
    height = figure.get_figheight()
    return caption, (0.28 + 0.14 * lines) / height, 1 - 0.25 / height


def plot_pairs(panels: list[dict], along: str, path, title: str, caption: str = "", signed: bool = False) -> None:
    """|δz| (x, ms) against |δx| (y, tokens) of every pair of a slice, on linear axes, one column each of panels,
    colored by the fixed key's level (a ramp per row, dots and crosses alternating): every level in the first row,
    those up to ZOOM_MAX[along] zoomed in the second. Through each level's points, its two-segment fit
    (fit_two_segments: two rays joined at the knee, one if they have the same slope) of the panel's rows (solid) and
    of its reference rows if any (dashed: the simulator's on the same cells, beside a measurement). The axes end past
    the points; a longer line is cut. panels: {title, rows, reference_rows (or None), note}. Writes path (PNG).
    signed: z₁ - z₂ against x₁ - x₂ instead, each pair in both orders (point-symmetric through the origin), the fits
    of the signed shifts (dz_signed) drawn through it both ways: a pair whose larger x was faster falls on the left
    of the origin's upper half."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    level_name = "π" if along == "c" else "c"
    figure, grid = plt.subplots(2, len(panels), figsize=(4.6 * len(panels), 8.4), squeeze=False)
    for column, panel in enumerate(panels):
        def shifts(rows: list[dict]) -> list[dict]:   # the pairs, dz the signed shift if signed
            return [{**pair, "dz": pair["dz_signed"]} if signed else pair for pair in pair_rows(rows, along)]

        pairs = shifts(panel["rows"])
        all_levels = sorted({pair["fixed"] for pair in pairs})
        fits = [(level_segments(pairs), "-")]
        if panel.get("reference_rows"):
            fits.append((level_segments(shifts(panel["reference_rows"])), "--"))
        zoomed = [level for level in all_levels if level <= ZOOM_MAX[along]]
        for row, levels in enumerate((all_levels, zoomed)):
            axes = grid[row][column]
            colors = level_colors(levels, along)   # the row's own ramp, so the zoomed levels stay apart
            markers = level_markers(levels)
            shown = [pair for pair in pairs if pair["fixed"] in levels]
            if not shown:
                axes.axis("off")
                continue
            for level in levels:
                members = [pair for pair in shown if pair["fixed"] == level]
                sides = (1, -1) if signed else (1,)
                axes.scatter([side * pair["dz"] for side in sides for pair in members],
                             [side * pair["dx"] for side in sides for pair in members],
                             s=18 if markers[level] == "o" else 30, marker=markers[level], color=colors[level],
                             edgecolors="white", linewidths=0.5, zorder=3)
                for by_level, style in fits:
                    fit = by_level.get(level)
                    if not fit:
                        continue
                    dx_end = max(pair["dx"] for pair in members) * 1.05
                    dx_line = [0, fit["knee"], dx_end] if fit["knee"] is not None else [0, dx_end]
                    if signed:   # through the origin both ways
                        dx_line = [-dx for dx in reversed(dx_line[1:])] + dx_line
                    axes.plot([math.copysign(two_segment_dz(fit, abs(dx)), dx) for dx in dx_line], dx_line,
                              linestyle=style,
                              color=colors[level], linewidth=1.6 if style == "-" else 1.1,
                              alpha=1.0 if style == "-" else 0.75, zorder=2)
            x_end = max(abs(pair["dz"]) for pair in shown) * 1.08 or 1
            y_end = max(pair["dx"] for pair in shown) * 1.08 or 1
            axes.set_xlim(-x_end if signed else 0, x_end)
            axes.set_ylim(-y_end if signed else 0, y_end)
            if signed:
                axes.axhline(0, color=MUTED, linewidth=0.7, zorder=1)
                axes.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
            if along == "pi":   # π's ticks at powers of 2, in K
                step = 2 ** max(0, math.floor(math.log2(max(pair["dx"] for pair in shown) / 8 or 1)))
                axes.yaxis.set_major_locator(MultipleLocator(step))
                axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: tokens_label(int(value))))
            style_axes(axes)
            if row == 0:
                note = panel.get("note", "")
                axes.set_title(panel["title"], fontsize=10, color=INK, loc="left", pad=6 + 9 * bool(note))
                if note:
                    axes.text(0, 1.015, note, transform=axes.transAxes, fontsize=7, color=MUTED, va="bottom", ha="left")
            else:
                axes.set_title(f"{panel['title']}: {level_name} ≤ {tokens_label(ZOOM_MAX[along])}, zoomed", fontsize=9,
                               color=INK, loc="left")
            bars = "" if signed else "|"
            axes.set_xlabel(f"{bars}z₁ − z₂{bars}, pre-barrier latency shift (ms)", fontsize=9, color=INK)
            axes.set_ylabel(f"{bars}{'c₁ − c₂' if along == 'c' else 'π₁ − π₂'}{bars} "
                            f"({'chunk' if along == 'c' else 'cached context'} tokens)", fontsize=9, color=INK)
            handles = [Line2D([], [], color=colors[level], marker=markers[level], linestyle="-",
                              markersize=4.5 if markers[level] == "o" else 6, markeredgecolor="white",
                              markeredgewidth=0.5, label=f"{level_name} = {tokens_label(level)}") for level in levels]
            axes.legend(handles=handles, fontsize=7, frameon=False, loc="lower right",
                        title=f"iso-{level_name} lines", title_fontsize=7)
    style_handles = [Line2D([], [], color=MUTED, marker="o", linestyle="none", markersize=4,
                            label=f"a pair of grid points at one {level_name}{', both orders' if signed else ''} "
                                  "(dots and crosses alternate by level)"),
                     Line2D([], [], color=MUTED, linestyle="-",
                            label=f"two-segment fit per {level_name}{' of the signed shifts' if signed else ''}, "
                                  "through 0, joined at a knee")]
    if any(panel.get("reference_rows") for panel in panels):
        style_handles.append(Line2D([], [], color=MUTED, linestyle="--", label="simulator's, on the same cells"))
    figure.legend(handles=style_handles, loc="lower center", ncol=len(style_handles), fontsize=7.5, frameon=False)
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    caption, bottom, top = figure_margins(figure, caption, len(panels))
    if caption:
        figure.text(0.01, 0.21 / figure.get_figheight(), caption, fontsize=7, color=MUTED, ha="left", va="bottom")
    figure.tight_layout(rect=(0, bottom, 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)


SMALL_CHUNKS = 512   # plot_z_vs_c's third row: the chunks below this, every π


def plot_z_vs_c(panels: list[dict], path, title: str, caption: str = "") -> None:
    """z itself (y, ms) against the chunk size c (x, tokens) on linear axes, a line per π through its cells, one column
    each of panels, colored by π (a ramp per row, dots and crosses alternating): every π in the first row, those up
    to ZOOM_MAX["c"] zoomed in the second, every π at c < SMALL_CHUNKS in the third. The reference rows if any are
    drawn dashed (the simulator's z on the same cells, beside a measurement). panels: {title, rows, reference_rows
    (or None), note}. Writes path (PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    figure, grid = plt.subplots(3, len(panels), figsize=(4.6 * len(panels), 12.4), squeeze=False)
    for column, panel in enumerate(panels):
        all_levels = sorted({row["pi"] for row in panel["rows"]})
        zoomed = [level for level in all_levels if level <= ZOOM_MAX["c"]]
        views = ((all_levels, math.inf, ""), (zoomed, math.inf, f"π ≤ {tokens_label(ZOOM_MAX['c'])}, zoomed"),
                 (all_levels, SMALL_CHUNKS, f"c < {tokens_label(SMALL_CHUNKS)}, zoomed"))
        for row_index, (levels, c_below, zoom_title) in enumerate(views):
            axes = grid[row_index][column]
            colors = level_colors(levels, "c")   # the row's own ramp, so the zoomed levels stay apart
            markers = level_markers(levels)
            shown = [row for row in panel["rows"] if row["pi"] in levels and row["c"] < c_below]
            if not shown:
                axes.axis("off")
                continue
            for level in levels:
                for rows, style in ((panel["rows"], "-"), (panel.get("reference_rows") or [], "--")):
                    members = sorted((row for row in rows if row["pi"] == level and row["c"] < c_below),
                                     key=lambda row: row["c"])
                    if not members:
                        continue
                    solid = style == "-"
                    axes.plot([row["c"] for row in members], [row["z_ms"] for row in members], linestyle=style,
                              color=colors[level], linewidth=1.5 if solid else 1.1, alpha=1.0 if solid else 0.75,
                              marker=markers[level] if solid else None,
                              markersize=4.5 if markers[level] == "o" else 6, markeredgecolor="white",
                              markeredgewidth=0.5, zorder=3 if solid else 2)
            axes.set_xlim(0, min(max(row["c"] for row in shown) * 1.03, c_below))
            axes.set_ylim(0, max(row["z_ms"] for row in shown) * 1.06 or 1)
            axes.xaxis.set_major_locator(MultipleLocator(2 ** max(0, math.floor(math.log2(max(row["c"] for row in shown) / 4)))))
            axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: tokens_label(int(value))))
            style_axes(axes)
            if row_index == 0:
                note = panel.get("note", "")
                axes.set_title(panel["title"], fontsize=10, color=INK, loc="left", pad=6 + 9 * bool(note))
                if note:
                    axes.text(0, 1.015, note, transform=axes.transAxes, fontsize=7, color=MUTED, va="bottom", ha="left")
            else:
                axes.set_title(f"{panel['title']}: {zoom_title}", fontsize=9, color=INK, loc="left")
            axes.set_xlabel("c, chunk size (tokens)", fontsize=9, color=INK)
            axes.set_ylabel("z, pre-barrier latency (ms)", fontsize=9, color=INK)
            handles = [Line2D([], [], color=colors[level], marker=markers[level], linestyle="-",
                              markersize=4.5 if markers[level] == "o" else 6, markeredgecolor="white",
                              markeredgewidth=0.5, label=f"π = {tokens_label(level)}") for level in levels]
            axes.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", title="iso-π lines",
                        title_fontsize=7)
    style_handles = [Line2D([], [], color=MUTED, marker="o", linestyle="-", markersize=4,
                            label="z of each cell, joined along c at one π (dots and crosses alternate by π)")]
    if any(panel.get("reference_rows") for panel in panels):
        style_handles.append(Line2D([], [], color=MUTED, linestyle="--", label="simulator's z, on the same cells"))
    figure.legend(handles=style_handles, loc="lower center", ncol=len(style_handles), fontsize=7.5, frameon=False)
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    caption, bottom, top = figure_margins(figure, caption, len(panels))
    if caption:
        figure.text(0.01, 0.21 / figure.get_figheight(), caption, fontsize=7, color=MUTED, ha="left", va="bottom")
    figure.tight_layout(rect=(0, bottom, 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_quadratic_share(panels: list[dict], path, title: str, caption: str = "") -> None:
    """The share of z in the new-token (causal, quadratic in c) attention kernel against π, a line per c, one panel
    each of panels ({title, rows, note}; the rows with new_kernel_ms). Writes path (PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes_row = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.0), squeeze=False)
    for axes, panel in zip(axes_row[0], panels):
        rows = [row for row in panel["rows"] if not math.isnan(quadratic_share(row))]
        pis = sorted({row["pi"] for row in rows})
        chunks = sorted({row["c"] for row in rows})
        colors = level_colors(chunks, "pi")
        markers = level_markers(chunks)
        for c in chunks:
            members = sorted((row for row in rows if row["c"] == c), key=lambda row: row["pi"])
            axes.plot([row["pi"] for row in members], [100 * quadratic_share(row) for row in members],
                      marker=markers[c], markersize=4 if markers[c] == "o" else 5.5, markeredgecolor="white",
                      markeredgewidth=0.5, linewidth=1.6, color=colors[c], label=f"c = {tokens_label(c)}")
        for level in (5, 10):
            axes.axhline(level, color=MUTED, linewidth=0.7, linestyle=":")
        step = 2 ** max(0, math.floor(math.log2(max(pis) / 8))) if pis and max(pis) > 0 else 1
        ticks = list(range(0, max(pis, default=0) + step, step))
        axes.set_xticks(ticks, [tokens_label(tick) for tick in ticks])
        axes.set_xlim(-step / 4, max(pis, default=0) + step / 4)
        style_axes(axes)
        axes.set_ylim(bottom=0)
        axes.set_title(panel["title"], fontsize=10, color=INK, loc="left")
        axes.set_xlabel("π, cached context (tokens)", fontsize=9, color=INK)
        axes.set_ylabel("new-token attention kernel / z (%)", fontsize=9, color=INK)
        if panel.get("note"):
            axes.text(0.98, 0.98, panel["note"], transform=axes.transAxes, fontsize=7, color=MUTED, va="top", ha="right")
        axes.legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    caption, bottom, top = figure_margins(figure, caption, len(panels))
    if caption:
        figure.text(0.01, 0.06 / figure.get_figheight(), caption, fontsize=7, color=MUTED, ha="left", va="bottom")
    figure.tight_layout(rect=(0, bottom - 0.2 / figure.get_figheight(), 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)
