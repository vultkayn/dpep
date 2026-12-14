"""ATOM's per-token weight w for the port's DP prefill cost balancing (phase 2 of the PrefillDelayer port, SGLang's
--atom-prefill-delayer-balance-token-weight; e3.yaml's work_aware arm, its setting token_weight), from an E1
campaign's cost fit. Standard library and yaml (summarize.py's) only; on the node, where the step logs are:
    python3 -m agentic_prefill.e1.token_weight <results_dir>/<campaign> [--resamples N] [--seed S]
or bash agentic_prefill/native/e1_token_weight.sh <campaign>. Reads the campaign's records and step logs as
summarize.py does (summarize.summarize_campaign: summarize.py need not have run), writes token_weight.csv and
token_weight.txt into the campaign directory and prints token_weight.txt.

The mapping. The port (managers/atom_prefill_cost_balance.py, ATOM's _chunk_cost) prices k new tokens after `start`
cached ones at k (w + start + k/2): one unit per (new token, context token) pair, w units per new token. E1's cost
model (summarize.py) is Δ = a + γ c + δ c (K_j + c/2) + η K_j. On the terms the two share,
γ c + δ c (K_j + c/2) = δ c (γ/δ + K_j + c/2), so w = γ/δ, in tokens: the context at which a new token's attention
costs as much as its per-token work. The balancer compares the ranks' costs with each other only, so δ's scale drops
out. ATOM's form has no a (fixed per chunk) and no η K_j (the cached keys and values read once per chunk).

Per group (batching, B, K_d) and fit (summarize.py's W fit, the primary, and its chunk fit):
- w = γ/δ of the fit, in tokens; none, the reason given, if δ <= 0 (the cost does not grow with the context: the
  balancing should count tokens, w -> infinity) or γ < 0 (the port takes no negative w).
- The W fit only: a 95% interval of w by bootstrap over the group's cells (each resample draws as many cells, with
  replacement, and refits; percentiles 2.5 and 97.5 over the resamples with a w; the count without one given).
- The ATOM-form fit: the same points fitted by γ' c + δ' c (K_j + c/2) alone (no a, no η), w' = γ'/δ', its R² beside
  the full fit's: the w that best fits the port's form as it stands, and how much of Δ that form leaves out. Unlike
  w, w' absorbs a and η K_j into γ' and δ'.
The recommendation, per group: the W fit's w rounded to a token (the chunk fit's where the W fit was skipped, as H1's
prediction does), as the launch flag and as e3.yaml's setting.
"""
import argparse
import random
from pathlib import Path

from agentic_prefill.e1 import summarize
from agentic_prefill.e2.summarize import format_number, percentile, write_csv

ATOM_DEFAULT = 360000            # the port's default, ATOM's own: not measured on this hardware
FLAG = "--atom-prefill-delayer-balance-token-weight"
ATOM_TERMS = ("gamma", "delta")
ATOM_COLUMNS = (1, 2)            # of summarize.chunk_features (and summed_features): c and c (K_j + c/2)
RESAMPLES = 2000
SEED = 0
INTERVAL = (2.5, 97.5)           # percentiles of the bootstrap
KINDS = ("W", "chunk")           # the recommendation's order, summarize.prediction_fit's


def delta_ns(coefficients: dict) -> float:
    return coefficients["delta"] * summarize.COST_COLUMNS["delta"][1]


def gamma_us(coefficients: dict) -> float:
    return coefficients["gamma"] * summarize.COST_COLUMNS["gamma"][1]


def token_weight(coefficients: dict) -> tuple[float | None, str | None]:
    """(w = γ/δ in tokens, None), or (None, the reason there is none)."""
    if coefficients["delta"] <= 0:
        return None, (f"δ = {format_number(delta_ns(coefficients))} ns/token pair <= 0: the cost does not grow with "
                      "the context (balance by tokens, w -> infinity)")
    if coefficients["gamma"] < 0:
        return None, f"γ = {format_number(gamma_us(coefficients))} µs/token < 0: no w >= 0 matches"
    return coefficients["gamma"] / coefficients["delta"], None


def atom_form_fit(features: list[list[float]], targets: list[float]) -> dict:
    """least_squares of the points on c and c (K_j + c/2) alone (module docstring)."""
    return summarize.least_squares([[row[k] for k in ATOM_COLUMNS] for row in features], targets, ATOM_TERMS)


def bootstrap(cells: list[summarize.Cell], resamples: int, rng: random.Random) -> dict:
    """The W fit's w over resamples of the cells (module docstring)."""
    weights = []
    for _ in range(resamples):
        fit = summarize.least_squares(*summarize.cost_fit_points(rng.choices(cells, k=len(cells)), "W"),
                                      summarize.COST_TERMS)
        weight = token_weight(fit["coefficients"])[0] if "coefficients" in fit else None
        if weight is not None:
            weights.append(weight)
    return {"bootstrap_resamples": resamples, "bootstrap_without_w": resamples - len(weights),
            "w_low_tokens": percentile(weights, INTERVAL[0]), "w_high_tokens": percentile(weights, INTERVAL[1])}


def weight_rows(summary: summarize.Summary, resamples: int = RESAMPLES, seed: int = SEED) -> list[dict]:
    """token_weight.csv's rows: per group and fit kind (module docstring)."""
    rows = []
    for group, cells in summarize.group_cells(summary.cells).items():
        for kind in KINDS:
            fit = summary.fits[(group, kind)]
            row = {"batching": group[0], "B": group[1], "K_d": group[2], "fit": kind, "points": fit["points"]}
            if "coefficients" not in fit:
                rows.append({**row, "status": "skipped", "reason": fit["reason"]})
                continue
            coefficients = fit["coefficients"]
            weight, reason = token_weight(coefficients)
            row.update(status="w" if weight is not None else "no w", reason=reason,
                       gamma_us_per_token=gamma_us(coefficients), delta_ns_per_token_pair=delta_ns(coefficients),
                       w_tokens=weight, R2=fit["R2"])
            if kind == "W":
                row.update(bootstrap(cells, resamples, random.Random(f"{seed}:{summarize.group_label(group)}")))
            atom = atom_form_fit(*summarize.cost_fit_points(cells, kind))
            if "coefficients" in atom:
                atom_weight, atom_reason = token_weight(atom["coefficients"])
                row.update(atom_gamma_us_per_token=gamma_us(atom["coefficients"]),
                           atom_delta_ns_per_token_pair=delta_ns(atom["coefficients"]), atom_w_tokens=atom_weight,
                           atom_R2=atom["R2"], atom_reason=atom_reason)
            else:
                row.update(atom_reason=atom["reason"])
            rows.append(row)
    return rows


def recommendations(rows: list[dict]) -> list[tuple[str, dict | None]]:
    """Per group, in rows' order: (its label, the row of the first kind of KINDS with a w, or None)."""
    by_group = {}
    for row in rows:
        by_group.setdefault((row["batching"], row["B"], row["K_d"]), {})[row["fit"]] = row
    chosen = []
    for group, kinds in by_group.items():
        best = next((kinds[kind] for kind in KINDS if kinds.get(kind, {}).get("w_tokens") is not None), None)
        chosen.append((summarize.group_label(group), best))
    return chosen


def interval_text(row: dict) -> str:
    if row.get("w_low_tokens") is None:
        return "-"
    return f"{format_number(row['w_low_tokens'])}-{format_number(row['w_high_tokens'])}"


def describe(summary: summarize.Summary, rows: list[dict], resamples: int, seed: int) -> str:
    """token_weight.txt (module docstring)."""
    lines = [f"E1 token weight of {summary.campaign_dir}: ATOM's chunk cost k (w + start + k/2) against E1's "
             "Δ = a + γc + δc(K_j + c/2) + ηK_j, so w = γ/δ in tokens",
             f"sample: summarize.py's fits over {len(summary.cells)} cells ({len(summary.injections)} measured "
             f"injections, every chunk forward); W-fit interval: {resamples} bootstrap resamples of each group's "
             f"cells, seed {seed}, percentiles {INTERVAL[0]:g}-{INTERVAL[1]:g}; the port's default {ATOM_DEFAULT} is "
             "ATOM's, not measured here", ""]
    if summary.problems:
        lines += [f"{len(summary.problems)} recorded runs not summarized (summarize.py's summary.txt lists them)", ""]
    columns = ["group", "fit", "points", "γ µs/tok", "δ ns/pair", "w tok", "w 95%", "R²", "w' (ATOM form)", "R²'"]
    table_rows = []
    for row in rows:
        label = summarize.group_label((row["batching"], row["B"], row["K_d"]))
        if row["status"] == "skipped":
            table_rows.append([label, row["fit"], row["points"], *["-"] * 7])
            continue
        table_rows.append([label, row["fit"], row["points"], row["gamma_us_per_token"], row["delta_ns_per_token_pair"],
                           row["w_tokens"], interval_text(row), row["R2"], row.get("atom_w_tokens"),
                           row.get("atom_R2")])
    lines += ["w per group and fit (W: one point per cell, the primary; chunk: one per cell and chunk index); w' and "
              "R²': the fit of ATOM's form alone (no a, no η):", *summarize.table(columns, table_rows), ""]
    notes = [f"  {summarize.group_label((row['batching'], row['B'], row['K_d']))} {row['fit']}: {reason}"
             for row in rows for reason in (row.get("reason"), row.get("atom_reason")) if reason]
    if notes:
        lines += ["fits without a w, and why:", *notes, ""]
    lines.append("recommended, per group (the W fit's w; the chunk fit's where the W fit has none):")
    for label, row in recommendations(rows):
        if row is None:
            lines.append(f"  {label}: none (no fit with a w)")
            continue
        weight = round(row["w_tokens"])
        lines.append(f"  {label}: {FLAG} {weight}   (e3.yaml work_aware setting token_weight: {weight}; from the "
                     f"{row['fit']} fit, 95% {interval_text(row)})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path, help="<results_dir>/<campaign>, run.py's")
    parser.add_argument("--resamples", type=int, default=RESAMPLES, help="bootstrap resamples per group")
    parser.add_argument("--seed", type=int, default=SEED)
    arguments = parser.parse_args(argv)
    summary = summarize.summarize_campaign(arguments.campaign_dir.resolve())
    rows = weight_rows(summary, arguments.resamples, arguments.seed)
    text = describe(summary, rows, arguments.resamples, arguments.seed)
    write_csv(summary.campaign_dir / "token_weight.csv", rows)
    (summary.campaign_dir / "token_weight.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
