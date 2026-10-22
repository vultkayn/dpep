"""Decode (output) length distribution of the agent_70k replay, as configs/replay.yaml sets it.

Run with numpy, scipy, matplotlib and yaml, thunderagent-replay's checkout and the study's on PYTHONPATH:
  PYTHONPATH=<thunderagent-replay>:<study> python analysis/p2_decode_distribution/decode_dist.py
Writes the plots and decode_quantiles.json next to this file.
ln ln X ~ N(mu, sigma); sample() rounds X and clips it to [1, hi]. Quantiles analytic (rounded to
integers); the 300 draws are client/requests.py's generate_request_list (seed 42).
"""
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy import integrate, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import simulator
from client.requests import generate_request_list

OUT = Path(__file__).resolve().parent
STUDY = OUT.parents[1]
CFG = yaml.safe_load((STUDY / "configs/replay.yaml").read_text())
WORKLOAD = CFG["workload"]
SPEC = WORKLOAD["decode_dist"]
FAMILY, P = simulator.dist(SPEC)
assert FAMILY == "loglognormal", SPEC
MU, SIGMA, HI = P["mu"], P["sigma"], P["hi"]
HI_ORIG = 65536                       # thunderagent-replay workloads/agent_70k.yaml's cap
SGLANG_CLIP = 4096                    # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION (D15)
STEP_MS = 30.0                        # rough decode step, an estimate
N_REQ, SEED = 300, CFG["seed"]                 # 42
QS = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]

# ln X = Y ~ lognormal(sigma, scale e^mu): Y's density is X's density per unit of ln(tokens)
Y = stats.lognorm(s=SIGMA, scale=math.exp(MU))


def sf(x):
    """P(X > x) before the cap."""
    return float(Y.sf(math.log(x)))


def quantile(q):
    return math.exp(Y.ppf(q))


def capped_mean(hi):
    """E[min(X, hi)] (X >= e > 1 here, so lo=1 never binds; rounding ignored)."""
    b = math.log(hi)
    body, _ = integrate.quad(lambda y: math.exp(y) * Y.pdf(y), 0, b, limit=400, points=[Y.median()])
    return body + hi * Y.sf(b)


q_before = {f"p{round(100 * q)}": round(quantile(q)) for q in QS}
q_after = {k: min(v, int(HI)) for k, v in q_before.items()}
mean_after, mean_orig = capped_mean(HI), capped_mean(HI_ORIG)
clipped = sf(HI - 0.5)                # round(X) >= 8192

reqs = generate_request_list(WORKLOAD, N_REQ, 5e-4, SEED)   # the rate does not change the lengths
nd = np.array([r["n_decode"] for r in reqs])
draws = dict(median=float(np.median(nd)), mean=float(nd.mean()), min=int(nd.min()), max=int(nd.max()),
             n_at_cap=int((nd >= HI).sum()), n_above_4096=int((nd > SGLANG_CLIP).sum()))

summary = dict(
    note=("n_decode of the agent_70k replay: ln ln X ~ N(mu, sigma), X rounded and clipped to [1, hi] "
          "(simulator.sample). Quantiles analytic, rounded to integers; 'after_cap' applies hi=8192. Means by "
          "numerical integration of E[min(X, hi)] (rounding ignored). draw_300_seed42: client/requests.py "
          "generate_request_list(replay.yaml workload, 300, rate, seed 42). Decode times are a rough estimate: "
          "tokens x 30 ms per decode step."),
    decode_dist=SPEC, original_fit_hi=HI_ORIG,
    quantiles_before_cap=q_before, quantiles_after_cap=q_after,
    mean_after_cap=mean_after, mean_original_fit_hi65536=mean_orig,
    fraction_clipped_at_8192=clipped, fraction_above_65536=sf(HI_ORIG - 0.5),
    fraction_above_4096_sglang_reservation_clip=sf(SGLANG_CLIP + 0.5),
    draw_300_seed42=draws,
    decode_time_estimate_s_at_30ms_step=dict(mean=mean_after * STEP_MS / 1e3, p90=q_after["p90"] * STEP_MS / 1e3,
                                             p99=q_after["p99"] * STEP_MS / 1e3, at_cap=HI * STEP_MS / 1e3),
)
(OUT / "decode_quantiles.json").write_text(json.dumps(summary, indent=2) + "\n")

# --- table -------------------------------------------------------------------------------------------
print("| | " + " | ".join(q_before) + " | mean | clipped @8192 |")
print("|---|" + "---|" * (len(QS) + 2))
print("| before cap | " + " | ".join(f"{v:,}" for v in q_before.values()) +
      f" | {mean_orig:,.0f} (hi 65536) | - |")
print("| after cap (hi 8192) | " + " | ".join(f"{v:,}" for v in q_after.values()) +
      f" | {mean_after:,.0f} | {100 * clipped:.2f} % |")
print()
print("| 300 draws, seed 42 | median | mean | min | max | at cap | > 4096 |")
print("|---|---|---|---|---|---|---|")
print(f"| | {draws['median']:,.0f} | {draws['mean']:,.0f} | {draws['min']} | {draws['max']:,} | {draws['n_at_cap']} |"
      f" {draws['n_above_4096']} |")
t = summary["decode_time_estimate_s_at_30ms_step"]
print(f"\nestimate @30 ms/step: mean {t['mean']:.0f} s, p90 {t['p90']:.0f} s, p99 {t['p99']:.0f} s, cap {t['at_cap']:.0f} s")
print(f"P(>4096) {100 * summary['fraction_above_4096_sglang_reservation_clip']:.2f} %, "
      f"P(>65536) {100 * summary['fraction_above_65536']:.3f} %")

# --- plots (style of analysis/p2_prefix_distribution) -----------------------------------------------
BLUE, GREY, INK, FAINT = "#2a78d6", "#8a8a85", "#3d3d3a", "#b5b4ad"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3dd", "grid.linewidth": 0.6})
MED = quantile(0.5)
TICKS = [10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5]
LABELS = ["10", "30", "100", "300", "1K", "3K", "10K", "30K", "100K"]


def ticks(ax, lo, hi):
    keep = [(t, l) for t, l in zip(TICKS, LABELS) if lo <= t <= hi]
    ax.set_xticks([t for t, _ in keep])
    ax.set_xticklabels([l for _, l in keep])
    ax.set_xlim(lo, hi)


def vline(ax, x, text, y_frac=0.97, **kw):
    ax.axvline(x, **kw)
    ax.text(x * 1.06, ax.get_ylim()[1] * y_frac if ax.get_yscale() == "linear" else y_frac, text,
            va="top", ha="left", fontsize=9, color=kw.get("color", INK))


# 1. density per unit ln(tokens): current law up to the cap, original fit's tail dashed past it
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.logspace(1, math.log10(1e5), 1500)
d = Y.pdf(np.log(x))
body, tail = x <= HI, (x >= HI) & (x <= HI_ORIG)
ax.plot(x[body], d[body], color=BLUE, lw=2.0, label="current, hi=8192")
ax.fill_between(x[body], d[body], color=BLUE, alpha=0.12, lw=0)
ax.plot(x[tail], d[tail], color=GREY, lw=1.8, ls="--",
        label=f"original fit's tail (hi=65536),\nmoved to 8192 by the cap: {100 * clipped:.1f} %")
ax.set_xscale("log")
ticks(ax, 10, 1e5)
ax.set_ylim(0, d.max() * 1.15)
vline(ax, HI, "cap 8192", y_frac=0.6, color=INK, lw=1)
vline(ax, MED, f"median {MED:,.0f}", color=INK, lw=1, ls=":")
ax.set_xlabel("decode (output) length n_decode (tokens, log scale)")
ax.set_ylabel("density per unit of ln(tokens)")
ax.set_title("Decode length density (agent_70k replay, ln ln X ~ N(1.854, 0.174))")
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "decode_density.png", dpi=150)
plt.close(fig)

# 2. survival P(X > x), log-log, before the cap
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.logspace(2, 5, 1200)
ax.plot(x, Y.sf(np.log(x)), color=BLUE, lw=2.0, label="P(n_decode > x), before the cap")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-5, 1.5)
ticks(ax, 100, 1e5)
ax.axhline(1 / N_REQ, color=FAINT, lw=1, ls=":")
ax.text(110, 1 / N_REQ * 1.15, "1 request in 300", fontsize=8.5, color="#6b6a64", va="bottom")
vline(ax, HI, f"cap 8192\n({100 * clipped:.1f} % clipped)", y_frac=0.9, color=INK, lw=1)
ax.axvline(SGLANG_CLIP, color="#6b6a64", lw=1, ls="--")
ax.text(SGLANG_CLIP * 0.94, 2e-4, f"SGLang reservation\nclip 4096\n({100 * sf(SGLANG_CLIP + 0.5):.1f} % above)",
        va="top", ha="right", fontsize=9, color="#6b6a64")
vline(ax, HI_ORIG, "original\nhi 65536", y_frac=0.9, color=GREY, lw=1, ls="--")
ax.set_xlabel("decode (output) length x (tokens, log scale)")
ax.set_ylabel("P(n_decode > x), before the cap")
ax.set_title("Decode length upper tail: survival function (value at 8192 = fraction clipped)")
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "decode_survival.png", dpi=150)
plt.close(fig)

# 3. the 300 requests P2 replays (seed 42)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_axisbelow(True)
bins = np.logspace(1, math.log10(HI * 1.001), 37)
counts, _, _ = ax.hist(nd, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
ax.set_ylim(0, counts.max() * 1.15)
ax.set_xscale("log")
ticks(ax, 10, 1e4)
ax.axvline(MED, color=INK, lw=1, ls="--")
ax.text(MED * 1.06, ax.get_ylim()[1] * 0.97, f"law's median {MED:,.0f}", va="top", fontsize=9, color=INK)
ax.axvline(HI, color=INK, lw=1)
ax.text(HI * 0.94, ax.get_ylim()[1] * 0.97, "cap 8192", va="top", ha="right", fontsize=9, color=INK)
ax.set_xlabel("decode (output) length n_decode (tokens, log scale)")
ax.set_ylabel("requests")
ax.set_title(f"P2 replay's 300 requests (seed 42): median {draws['median']:,.0f}, mean {draws['mean']:,.0f}, "
             f"max {draws['max']:,}, {draws['n_at_cap']} at cap", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "decode_draws_300_seed42.png", dpi=150)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.iterdir()))
