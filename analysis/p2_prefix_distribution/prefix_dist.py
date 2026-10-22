"""Scaled-down prefix distributions for the agent_70k replay: lognormal vs log-t candidates.

Run with numpy, scipy and matplotlib, thunderagent-replay's checkout on PYTHONPATH:
  PYTHONPATH=<thunderagent-replay> python analysis/p2_prefix_distribution/prefix_dist.py
Writes the plots and candidates.json next to this file. Draws of 300 requests use thunderagent-replay's
own RequestGenerator (seed 42), with a "logt" family registered at runtime, as it was written before the
simulator had one (thunderagent-replay 6530c72). The candidates have no floor; replay.yaml's choice,
df 3, later gained lo=20000 (2026-10-22).
"""
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy import integrate, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import simulator  # noqa: E402

OUT = Path(__file__).resolve().parent
POOL = 524_288
HI = 200_000
SIGMA = 0.483
MU50 = math.log(50_000)
PREFILL = "lognormal:mu=7.42,sigma=1.07"
DECODE = "loglognormal:mu=1.854,sigma=0.174,hi=8192"
N_REQ, SEED = 300, 42


# --- a log-t family for the simulator, registered at runtime (proposal; not in simulator.py) ----------
def _logt_draw(rng, p):
    # T = Z / sqrt(V/df), V ~ chi2(df) = Gamma(df/2, scale 2)
    t = rng.normalvariate(0.0, 1.0) / math.sqrt(rng.gammavariate(p["df"] / 2, 2.0) / p["df"])
    return math.exp(p["mu"] + p["sigma"] * t)


def _logt_pdf(x, p):
    if x <= 0:
        return 0.0
    df, z = p["df"], (math.log(x) - p["mu"]) / p["sigma"]
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    return c * (1 + z * z / df) ** (-(df + 1) / 2) / (p["sigma"] * x)


simulator.DISTS["logt"] = (("mu", "sigma", "df"), _logt_draw, _logt_pdf)


# --- candidates ---------------------------------------------------------------------------------------
def t_scale_sd(df):      # log-space SD = SIGMA
    return SIGMA * math.sqrt((df - 2) / df)


def t_scale_iqr(df):     # log-space IQR = the lognormal's
    return SIGMA * stats.norm.ppf(0.75) / stats.t.ppf(0.75, df)


CANDIDATES = [  # key, label, family, params
    ("lognormal_70k_current", "lognormal 70K (current)", "lognormal", dict(mu=11.156, sigma=SIGMA)),
    ("lognormal_50k", "lognormal 50K, sigma 0.483", "lognormal", dict(mu=MU50, sigma=SIGMA)),
    ("logt_50k_df3_sd", "log-t 50K, df 3 (SD-matched)", "logt", dict(mu=MU50, sigma=t_scale_sd(3), df=3)),
    ("logt_50k_df5_sd", "log-t 50K, df 5 (SD-matched)", "logt", dict(mu=MU50, sigma=t_scale_sd(5), df=5)),
    ("logt_50k_df8_sd", "log-t 50K, df 8 (SD-matched)", "logt", dict(mu=MU50, sigma=t_scale_sd(8), df=8)),
    ("logt_50k_df5_iqr", "log-t 50K, df 5 (IQR-matched)", "logt", dict(mu=MU50, sigma=t_scale_iqr(5), df=5)),
]


def frozen(family, p):
    """The law of ln X (before rounding and clipping)."""
    if family == "lognormal":
        return stats.norm(p["mu"], p["sigma"])
    return stats.t(p["df"], p["mu"], p["sigma"])


def capped_mean(law, hi=HI, lo=1):
    """E[min(max(X, lo), hi)], X = exp(L); rounding ignored (< 0.5 token)."""
    a, b = math.log(lo), math.log(hi)
    body, _ = integrate.quad(lambda y: math.exp(y) * law.pdf(y), a, b, limit=400, points=[law.median()])
    return lo * law.cdf(a) + body + hi * law.sf(b)


def mean_decode():
    # ln ln X ~ N(1.854, 0.174), X clipped at 8192
    law = stats.norm(1.854, 0.174)
    b = math.log(math.log(8192))
    body, _ = integrate.quad(lambda y: math.exp(math.exp(y)) * law.pdf(y), -10, b, limit=400)
    return body + 8192 * law.sf(b)


MEAN_PREFILL = math.exp(7.42 + 1.07 ** 2 / 2)
MEAN_DECODE = mean_decode()
QS = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999]


def spec(family, p):
    keys = ("mu", "sigma", "df") if family == "logt" else ("mu", "sigma")
    fmt = {"mu": "{:.3f}", "sigma": "{:.4f}", "df": "{:g}"}
    return f"{family}:" + ",".join(f"{k}={fmt[k].format(p[k])}" for k in keys) + f",hi={HI}"


def draw_prefixes(prefix_spec, n=N_REQ, seed=SEED):
    """The replay's 300 prefixes, as client/requests.py draws them (rate does not change the lengths)."""
    gen = simulator.RequestGenerator(n, 5e-4, simulator.dist(PREFILL), simulator.dist(DECODE),
                                     simulator.dist(prefix_spec), random.Random(seed))
    out = []
    while gen.next_arrival < math.inf:
        out += gen.pull(gen.next_arrival)
    return np.array([r.prefix for r in out]), np.array([r.n_prefill for r in out]), np.array([r.n_decode for r in out])


rows = []
for key, label, family, p in CANDIDATES:
    # round the parameters as the distribution string will carry them
    s = spec(family, p)
    p = simulator.dist(s)[1]
    law = frozen(family, p)
    q_uncapped = {f"p{100 * q:g}": float(math.exp(law.ppf(q))) for q in QS}
    q_capped = {k: min(v, HI) for k, v in q_uncapped.items()}
    m = capped_mean(law)
    lo_c, hi_c = math.log(0.8), math.log(1.25)
    pre, npf, ndc = draw_prefixes(s)
    row = dict(
        key=key, label=label, dist=s, family=family,
        params={k: p[k] for k in p if k != "hi"}, hi=HI,
        log_space_sd=float(law.std()), log_space_iqr=float(law.ppf(0.75) - law.ppf(0.25)),
        quantiles_tokens_capped=q_capped, quantiles_tokens_uncapped=q_uncapped,
        mean_prefix_capped=m,
        clipped_fraction_at_hi=float(law.sf(math.log(HI))),
        share_within_0p8x_1p25x_median=float(law.cdf(law.median() + hi_c) - law.cdf(law.median() + lo_c)),
        fraction_below_10k=float(law.cdf(math.log(10_000))),
        fraction_below_5k=float(law.cdf(math.log(5_000))),
        fraction_below_12p5k_mirrored_floor=float(law.cdf(math.log(12_500))),
        mean_context_tokens=m + MEAN_PREFILL + MEAN_DECODE,
        mean_resident_per_rank=POOL / (m + MEAN_PREFILL + MEAN_DECODE),
        draw_300_seed42=dict(
            median=float(np.median(pre)), mean=float(pre.mean()), min=int(pre.min()), max=int(pre.max()),
            n_clipped_at_hi=int((pre >= HI).sum()), n_below_10k=int((pre < 10_000).sum()),
            mean_context=float((pre + npf + ndc).mean()),
            mean_resident_per_rank=float(POOL / (pre + npf + ndc).mean())),
    )
    rows.append(row)
    row["_draws"] = pre

# --- table -------------------------------------------------------------------------------------------
def k(x):
    return f"{x / 1000:.1f}K" if x < 199_999.5 else "200K*"


print(f"mean new tokens {MEAN_PREFILL:.0f}, mean decode (hi 8192) {MEAN_DECODE:.0f}")
hdr = "| candidate | dist | " + " | ".join(f"p{100 * q:g}" for q in QS) + \
      " | mean (capped) | clipped @200K | within 0.8-1.25x median | <10K | resident/rank |"
print(hdr)
print("|" + "---|" * (hdr.count("|") - 1))
for r in rows:
    q = r["quantiles_tokens_capped"]
    print(f"| {r['label']} | `{r['dist']}` | " + " | ".join(k(v) for v in q.values()) +
          f" | {r['mean_prefix_capped'] / 1000:.1f}K | {100 * r['clipped_fraction_at_hi']:.2f} % |"
          f" {100 * r['share_within_0p8x_1p25x_median']:.1f} % | {100 * r['fraction_below_10k']:.2f} % |"
          f" {r['mean_resident_per_rank']:.2f} |")
print()
print("| candidate | median | mean | min | max | n >= 200K | n < 10K | resident/rank |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    d = r["draw_300_seed42"]
    print(f"| {r['label']} | {d['median'] / 1000:.1f}K | {d['mean'] / 1000:.1f}K | {d['min'] / 1000:.1f}K |"
          f" {d['max'] / 1000:.1f}K | {d['n_clipped_at_hi']} | {d['n_below_10k']} | {d['mean_resident_per_rank']:.2f} |")
for r in rows:
    print(r["key"], {kk: round(v / 1000, 1) for kk, v in r["quantiles_tokens_uncapped"].items()})

# --- plots -------------------------------------------------------------------------------------------
STYLE = {  # reference palette, slots in fixed order; the current 70K as a neutral reference
    "lognormal_70k_current": dict(color="#8a8a85", ls="--", lw=1.8),
    "lognormal_50k": dict(color="#2a78d6", ls="-", lw=2.0),
    "logt_50k_df3_sd": dict(color="#eb6834", ls="-", lw=2.0),
    "logt_50k_df5_sd": dict(color="#1baf7a", ls="-", lw=2.0),
    "logt_50k_df8_sd": dict(color="#eda100", ls="-", lw=2.0),
    "logt_50k_df5_iqr": dict(color="#e87ba4", ls=":", lw=2.0),
}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3dd", "grid.linewidth": 0.6})
x = np.logspace(math.log10(2_000), math.log10(1_000_000), 1200)


def cap_line(ax):
    ax.axvline(HI, color="#3d3d3a", lw=1, ls="-")
    ax.text(HI * 1.05, ax.get_ylim()[1] * 0.97, "cap 200K", va="top", ha="left", fontsize=9, color="#3d3d3a")


# 1. density of ln X per unit ln x (area-true on a log x axis), uncapped, cap marked
fig, ax = plt.subplots(figsize=(8, 4.6))
for r in rows:
    law = frozen(r["family"], r["params"])
    ax.plot(x, law.pdf(np.log(x)), label=r["label"], **STYLE[r["key"]])
ax.set_xscale("log")
ax.set_xlim(2_000, 1_000_000)
ax.set_ylim(0, None)
ax.set_xticks([2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6])
ax.set_xticklabels(["2K", "5K", "10K", "20K", "50K", "100K", "200K", "500K", "1M"])
ax.set_xlabel("cached prefix length (tokens, log scale)")
ax.set_ylabel("density per unit of ln(tokens)")
ax.set_title("Prefix length density: current 70K lognormal vs 50K candidates")
cap_line(ax)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "prefix_density.png", dpi=150)
plt.close(fig)

# 2. survival P(X > x), log-log, uncapped laws (the cap sets everything past 200K to 200K)
fig, ax = plt.subplots(figsize=(8, 4.6))
for r in rows:
    law = frozen(r["family"], r["params"])
    ax.plot(x, law.sf(np.log(x)), label=r["label"], **STYLE[r["key"]])
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(10_000, 1_000_000)
ax.set_ylim(1e-5, 1.2)
ax.set_xticks([1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6])
ax.set_xticklabels(["10K", "20K", "50K", "100K", "200K", "500K", "1M"])
ax.axhline(1 / N_REQ, color="#b5b4ad", lw=1, ls=":")
ax.text(11_000, 1 / N_REQ * 1.15, "1 request in 300", fontsize=8.5, color="#6b6a64", va="bottom")
ax.set_xlabel("cached prefix length x (tokens, log scale)")
ax.set_ylabel("P(prefix > x), before the cap")
ax.set_title("Upper tail: survival function (value at 200K = fraction clipped)")
cap_line(ax)
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "prefix_survival.png", dpi=150)
plt.close(fig)

# 3. 300 draws, seed 42: recommended vs scaled lognormal
REC = "logt_50k_df3_sd"
by = {r["key"]: r for r in rows}
bins = np.logspace(math.log10(2_000), math.log10(HI * 1.001), 36)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True, sharex=True)
for ax, key in zip(axes, ["lognormal_50k", "logt_50k_df5_sd", REC]):
    r = by[key]
    d = r["draw_300_seed42"]
    ax.set_axisbelow(True)
    ax.hist(r["_draws"], bins=bins, color=STYLE[key]["color"], edgecolor="white", linewidth=0.8)
    ax.axvline(50_000, color="#3d3d3a", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5])
    ax.set_xticklabels(["2K", "5K", "10K", "20K", "50K", "100K", "200K"])
    ax.set_title(f"{r['label']}{' (recommended)' if key == REC else ''}\n300 draws, seed 42: median {d['median'] / 1e3:.1f}K, "
                 f"max {d['max'] / 1e3:.0f}K, {d['n_clipped_at_hi']} at cap", fontsize=9.5)
    ax.set_xlabel("cached prefix length (tokens, log scale)")
axes[0].set_ylabel("requests")
fig.tight_layout()
fig.savefig(OUT / "prefix_draws_300_seed42.png", dpi=150)
plt.close(fig)

# --- json --------------------------------------------------------------------------------------------
for r in rows:
    r.pop("_draws")
summary = dict(
    note=("Cached-prefix candidates for the agent_70k replay at median 50K. ln(prefix) ~ mu + sigma*N(0,1) "
          "(lognormal) or mu + sigma*StudentT(df) (logt, proposed family, not yet in simulator.DISTS). "
          "Quantiles analytic; 'capped' applies hi=200000. Means are E[min(X, 200000)] by numerical "
          "integration (rounding ignored). Resident requests per rank = pool / (mean prefix + mean new "
          "tokens + mean decode). draw_300_seed42: the replay's own RequestGenerator draw (seed 42, 300 "
          "requests); for logt it depends on the proposed sampler Z / sqrt(Gamma(df/2, 2)/df)."),
    pool_tokens_per_rank=POOL, prefill_dist=PREFILL, decode_dist=DECODE,
    mean_new_tokens=MEAN_PREFILL, mean_decode_tokens_capped=MEAN_DECODE,
    recommended=REC, candidates=rows)
(OUT / "candidates.json").write_text(json.dumps(summary, indent=2) + "\n")
print("wrote", sorted(p.name for p in OUT.iterdir()))
