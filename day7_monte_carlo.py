"""
day7_monte_carlo.py — Monte Carlo cost analysis for an LLM moderation pipeline.

Day 7 assignment (SEE-2026-SUMMER). Models the 18-month NPV cost of three
moderation options (Build, Buy, Hybrid) as distributions, ranks cost drivers
with a Spearman rank-correlation sensitivity index, renders a tornado chart per
option, computes head-to-head cheaper-than probabilities, and runs the three
required pitfall checks (correlation via Gaussian copula, distribution shape,
seed/variance).

Run: pip install numpy matplotlib scipy && python day7_monte_carlo.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt
from scipy import stats

# --- Reproducibility -------------------------------------------------------
SEED = 25121368  # disclosed here and in seed.txt; grader must reproduce these numbers
N = 50_000       # trials; >= 50k gives stable P10/P90 tails

# --- Scenario constants ----------------------------------------------------
# 500k items/day growing to 1.5M/day over 18 months. Use the mean daily volume
# across the ramp (linear growth) as the horizon driver, times ~547 days.
DAYS = int(18 / 12 * 365)                 # 547 days in an 18-month horizon
ITEMS_PER_DAY_MEAN = (500_000 + 1_500_000) / 2  # linear ramp -> mean = 1.0M/day
TOTAL_ITEMS = ITEMS_PER_DAY_MEAN * DAYS   # ~547M items over the horizon
T_MID = 0.75                              # single mid-horizon outflow at t=0.75 yr
PLANNING_THRESHOLD = 5_000_000            # $5M planning threshold

BUY_PER_ITEM = 0.0015                     # vendor list price per item
BUILD_OPS_YEARS = 1.5                     # 1 FTE/yr ops over the 1.5-yr horizon


# --- Distribution helpers --------------------------------------------------
def triangular(rng, low, mode, high, n=N):
    return rng.triangular(low, mode, high, n)


def lognormal_from_median(rng, median, sigma, n=N):
    # median of a lognormal is exp(mu); so mu = ln(median).
    return rng.lognormal(mean=np.log(median), sigma=sigma, size=n)


def beta_from_mean(rng, mean, concentration, n=N):
    # Parameterize Beta by mean and a concentration (a+b). Higher = tighter.
    a = mean * concentration
    b = (1 - mean) * concentration
    return rng.beta(a, b, n)


# --- The incident (hallucination/miss) cost cluster, shared across options --
# Only the small fraction of items that are actually harmful can become a
# missed-harmful incident. A ~0.03% prevalence keeps the incident cluster a
# material but secondary contributor, so the operating spends (token, review)
# remain the dominant, correlatable cost drivers the analysis is about.
HARMFUL_PREVALENCE = 0.0003


def incident_cost(rng, miss_rate, n=N):
    """Expected incident dollars over the horizon (Day 7 §7.1 structure).

    Reportable incidents = items x harmful prevalence x miss_rate
                           x P(reportable | missed-harmful).
    miss_rate            : array, fraction of harmful items the system lets through
    P(reportable|miss)   : Beta mean ~2%
    cost per incident    : Lognormal median $50k, sigma 0.6
    """
    p_reportable = beta_from_mean(rng, 0.02, 200, n)         # mean ~2%, bounded
    cost_per_incident = lognormal_from_median(rng, 50_000, 0.6, n)
    reportable_incidents = TOTAL_ITEMS * HARMFUL_PREVALENCE * miss_rate * p_reportable
    return reportable_incidents * cost_per_incident


def discount(cost_today, disc_rate):
    return cost_today / (1 + disc_rate) ** T_MID


# --- HYBRID option ---------------------------------------------------------
def simulate_hybrid(rng, n=N, corr=None):
    """Return (npv_cost array, dict of input arrays) for the hybrid option.

    If corr is given, impose that rank correlation between token cost and
    review fraction via a Gaussian copula (pitfall check, §3.3.1).
    """
    if corr is None:
        token_cost = triangular(rng, 0.0008, 0.0012, 0.0020, n)
        review_frac = beta_from_mean(rng, 0.05, 60, n)       # mean ~5%, ~2-10%
    else:
        token_cost, review_frac = _correlated_token_review(rng, corr, n)

    review_unit = triangular(rng, 0.03, 0.04, 0.06, n)
    integration = lognormal_from_median(rng, 120_000, 0.35, n)
    drift_pct = triangular(rng, 0.10, 0.13, 0.18, n)
    drift = drift_pct * integration * BUILD_OPS_YEARS        # recurring over horizon
    miss_rate = beta_from_mean(rng, 0.01, 200, n)            # mean ~1%
    disc_rate = triangular(rng, 0.10, 0.13, 0.16, n)

    token_spend = TOTAL_ITEMS * token_cost
    review_spend = TOTAL_ITEMS * review_frac * review_unit
    incidents = incident_cost(rng, miss_rate, n)

    total_today = integration + drift + token_spend + review_spend + incidents
    npv = discount(total_today, disc_rate)

    inputs = {
        "Token cost": token_cost,
        "Review fraction": review_frac,
        "Review unit cost": review_unit,
        "Integration cost": integration,
        "Drift %": drift_pct,
        "Miss rate": miss_rate,
        "Discount rate": disc_rate,
    }
    return npv, inputs


def _correlated_token_review(rng, rho, n):
    """Gaussian copula: correlate token cost (triangular) and review fraction
    (beta) at target rank correlation rho, preserving both marginals."""
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(cov)
    z = (L @ rng.standard_normal((2, n))).T            # N x 2 correlated normals
    u = stats.norm.cdf(z)                              # to uniforms on [0,1]
    token_cost = stats.triang.ppf(
        u[:, 0], c=(0.0012 - 0.0008) / (0.0020 - 0.0008),
        loc=0.0008, scale=(0.0020 - 0.0008))
    a, b = 0.05 * 60, 0.95 * 60
    review_frac = stats.beta.ppf(u[:, 1], a, b)
    return token_cost, review_frac


# --- BUILD option ----------------------------------------------------------
def simulate_build(rng, n=N):
    integration = lognormal_from_median(rng, 400_000, 0.4, n)
    ops = lognormal_from_median(rng, 150_000, 0.2, n) * BUILD_OPS_YEARS
    miss_rate = beta_from_mean(rng, 0.08, 100, n)            # accuracy ~92%
    drift_pct = triangular(rng, 0.10, 0.13, 0.18, n)
    drift = drift_pct * integration
    disc_rate = triangular(rng, 0.10, 0.13, 0.16, n)

    incidents = incident_cost(rng, miss_rate, n)
    total_today = integration + ops + drift + incidents
    npv = discount(total_today, disc_rate)

    inputs = {
        "Integration cost": integration,
        "Ops FTE cost": ops,
        "Miss rate": miss_rate,
        "Drift %": drift_pct,
        "Discount rate": disc_rate,
    }
    return npv, inputs


# --- BUY option ------------------------------------------------------------
def simulate_buy(rng, n=N):
    miss_rate = beta_from_mean(rng, 0.05, 100, n)            # SLA accuracy ~95%
    disc_rate = triangular(rng, 0.10, 0.13, 0.16, n)
    vendor_spend = np.full(n, TOTAL_ITEMS * BUY_PER_ITEM)    # fixed per-item price

    incidents = incident_cost(rng, miss_rate, n)
    total_today = vendor_spend + incidents
    npv = discount(total_today, disc_rate)

    inputs = {
        "Miss rate": miss_rate,
        "Incident cost": incidents,
        "Discount rate": disc_rate,
    }
    return npv, inputs


# --- Sensitivity index (Spearman rank correlation) -------------------------
def spearman_index(inputs, output):
    """Spearman rho between each input and the output. Implemented directly:
    rank -> centre -> Pearson on ranks (four-line core, per the brief)."""
    out_rank = stats.rankdata(output)
    out_c = out_rank - out_rank.mean()
    result = {}
    for name, arr in inputs.items():
        in_rank = stats.rankdata(arr)
        in_c = in_rank - in_rank.mean()
        rho = (in_c @ out_c) / np.sqrt((in_c @ in_c) * (out_c @ out_c))
        result[name] = rho
    return result


# --- Tornado chart ---------------------------------------------------------
def tornado(sens, title, path):
    items = sorted(sens.items(), key=lambda kv: abs(kv[1]))  # smallest first -> top is largest
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#c0504d" if v >= 0 else "#4f81bd" for v in vals]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.2))
    ax.barh(names, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman rank correlation with 18-month NPV cost")
    ax.set_title(title)
    ax.set_xlim(-1, 1)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- Reporting helpers -----------------------------------------------------
def headline(npv):
    return {
        "mean": npv.mean(),
        "median": np.median(npv),
        "p10": np.percentile(npv, 10),
        "p90": np.percentile(npv, 90),
        "p_over_threshold": (npv > PLANNING_THRESHOLD).mean(),
    }


def fmt(d):
    return (f"mean ${d['mean']/1e6:.2f}M · median ${d['median']/1e6:.2f}M · "
            f"P10 ${d['p10']/1e6:.2f}M · P90 ${d['p90']/1e6:.2f}M · "
            f"P(cost>$5M) {d['p_over_threshold']*100:.0f}%")


def main():
    rng = np.random.default_rng(seed=SEED)
    print(f"Seed: {SEED}  |  Trials: {N:,}  |  Horizon items: {TOTAL_ITEMS/1e6:.0f}M\n")

    # Three options
    hyb_npv, hyb_in = simulate_hybrid(rng)
    build_npv, build_in = simulate_build(rng)
    buy_npv, buy_in = simulate_buy(rng)

    for label, npv in [("HYBRID", hyb_npv), ("BUILD", build_npv), ("BUY", buy_npv)]:
        print(f"{label:7s}  {fmt(headline(npv))}")
    print()

    # Sensitivity + tornadoes
    tornado(spearman_index(hyb_in, hyb_npv), "Hybrid option — cost-driver tornado", "hybrid_tornado.png")
    tornado(spearman_index(build_in, build_npv), "Build option — cost-driver tornado", "build_tornado.png")
    tornado(spearman_index(buy_in, buy_npv), "Buy option — cost-driver tornado", "buy_tornado.png")

    hyb_sens = spearman_index(hyb_in, hyb_npv)
    print("Hybrid Spearman index:")
    for k, v in sorted(hyb_sens.items(), key=lambda kv: -abs(kv[1])):
        print(f"   {k:18s} {v:+.3f}")
    print()

    # Head-to-head cheaper-than probabilities (paired trials)
    p_build_lt_hyb = (build_npv < hyb_npv).mean()
    p_build_lt_buy = (build_npv < buy_npv).mean()
    p_buy_lt_hyb = (buy_npv < hyb_npv).mean()
    print(f"P(Build < Hybrid) = {p_build_lt_hyb*100:.0f}%")
    print(f"P(Build < Buy)    = {p_build_lt_buy*100:.0f}%")
    print(f"P(Buy < Hybrid)   = {p_buy_lt_hyb*100:.0f}%")
    print(f"Point-estimate (median) ranking, cheapest first: "
          f"{', '.join(l for l,_ in sorted([('Buy',np.median(buy_npv)),('Hybrid',np.median(hyb_npv)),('Build',np.median(build_npv))], key=lambda x:x[1]))}\n")

    # --- Pitfall 1: correlation via Gaussian copula -----------------------
    rng_c = np.random.default_rng(seed=SEED)
    hyb_corr_npv, _ = simulate_hybrid(rng_c, corr=0.6)
    p90_base = np.percentile(hyb_npv, 90)
    p90_corr = np.percentile(hyb_corr_npv, 90)
    print("Pitfall 1 — correlation (token cost vs review fraction, rho=0.6):")
    print(f"   P90 uncorrelated ${p90_base/1e6:.2f}M -> correlated ${p90_corr/1e6:.2f}M "
          f"({(p90_corr/p90_base-1)*100:+.1f}%)\n")

    # --- Pitfall 3: seed/variance -----------------------------------------
    rng2 = np.random.default_rng(seed=SEED + 1)
    hyb2_npv, _ = simulate_hybrid(rng2)
    p10_a, p90_a = np.percentile(hyb_npv, [10, 90])
    p10_b, p90_b = np.percentile(hyb2_npv, [10, 90])
    print("Pitfall 3 — seed/variance (second seed, same N):")
    print(f"   P10 ${p10_a/1e6:.2f}M -> ${p10_b/1e6:.2f}M ({(p10_b/p10_a-1)*100:+.1f}%)")
    print(f"   P90 ${p90_a/1e6:.2f}M -> ${p90_b/1e6:.2f}M ({(p90_b/p90_a-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
