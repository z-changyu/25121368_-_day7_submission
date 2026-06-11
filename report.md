# Day 7 Monte Carlo — LLM Moderation Pipeline Cost Analysis

**Author:** Changyu Zhang
**Simulation:** 50,000 trials, `numpy.random.default_rng`, seed 25121368 (see `seed.txt`).
All dollar figures rounded to the nearest $10k; probabilities to the nearest percentage point.

## Headline

The hybrid moderation option's 18-month NPV cost has a **median of $3.05M**, a **P10–P90 range of $1.81M–$6.10M**, and a **17% probability of exceeding the $5M planning threshold**. The three largest cost drivers are the **moderation miss rate** (Spearman ρ = +0.56), the **fraction of items routed to human review** (ρ = +0.42), and the **human-review unit cost** (ρ = +0.11); together the top three explain roughly **98% of the rank-correlation signal**, with the miss-rate-driven incident cluster and the human-review volume dominating. By contrast, the build option (median $10.84M, P10–P90 $3.89M–$30.74M, 83% over threshold) and the buy option (median $6.93M, P10–P90 $2.55M–$20.13M, 66% over threshold) are both substantially more expensive in the central case, so hybrid is the recommended path — its largest single risk is the miss rate, which is where eval and mitigation budget should concentrate.

## Distribution choices (one line each)

- **Per-item token cost — Triangular ($0.0008/$0.0012/$0.0020):** defensible low/likely/high, no basis for a precise shape.
- **Review fraction — Beta (mean ≈ 5%, ~2–10%):** a proportion bounded on [0, 1].
- **Human-review unit cost — Triangular ($0.03/$0.04/$0.06):** positive unit cost with a known band.
- **Build / integration cost — Lognormal (median $120k hybrid / $400k build, σ ≈ 0.35–0.4):** positive and right-skewed; overruns dominate underruns.
- **Drift / re-eval budget — Triangular (10/13/18% of integration):** a defensible percentage band on a positive base.
- **Miss rate — Beta (mean ≈ 1% hybrid, 8% build, 5% buy):** a bounded probability.
- **P(miss becomes reportable) — Beta (mean ≈ 2%):** a bounded probability.
- **Cost per reportable incident — Lognormal (median $50k, σ ≈ 0.6):** positive, heavily right-skewed.
- **Discount rate — Triangular (10/13/16%):** defensible as a band, not a symmetric normal.
- **Ops FTE cost (build) — Lognormal (median $150k/yr, σ ≈ 0.2):** positive, mildly right-skewed labor cost.

**No normal distribution was used on any input** — every input is bounded on [0, 1] (Beta) or strictly positive (Triangular/Lognormal), so a normal would have sampled negative costs and impossible >100% rates and erased the right-skew that is the point of the analysis.

## Tornado interpretation

See `hybrid_tornado.png`, `build_tornado.png`, `buy_tornado.png`. For the hybrid option the top driver is the **moderation miss rate** (ρ = +0.56, via the reportable-incident cost cluster), followed by **human-review fraction** (ρ = +0.42); these top two alone account for ~96% of the squared-rank-correlation signal, and the top three reach ~98%. The discount rate is the only negative bar (ρ = −0.02), correctly on the opposite side of zero — a higher rate lowers the discounted cost. For build and buy, the miss rate and the incident-cost cluster dominate even more strongly, because their higher miss rates (8% and 5%) feed the same $50k-median incident distribution.

## Head-to-head comparison

- **P(Build cheaper than Hybrid) = 10%**
- **P(Buy cheaper than Hybrid) = 20%**
- **P(Build cheaper than Buy) = 35%**

The point-estimate (median) ranking, cheapest first, is **Hybrid ($3.05M) < Buy ($6.93M) < Build ($10.84M)**. The probability-weighted ranking **agrees**: hybrid is cheaper than buy in 80% of paired trials and cheaper than build in 90%, and buy beats build in 65%. Because the two rankings agree there is no reversal to flag, so the hybrid recommendation is robust to the uncertainty, not just to the point estimate — with the caveat that hybrid still carries a long right tail (P90 $6.10M), making the miss rate the metric to watch.

## Pitfall checks

**1. Ignored correlations (Gaussian copula, ρ = 0.6 between token cost and review fraction).** Imposing the target correlation (achieved Spearman ≈ 0.59, marginals preserved) moved the hybrid **P90 from $6.10M to $6.07M, a −0.5% change** — negligible, and the reason is instructive. Token-cost spend has a standard deviation (~$0.14M) about five times smaller than human-review spend (~$0.61M), so coupling the minor driver to the larger one adds almost no joint tail risk. The general warning still holds — correlation typically inflates P90 by 15–30% when *both* coupled inputs are material drivers — but here token cost is minor (ρ = +0.09), so the coupling has little to amplify. The lesson: the copula must connect inputs that actually move the output.

**2. Wrong distribution shape.** As stated above, no normal distribution was used. Every input is modeled with Beta (bounded probabilities) or Triangular/Lognormal (positive-only costs and rates), so the model never samples a negative cost or an impossible rate, and the output preserves the right-skew visible in the gap between the mean ($3.68M) and median ($3.06M).

**3. Seed and variance.** Re-running the hybrid Monte Carlo at the same N = 50,000 with a different seed (25121369) moved **P10 by −0.3% ($1.81M → $1.80M) and P90 by +0.1% ($6.10M → $6.10M)**. Both are well under the 2% stability bar, so N = 50,000 gives stable tail estimates and no increase in N is required.
