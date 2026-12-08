"""Sample-size simulation for the paired base-vs-LoRA design.

Model of one benchmark (all numbers are assumptions you can change):
    item i has base success probability q_i ~ Beta(p*kappa, (1-p)*kappa)
        small kappa: items are mostly always-right or always-wrong (a consistent model)
        large kappa: every item sits near p (much sampling noise)
    LoRA: logit(q_i') = logit(q_i) + shift + N(0, tau); shift is solved so the mean drop equals delta
        tau > 0 means items churn both ways even with no net drop
    each model answers each item k times (k seeds); the score per item is the mean over seeds

Two questions per (n items, k seeds):
    P(NO DROP)   with no true drop, how often the one-sided 95% lower bound clears -margin
    P(detect)    with a true drop of `delta` points, how often the two-sided 95% CI excludes 0

The interval uses the normal approximation to the paired bootstrap (mean d +- z * sd(d)/sqrt(n)), which the
bootstrap matches closely at these n. Run:  python -m geneval.power  [--reps 1000]
The real sd(d_i) comes from the base-vs-base noise-floor run (geneval.compare prints it with n_required).
"""

from __future__ import annotations

import argparse

import numpy as np


def _logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _shift_for(q, delta, tau, rng):
    """The logit shift that moves the mean of q by delta (negative = a drop), found by bisection."""
    noise = rng.normal(0, tau, size=q.shape) if tau > 0 else 0.0
    target = q.mean() + delta
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(_logit(q) + mid + noise).mean() < target:
            lo = mid
        else:
            hi = mid
    return _sigmoid(_logit(q) + (lo + hi) / 2 + noise)


def simulate(n, k, p, kappa, delta, tau, margin, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    no_drop = detect = 0
    sds = []
    for _ in range(reps):
        q = rng.beta(p * kappa, (1 - p) * kappa, size=n)
        q2 = _shift_for(q, delta, tau, rng) if (delta != 0 or tau > 0) else q
        a = rng.binomial(k, q) / k
        b = rng.binomial(k, q2) / k
        d = b - a
        m, sd = d.mean(), d.std(ddof=1)
        se = sd / np.sqrt(n)
        sds.append(sd)
        if m - 1.645 * se >= -margin:
            no_drop += 1
        if m + 1.96 * se < 0:
            detect += 1
    return no_drop / reps, detect / reps, float(np.mean(sds))


def n_required(sd_d, margin, alpha_z=1.645, power_z=0.8416):
    """Items needed so a one-sided 5% test at `margin` has 80% power: n = ((z_a + z_b) * sd_d / margin)^2."""
    return int(np.ceil(((alpha_z + power_z) * sd_d / margin) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--margin", type=float, default=2.0, help="points")
    ap.add_argument("--drop", type=float, default=3.0, help="true drop to detect, points")
    ap.add_argument("--tau", type=float, default=0.3, help="item churn in logit units")
    args = ap.parse_args()
    m, dl = args.margin / 100, -args.drop / 100
    print(f"margin {args.margin} pt, true drop {args.drop} pt, churn tau {args.tau}; {args.reps} reps per cell\n")
    print("| base acc | kappa | seeds | sd(d_i) | n for 80% NO-DROP at margin | n=300 P(no drop) | n=300 P(detect) |"
          " n=800 P(no drop) | n=800 P(detect) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for p in (0.6, 0.8, 0.9):
        for kappa in (0.3, 1.0, 4.0):
            for k in (1, 3):
                nd300, _, sd = simulate(300, k, p, kappa, 0.0, args.tau, m, args.reps)
                _, de300, _ = simulate(300, k, p, kappa, dl, args.tau, m, args.reps, seed=1)
                nd800, _, _ = simulate(800, k, p, kappa, 0.0, args.tau, m, args.reps, seed=2)
                _, de800, _ = simulate(800, k, p, kappa, dl, args.tau, m, args.reps, seed=3)
                print(f"| {p:.1f} | {kappa:g} | {k} | {sd:.3f} | {n_required(sd, m)} | {nd300:.2f} | {de300:.2f} |"
                      f" {nd800:.2f} | {de800:.2f} |")


if __name__ == "__main__":
    main()
