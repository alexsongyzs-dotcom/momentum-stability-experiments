"""Rebuild the two real-data figures from the released per-run records."""
import csv
from collections import defaultdict

import numpy as np
from experiments import ROOT, BLUE, RED, INK, GOLD, plt, save


def records(name):
    with (ROOT / (name + ".csv")).open(newline="", encoding="ascii") as f:
        yield from csv.DictReader(f)


def panel(ax, title, xlab, ylab):
    ax.set_title(title, fontsize=9, fontweight="bold", color=INK, pad=5)
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.grid(False, axis="x")
    ax.tick_params(length=2.5, pad=2)


def diabetes():
    # Index the data explicitly so that row order does not affect the results.
    splits = defaultdict(dict)
    for r in records("real_results"):
        s = splits[float(r["beta"]), r["split"]]
        s[float(r["t"])] = float(r["exponent_ABAB"]), float(r["exponent_AABB"])
    assert len(splits) == 606 and all(len(s) == 99 for s in splits.values())
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.70, 2.12), layout="constrained",
                                  width_ratios=(1.14, 1.01, .85))
    s = splits[.9, "PC1"]
    t = np.array(sorted(s))
    alt, group = np.array([s[i] for i in t]).T
    panel(a, r"(a) Order at $\beta=0.9$", r"Step fraction $t$", "Exponent per update")
    a.axhline(0, c=INK, lw=.8, ls=":")
    for y, other, color, style, label in ((alt, group, RED, "-", "ABAB"),
                                         (group, alt, BLUE, "--", "AABB")):
        mask = (y > 0) & (other < 0)
        a.fill_between(t, 0, 1, where=mask, transform=a.get_xaxis_transform(),
                       step="mid", color=color, alpha=.11, lw=0)
        a.plot(t, y, ls=style, color=color, label=label)
        print(label, "alone unstable", mask.sum(), t[mask].min(), t[mask].max())
    a.set(xlim=(0, 1), ylim=(-.1, .8), xticks=np.arange(0, 1.01, .2))
    a.legend(loc="upper left", handlelength=2)

    panel(b, "(b) Order reversals", r"Momentum $\beta$", "Reversals out of 99")
    betas = sorted({beta for beta, _ in splits})
    for i, beta in enumerate(betas):
        counts = {k: sum(x*y < 0 for x, y in s.values())
                  for (v, k), s in splits.items() if v == beta}
        pc = counts.pop("PC1")
        lo, hi = np.percentile(list(counts.values()), [25, 75])
        mean = np.mean(list(counts.values()))
        b.vlines(i+.12, lo, hi, color=BLUE, lw=3, alpha=.45)
        b.plot(i+.12, mean, "o", color=BLUE, ms=4, label="Random" if not i else None)
        b.plot(i-.12, pc, "D", color=INK, ms=3.7, label="PC1" if not i else None)
        print("beta", beta, "PC1", pc, "random mean", mean)
    b.set(ylim=(-3, 55), xlim=(-.55, len(betas)-.45))
    b.set_xticks(range(len(betas)), [f"{v:g}" for v in betas])
    b.legend(loc="upper left", handlelength=.8, borderpad=.1)

    pairs = defaultdict(dict)
    for r in records("restart_results"):
        if float(r["fraction"]) == .5:
            pairs[int(r["seed"])][r["method"]] = float(r["peak_ratio"])
    assert len(pairs) == 20 and all(v["Periodic"] == v["Product"] for v in pairs.values())
    peaks = np.array([[v["Fixed"], v["Periodic"]] for v in pairs.values()])
    panel(c, r"(c) Resets at $t=0.50$", "Momentum policy", "Peak / initial test RMSE")
    c.axhline(2, ls=":", color=INK, lw=.9)
    for y in peaks:
        c.plot([0, 1], y, "o-", color="#8fabb9", ms=2.6, lw=.65, alpha=.72)
    med = np.median(peaks, axis=0)
    print("peak medians", med, "paired reductions", sum(peaks[:, 1] < peaks[:, 0]))
    c.plot([0, 1], med, "o-", color=INK, ms=4, lw=1.6)
    for i, y in enumerate(med):
        c.annotate(f"{y:.2f}", (i, y), xytext=(5 if i else -5, 0),
                   textcoords="offset points", ha="left" if i else "right",
                   va="center", color=INK, fontsize=8)
    c.set(xlim=(-.52, 1.52), ylim=(.9, 4.35), yticks=[1, 2, 3, 4])
    c.set_xticks([0, 1], ["Fixed", "Reset"])
    save(fig, "diabetes")


def mnist():
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(6.70, 3.90), layout="constrained")
    step = r"Step fraction $\eta/\eta_0$"
    panel(a, "(a) Peak amplification", step, "Median peak log gain")
    panel(b, "(b) Gain above 100", step, "Flagged seeds out of 10")
    panel(c, "(c) Test performance", step, r"Test accuracy (\%)")
    panel(d, "(d) Detuning", r"Period $N=1/h$", "Centered log peak variance")
    for ax in (a, b, c):
        ax.set(xlim=(.025, 1.025), xticks=[.05, .2, .4, .6, .8, 1])
        ax.set_xticklabels(["0.05", "0.2", "0.4", "0.6", "0.8", "1.0"])
    a.axhline(np.log(100), color=INK, lw=.9, ls=":")
    a.text(.09, np.log(100)+.23, r"$\log 100$", color=INK, fontsize=8)
    a.set(ylim=(2.45, 10), yticks=[3, 4, 6, 8, 10])
    b.set(ylim=(-.55, 10.2), yticks=range(0, 11, 2))
    c.set(ylim=(49, 100), yticks=[50, 60, 70, 80, 90, 100])
    noise = defaultdict(dict)
    for name, ridge in (("network", .01), ("network_ridge", .03)):
        orders = {}
        for r in records(name):
            mode, seed = int(r["mode"]), int(r["seed"])
            if mode:
                orders[mode, seed, float(r["scale"])] = float(r["peak"]), float(r["accuracy"])
            elif abs(float(r["delta"])) >= .15:
                noise[seed][round(1/float(r["h"]))] = float(r["peak"])
        x = sorted({key[2] for key in orders})
        assert len(orders) == 220 and len(x) == 11
        for mode, label, color, marker in [(1, "ABAB", RED, "o"), (2, "AABB", BLUE, "s")]:
            data = np.array([[orders[mode, i, t] for i in range(10)] for t in x])
            peak = data[:, :, 0]
            acc = 100 * data[:, :, 1]
            style = dict(color=color, marker=marker, ms=3.5, lw=1.25)
            flags = (peak > np.log(100)).sum(axis=1)
            b.plot(x, flags, **style, ls="-" if ridge == .01 else "--",
                   mfc=color if ridge == .01 else "white", label=f"{label}, {ridge:.2f}")
            print(ridge, label, "flags", flags.sum(), "last step peak, accuracy",
                  np.median(peak[-1]), np.median(acc[-1]))
            if ridge == .01:
                a.plot(x, np.median(peak, axis=1), **style, label=label)
                lo, mid, hi = np.percentile(acc, [25, 50, 75], axis=1)
                c.fill_between(x, lo, hi, color=color, alpha=.15, lw=0)
                c.plot(x, mid, **style, label=label)
    a.legend(loc="upper left")
    b.legend(loc="upper left", handlelength=2.2, labelspacing=.3)
    c.legend(loc="lower left")

    n = np.array([32, 64, 128, 256, 512])
    assert len(noise) == 4
    log_peak = np.array([[s[t] for t in n] for s in noise.values()])
    med = np.median(log_peak, axis=0)
    # Use the same offset for every path so their pointwise median equals
    # the change of medians in the appendix, even when seed ranks cross.
    xpos = np.arange(len(n))
    for i, y in enumerate(log_peak):
        d.plot(xpos, y-med[0], color="#8fabb9", lw=.95, marker=".", ms=3,
               label="Calibrated seeds" if i == 0 else None)
    d.plot(xpos, med-med[0], "o-", color=INK, ms=3.5, label="Network median")
    scalar = 4*.00231856*(n-n[0]) + .5*np.log(n/n[0])
    d.plot(xpos, scalar, "^--", color=GOLD, ms=4, label="Scalar benchmark")
    print("network changes", med-med[0], "scalar changes", scalar)
    d.set_xticks(xpos, n)
    d.set(ylim=(-.42, 6.35), yticks=range(0, 7, 2))
    d.legend(loc="upper left", labelspacing=.35)
    save(fig, "mnist")


if __name__ == "__main__":
    diabetes()
    mnist()
