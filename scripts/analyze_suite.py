#!/usr/bin/env python3
"""Offline analysis of results/suite/raw_results.jsonl.

Every prompt was answered by both models, so any routing policy can be
scored without new API calls. The router sends a prompt to gpt-4o when its
complexity score is >= a threshold, otherwise to gpt-4o-mini.

Outputs results/suite/summary.json and results/suite/cost_quality.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCHES = ["mmlu", "gsm8k", "humaneval", "mtbench"]
NAMES = {"mmlu": "MMLU", "gsm8k": "GSM8K", "humaneval": "HumanEval", "mtbench": "MT-Bench", "all": "All (pooled)"}
TARGET = 0.99  # quality target (fraction of always-gpt-4o) for threshold selection
DEFAULT_TAU = 0.85  # score >= 0.85 -> "frontier" tier -> gpt-4o in an OpenAI-only setup


def read_jsonl(path: Path):
    if path.suffix == ".gz":
        import gzip
        with gzip.open(path, "rt") as f:
            return [json.loads(l) for l in f]
    return [json.loads(l) for l in path.read_text().splitlines()]


def load(path: Path):
    rows = read_jsonl(path)
    keep = [r for r in rows if r["cheap"]["quality"] is not None and r["strong"]["quality"] is not None]
    d = {
        "bench": np.array([r["bench"] for r in keep]),
        "s": np.array([r["complexity_score"] for r in keep]),
        "qc": np.array([r["cheap"]["quality"] for r in keep], float),
        "qs": np.array([r["strong"]["quality"] for r in keep], float),
        "cc": np.array([r["cheap"]["gen_cost_usd"] for r in keep]),
        "cs": np.array([r["strong"]["gen_cost_usd"] for r in keep]),
    }
    judge = sum(r["cheap"]["judge_cost_usd"] + r["strong"]["judge_cost_usd"] for r in rows)
    return d, len(rows) - len(keep), judge


def sub(d, mask):
    return {k: v[mask] for k, v in d.items()}


def policy(d, tau):
    use = d["s"] >= tau
    q = np.where(use, d["qs"], d["qc"]).mean()
    c = np.where(use, d["cs"], d["cc"]).sum()
    return q, c, use.mean()


def endpoints(d):
    return d["qc"].mean(), d["cc"].sum(), d["qs"].mean(), d["cs"].sum()


def random_matched(d, cost):
    """Expected quality of random routing with the same expected cost."""
    qc, cc, qs, cs = endpoints(d)
    p = 0.0 if cs == cc else np.clip((cost - cc) / (cs - cc), 0, 1)
    return qc + p * (qs - qc), p


def point_metrics(d, tau):
    qc, cc, qs, cs = endpoints(d)
    q, c, frac = policy(d, tau)
    qr, p = random_matched(d, c)
    return {
        "quality": q, "cost_usd": c, "frac_to_gpt4o": frac,
        "retention_pct": 100 * q / qs, "cost_reduction_pct": 100 * (1 - c / cs),
        "random_matched_quality": qr, "delta_vs_random": q - qr,
    }


def bootstrap(d, tau, n, rng, stratify=True):
    keys = ["quality", "retention_pct", "cost_reduction_pct", "delta_vs_random"]
    out = {k: [] for k in keys}
    out.update({"cheap_quality": [], "gpt4o_quality": []})
    groups = [np.where(d["bench"] == b)[0] for b in np.unique(d["bench"])] if stratify else [np.arange(len(d["s"]))]
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        bd = sub(d, idx)
        m = point_metrics(bd, tau)
        for k in keys:
            out[k].append(m[k])
        out["cheap_quality"].append(bd["qc"].mean())
        out["gpt4o_quality"].append(bd["qs"].mean())
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def random_seeds(d, frac, seeds):
    """Actual random routing (Bernoulli per prompt) over many seeds."""
    qs_, cs_ = [], []
    for seed in range(seeds):
        r = np.random.default_rng(seed)
        use = r.random(len(d["s"])) < frac
        qs_.append(np.where(use, d["qs"], d["qc"]).mean())
        cs_.append(np.where(use, d["cs"], d["cc"]).sum())
    qs_, cs_ = np.array(qs_), np.array(cs_)
    return {"quality_mean": float(qs_.mean()), "quality_95": [float(np.percentile(qs_, 2.5)), float(np.percentile(qs_, 97.5))],
            "cost_mean_usd": float(cs_.mean())}


def auroc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ties
    for v in np.unique(allv):
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sweep(d):
    taus = np.unique(np.concatenate([[0.0, 1.0001], np.quantile(d["s"], np.linspace(0, 1, 101)), [DEFAULT_TAU]]))
    _, _, _, cs = endpoints(d)
    pts = []
    for t in taus:
        q, c, f = policy(d, t)
        pts.append((float(t), float(c / cs), float(q), float(f)))
    return pts


def cheapest_tau_for(d, target_ret):
    _, _, qs, cs = endpoints(d)
    best = None
    for t, crel, q, f in sweep(d):
        if q >= target_ret * qs and (best is None or crel < best[1]):
            best = (t, crel)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "results" / "suite" / "raw_results.jsonl.gz")
    ap.add_argument("--outdir", type=Path, default=ROOT / "results" / "suite")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    d, dropped, judge_cost = load(args.input)
    summary = {"target": TARGET, "n_items": int(len(d["s"])), "dropped_unscored": dropped, "default_threshold": DEFAULT_TAU,
               "judge_cost_usd": judge_cost, "generation_cost_usd_both_models": float(d["cc"].sum() + d["cs"].sum()),
               "per_benchmark": {}, "generalization": {}}

    for b in BENCHES + ["all"]:
        bd = d if b == "all" else sub(d, d["bench"] == b)
        qc, cc, qs, cs = endpoints(bd)
        m = point_metrics(bd, DEFAULT_TAU)
        ci = bootstrap(bd, DEFAULT_TAU, args.boot, rng)
        oracle_use = bd["qs"] > bd["qc"]
        lab = bd["qs"] > bd["qc"]
        tau95 = cheapest_tau_for(bd, TARGET)
        m95 = point_metrics(bd, tau95)
        summary["per_benchmark"][b] = {
            "n": int(len(bd["s"])),
            "cheap_quality": qc, "gpt4o_quality": qs, "cheap_cost_usd": cc, "gpt4o_cost_usd": cs,
            "default_router": m, "default_router_ci95": ci,
            "random_routing_same_fraction": random_seeds(bd, m["frac_to_gpt4o"], args.seeds),
            "oracle": {"quality": float(np.where(oracle_use, bd["qs"], bd["qc"]).mean()),
                       "cost_reduction_pct": float(100 * (1 - np.where(oracle_use, bd["cs"], bd["cc"]).sum() / cs)),
                       "frac_to_gpt4o": float(oracle_use.mean())},
            "auroc_score_vs_gpt4o_better": auroc(bd["s"], lab),
            "frac_gpt4o_strictly_better": float(lab.mean()),
            "frac_cheap_strictly_better": float((bd["qc"] > bd["qs"]).mean()),
            "in_sample_tau_for_target": tau95, "in_sample_target_point": m95,
            "curve": sweep(bd),
        }

    # Pooled router vs random routing *within* each benchmark (same per-benchmark fraction).
    # Separates "knows which benchmark is hard" from "knows which prompt is hard".
    def within_delta(dd):
        tot = 0.0
        for b in BENCHES:
            bd = sub(dd, dd["bench"] == b)
            if len(bd["s"]):
                tot += point_metrics(bd, DEFAULT_TAU)["delta_vs_random"] * len(bd["s"])
        return tot / len(dd["s"])
    groups = [np.where(d["bench"] == b)[0] for b in BENCHES]
    boots = [within_delta(sub(d, np.concatenate([rng.choice(g, len(g)) for g in groups]))) for _ in range(args.boot)]
    summary["per_benchmark"]["all"]["delta_vs_within_benchmark_random"] = within_delta(d)
    summary["per_benchmark"]["all"]["delta_vs_within_benchmark_random_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    # Leave-one-benchmark-out: pick the threshold on the other three, test on the held-out one.
    for b in BENCHES:
        train, test = sub(d, d["bench"] != b), sub(d, d["bench"] == b)
        tau = cheapest_tau_for(train, TARGET)
        m = point_metrics(test, tau)
        ci = bootstrap(test, tau, args.boot, rng)
        summary["generalization"][b] = {"tau_from_other_benchmarks": tau, "held_out": m, "held_out_ci95": ci,
                                        "met_target": bool(m["retention_pct"] >= 100 * TARGET),
                                        "in_sample_tau": cheapest_tau_for(test, TARGET)}

    # Repeat runs (sampled at temperature 0.7 with different seeds), if present.
    runs = {"greedy": d}
    for f in sorted(args.input.parent.glob("raw_results_seed*.jsonl*")):
        name = f.name.split(".")[0].replace("raw_results_", "")
        if name in runs:  # same run stored as .jsonl and .jsonl.gz
            continue
        rd, _, jc = load(f)
        if len(rd["s"]) == len(d["s"]):
            runs[name] = rd
            summary["judge_cost_usd"] += jc
            summary["generation_cost_usd_both_models"] += float(rd["cc"].sum() + rd["cs"].sum())
    summary["runs"] = list(runs)
    summary["across_runs"] = {}
    for b in BENCHES + ["all"]:
        per = []
        for name, rd in runs.items():
            bd = rd if b == "all" else sub(rd, rd["bench"] == b)
            m = point_metrics(bd, DEFAULT_TAU)
            per.append({"run": name, "cheap_quality": float(bd["qc"].mean()), "gpt4o_quality": float(bd["qs"].mean()),
                        **{k: float(m[k]) for k in ("quality", "retention_pct", "cost_reduction_pct", "delta_vs_random")}})
        summary["across_runs"][b] = per

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    plot(summary, args.outdir / "cost_quality.png")
    print_table(summary)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 3, figsize=(15, 9))
    axes = grid.ravel()
    for ax, b in zip(axes, BENCHES + ["all"]):
        s = summary["per_benchmark"][b]
        curve = np.array(s["curve"])
        qs, qc = s["gpt4o_quality"], s["cheap_quality"]
        crel_c = s["cheap_cost_usd"] / s["gpt4o_cost_usd"]
        ax.plot(curve[:, 1], curve[:, 2], "-", color="#059669", lw=2, label="router (threshold sweep)")
        ax.plot([crel_c, 1], [qc, qs], "--", color="#9ca3af", label="random routing (expected)")
        ax.scatter([crel_c], [qc], color="#2563eb", zorder=5, label="always gpt-4o-mini")
        ax.scatter([1], [qs], color="#dc2626", zorder=5, label="always gpt-4o")
        dr = s["default_router"]
        ax.scatter([1 - dr["cost_reduction_pct"] / 100], [dr["quality"]], marker="*", s=180, color="#f59e0b",
                   zorder=6, label="router, default threshold")
        o = s["oracle"]
        ax.scatter([1 - o["cost_reduction_pct"] / 100], [o["quality"]], marker="x", color="black", zorder=5,
                   label="oracle (upper bound)")
        ax.set_title(f"{NAMES[b]} (n={s['n']})")
        ax.set_xlabel("cost relative to always-gpt-4o")
        ax.grid(alpha=0.3)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("quality (accuracy / pass@1 / judge score ÷ 10)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(handles, labels, loc="center", fontsize=11, frameon=False)
    fig.suptitle("Cost vs quality: complexity router threshold sweep (gpt-4o-mini / gpt-4o)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def print_table(summary):
    print(f"items scored: {summary['n_items']} (dropped {summary['dropped_unscored']})")
    print(f"{'bench':10s} {'mini':>6s} {'4o':>6s} {'router':>7s} {'to4o':>5s} {'ret%':>6s} {'ret CI':>15s} {'cost-%':>7s} {'cost CI':>15s} {'dRand':>7s} {'dRand CI':>17s} {'AUROC':>6s}")
    for b in BENCHES + ["all"]:
        s = summary["per_benchmark"][b]
        m, ci = s["default_router"], s["default_router_ci95"]
        au = s["auroc_score_vs_gpt4o_better"]
        print(f"{b:10s} {s['cheap_quality']:6.3f} {s['gpt4o_quality']:6.3f} {m['quality']:7.3f} {m['frac_to_gpt4o']:5.2f} "
              f"{m['retention_pct']:6.1f} [{ci['retention_pct'][0]:5.1f},{ci['retention_pct'][1]:5.1f}] "
              f"{m['cost_reduction_pct']:7.1f} [{ci['cost_reduction_pct'][0]:5.1f},{ci['cost_reduction_pct'][1]:5.1f}] "
              f"{m['delta_vs_random']:+7.3f} [{ci['delta_vs_random'][0]:+.3f},{ci['delta_vs_random'][1]:+.3f}] "
              f"{au if au is None else round(au, 3)}")
    a = summary["per_benchmark"]["all"]
    print(f"pooled delta vs within-benchmark random: {a['delta_vs_within_benchmark_random']:+.4f} {a['delta_vs_within_benchmark_random_ci95']}")
    for b in BENCHES + ["all"]:
        s = summary["per_benchmark"][b]
        print(f"  {b:10s} oracle q={s['oracle']['quality']:.3f} cost-{s['oracle']['cost_reduction_pct']:.1f}%  in-sample tau@target={s['in_sample_tau_for_target']:.3f} cost-{s['in_sample_target_point']['cost_reduction_pct']:.1f}% ret={s['in_sample_target_point']['retention_pct']:.1f}%  4o>mini {s['frac_gpt4o_strictly_better']:.3f} mini>4o {s['frac_cheap_strictly_better']:.3f}")
    if len(summary.get("runs", [])) > 1:
        print("across runs " + ", ".join(summary["runs"]) + " (default threshold):")
        for b, per in summary["across_runs"].items():
            f = lambda k: "/".join(f"{x[k]:.3f}" if abs(x[k]) < 2 else f"{x[k]:.1f}" for x in per)
            print(f"  {b:10s} mini {f('cheap_quality')}  4o {f('gpt4o_quality')}  ret% {f('retention_pct')}  cost-% {f('cost_reduction_pct')}  dRand {f('delta_vs_random')}")
    print(f"leave-one-benchmark-out (target {TARGET:.0%} of gpt-4o quality):")
    for b, g in summary["generalization"].items():
        m = g["held_out"]
        print(f"  {b:10s} tau={g['tau_from_other_benchmarks']:.3f} ret={m['retention_pct']:.1f}% cost-{m['cost_reduction_pct']:.1f}% dRand={m['delta_vs_random']:+.3f} met={g['met_target']} (in-sample tau={g['in_sample_tau']:.3f})")


if __name__ == "__main__":
    main()
