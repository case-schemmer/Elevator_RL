import argparse
import csv
from dataclasses import replace
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import (
    BasePolicy,
    NearestCarPolicy,
    NikovskiBrandDPPolicy,
    ObservableETDPolicy,
    RLPolicy,
    RandomPolicy,
)
from config import SimConfig
from simulator import ElevatorSMDP


# Publication-ready matplotlib styling for a compact paper
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "Random": "#999999",
    "Nearest Car": "#E69F00",
    "Observable ETD": "#56B4E9",
    "Nikovski-Brand DP": "#009E73",
    "Flat-MLP D3QN": "#CC79A7",
    "Wan et al. (2024)": "#D55E00",
    "DeepSets D3QN (No Time)": "#8C564B",
    "DeepSets D3QN (Linear)": "#6A3D9A",
    "DeepSets D3QN (Ours)": "#0072B2",
}

LINESTYLES = {
    "Random": ":",
    "Nearest Car": "-.",
    "Observable ETD": "--",
    "Nikovski-Brand DP": "--",
    "Flat-MLP D3QN": "-.",
    "Wan et al. (2024)": "-",
    "DeepSets D3QN (No Time)": ":",
    "DeepSets D3QN (Linear)": ":",
    "DeepSets D3QN (Ours)": "-",
}


def get_color(name: str, idx: int) -> str:
    if name in PALETTE:
        return PALETTE[name]
    fallback = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    return fallback[idx % len(fallback)]


def evaluate_policy_detailed(
    policy: BasePolicy,
    sim_cfg: SimConfig,
    eval_seeds: List[int],
) -> Dict:
    """Runs held-out workday rollouts and collects per-day metrics + pooled passenger waits."""
    env = ElevatorSMDP(sim_cfg)
    day_metrics: List[Dict[str, float]] = []
    all_waits: List[np.ndarray] = []
    all_timestamps: List[np.ndarray] = []

    t0 = time.perf_counter()
    for seed in eval_seeds:
        obs, mask = env.reset(day_seed=seed)
        policy.reset(env)
        done = False
        while not done:
            action = policy.select_action(env, obs, mask)
            obs, mask, _, _, done, info = env.step(action)
        day_metrics.append({
            "awt": float(info["awt"]),
            "aswt": float(info["aswt"]),
            "p95_wait": float(info["p95_wait"]),
            "ajt": float(info["ajt"]),
            "full_car_skips": float(info["full_car_skips"]),
            "multi_car_dispatches": float(info["multi_car_dispatches"]),
            "floors_traveled": float(env.total_floors_traveled),
        })
        all_waits.append(np.asarray(env.wait_times, dtype=np.float32))
        all_timestamps.append(np.asarray(env.wait_timestamps, dtype=np.float32))

    elapsed = time.perf_counter() - t0
    summary = {}
    for k in day_metrics[0].keys():
        vals = [m[k] for m in day_metrics]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    waits_cat = np.concatenate(all_waits)
    ts_cat = np.concatenate(all_timestamps)
    print(
        f"  {policy.name:<25s} | AWT={summary['awt_mean']:5.2f}±{summary['awt_std']:4.2f}s | "
        f"ASWT={summary['aswt_mean']:7.1f} | P95={summary['p95_wait_mean']:5.1f}s | "
        f"AJT={summary['ajt_mean']:5.1f}s | skips={summary['full_car_skips_mean']:5.1f} | "
        f"multi={summary['multi_car_dispatches_mean']:5.1f} | ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "name": policy.name,
        "summary": summary,
        "day_metrics": day_metrics,
        "waits": waits_cat,
        "timestamps": ts_cat,
    }


def save_summary_tables(results: List[Dict], out_dir: str) -> None:
    csv_path = os.path.join(out_dir, "summary_table.csv")
    tex_path = os.path.join(out_dir, "summary_table.tex")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Method", "AWT_mean", "AWT_std", "ASWT_mean", "ASWT_std",
            "P95_mean", "P95_std", "AJT_mean", "AJT_std",
            "Skips_mean", "MultiCar_mean",
        ])
        for r in results:
            s = r["summary"]
            w.writerow([
                r["name"],
                f"{s['awt_mean']:.2f}", f"{s['awt_std']:.2f}",
                f"{s['aswt_mean']:.1f}", f"{s['aswt_std']:.1f}",
                f"{s['p95_wait_mean']:.2f}", f"{s['p95_wait_std']:.2f}",
                f"{s['ajt_mean']:.2f}", f"{s['ajt_std']:.2f}",
                f"{s['full_car_skips_mean']:.1f}",
                f"{s['multi_car_dispatches_mean']:.1f}",
            ])

    # Identify best (lowest) mean for AWT, ASWT, P95, AJT to bold in LaTeX
    best_awt = min(r["summary"]["awt_mean"] for r in results)
    best_aswt = min(r["summary"]["aswt_mean"] for r in results)
    best_p95 = min(r["summary"]["p95_wait_mean"] for r in results)
    best_ajt = min(r["summary"]["ajt_mean"] for r in results)

    def fmt(val: float, std: float, best: float, dec: int = 1) -> str:
        txt = f"{val:.{dec}f} \\pm {std:.{dec}f}"
        return f"$\\mathbf{{{txt}}}$" if abs(val - best) < 1e-6 else f"${txt}$"

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Held-out workday evaluation (Mean $\\pm$ SD across seeded test days; $n=26, k=6, p=1500$).}",
        "\\label{tab:main_results}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & AWT (s) $\\downarrow$ & ASWT ($\\text{s}^2$) $\\downarrow$ & $P_{95}$ Wait (s) $\\downarrow$ & AJT (s) $\\downarrow$ & Skips & Multi-Car \\\\",
        "\\midrule",
    ]
    for r in results:
        s = r["summary"]
        lines.append(
            f"{r['name']} & "
            f"{fmt(s['awt_mean'], s['awt_std'], best_awt, 2)} & "
            f"{fmt(s['aswt_mean'], s['aswt_std'], best_aswt, 0)} & "
            f"{fmt(s['p95_wait_mean'], s['p95_wait_std'], best_p95, 1)} & "
            f"{fmt(s['ajt_mean'], s['ajt_std'], best_ajt, 1)} & "
            f"{s['full_car_skips_mean']:.1f} & {s['multi_car_dispatches_mean']:.0f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])

    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved tables -> {csv_path} and {tex_path}")


def plot_learning_curves(
    rl_specs: List[Dict],
    baseline_summaries: Dict[str, Dict],
    out_dir: str,
) -> None:
    """Plot held-out Eval AWT and Eval P95 vs. training episodes from metrics.csv."""
    valid_curves = []
    for spec in rl_specs:
        csv_path = os.path.join(spec["dir"], "metrics.csv")
        if not os.path.isfile(csv_path):
            continue
        eps, eval_awt, eval_p95 = [], [], []
        with open(csv_path, "r") as f:
            for row in csv.DictReader(f):
                if row.get("eval_awt"):
                    eps.append(int(row["episode"]))
                    eval_awt.append(float(row["eval_awt"]))
                    eval_p95.append(float(row["eval_p95"]))
        if eps:
            valid_curves.append((spec["name"], np.array(eps), np.array(eval_awt), np.array(eval_p95)))

    if not valid_curves:
        print("Skipping fig1_learning_curves (no metrics.csv files found).")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    for idx, (name, eps, awt, p95) in enumerate(valid_curves):
        color = get_color(name, idx)
        ls = LINESTYLES.get(name, "-")
        lw = 2.2 if "Ours" in name else 1.6
        axes[0].plot(eps, awt, label=name, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=2.5)
        axes[1].plot(eps, p95, label=name, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=2.5)

    for bname in ("Observable ETD", "Nikovski-Brand DP"):
        if bname in baseline_summaries:
            color = get_color(bname, 0)
            axes[0].axhline(
                baseline_summaries[bname]["awt_mean"], color=color, linestyle="--", linewidth=1.4, label=bname
            )
            axes[1].axhline(
                baseline_summaries[bname]["p95_wait_mean"], color=color, linestyle="--", linewidth=1.4, label=bname
            )

    axes[0].set_title("Held-Out Average Wait Time (AWT)")
    axes[0].set_xlabel("Training Episode (Workday)")
    axes[0].set_ylabel("AWT (s)")

    axes[1].set_title("Held-Out 95th-Percentile Wait ($P_{95}$)")
    axes[1].set_xlabel("Training Episode (Workday)")
    axes[1].set_ylabel("$P_{95}$ Wait (s)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=min(4, len(labels)), frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig1_learning_curves.{ext}"))
    plt.close(fig)
    print(f"Saved -> {os.path.join(out_dir, 'fig1_learning_curves.pdf')}")


def plot_wait_cdf(results: List[Dict], out_dir: str, max_x: float = 150.0) -> None:
    """Empirical CDF of pooled passenger wait times across held-out test days."""
    fig, ax = plt.subplots(figsize=(5.8, 3.8))

    for idx, r in enumerate(results):
        name = r["name"]
        waits = np.sort(r["waits"])
        # Subsample cleanly for crisp vector PDFs without 150k redundant vertices
        step = max(1, len(waits) // 1500)
        xs = waits[::step]
        ys = np.linspace(0.0, 1.0, len(waits))[::step]
        lw = 2.3 if "Ours" in name else 1.6
        ax.plot(xs, ys, label=name, color=get_color(name, idx), linestyle=LINESTYLES.get(name, "-"), linewidth=lw)

    ax.axhline(0.95, color="#444444", linestyle=":", linewidth=1.0)
    ax.text(max_x * 0.98, 0.935, "$P_{95}$", ha="right", va="top", fontsize=8.5, color="#444444")

    ax.set_xlim(0, max_x)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Passenger Waiting Time (s)")
    ax.set_ylabel("Empirical CDF $P(W \\leq w)$")
    ax.set_title("Empirical CDF of Passenger Wait Times (Held-Out Days)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig2_wait_cdf.{ext}"))
    plt.close(fig)
    print(f"Saved -> {os.path.join(out_dir, 'fig2_wait_cdf.pdf')}")


def plot_time_of_day(results: List[Dict], out_dir: str, bin_minutes: int = 15) -> None:
    """Binned AWT across the workday (8:15 AM to 5:45 PM) showing traffic regimes."""
    # t=0 is 9:00 AM => hour = 9.0 + t / 3600.0
    bin_hr = bin_minutes / 60.0
    edges = np.arange(8.25, 17.75 + 1e-9, bin_hr)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(7.2, 3.8))

    # Shade peak regimes (9:00 AM +/- 30m and 5:00 PM +/- 30m)
    ax.axvspan(8.5, 9.5, color="#FDEBD0", alpha=0.45, label="_nolegend_")
    ax.axvspan(16.5, 17.5, color="#D6EAF8", alpha=0.45, label="_nolegend_")

    for idx, r in enumerate(results):
        name = r["name"]
        if name == "Random":
            # Exclude Random from time-of-day curve so vertical scale stays readable
            continue
        hours = 9.0 + r["timestamps"] / 3600.0
        waits = r["waits"]
        bin_means = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            in_bin = waits[(hours >= lo) & (hours < hi)]
            bin_means.append(float(np.mean(in_bin)) if len(in_bin) >= 20 else np.nan)
        lw = 2.3 if "Ours" in name else 1.5
        ax.plot(
            centers, bin_means, label=name,
            color=get_color(name, idx), linestyle=LINESTYLES.get(name, "-"), linewidth=lw,
        )

    ymax = ax.get_ylim()[1]
    ax.text(9.0, ymax * 0.95, "Morning\nUp-Peak", ha="center", va="top", fontsize=8, color="#875A12")
    ax.text(13.0, ymax * 0.95, "Midday Inter-Floor", ha="center", va="top", fontsize=8, color="#555555")
    ax.text(17.0, ymax * 0.95, "Evening\nDown-Peak", ha="center", va="top", fontsize=8, color="#1B4F72")

    ax.set_xlim(8.25, 17.75)
    ax.set_xticks(range(9, 18))
    ax.set_xticklabels([f"{h if h <= 12 else h - 12}{'a' if h < 12 else 'p'}" for h in range(9, 18)])
    ax.set_xlabel("Time of Day")
    ax.set_ylabel(f"Mean Wait Time ({bin_minutes}-min bins, s)")
    ax.set_title("Workday Wait-Time Profile Across Traffic Regimes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig3_time_of_day.{ext}"))
    plt.close(fig)
    print(f"Saved -> {os.path.join(out_dir, 'fig3_time_of_day.pdf')}")


def run_zero_shot_scaling(
    deepsets_ckpt: str,
    base_cfg: SimConfig,
    eval_seeds: List[int],
    car_counts: List[int],
    out_dir: str,
    hidden_dim: int = 64,
) -> None:
    """H2 test: zero-shot generalization of k=6 DeepSets weights across car counts k."""
    if not os.path.isfile(deepsets_ckpt):
        print(f"Skipping zero-shot scaling (checkpoint not found: {deepsets_ckpt})")
        return

    print(f"\nRunning H2 Zero-Shot Fleet Scaling across k={car_counts}...", flush=True)
    methods = ["Nearest Car", "Observable ETD", "Nikovski-Brand DP", "DeepSets D3QN (Ours)"]
    awt_curves = {m: [] for m in methods}
    std_curves = {m: [] for m in methods}

    for k in car_counts:
        print(f"\n--- Fleet size k={k} ---", flush=True)
        cfg_k = replace(base_cfg, num_cars=k)
        policies: List[BasePolicy] = [
            NearestCarPolicy(),
            ObservableETDPolicy(),
            NikovskiBrandDPPolicy(),
            RLPolicy("DeepSets D3QN (Ours)", deepsets_ckpt, "deepsets", cfg_k, hidden_dim=hidden_dim),
        ]
        for pol in policies:
            res = evaluate_policy_detailed(pol, cfg_k, eval_seeds)
            awt_curves[pol.name].append(res["summary"]["awt_mean"])
            std_curves[pol.name].append(res["summary"]["awt_std"])

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ks = np.array(car_counts)
    for idx, m in enumerate(methods):
        ys = np.array(awt_curves[m])
        errs = np.array(std_curves[m])
        lw = 2.3 if "Ours" in m else 1.6
        color = get_color(m, idx)
        ax.plot(ks, ys, label=m, color=color, linestyle=LINESTYLES.get(m, "-"), linewidth=lw, marker="o", markersize=4.5)
        ax.fill_between(ks, ys - errs, ys + errs, color=color, alpha=0.12)

    ax.axvline(base_cfg.num_cars, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(base_cfg.num_cars + 0.12, ax.get_ylim()[1] * 0.92, "Trained ($k=6$)", fontsize=8.5, color="#444444")
    ax.set_xticks(car_counts)
    ax.set_xlabel("Number of Elevator Cars ($k$)")
    ax.set_ylabel("Held-Out AWT (s)")
    ax.set_title("Zero-Shot Fleet-Size Generalization (Trained at $k=6$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig4_zero_shot_scaling.{ext}"))
    plt.close(fig)
    print(f"Saved -> {os.path.join(out_dir, 'fig4_zero_shot_scaling.pdf')}")


def parse_rl_spec(spec_str: str) -> Dict:
    """Format: Label:arch:run_dir  OR  Label:arch:run_dir:ablate_time"""
    parts = spec_str.split(":")
    if len(parts) < 3:
        raise ValueError(f"Invalid --rl-run format '{spec_str}'. Use Label:arch:run_dir[:ablate_time]")
    return {
        "name": parts[0],
        "arch": parts[1],
        "dir": parts[2],
        "ablate_time": (len(parts) >= 4 and parts[3].lower() in ("1", "true", "ablate", "ablate_time")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate elevator baselines + RL models and generate paper plots.")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--eval-days", type=int, default=10, help="Number of held-out test workdays.")
    parser.add_argument("--seed-offset", type=int, default=10_000)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--reward", choices=["squared", "linear"], default="squared")
    parser.add_argument(
        "--rl-run", action="append", default=[],
        help="Add an RL run as 'Label:arch:run_dir[:ablate_time]'. Can be passed multiple times.",
    )
    parser.add_argument("--run-scaling", action="store_true", help="Run H2 zero-shot fleet-size scaling plot.")
    parser.add_argument("--scaling-cars", type=int, nargs="+", default=[4, 5, 6, 8, 10])
    parser.add_argument("--scaling-days", type=int, default=5)
    parser.add_argument("--plot-only", action="store_true", help="Reload cached results and regenerate plots only.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.makedirs(args.out_dir, exist_ok=True)
    eval_seeds = [args.seed_offset + i for i in range(args.eval_days)]
    base_cfg = SimConfig(
        reward_mode=args.reward,
        reward_scale=1e4 if args.reward == "squared" else 1e2,
    )

    # Default run discovery if user didn't supply explicit --rl-run arguments
    if args.rl_run:
        rl_specs = [parse_rl_spec(s) for s in args.rl_run]
    else:
        rl_specs = [
            {"name": "Flat-MLP D3QN", "arch": "flat_mlp", "dir": "runs/flat_mlp_s42", "ablate_time": False},
            {"name": "Wan et al. (2024)", "arch": "flat_mlp", "dir": "runs/wan2024_s42", "ablate_time": False},
            {"name": "DeepSets D3QN (No Time)", "arch": "deepsets", "dir": "runs/deepsets_notime_s42", "ablate_time": True},
            {"name": "DeepSets D3QN (Ours)", "arch": "deepsets", "dir": "runs/deepsets_s42", "ablate_time": False},
        ]

    cache_json = os.path.join(args.out_dir, "raw_eval_summary.json")
    cache_npz = os.path.join(args.out_dir, "raw_eval_arrays.npz")

    if args.plot_only and os.path.isfile(cache_json) and os.path.isfile(cache_npz):
        print(f"Loading cached evaluation data from {args.out_dir}...")
        with open(cache_json, "r") as f:
            meta = json.load(f)
        arrs = np.load(cache_npz)
        results = []
        for i, entry in enumerate(meta):
            entry["waits"] = arrs[f"waits_{i}"]
            entry["timestamps"] = arrs[f"ts_{i}"]
            results.append(entry)
    else:
        print(f"Evaluating on {args.eval_days} held-out workdays (seeds {eval_seeds[0]}..{eval_seeds[-1]}):", flush=True)
        results = []

        # 1. Built-in heuristic & DP baselines
        builtin_policies: List[BasePolicy] = [
            RandomPolicy(seed=0),
            NearestCarPolicy(),
            ObservableETDPolicy(),
            NikovskiBrandDPPolicy(),
        ]
        for pol in builtin_policies:
            results.append(evaluate_policy_detailed(pol, base_cfg, eval_seeds))

        # 2. Trained RL models (skips any directory that hasn't finished/started yet)
        for spec in rl_specs:
            ckpt = os.path.join(spec["dir"], "best_model.pt")
            if not os.path.isfile(ckpt):
                print(f"  [Skipping {spec['name']} — checkpoint not found at {ckpt}]", flush=True)
                continue
            cfg_rl = replace(base_cfg, ablate_time=spec["ablate_time"])
            pol = RLPolicy(
                name=spec["name"],
                checkpoint_path=ckpt,
                arch=spec["arch"],
                sim_cfg=cfg_rl,
                hidden_dim=args.hidden_dim,
            )
            results.append(evaluate_policy_detailed(pol, cfg_rl, eval_seeds))

        # Cache results for fast plot re-rendering
        meta_to_save = [{"name": r["name"], "summary": r["summary"], "day_metrics": r["day_metrics"]} for r in results]
        with open(cache_json, "w") as f:
            json.dump(meta_to_save, f, indent=2)
        np_dict = {}
        for i, r in enumerate(results):
            np_dict[f"waits_{i}"] = r["waits"]
            np_dict[f"ts_{i}"] = r["timestamps"]
        np.savez_compressed(cache_npz, **np_dict)

    save_summary_tables(results, args.out_dir)

    baseline_summaries = {r["name"]: r["summary"] for r in results}
    plot_learning_curves(rl_specs, baseline_summaries, args.out_dir)
    plot_wait_cdf(results, args.out_dir)
    plot_time_of_day(results, args.out_dir)

    if args.run_scaling:
        ds_spec = next((s for s in rl_specs if s["arch"] == "deepsets" and not s["ablate_time"]), None)
        if ds_spec is not None:
            run_zero_shot_scaling(
                deepsets_ckpt=os.path.join(ds_spec["dir"], "best_model.pt"),
                base_cfg=base_cfg,
                eval_seeds=eval_seeds[: args.scaling_days],
                car_counts=args.scaling_cars,
                out_dir=args.out_dir,
                hidden_dim=args.hidden_dim,
            )


if __name__ == "__main__":
    main()