#!/usr/bin/env python3
"""
Non-parametric bootstrap CI analysis for SFT / LoRA-SFT / DPO models.

Data: 20 EuroEval test iterations per task per model
      (raw_scores_0_100 arrays from bootstrap_raw_scores_k20_lore_sft_dpo.json)

Method: resample the K=20 iteration scores with replacement N_BOOTSTRAP times,
        compute the mean of each resample → bootstrap distribution of the mean.
        95 % CI = [2.5th, 97.5th] percentile (non-parametric percentile bootstrap).

Pairwise comparisons: for each model pair, build a bootstrap distribution of the
        score difference by independently resampling both models and subtracting;
        p-value = proportion of bootstrap differences that cross zero (two-sided).

Outputs (all saved to the same folder as this script):
  bootstrap_ci_results.json       – per-model, per-task CIs
  pairwise_comparison.json        – all pairwise p-values and difference CIs
  plots/
    distributions_per_task.png    – 6-panel: one per task, all 3 models overlaid
    aggregate_distribution.png    – aggregate bootstrap distributions, all models
    ci_summary.png                – point + error-bar summary across tasks
    pairwise_differences.png      – bootstrap distributions of pairwise Δ
    heatmap_pvalues.png           – pairwise p-value heatmap across tasks
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import scipy.stats as sp_stats

# ── Config ───────────────────────────────────────────────────────────────────────

HERE         = Path(__file__).parent
DATA_DIR     = HERE / "data"
DATA_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_lora_sft_dpo.json"
PLOTS_DIR    = HERE / "plots"

N_BOOTSTRAP  = 10_000
CI_ALPHA     = 0.05
RANDOM_SEED  = 42

TASK_DISPLAY = {
    "swerec":       "SweRec",
    "scala-sv":     "ScaLA-SV",
    "suc3":         "SUC3",
    "scandiqa-sv":  "ScandiQA-SV",
    "mmlu-sv":      "MMLU-SV",
    "hellaswag-sv": "HellaSwag-SV",
}
TASKS = list(TASK_DISPLAY.keys())

MODEL_DISPLAY = {
    "sft":      "SFT",
    "lora-sft": "LoRA-SFT",
    "dpo":      "DPO",
}
MODEL_COLORS = {
    "sft":      "#3A86FF",
    "lora-sft": "#FF006E",
    "dpo":      "#FB8500",
}

# ── Bootstrap core ───────────────────────────────────────────────────────────────

def bootstrap_mean(scores: np.ndarray, n: int = N_BOOTSTRAP, seed: int = RANDOM_SEED) -> np.ndarray:
    """Resample scores (with replacement) n times; return array of bootstrap means."""
    rng = np.random.default_rng(seed)
    K   = len(scores)
    idx = rng.integers(0, K, size=(n, K))
    return scores[idx].mean(axis=1)


def percentile_ci(boot: np.ndarray, alpha: float = CI_ALPHA) -> tuple[float, float]:
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def pairwise_diff_boot(boot_a: np.ndarray, boot_b: np.ndarray) -> np.ndarray:
    """Bootstrap distribution of (b − a)."""
    return boot_b - boot_a


def two_sided_pvalue(diff_boot: np.ndarray) -> float:
    """Proportion-based two-sided p-value: 2 × min(P(Δ≤0), P(Δ≥0))."""
    p_neg = float(np.mean(diff_boot <= 0))
    p_pos = float(np.mean(diff_boot >= 0))
    return float(2 * min(p_neg, p_pos))


# ── Data loading ─────────────────────────────────────────────────────────────────

def load_data() -> dict:
    return json.loads(DATA_FILE.read_text())


def get_scores(data: dict, model: str, task: str) -> np.ndarray:
    return np.array(data["models"][model]["datasets"][task]["raw_scores_0_100"])


def get_aggregate(data: dict, model: str) -> np.ndarray:
    return np.array(data["models"][model]["aggregate_raw"])


# ── Run bootstrap for all models and tasks ────────────────────────────────────────

def run_bootstrap(data: dict) -> dict:
    """Return nested dict: results[model][task] = {obs, ci_lo, ci_hi, boot}."""
    results = {}
    rng_offset = 0

    for model in data["models"]:
        results[model] = {}

        for task in TASKS:
            scores = get_scores(data, model, task)
            boot   = bootstrap_mean(scores, seed=RANDOM_SEED + rng_offset)
            ci     = percentile_ci(boot)
            results[model][task] = {
                "observed": float(scores.mean()),
                "ci_lo":    ci[0],
                "ci_hi":    ci[1],
                "boot":     boot,
                "raw":      scores,
            }
            rng_offset += 1

        # Aggregate
        agg    = get_aggregate(data, model)
        boot_a = bootstrap_mean(agg, seed=RANDOM_SEED + rng_offset)
        ci_a   = percentile_ci(boot_a)
        results[model]["aggregate"] = {
            "observed": float(agg.mean()),
            "ci_lo":    ci_a[0],
            "ci_hi":    ci_a[1],
            "boot":     boot_a,
            "raw":      agg,
        }
        rng_offset += 1

    return results


def run_pairwise(results: dict) -> dict:
    """All pairwise comparisons for every task + aggregate."""
    models  = list(results.keys())
    tasks   = TASKS + ["aggregate"]
    pairs   = list(combinations(models, 2))
    compare = {}

    for (m_a, m_b) in pairs:
        key = f"{MODEL_DISPLAY[m_b]}_vs_{MODEL_DISPLAY[m_a]}"
        compare[key] = {}
        for task in tasks:
            diff_boot = pairwise_diff_boot(results[m_a][task]["boot"],
                                           results[m_b][task]["boot"])
            diff_obs  = results[m_b][task]["observed"] - results[m_a][task]["observed"]
            ci        = percentile_ci(diff_boot)
            p         = two_sided_pvalue(diff_boot)
            compare[key][task] = {
                "diff":      float(diff_obs),
                "ci_lo":     ci[0],
                "ci_hi":     ci[1],
                "p_value":   p,
                "significant": p < CI_ALPHA,
                "diff_boot": diff_boot,
            }

    return compare


# ── Plots ────────────────────────────────────────────────────────────────────────

def _sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def plot_distributions_per_task(results: dict, compare: dict, save_path: Path) -> None:
    """6-panel plot: one subplot per task, all 3 models overlaid."""
    models = list(results.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, task in zip(axes, TASKS):
        tname = TASK_DISPLAY[task]
        for model in models:
            r     = results[model][task]
            color = MODEL_COLORS[model]
            label = f"{MODEL_DISPLAY[model]} {r['observed']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}]"
            ax.hist(r["boot"], bins=60, alpha=0.45, color=color,
                    edgecolor="none", density=True, label=label)
            ax.axvline(r["observed"], color=color, lw=2.0)
            ax.axvline(r["ci_lo"], color=color, lw=1.2, ls="--", alpha=0.7)
            ax.axvline(r["ci_hi"], color=color, lw=1.2, ls="--", alpha=0.7)

        ax.set_title(tname, fontsize=11, fontweight="bold")
        ax.set_xlabel("Score (0–100)", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Bootstrap distributions per task (K=20 EuroEval iterations, 10 k resamples)\n"
        "Vertical lines = observed mean; dashed = 95 % CI bounds",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_aggregate_distribution(results: dict, save_path: Path) -> None:
    """Single panel: aggregate distributions for all 3 models."""
    models = list(results.keys())
    fig, ax = plt.subplots(figsize=(7, 4))

    for model in models:
        r     = results[model]["aggregate"]
        color = MODEL_COLORS[model]
        label = (f"{MODEL_DISPLAY[model]}  "
                 f"{r['observed']:.2f}  [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]")
        ax.hist(r["boot"], bins=80, alpha=0.50, color=color,
                edgecolor="none", density=True, label=label)
        ax.axvline(r["observed"], color=color, lw=2.2, zorder=5)
        ax.axvline(r["ci_lo"], color=color, lw=1.3, ls="--", alpha=0.75)
        ax.axvline(r["ci_hi"], color=color, lw=1.3, ls="--", alpha=0.75)

    ax.set_xlabel("Aggregate EuroEval score (0–100)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(
        "Aggregate bootstrap distribution – all models\n"
        "(mean of 6 tasks per iteration, 10 k resamples)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_ci_summary(results: dict, compare: dict, save_path: Path) -> None:
    """Point + CI errorbar for every task + aggregate, all models side by side."""
    tasks_all  = TASKS + ["aggregate"]
    tnames     = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]
    models     = list(results.keys())
    n_tasks    = len(tasks_all)
    x_base     = np.arange(n_tasks)
    offsets    = np.linspace(-0.25, 0.25, len(models))

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, model in enumerate(models):
        color = MODEL_COLORS[model]
        xs, ys, lo_errs, hi_errs = [], [], [], []

        for j, task in enumerate(tasks_all):
            r = results[model][task]
            xs.append(x_base[j] + offsets[i])
            ys.append(r["observed"])
            lo_errs.append(r["observed"] - r["ci_lo"])
            hi_errs.append(r["ci_hi"] - r["observed"])

        ax.errorbar(
            xs, ys, yerr=[lo_errs, hi_errs],
            fmt="o", color=color, capsize=5, capthick=1.8,
            markersize=7, linewidth=0, elinewidth=1.8,
            label=MODEL_DISPLAY[model], zorder=4,
        )

    # Significance markers between best and worst model per task
    pairs_keys = list(compare.keys())
    for j, task in enumerate(tasks_all):
        task_ps = []
        for pk in pairs_keys:
            p = compare[pk][task]["p_value"]
            task_ps.append(p)
        min_p = min(task_ps)
        if min_p < CI_ALPHA:
            # place marker above the highest CI upper bound
            max_hi = max(results[m][task]["ci_hi"] for m in models)
            ax.text(x_base[j], max_hi + 0.8, _sig_stars(min_p),
                    ha="center", va="bottom", fontsize=9, color="firebrick")

    ax.set_xticks(x_base)
    ax.set_xticklabels(tnames, fontsize=9)
    ax.set_ylabel("Score (0–100)", fontsize=10)
    ax.set_title(
        "Per-task scores ± 95 % bootstrap CI  (* p<0.05, ** p<0.01, *** p<0.001)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_pairwise_differences(compare: dict, save_path: Path) -> None:
    """Bootstrap distributions of Δ = model_B − model_A for all pairs × tasks."""
    pairs      = list(compare.keys())
    tasks_all  = TASKS + ["aggregate"]
    tnames     = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]
    n_pairs    = len(pairs)
    n_tasks    = len(tasks_all)

    fig, axes = plt.subplots(n_pairs, n_tasks, figsize=(3.5 * n_tasks, 3.5 * n_pairs))
    if n_pairs == 1:
        axes = axes[np.newaxis, :]

    for row, pair_key in enumerate(pairs):
        label_a, label_b = pair_key.split("_vs_")
        for col, (task, tname) in enumerate(zip(tasks_all, tnames)):
            ax    = axes[row, col]
            comp  = compare[pair_key][task]
            diff_boot = comp["diff_boot"]
            diff_obs  = comp["diff"]
            ci_lo, ci_hi = comp["ci_lo"], comp["ci_hi"]
            p = comp["p_value"]

            color = "#2ECC71" if diff_obs > 0 else "#E74C3C"
            ax.hist(diff_boot, bins=60, color=color, alpha=0.60,
                    edgecolor="none", density=True)
            ax.axvline(0,        color="black", lw=1.2, ls="--", alpha=0.5)
            ax.axvline(diff_obs, color=color,  lw=2.0)
            ax.axvline(ci_lo, color=color, lw=1.0, ls=":", alpha=0.8)
            ax.axvline(ci_hi, color=color, lw=1.0, ls=":", alpha=0.8)

            title_txt = tname if row == 0 else ""
            ax.set_title(title_txt, fontsize=9)
            stars = _sig_stars(p)
            ax.set_xlabel(f"Δ={diff_obs:+.1f}  {stars}", fontsize=8,
                          color="firebrick" if p < CI_ALPHA else "black")
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(f"{label_b}\nvs {label_a}", fontsize=8)
            ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Bootstrap distributions of score difference (Δ = row_top − row_bottom)\n"
        "Green = positive Δ, red = negative Δ; dashed = zero; dotted = 95 % CI",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_heatmap_pvalues(compare: dict, save_path: Path) -> None:
    """Heatmap of p-values for all pairwise comparisons across tasks."""
    pairs     = list(compare.keys())
    tasks_all = TASKS + ["aggregate"]
    tnames    = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]

    # Build matrix: rows = pairs, cols = tasks
    p_matrix   = np.zeros((len(pairs), len(tasks_all)))
    diff_matrix = np.zeros_like(p_matrix)

    for i, pk in enumerate(pairs):
        for j, task in enumerate(tasks_all):
            p_matrix[i, j]    = compare[pk][task]["p_value"]
            diff_matrix[i, j] = compare[pk][task]["diff"]

    fig, ax = plt.subplots(figsize=(10, 3 + 0.8 * len(pairs)))

    # Color by significance level
    cmap = plt.cm.RdYlGn_r
    norm = mcolors.BoundaryNorm([0, 0.001, 0.01, 0.05, 0.1, 1.0], cmap.N)
    im   = ax.imshow(p_matrix, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(tasks_all)))
    ax.set_xticklabels(tnames, fontsize=10)
    ax.set_yticks(range(len(pairs)))
    pair_labels = [pk.replace("_vs_", " vs ") for pk in pairs]
    ax.set_yticklabels(pair_labels, fontsize=10)

    # Annotate cells with p and Δ
    for i in range(len(pairs)):
        for j in range(len(tasks_all)):
            p    = p_matrix[i, j]
            diff = diff_matrix[i, j]
            text = f"p={p:.3f}\nΔ={diff:+.1f}"
            color = "white" if p < 0.01 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("p-value", fontsize=9)
    cbar.set_ticks([0.001, 0.01, 0.05, 0.1, 0.5, 1.0])

    ax.set_title(
        "Pairwise p-values (two-sided proportion bootstrap)\n"
        "Green = significant (p < 0.05)",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── Save JSON results ─────────────────────────────────────────────────────────────

def save_ci_results(results: dict, path: Path) -> None:
    out = {}
    for model, tasks in results.items():
        out[MODEL_DISPLAY[model]] = {}
        for task, r in tasks.items():
            tname = TASK_DISPLAY.get(task, task)
            out[MODEL_DISPLAY[model]][tname] = {
                "observed": r["observed"],
                "ci_lo":    r["ci_lo"],
                "ci_hi":    r["ci_hi"],
                "ci_width": r["ci_hi"] - r["ci_lo"],
                "n_iterations": len(r["raw"]),
                "n_bootstrap":  N_BOOTSTRAP,
            }
    path.write_text(json.dumps(out, indent=2))
    print(f"  Saved: {path.name}")


def save_pairwise_results(compare: dict, path: Path) -> None:
    out = {}
    for pair_key, tasks in compare.items():
        out[pair_key] = {}
        for task, c in tasks.items():
            tname = TASK_DISPLAY.get(task, task)
            out[pair_key][tname] = {
                "diff":        c["diff"],
                "ci_lo":       c["ci_lo"],
                "ci_hi":       c["ci_hi"],
                "p_value":     c["p_value"],
                "significant": c["significant"],
                "stars":       _sig_stars(c["p_value"]),
            }
    path.write_text(json.dumps(out, indent=2))
    print(f"  Saved: {path.name}")


# ── Summary table ─────────────────────────────────────────────────────────────────

def print_summary(results: dict, compare: dict) -> None:
    tasks_all = TASKS + ["aggregate"]
    models    = list(results.keys())

    print("\n" + "=" * 90)
    header = f"{'Task':<16}" + "".join(
        f"  {MODEL_DISPLAY[m]:>22}" for m in models
    )
    print(header)
    print("-" * 90)

    for task in tasks_all:
        tname = TASK_DISPLAY.get(task, "AGGREGATE").upper() if task == "aggregate" \
                else TASK_DISPLAY[task]
        row = f"{tname:<16}"
        for m in models:
            r = results[m][task]
            row += f"  {r['observed']:>6.2f} [{r['ci_lo']:>5.1f},{r['ci_hi']:>5.1f}]"
        print(row)

    print("=" * 90)
    print("\nPairwise comparisons (Δ = row model − reference, * p<0.05):")
    print("-" * 90)

    for pair_key, tasks in compare.items():
        label_b, label_a = pair_key.split("_vs_")
        print(f"\n  {label_b} vs {label_a}:")
        for task in tasks_all:
            tname = TASK_DISPLAY.get(task, "Aggregate")
            c     = tasks[task]
            stars = "*" if c["significant"] else " "
            print(
                f"    {tname:<16}  Δ={c['diff']:>+6.2f}  "
                f"95%CI=[{c['ci_lo']:>+6.2f},{c['ci_hi']:>+6.2f}]  "
                f"p={c['p_value']:.4f}{stars}"
            )

    print()


# ── Main ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)

    print("Loading data …")
    data = load_data()
    print(f"  Models:  {list(data['models'].keys())}")
    print(f"  Tasks:   {TASKS}")
    print(f"  K (iterations per task): 20")

    print("\nRunning bootstrap (N={:,}) …".format(N_BOOTSTRAP))
    results = run_bootstrap(data)

    print("Running pairwise comparisons …")
    compare = run_pairwise(results)

    print("\nSaving JSON outputs …")
    save_ci_results(results,   HERE / "bootstrap_ci_results.json")
    save_pairwise_results(compare, HERE / "pairwise_comparison.json")

    print("\nGenerating plots …")
    plot_distributions_per_task(
        results, compare,
        save_path=PLOTS_DIR / "distributions_per_task.png",
    )
    plot_aggregate_distribution(
        results,
        save_path=PLOTS_DIR / "aggregate_distribution.png",
    )
    plot_ci_summary(
        results, compare,
        save_path=PLOTS_DIR / "ci_summary.png",
    )
    plot_pairwise_differences(
        compare,
        save_path=PLOTS_DIR / "pairwise_differences.png",
    )
    plot_heatmap_pvalues(
        compare,
        save_path=PLOTS_DIR / "heatmap_pvalues.png",
    )

    print_summary(results, compare)
    print(f"All outputs → {HERE}")


if __name__ == "__main__":
    main()
