
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── paths ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

BASELINE_FILE = DATA_DIR / "bootstrap_raw_scores_k20_qwen3_baseline.json"
SFT_LORA_DPO  = DATA_DIR / "bootstrap_raw_scores_k20_lora_sft_dpo.json"
GRPO_FILE     = DATA_DIR / "bootstrap_raw_scores_k20_grpo_checkpoints.json"
SP100_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_sp100.json"

TASKS = ["SweRec", "ScaLA-SV", "SUC3", "ScandiQA-SV", "MMLU-SV", "HellaSwag-SV"]
TASK_KEYS_BASELINE = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]
TASK_KEYS_LOWER    = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]
N_BOOT = 10_000
RNG = np.random.default_rng(42)

# ── bootstrap helpers ─────────────────────────────────────────────────────────
def bootstrap_mean(scores, n=N_BOOT):
    scores = np.array(scores)
    k = len(scores)
    resamples = RNG.choice(scores, size=(n, k), replace=True)
    return resamples.mean(axis=1)

def ci95(dist):
    return float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))

def pairwise(dist_a, dist_b):
    diff = dist_a - dist_b
    p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
    lo, hi = ci95(diff)
    return float(diff.mean()), lo, hi, float(p)

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def main():
    # ── load baseline ─────────────────────────────────────────────────────────────
    with open(BASELINE_FILE) as f:
        raw_base = json.load(f)

    base_data = raw_base["models"]["baseline"]
    baseline_scores = {}
    for key, task in zip(TASK_KEYS_BASELINE, TASKS):
        baseline_scores[task] = base_data["datasets"][key]["raw_scores_0_100"]
    baseline_scores["Aggregate"] = base_data["aggregate_raw"]

    # ── load SFT / LoRA / DPO ────────────────────────────────────────────────────
    with open(SFT_LORA_DPO) as f:
        raw_sld = json.load(f)

    def extract_model(raw, model_key):
        """Works for both SFT/LoRA/DPO and GRPO JSON files (same nested structure)."""
        m = raw["models"][model_key]
        out = {}
        for key, task in zip(TASK_KEYS_LOWER, TASKS):
            out[task] = m["datasets"][key]["raw_scores_0_100"]
        out["Aggregate"] = m["aggregate_raw"]
        return out

    sft_scores  = extract_model(raw_sld, "sft")
    lora_scores = extract_model(raw_sld, "lora-sft")
    dpo_scores  = extract_model(raw_sld, "dpo")

    # ── load GRPO models ──────────────────────────────────────────────────────────
    with open(GRPO_FILE) as f:
        raw_grpo = json.load(f)
    with open(SP100_FILE) as f:
        raw_sp100 = json.load(f)

    sp100_scores = extract_model(raw_sp100, "sp-100")
    sp400_scores = extract_model(raw_grpo,  "sp-400")
    ev100_scores = extract_model(raw_grpo,  "ev-100")
    ev300_scores = extract_model(raw_grpo,  "ev-300")

    ALL_MODELS = {
        "Baseline": baseline_scores,
        "SFT":      sft_scores,
        "LoRA-SFT": lora_scores,
        "DPO":      dpo_scores,
        "sp-GRPO-100": sp100_scores,
        "sp-GRPO-400": sp400_scores,
        "ev-GRPO-100": ev100_scores,
        "ev-GRPO-300": ev300_scores,
    }

    # ── bootstrap distributions for all models ────────────────────────────────────
    print("Running bootstrap (N=10,000) for all models...")
    boot_dists = {}
    ci_results = {}

    for model, scores in ALL_MODELS.items():
        boot_dists[model] = {}
        ci_results[model] = {}
        for task in TASKS + ["Aggregate"]:
            dist = bootstrap_mean(scores[task])
            lo, hi = ci95(dist)
            obs = float(np.mean(scores[task]))
            boot_dists[model][task] = dist
            ci_results[model][task] = {
                "observed": obs,
                "ci_lo": lo,
                "ci_hi": hi,
                "ci_width": hi - lo,
                "k_iterations": len(scores[task]),
                "n_bootstrap": N_BOOT,
                "method": "non-parametric percentile (K=20)"
            }

    # ── pairwise comparisons: Baseline vs all others ─────────────────────────────
    print("Computing pairwise comparisons (Baseline vs all)...")
    pairwise_vs_baseline = {}
    compare_models = ["SFT", "LoRA-SFT", "DPO", "sp-GRPO-100", "sp-GRPO-400", "ev-GRPO-100", "ev-GRPO-300"]

    for other in compare_models:
        key = f"Baseline_vs_{other}"
        pairwise_vs_baseline[key] = {}
        for task in TASKS + ["Aggregate"]:
            diff_mean, lo, hi, p = pairwise(
                boot_dists["Baseline"][task],
                boot_dists[other][task]
            )
            pairwise_vs_baseline[key][task] = {
                "diff": diff_mean, "ci_lo": lo, "ci_hi": hi,
                "p_value": p, "significant": p < 0.05, "stars": stars(p)
            }

    # ── save CIs ──────────────────────────────────────────────────────────────────
    ci_out = {m: {t: ci_results[m][t] for t in TASKS + ["Aggregate"]} for m in ALL_MODELS}
    with open(HERE / "bootstrap_ci_all_models.json", "w") as f:
        json.dump(ci_out, f, indent=2)

    with open(HERE / "pairwise_baseline_vs_all.json", "w") as f:
        json.dump(pairwise_vs_baseline, f, indent=2)

    print("  Saved bootstrap_ci_all_models.json")
    print("  Saved pairwise_baseline_vs_all.json")

    # ── print summary table ───────────────────────────────────────────────────────
    print("\n=== AGGREGATE BOOTSTRAP RESULTS (95% CI) ===")
    print(f"{'Model':<16} {'Mean':>7} {'CI_lo':>7} {'CI_hi':>7}")
    print("-" * 42)
    for model in ALL_MODELS:
        r = ci_results[model]["Aggregate"]
        print(f"{model:<16} {r['observed']:>7.2f} {r['ci_lo']:>7.2f} {r['ci_hi']:>7.2f}")

    print("\n=== PAIRWISE: Baseline vs others (Aggregate) ===")
    print(f"{'Comparison':<28} {'Δ':>7} {'CI_lo':>7} {'CI_hi':>7} {'p':>7} {'sig':>5}")
    print("-" * 62)
    for other in compare_models:
        key = f"Baseline_vs_{other}"
        r = pairwise_vs_baseline[key]["Aggregate"]
        print(f"{'Baseline vs ' + other:<28} {r['diff']:>7.2f} {r['ci_lo']:>7.2f} {r['ci_hi']:>7.2f} {r['p_value']:>7.4f} {r['stars']:>5}")

    # ── PLOT 1: Aggregate CI forest plot (all models) ─────────────────────────────
    MODEL_ORDER = ["SFT", "LoRA-SFT", "DPO", "Baseline", "sp-GRPO-100", "sp-GRPO-400", "ev-GRPO-100", "ev-GRPO-300"]
    COLORS = {
        "Baseline":    "#2C3E50",
        "SFT":         "#E74C3C",
        "LoRA-SFT":    "#E67E22",
        "DPO":         "#8E44AD",
        "sp-GRPO-100": "#27AE60",
        "sp-GRPO-400": "#1ABC9C",
        "ev-GRPO-100": "#2980B9",
        "ev-GRPO-300": "#3498DB",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = range(len(MODEL_ORDER))

    for i, model in enumerate(MODEL_ORDER):
        r = ci_results[model]["Aggregate"]
        obs, lo, hi = r["observed"], r["ci_lo"], r["ci_hi"]
        color = COLORS[model]
        lw = 2.5 if model == "Baseline" else 1.5
        ms = 9 if model == "Baseline" else 7
        ax.plot([lo, hi], [i, i], color=color, lw=lw, solid_capstyle="round")
        ax.plot(obs, i, "o", color=color, ms=ms, zorder=5)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(MODEL_ORDER, fontsize=11)
    ax.set_xlabel("EuroEval Swedish Aggregate Score", fontsize=11)
    ax.set_title("Aggregate Score: 95% Bootstrap CI (K=20 iterations)", fontsize=12, fontweight="bold")
    ax.axvline(ci_results["Baseline"]["Aggregate"]["observed"], color="#2C3E50", lw=1, ls="--", alpha=0.5, label="Baseline mean")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "forest_plot_aggregate.png", dpi=150)
    plt.close()
    print("\nSaved forest_plot_aggregate.png")

    # ── PLOT 2: Pairwise difference (Baseline − other) with CI ───────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    compare_labels = compare_models
    y_pos = range(len(compare_labels))

    for i, other in enumerate(compare_labels):
        key = f"Baseline_vs_{other}"
        r = pairwise_vs_baseline[key]["Aggregate"]
        diff, lo, hi, p = r["diff"], r["ci_lo"], r["ci_hi"], r["p_value"]
        color = "#27AE60" if diff > 0 else "#E74C3C"
        sig = r["stars"]
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(diff, i, "D", color=color, ms=7, zorder=5)
        ax.text(max(hi, 0) + 0.05, i, f"{sig}", va="center", fontsize=9, color=color)

    ax.axvline(0, color="black", lw=1, ls="--", alpha=0.7)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([f"Baseline − {m}" for m in compare_labels], fontsize=10)
    ax.set_xlabel("Aggregate Difference (Baseline − Other)", fontsize=11)
    ax.set_title("Baseline vs All Models: Pairwise Differences (95% CI)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "pairwise_baseline_vs_all.png", dpi=150)
    plt.close()
    print("Saved pairwise_baseline_vs_all.png")

    # ── PLOT 3: Per-task CIs for Baseline vs DPO vs sp-GRPO-100 ─────────────────
    focus_models = ["Baseline", "DPO", "sp-GRPO-100", "ev-GRPO-300"]
    focus_colors = [COLORS[m] for m in focus_models]
    n_tasks = len(TASKS)
    x = np.arange(n_tasks)
    width = 0.2

    fig, ax = plt.subplots(figsize=(13, 5))
    for j, (model, color) in enumerate(zip(focus_models, focus_colors)):
        means = [ci_results[model][t]["observed"] for t in TASKS]
        errs_lo = [ci_results[model][t]["observed"] - ci_results[model][t]["ci_lo"] for t in TASKS]
        errs_hi = [ci_results[model][t]["ci_hi"] - ci_results[model][t]["observed"] for t in TASKS]
        offset = (j - 1.5) * width
        ax.bar(x + offset, means, width, color=color, alpha=0.8, label=model)
        ax.errorbar(x + offset, means, yerr=[errs_lo, errs_hi], fmt="none", color="black", capsize=3, lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(TASKS, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Per-Task Scores: Baseline vs DPO vs sp-GRPO-100 vs ev-GRPO-300 (95% CI)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "per_task_baseline_vs_grpo.png", dpi=150)
    plt.close()
    print("Saved per_task_baseline_vs_grpo.png")

    # ── PLOT 4: Per-task pairwise (Baseline − sp-GRPO-100) ───────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    task_list = TASKS + ["Aggregate"]

    for i, task in enumerate(task_list):
        ax = axes[i]
        for j, other in enumerate(compare_models):
            key = f"Baseline_vs_{other}"
            r = pairwise_vs_baseline[key][task]
            diff, lo, hi = r["diff"], r["ci_lo"], r["ci_hi"]
            color = "#27AE60" if diff >= 0 else "#E74C3C"
            ax.plot([lo, hi], [j, j], color=color, lw=2, solid_capstyle="round")
            ax.plot(diff, j, "o", color=color, ms=6, zorder=5)
            ax.text(max(abs(lo), abs(hi)) * 1.05 + max(hi, 0.1), j,
                    r["stars"], va="center", fontsize=7, color=color)
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_yticks(range(len(compare_models)))
        ax.set_yticklabels([m.replace("sp-GRPO-", "sp-").replace("ev-GRPO-", "ev-") for m in compare_models], fontsize=7)
        ax.set_title(task, fontsize=9, fontweight="bold")
        ax.grid(axis="x", alpha=0.2)

    axes[-1].set_visible(False)
    fig.suptitle("Baseline − Other (per task, 95% CI)\nPositive = Baseline better", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "per_task_pairwise_all.png", dpi=150)
    plt.close()
    print("Saved per_task_pairwise_all.png")

    # ── PLOT 5: Bootstrap distributions (aggregate, all models) ──────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    for model in MODEL_ORDER:
        dist = boot_dists[model]["Aggregate"]
        lw = 2.5 if model == "Baseline" else 1.2
        ls = "-" if model == "Baseline" else "--"
        ax.hist(dist, bins=60, alpha=0.25, color=COLORS[model], density=True)
        # KDE-like smoothing via histogram
        counts, edges = np.histogram(dist, bins=80, density=True)
        centres = (edges[:-1] + edges[1:]) / 2
        ax.plot(centres, counts, color=COLORS[model], lw=lw, ls=ls, label=model)

    ax.set_xlabel("Bootstrap Aggregate Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Bootstrap Distributions: Aggregate Score (all models)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "aggregate_bootstrap_distributions.png", dpi=150)
    plt.close()
    print("Saved aggregate_bootstrap_distributions.png")

    print("\nDone. All results saved to:", HERE)


if __name__ == "__main__":
    main()
