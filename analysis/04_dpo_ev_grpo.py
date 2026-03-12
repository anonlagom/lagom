
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

JSONL_FILE    = DATA_DIR / "iter-100.jsonl"
BASELINE_FILE = DATA_DIR / "bootstrap_raw_scores_k20_qwen3_baseline.json"
SFT_LORA_DPO  = DATA_DIR / "bootstrap_raw_scores_k20_lora_sft_dpo.json"
GRPO_FILE     = DATA_DIR / "bootstrap_raw_scores_k20_grpo_checkpoints.json"
SP100_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_sp100.json"

TASKS          = ["SweRec", "ScaLA-SV", "SUC3", "ScandiQA-SV", "MMLU-SV", "HellaSwag-SV"]
TASK_KEYS_LOW  = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]
# primary metric key per dataset in the raw list
METRIC_KEY = {
    "swerec":      "mcc",
    "scala-sv":    "mcc",
    "suc3":        "micro_f1_no_misc",
    "scandiqa-sv": "f1",
    "mmlu-sv":     "mcc",
    "hellaswag-sv": "mcc",
}
# whether raw values are in [0,1] (needs ×100) or already percentage
SCALE = {
    "swerec": 100, "scala-sv": 100, "suc3": 100,
    "scandiqa-sv": 1,   # already 0-100
    "mmlu-sv": 100, "hellaswag-sv": 100,
}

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
    # ── parse DPO-ev-GRPO JSONL ───────────────────────────────────────────────────
    print("Parsing DPO-ev-GRPO iter-100 JSONL...")
    dpo_evgrpo_scores = {}
    for line in JSONL_FILE.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ds   = rec["dataset"]
        key  = METRIC_KEY[ds]
        scale = SCALE[ds]
        raw  = [entry[key] * scale for entry in rec["results"]["raw"]]
        dpo_evgrpo_scores[TASKS[TASK_KEYS_LOW.index(ds)]] = raw

    # compute per-iteration aggregate (mean of 6 tasks per iteration)
    k = len(next(iter(dpo_evgrpo_scores.values())))
    agg_raw = []
    for i in range(k):
        agg_raw.append(np.mean([dpo_evgrpo_scores[t][i] for t in TASKS]))
    dpo_evgrpo_scores["Aggregate"] = agg_raw

    print(f"  K={k} iterations loaded")
    print(f"  Aggregate mean: {np.mean(agg_raw):.2f}")

    # ── load other models ─────────────────────────────────────────────────────────
    def extract_model(raw, model_key):
        m = raw["models"][model_key]
        out = {}
        for key, task in zip(TASK_KEYS_LOW, TASKS):
            out[task] = m["datasets"][key]["raw_scores_0_100"]
        out["Aggregate"] = m["aggregate_raw"]
        return out

    with open(BASELINE_FILE) as f: raw_base = json.load(f)
    with open(SFT_LORA_DPO)  as f: raw_sld  = json.load(f)
    with open(GRPO_FILE)      as f: raw_grpo = json.load(f)
    with open(SP100_FILE)     as f: raw_sp100 = json.load(f)

    base_data = raw_base["models"]["baseline"]
    baseline_scores = {}
    for key, task in zip(TASK_KEYS_LOW, TASKS):
        baseline_scores[task] = base_data["datasets"][key]["raw_scores_0_100"]
    baseline_scores["Aggregate"] = base_data["aggregate_raw"]

    ALL_MODELS = {
        "Baseline":        baseline_scores,
        "SFT":             extract_model(raw_sld,  "sft"),
        "LoRA-SFT":        extract_model(raw_sld,  "lora-sft"),
        "DPO":             extract_model(raw_sld,  "dpo"),
        "sp-GRPO-100":     extract_model(raw_sp100, "sp-100"),
        "sp-GRPO-400":     extract_model(raw_grpo,  "sp-400"),
        "ev-GRPO-100":     extract_model(raw_grpo,  "ev-100"),
        "ev-GRPO-300":     extract_model(raw_grpo,  "ev-300"),
        "DPO-evGRPO-100":  dpo_evgrpo_scores,
    }

    # ── bootstrap all models ──────────────────────────────────────────────────────
    print("Running bootstrap (N=10,000)...")
    boot_dists = {}
    ci_results = {}
    for model, scores in ALL_MODELS.items():
        boot_dists[model] = {}
        ci_results[model] = {}
        for task in TASKS + ["Aggregate"]:
            dist = bootstrap_mean(scores[task])
            lo, hi = ci95(dist)
            obs = float(np.mean(scores[task]))
            k_val = len(scores[task])
            boot_dists[model][task] = dist
            ci_results[model][task] = {
                "observed": obs, "ci_lo": lo, "ci_hi": hi,
                "ci_width": hi - lo, "k_iterations": k_val,
                "n_bootstrap": N_BOOT,
                "method": f"non-parametric percentile (K={k_val})"
            }

    # ── pairwise: DPO-evGRPO-100 vs all others ───────────────────────────────────
    compare_models = ["Baseline", "SFT", "LoRA-SFT", "DPO", "sp-GRPO-100",
                      "sp-GRPO-400", "ev-GRPO-100", "ev-GRPO-300"]
    pairwise_results = {}
    for other in compare_models:
        key = f"DPO-evGRPO-100_vs_{other}"
        pairwise_results[key] = {}
        for task in TASKS + ["Aggregate"]:
            diff_mean, lo, hi, p = pairwise(
                boot_dists["DPO-evGRPO-100"][task],
                boot_dists[other][task]
            )
            pairwise_results[key][task] = {
                "diff": diff_mean, "ci_lo": lo, "ci_hi": hi,
                "p_value": p, "significant": p < 0.05, "stars": stars(p)
            }

    # ── save JSON outputs ─────────────────────────────────────────────────────────
    with open(HERE / "bootstrap_ci_all_models.json", "w") as f:
        json.dump({m: {t: ci_results[m][t] for t in TASKS + ["Aggregate"]} for m in ALL_MODELS}, f, indent=2)
    with open(HERE / "pairwise_dpo_evgrpo_vs_all.json", "w") as f:
        json.dump(pairwise_results, f, indent=2)
    print("  Saved bootstrap_ci_all_models.json")
    print("  Saved pairwise_dpo_evgrpo_vs_all.json")

    # ── print summary ─────────────────────────────────────────────────────────────
    print("\n=== AGGREGATE BOOTSTRAP RESULTS (95% CI) ===")
    print(f"{'Model':<20} {'K':>3} {'Mean':>7} {'CI_lo':>7} {'CI_hi':>7}")
    print("-" * 50)
    for model in ALL_MODELS:
        r = ci_results[model]["Aggregate"]
        print(f"{model:<20} {r['k_iterations']:>3} {r['observed']:>7.2f} {r['ci_lo']:>7.2f} {r['ci_hi']:>7.2f}")

    print("\n=== PAIRWISE: DPO-evGRPO-100 vs others (Aggregate) ===")
    print(f"{'Comparison':<34} {'Δ':>7} {'CI_lo':>7} {'CI_hi':>7} {'p':>7} {'sig':>5}")
    print("-" * 68)
    for other in compare_models:
        key = f"DPO-evGRPO-100_vs_{other}"
        r = pairwise_results[key]["Aggregate"]
        print(f"{'DPO-evGRPO-100 vs ' + other:<34} {r['diff']:>7.2f} {r['ci_lo']:>7.2f} {r['ci_hi']:>7.2f} {r['p_value']:>7.4f} {r['stars']:>5}")

    # ── colour map ────────────────────────────────────────────────────────────────
    COLORS = {
        "Baseline":       "#2C3E50",
        "SFT":            "#E74C3C",
        "LoRA-SFT":       "#E67E22",
        "DPO":            "#8E44AD",
        "sp-GRPO-100":    "#27AE60",
        "sp-GRPO-400":    "#1ABC9C",
        "ev-GRPO-100":    "#2980B9",
        "ev-GRPO-300":    "#3498DB",
        "DPO-evGRPO-100": "#C0392B",   # bold red — the new model
    }

    MODEL_ORDER = [
        "SFT", "LoRA-SFT", "DPO", "Baseline",
        "sp-GRPO-100", "sp-GRPO-400",
        "ev-GRPO-100", "ev-GRPO-300",
        "DPO-evGRPO-100",
    ]

    # ── PLOT 1: Forest plot (aggregate, all models) ───────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, model in enumerate(MODEL_ORDER):
        r = ci_results[model]["Aggregate"]
        obs, lo, hi = r["observed"], r["ci_lo"], r["ci_hi"]
        lw = 3 if model == "DPO-evGRPO-100" else (2 if model == "Baseline" else 1.5)
        ms = 10 if model == "DPO-evGRPO-100" else (9 if model == "Baseline" else 7)
        marker = "D" if model == "DPO-evGRPO-100" else "o"
        ax.plot([lo, hi], [i, i], color=COLORS[model], lw=lw, solid_capstyle="round")
        ax.plot(obs, i, marker, color=COLORS[model], ms=ms, zorder=5)
        # annotate K if K=10
        if r["k_iterations"] == 10:
            ax.text(hi + 0.08, i, "K=10", va="center", fontsize=7, color=COLORS[model])

    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=10)
    ax.set_xlabel("EuroEval Swedish Aggregate Score", fontsize=11)
    ax.set_title("Aggregate Score: 95% Bootstrap CI\n(◆ = DPO-evGRPO-100, K=10; others K=20)", fontsize=11, fontweight="bold")
    ax.axvline(ci_results["Baseline"]["Aggregate"]["observed"], color="#2C3E50",
               lw=1, ls="--", alpha=0.5, label="Baseline mean")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "forest_plot_aggregate.png", dpi=150)
    plt.close()
    print("\nSaved forest_plot_aggregate.png")

    # ── PLOT 2: Pairwise difference (DPO-evGRPO-100 − other) ─────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, other in enumerate(compare_models):
        key = f"DPO-evGRPO-100_vs_{other}"
        r = pairwise_results[key]["Aggregate"]
        diff, lo, hi = r["diff"], r["ci_lo"], r["ci_hi"]
        color = "#27AE60" if diff > 0 else "#E74C3C"
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(diff, i, "D", color=color, ms=7, zorder=5)
        ax.text(max(hi, 0) + 0.05, i, r["stars"], va="center", fontsize=9, color=color)

    ax.axvline(0, color="black", lw=1, ls="--", alpha=0.7)
    ax.set_yticks(range(len(compare_models)))
    ax.set_yticklabels([f"DPO-evGRPO-100 − {m}" for m in compare_models], fontsize=9)
    ax.set_xlabel("Aggregate Difference (DPO-evGRPO-100 − Other)", fontsize=11)
    ax.set_title("DPO-evGRPO-100 vs All Models: Pairwise Differences (95% CI)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "pairwise_dpo_evgrpo_vs_all.png", dpi=150)
    plt.close()
    print("Saved pairwise_dpo_evgrpo_vs_all.png")

    # ── PLOT 3: Per-task bars — focus models ─────────────────────────────────────
    focus_models  = ["Baseline", "DPO", "sp-GRPO-100", "ev-GRPO-300", "DPO-evGRPO-100"]
    focus_colors  = [COLORS[m] for m in focus_models]
    n_tasks = len(TASKS)
    x = np.arange(n_tasks)
    width = 0.16

    fig, ax = plt.subplots(figsize=(14, 5))
    for j, (model, color) in enumerate(zip(focus_models, focus_colors)):
        means   = [ci_results[model][t]["observed"] for t in TASKS]
        errs_lo = [ci_results[model][t]["observed"] - ci_results[model][t]["ci_lo"] for t in TASKS]
        errs_hi = [ci_results[model][t]["ci_hi"] - ci_results[model][t]["observed"] for t in TASKS]
        offset  = (j - 2) * width
        lbl = f"{model} (K=10)" if ci_results[model]["Aggregate"]["k_iterations"] == 10 else model
        ax.bar(x + offset, means, width, color=color, alpha=0.82, label=lbl)
        ax.errorbar(x + offset, means, yerr=[errs_lo, errs_hi],
                    fmt="none", color="black", capsize=3, lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(TASKS, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Per-Task Scores: Baseline / DPO / sp-GRPO-100 / ev-GRPO-300 / DPO-evGRPO-100 (95% CI)",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "per_task_baseline_vs_grpo.png", dpi=150)
    plt.close()
    print("Saved per_task_baseline_vs_grpo.png")

    # ── PLOT 4: Per-task pairwise (all tasks × all comparisons) ──────────────────
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    task_list = TASKS + ["Aggregate"]

    for i, task in enumerate(task_list):
        ax = axes[i]
        for j, other in enumerate(compare_models):
            key = f"DPO-evGRPO-100_vs_{other}"
            r = pairwise_results[key][task]
            diff, lo, hi = r["diff"], r["ci_lo"], r["ci_hi"]
            color = "#27AE60" if diff >= 0 else "#E74C3C"
            ax.plot([lo, hi], [j, j], color=color, lw=2, solid_capstyle="round")
            ax.plot(diff, j, "o", color=color, ms=6, zorder=5)
            spread = max(abs(lo), abs(hi), 0.5)
            ax.text(spread * 1.05 + max(hi, 0.1), j,
                    r["stars"], va="center", fontsize=7, color=color)
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_yticks(range(len(compare_models)))
        ax.set_yticklabels([m.replace("sp-GRPO-", "sp-").replace("ev-GRPO-", "ev-") for m in compare_models], fontsize=7)
        ax.set_title(task, fontsize=9, fontweight="bold")
        ax.grid(axis="x", alpha=0.2)

    axes[-1].set_visible(False)
    fig.suptitle("DPO-evGRPO-100 − Other (per task, 95% CI)\nPositive = DPO-evGRPO-100 better",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "per_task_pairwise_all.png", dpi=150)
    plt.close()
    print("Saved per_task_pairwise_all.png")

    # ── PLOT 5: Bootstrap distribution overlays (aggregate) ───────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    for model in MODEL_ORDER:
        dist = boot_dists[model]["Aggregate"]
        lw   = 2.8 if model == "DPO-evGRPO-100" else (2 if model == "Baseline" else 1.2)
        ls   = "-"  if model in ("DPO-evGRPO-100", "Baseline") else "--"
        counts, edges = np.histogram(dist, bins=80, density=True)
        centres = (edges[:-1] + edges[1:]) / 2
        ax.hist(dist, bins=60, alpha=0.15, color=COLORS[model], density=True)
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

    print("\nAll done. Results in:", HERE)


if __name__ == "__main__":
    main()
