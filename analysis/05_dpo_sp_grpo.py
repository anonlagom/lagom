
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

DPOSP_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_dpo_sp_grpo_checkpoints.json"
DPOSP400_FILE = DATA_DIR / "bootstrap_raw_scores_k20_dpo_sp_grpo_iter400.json"
DPOEV_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_dpo_ev_grpo.json"
BASELINE_FILE = DATA_DIR / "bootstrap_raw_scores_k20_qwen3_baseline.json"
SFT_LORA_DPO  = DATA_DIR / "bootstrap_raw_scores_k20_lora_sft_dpo.json"
GRPO_FILE     = DATA_DIR / "bootstrap_raw_scores_k20_grpo_checkpoints.json"
SP100_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_sp100.json"

TASKS         = ["SweRec", "ScaLA-SV", "SUC3", "ScandiQA-SV", "MMLU-SV", "HellaSwag-SV"]
TASK_KEYS_LOW = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]
DPOSP_ITERS   = ["iter_100", "iter_200", "iter_300", "iter_400"]
DPOEV_ITERS   = ["iter_100", "iter_200", "iter_300", "iter_400"]
COMPARE_ORDER = ["Baseline", "DPO", "sp-GRPO-100", "sp-GRPO-400", "ev-GRPO-100", "ev-GRPO-300"]
N_BOOT        = 10_000
RNG           = np.random.default_rng(42)

# ── helpers ───────────────────────────────────────────────────────────────────
def bootstrap_mean(scores):
    scores = np.array(scores)
    idx = RNG.integers(0, len(scores), size=(N_BOOT, len(scores)))
    return scores[idx].mean(axis=1)

def ci95(dist):
    return float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))

def pairwise_p(dist_a, dist_b):
    diff = dist_a - dist_b
    return float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def extract_model(raw, model_key):
    m = raw["models"][model_key]
    out = {task: m["datasets"][k]["raw_scores_0_100"]
           for k, task in zip(TASK_KEYS_LOW, TASKS)}
    out["Aggregate"] = m["aggregate_raw"]
    return out

def run_bootstrap(scores_dict):
    results = {}
    for name, scores in scores_dict.items():
        results[name] = {}
        for task in TASKS + ["Aggregate"]:
            dist = bootstrap_mean(scores[task])
            lo, hi = ci95(dist)
            results[name][task] = {
                "dist":     dist,
                "observed": float(np.mean(scores[task])),
                "ci_lo":    lo,
                "ci_hi":    hi,
                "k":        len(scores[task]),
            }
    return results


def main():
    # ── load data ─────────────────────────────────────────────────────────────────
    print("Loading data...")
    with open(DPOSP_FILE)    as f: raw_dposp  = json.load(f)
    with open(DPOSP400_FILE) as f: raw_dposp400 = json.load(f)
    with open(DPOEV_FILE)    as f: raw_dpoev  = json.load(f)
    with open(BASELINE_FILE) as f: raw_base   = json.load(f)
    with open(SFT_LORA_DPO)  as f: raw_sld    = json.load(f)
    with open(GRPO_FILE)     as f: raw_grpo   = json.load(f)
    with open(SP100_FILE)    as f: raw_sp100  = json.load(f)

    # DPO-sp-GRPO iterations (100, 200, 300, 400)
    dposp_models = {itr: extract_model(raw_dposp, itr)
                    for itr in ["iter_100", "iter_200", "iter_300"]}
    dposp_models["iter_400"] = extract_model(raw_dposp400, "iter_400")

    # DPO-evGRPO iterations (100, 200, 300, 400)
    dpoev_models = {itr: extract_model(raw_dpoev, itr)
                    for itr in ["iter_100", "iter_200", "iter_300", "iter_400"]}

    # Baseline
    base_data = raw_base["models"]["baseline"]
    baseline_scores = {task: base_data["datasets"][k]["raw_scores_0_100"]
                       for k, task in zip(TASK_KEYS_LOW, TASKS)}
    baseline_scores["Aggregate"] = base_data["aggregate_raw"]

    # Comparison models
    comparison_scores = {
        "Baseline":    baseline_scores,
        "DPO":         extract_model(raw_sld,  "dpo"),
        "sp-GRPO-100": extract_model(raw_sp100, "sp-100"),
        "sp-GRPO-400": extract_model(raw_grpo,  "sp-400"),
        "ev-GRPO-100": extract_model(raw_grpo,  "ev-100"),
        "ev-GRPO-300": extract_model(raw_grpo,  "ev-300"),
    }

    # ── bootstrap ─────────────────────────────────────────────────────────────────
    print("Running bootstrap (N=10,000)...")
    dposp_ci   = run_bootstrap(dposp_models)
    dpoev_ci   = run_bootstrap(dpoev_models)
    compare_ci = run_bootstrap(comparison_scores)

    # ── print summary ─────────────────────────────────────────────────────────────
    print("\n=== DPO-sp-GRPO ITERATIONS (Aggregate, 95% CI) ===")
    for itr in DPOSP_ITERS:
        r = dposp_ci[itr]["Aggregate"]
        print(f"  DPO-sp-GRPO-{itr[-3:]}: {r['observed']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]  (K={r['k']})")

    print("\n=== DPO-evGRPO ITERATIONS (Aggregate, 95% CI) ===")
    for itr in ["iter_100", "iter_200", "iter_300", "iter_400"]:
        r = dpoev_ci[itr]["Aggregate"]
        print(f"  DPO-evGRPO-{itr[-3:]}: {r['observed']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]  (K={r['k']})")

    print("\n=== COMPARISON MODELS (Aggregate, 95% CI) ===")
    for name, ci in compare_ci.items():
        r = ci["Aggregate"]
        print(f"  {name:<14}: {r['observed']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]  (K={r['k']})")

    print("\n=== PAIRWISE DPO-sp-GRPO vs Baseline (Aggregate) ===")
    for itr in DPOSP_ITERS:
        da = dposp_ci[itr]["Aggregate"]["dist"]
        db = compare_ci["Baseline"]["Aggregate"]["dist"]
        diff = float((da - db).mean())
        p = pairwise_p(da, db)
        lo, hi = ci95(da - db)
        print(f"  DPO-sp-GRPO-{itr[-3:]} vs Baseline: Δ={diff:+.2f} [{lo:.2f},{hi:.2f}] p={p:.4f} {stars(p)}")

    # ── save CI JSON ──────────────────────────────────────────────────────────────
    ci_out = {}
    for itr, ci in dposp_ci.items():
        ci_out[f"DPO-sp-GRPO-{itr[-3:]}"] = {
            t: {"observed": ci[t]["observed"], "ci_lo": ci[t]["ci_lo"],
                "ci_hi": ci[t]["ci_hi"], "k": ci[t]["k"]}
            for t in TASKS + ["Aggregate"]
        }
    for itr, ci in dpoev_ci.items():
        ci_out[f"DPO-evGRPO-{itr[-3:]}"] = {
            t: {"observed": ci[t]["observed"], "ci_lo": ci[t]["ci_lo"],
                "ci_hi": ci[t]["ci_hi"], "k": ci[t]["k"]}
            for t in TASKS + ["Aggregate"]
        }
    for name, ci in compare_ci.items():
        ci_out[name] = {
            t: {"observed": ci[t]["observed"], "ci_lo": ci[t]["ci_lo"],
                "ci_hi": ci[t]["ci_hi"], "k": ci[t]["k"]}
            for t in TASKS + ["Aggregate"]
        }
    with open(HERE / "bootstrap_ci_all.json", "w") as f:
        json.dump(ci_out, f, indent=2)
    print("\nSaved bootstrap_ci_all.json")

    # ── colour palettes ───────────────────────────────────────────────────────────
    DPOSP_PALETTE = {
        "iter_100": "#6C3483",   # dark purple
        "iter_200": "#9B59B6",   # medium purple
        "iter_300": "#C39BD3",   # light purple
        "iter_400": "#E8DAEF",   # very light purple
    }
    DPOEV_PALETTE = {
        "iter_100": "#C0392B",
        "iter_200": "#E74C3C",
        "iter_300": "#F39C12",
        "iter_400": "#D35400",
    }
    COMPARE_PALETTE = {
        "Baseline":    "#2C3E50",
        "DPO":         "#8E44AD",
        "sp-GRPO-100": "#27AE60",
        "sp-GRPO-400": "#1ABC9C",
        "ev-GRPO-100": "#2980B9",
        "ev-GRPO-300": "#3498DB",
    }

    # ─────────────────────────────────────────────────────────────────────────────
    # PLOT 1: DPO-sp-GRPO only vs comparison models (mirrors the existing ev plot)
    # ─────────────────────────────────────────────────────────────────────────────
    y_dposp   = list(range(1, len(DPOSP_ITERS) + 1))         # 1, 2, 3
    y_compare = list(range(len(DPOSP_ITERS) + 2,
                            len(DPOSP_ITERS) + 2 + len(COMPARE_ORDER)))  # 5..10
    y_sep_sp  = (y_dposp[-1] + y_compare[0]) / 2             # 4.0

    fig, ax = plt.subplots(figsize=(9, 6))

    for itr, y in zip(DPOSP_ITERS, y_dposp):
        r = dposp_ci[itr]["Aggregate"]
        color = DPOSP_PALETTE[itr]
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.plot(r["observed"], y, "D", color=color, ms=8, zorder=5)

    for name, y in zip(COMPARE_ORDER, y_compare):
        r = compare_ci[name]["Aggregate"]
        color = COMPARE_PALETTE[name]
        lw = 2.5 if name == "Baseline" else 1.8
        marker = "s" if name == "Baseline" else "o"
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=lw, solid_capstyle="round")
        ax.plot(r["observed"], y, marker, color=color,
                ms=8 if name == "Baseline" else 7, zorder=5)

    base_obs = compare_ci["Baseline"]["Aggregate"]["observed"]
    ax.axvline(base_obs, color="#2C3E50", lw=1, ls="--", alpha=0.45,
               label=f"Baseline = {base_obs:.2f}")
    ax.axhline(y_sep_sp, color="grey", lw=0.7, ls=":", alpha=0.6)

    all_y      = list(y_dposp) + list(y_compare)
    all_labels = [f"DPO-sp-GRPO-{i[-3:]}" for i in DPOSP_ITERS] + COMPARE_ORDER
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_labels, fontsize=10)
    ax.set_xlabel("EuroEval Swedish Aggregate Score", fontsize=11)
    ax.set_title("Forest Plot: 95% Bootstrap CI (Aggregate)\nDPO-sp-GRPO Iterations vs Comparison Models",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right", framealpha=0.85)
    ax.grid(axis="x", alpha=0.3)
    x_lo = min(min(dposp_ci[i]["Aggregate"]["ci_lo"] for i in DPOSP_ITERS),
               min(compare_ci[n]["Aggregate"]["ci_lo"] for n in COMPARE_ORDER)) - 0.5
    x_hi = max(max(dposp_ci[i]["Aggregate"]["ci_hi"] for i in DPOSP_ITERS),
               max(compare_ci[n]["Aggregate"]["ci_hi"] for n in COMPARE_ORDER)) + 0.3
    ax.set_xlim(x_lo, x_hi)
    fig.tight_layout()
    fig.savefig(HERE / "forest_plot_dposp_vs_comparisons.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved forest_plot_dposp_vs_comparisons.png")

    # ─────────────────────────────────────────────────────────────────────────────
    # PLOT 2: Combined — DPO-sp-GRPO + DPO-evGRPO + comparison models
    # Layout (bottom to top):
    #   DPO-sp-GRPO-100/200/300  (purple, diamonds)
    #   --- gap ---
    #   DPO-evGRPO-100/200/300/400  (red/orange, diamonds)
    #   --- gap ---
    #   Baseline/DPO/sp/ev  (comparison, circles/square)
    # ─────────────────────────────────────────────────────────────────────────────
    n_sp  = len(DPOSP_ITERS)   # 3
    n_ev  = len(DPOEV_ITERS)   # 4
    n_cmp = len(COMPARE_ORDER) # 6

    y_sp_start   = 1
    y_ev_start   = y_sp_start  + n_sp + 1   # 5
    y_cmp_start  = y_ev_start  + n_ev + 1   # 10

    y_dposp2  = list(range(y_sp_start,  y_sp_start  + n_sp))   # 1,2,3
    y_dpoev2  = list(range(y_ev_start,  y_ev_start  + n_ev))   # 5,6,7,8
    y_compare2= list(range(y_cmp_start, y_cmp_start + n_cmp))  # 10,11,12,13,14,15

    y_sep1 = (y_dposp2[-1] + y_dpoev2[0]) / 2    # 4.0
    y_sep2 = (y_dpoev2[-1] + y_compare2[0]) / 2  # 9.0

    fig, ax = plt.subplots(figsize=(9, 8))

    # DPO-sp-GRPO (bottom)
    for itr, y in zip(DPOSP_ITERS, y_dposp2):
        r = dposp_ci[itr]["Aggregate"]
        color = DPOSP_PALETTE[itr]
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.plot(r["observed"], y, "D", color=color, ms=8, zorder=5)

    # DPO-evGRPO (middle)
    for itr, y in zip(DPOEV_ITERS, y_dpoev2):
        r = dpoev_ci[itr]["Aggregate"]
        color = DPOEV_PALETTE[itr]
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.plot(r["observed"], y, "D", color=color, ms=8, zorder=5)

    # Comparison models (top)
    for name, y in zip(COMPARE_ORDER, y_compare2):
        r = compare_ci[name]["Aggregate"]
        color = COMPARE_PALETTE[name]
        lw = 2.5 if name == "Baseline" else 1.8
        marker = "s" if name == "Baseline" else "o"
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=lw, solid_capstyle="round")
        ax.plot(r["observed"], y, marker, color=color,
                ms=8 if name == "Baseline" else 7, zorder=5)

    # Reference line + separators
    base_obs = compare_ci["Baseline"]["Aggregate"]["observed"]
    ax.axvline(base_obs, color="#2C3E50", lw=1, ls="--", alpha=0.45,
               label=f"Baseline = {base_obs:.2f}")
    ax.axhline(y_sep1, color="grey", lw=0.7, ls=":", alpha=0.6)
    ax.axhline(y_sep2, color="grey", lw=0.7, ls=":", alpha=0.6)

    # Y labels
    all_y2      = list(y_dposp2) + list(y_dpoev2) + list(y_compare2)
    all_labels2 = ([f"DPO-sp-GRPO-{i[-3:]}" for i in DPOSP_ITERS] +
                   [f"DPO-evGRPO-{i[-3:]}"  for i in DPOEV_ITERS] +
                   COMPARE_ORDER)
    ax.set_yticks(all_y2)
    ax.set_yticklabels(all_labels2, fontsize=9.5)
    ax.set_xlabel("EuroEval Swedish Aggregate Score", fontsize=11)
    ax.set_title("Forest Plot: 95% Bootstrap CI (Aggregate)\nDPO-sp-GRPO & DPO-evGRPO vs Comparison Models",
                 fontsize=11, fontweight="bold")

    ax.legend(fontsize=9, loc="lower right", framealpha=0.85)
    ax.grid(axis="x", alpha=0.3)

    all_lo = (list(dposp_ci[i]["Aggregate"]["ci_lo"] for i in DPOSP_ITERS) +
              list(dpoev_ci[i]["Aggregate"]["ci_lo"] for i in DPOEV_ITERS) +
              list(compare_ci[n]["Aggregate"]["ci_lo"] for n in COMPARE_ORDER))
    all_hi = (list(dposp_ci[i]["Aggregate"]["ci_hi"] for i in DPOSP_ITERS) +
              list(dpoev_ci[i]["Aggregate"]["ci_hi"] for i in DPOEV_ITERS) +
              list(compare_ci[n]["Aggregate"]["ci_hi"] for n in COMPARE_ORDER))
    ax.set_xlim(min(all_lo) - 0.5, max(all_hi) + 0.3)

    fig.tight_layout()
    fig.savefig(HERE / "forest_plot_combined_all_models.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved forest_plot_combined_all_models.png")

    # ─────────────────────────────────────────────────────────────────────────────
    # PLOT 3: Per-task forest plot for DPO-sp-GRPO vs comparison models
    # ─────────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax_i, task in enumerate(TASKS):
        ax = axes[ax_i]

        for itr, y in zip(DPOSP_ITERS, y_dposp):
            r = dposp_ci[itr][task]
            color = DPOSP_PALETTE[itr]
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(r["observed"], y, "D", color=color, ms=7, zorder=5)

        for name, y in zip(COMPARE_ORDER, y_compare):
            r = compare_ci[name][task]
            color = COMPARE_PALETTE[name]
            lw = 2.2 if name == "Baseline" else 1.6
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=color, lw=lw, solid_capstyle="round")
            ax.plot(r["observed"], y, "s" if name == "Baseline" else "o",
                    color=color, ms=7 if name == "Baseline" else 6, zorder=5)

        ax.axvline(compare_ci["Baseline"][task]["observed"],
                   color="#2C3E50", lw=0.9, ls="--", alpha=0.4)
        ax.axhline(y_sep_sp, color="grey", lw=0.6, ls=":", alpha=0.5)
        ax.set_yticks(all_y)
        ax.set_yticklabels(all_labels, fontsize=7)
        ax.set_title(task, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Per-Task Bootstrap CIs: DPO-sp-GRPO Iterations vs Comparison Models",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "forest_plot_per_task.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved forest_plot_per_task.png")

    print("\nAll done. Outputs in:", HERE)


if __name__ == "__main__":
    main()
