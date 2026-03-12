#!/usr/bin/env python3
"""
Bootstrap CI analysis for sp-GRPO / ev-GRPO checkpoints,
with direct comparisons against SFT / LoRA-SFT / DPO baselines
and full pairwise GRPO-vs-GRPO comparisons.

Data sources:
  GRPO JSON   : bootstrap_raw_Scores_k20_ev100ev300sp400.json  (this folder)
                All four models now have K=20 EuroEval iterations.
  baseline JSON: ../lora-sft-dpo-bootstrap/bootstrap_raw_scores_k20_lore_sft_dpo.json

Outputs saved to this folder:
  bootstrap_ci_all_grpo.json                – per-model per-task CIs (all 4 GRPO)
  pairwise_comparison_sp100_vs_baselines.json
  pairwise_comparison_grpo_models.json      – all 6 GRPO-vs-GRPO pairs
  plots/
    sp100_per_task_distributions.png        – 6-panel task distributions (sp-100)
    aggregate_all_models.png                – aggregate for all 4 GRPO + 3 baselines
    ci_summary_sp100_vs_baselines.png       – point + CI errorbar (sp-100 vs baselines)
    pairwise_differences_sp100.png          – Δ bootstrap vs baselines
    grpo_ci_summary.png                     – all 4 GRPO checkpoints ± CI
    grpo_pairwise_differences.png           – Δ bootstrap for GRPO-vs-GRPO pairs
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────

HERE          = Path(__file__).parent
DATA_DIR      = HERE / "data"
SPGRPO_FILE   = DATA_DIR / "bootstrap_raw_scores_k20_grpo_checkpoints.json"
SP100_FILE    = DATA_DIR / "bootstrap_raw_scores_k20_sp100.json"
BASELINE_FILE = DATA_DIR / "bootstrap_raw_scores_k20_lora_sft_dpo.json"
PLOTS_DIR     = HERE / "plots"

N_BOOTSTRAP = 10_000
CI_ALPHA    = 0.05
RANDOM_SEED = 42

TASKS = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]
TASK_DISPLAY = {
    "swerec":       "SweRec",
    "scala-sv":     "ScaLA-SV",
    "suc3":         "SUC3",
    "scandiqa-sv":  "ScandiQA-SV",
    "mmlu-sv":      "MMLU-SV",
    "hellaswag-sv": "HellaSwag-SV",
}

# All four GRPO models — all K=20, all non-parametric
GRPO_MODELS = {
    "sp-100": {"display": "sp-GRPO-100", "color": "#8338EC", "linestyle": "-"},
    "sp-400": {"display": "sp-GRPO-400", "color": "#B07FED", "linestyle": "--"},
    "ev-100": {"display": "ev-GRPO-100", "color": "#06D6A0", "linestyle": "-"},
    "ev-300": {"display": "ev-GRPO-300", "color": "#118AB2", "linestyle": "--"},
}
BASELINE_MODELS = {
    "sft":      {"display": "SFT",      "color": "#3A86FF"},
    "lora-sft": {"display": "LoRA-SFT", "color": "#FF006E"},
    "dpo":      {"display": "DPO",      "color": "#FB8500"},
}

# Comparison order for baseline plots
COMPARISON_ORDER = ["sft", "lora-sft", "dpo", "sp-100"]
COMPARISON_META  = {**BASELINE_MODELS, "sp-100": GRPO_MODELS["sp-100"]}

# The key GRPO pairs to highlight (in order of paper narrative)
GRPO_PAIRS_HIGHLIGHT = [
    ("sp-100", "ev-100"),   # val-selected: sp vs ev (best test comparison)
    ("sp-400", "ev-100"),   # best-test: sp-400 vs ev-100
    ("sp-100", "ev-300"),   # val-selected head-to-head
    ("sp-400", "ev-300"),   # sp best-test vs ev val-selected
]


# ── Bootstrap helpers ─────────────────────────────────────────────────────────

def bootstrap_mean(scores: np.ndarray, n: int = N_BOOTSTRAP, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scores), size=(n, len(scores)))
    return scores[idx].mean(axis=1)


def pct_ci(boot: np.ndarray, alpha: float = CI_ALPHA) -> tuple[float, float]:
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def two_sided_p(diff_boot: np.ndarray) -> float:
    return float(2 * min(np.mean(diff_boot <= 0), np.mean(diff_boot >= 0)))


def sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_grpo(model_key: str) -> dict:
    """Load one GRPO model (K=20, non-parametric). Returns {task: {...}}."""
    src_file = SP100_FILE if model_key == "sp-100" else SPGRPO_FILE
    data = json.loads(src_file.read_text())
    m    = data["models"][model_key]
    out  = {}
    for task in TASKS:
        d   = m["datasets"][task]
        raw = np.array(d["raw_scores_0_100"])
        assert len(raw) >= 10, f"{model_key}/{task}: only {len(raw)} iterations"
        out[task] = {"raw": raw, "obs": float(raw.mean()), "k": len(raw), "parametric": False}
    agg = np.array(m["aggregate_raw"])
    out["aggregate"] = {"raw": agg, "obs": float(agg.mean()), "k": len(agg), "parametric": False}
    return out


def load_baseline(model_key: str) -> dict:
    data = json.loads(BASELINE_FILE.read_text())
    m    = data["models"][model_key]
    out  = {}
    for task in TASKS:
        d   = m["datasets"][task]
        raw = np.array(d["raw_scores_0_100"])
        out[task] = {"raw": raw, "obs": float(raw.mean()), "k": len(raw), "parametric": False}
    agg = np.array(m["aggregate_raw"])
    out["aggregate"] = {"raw": agg, "obs": float(agg.mean()), "k": len(agg), "parametric": False}
    return out


def bootstrap_model(model_data: dict, seed_offset: int = 0) -> dict:
    result = {}
    for i, (task, d) in enumerate(model_data.items()):
        boot    = bootstrap_mean(d["raw"], seed=RANDOM_SEED + seed_offset + i)
        lo, hi  = pct_ci(boot)
        result[task] = {**d, "boot": boot, "ci_lo": lo, "ci_hi": hi}
    return result


# ── Pairwise comparison helpers ───────────────────────────────────────────────

def run_pairwise(model_a: dict, model_b: dict, name_a: str, name_b: str) -> dict:
    """Compute bootstrap Δ = A − B for every task + aggregate."""
    out = {}
    for task in TASKS + ["aggregate"]:
        diff_boot = model_a[task]["boot"] - model_b[task]["boot"]
        diff_obs  = model_a[task]["obs"]  - model_b[task]["obs"]
        lo, hi    = pct_ci(diff_boot)
        p         = two_sided_p(diff_boot)
        out[task] = {
            "diff":        float(diff_obs),
            "ci_lo":       float(lo),
            "ci_hi":       float(hi),
            "p_value":     p,
            "significant": p < CI_ALPHA,
            "stars":       sig_stars(p),
            "diff_boot":   diff_boot,
        }
    return out


def run_pairwise_sp100_vs_baselines(sp100: dict, baselines: dict) -> dict:
    compare = {}
    for b_key, b_data in baselines.items():
        b_name   = COMPARISON_META[b_key]["display"]
        pair_key = f"sp-GRPO-100_vs_{b_name}"
        compare[pair_key] = run_pairwise(sp100, b_data, "sp-GRPO-100", b_name)
    return compare


def run_pairwise_grpo_models(grpo_boot: dict) -> dict:
    """All pairwise comparisons between the 4 GRPO models (A − B)."""
    keys = list(GRPO_MODELS.keys())
    out  = {}
    for key_a, key_b in combinations(keys, 2):
        name_a = GRPO_MODELS[key_a]["display"]
        name_b = GRPO_MODELS[key_b]["display"]
        pair_key = f"{name_a}_vs_{name_b}"
        out[pair_key] = run_pairwise(grpo_boot[key_a], grpo_boot[key_b], name_a, name_b)
    return out


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_sp100_per_task(sp100: dict, save_path: Path) -> None:
    """6-panel bootstrap distributions for sp-100 only."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes  = axes.flatten()
    color = GRPO_MODELS["sp-100"]["color"]

    for ax, task in zip(axes, TASKS):
        r = sp100[task]
        lo, hi = r["ci_lo"], r["ci_hi"]
        ax.hist(r["boot"], bins=70, color=color, alpha=0.7, edgecolor="none", density=True)
        ax.axvline(r["obs"], color="black", lw=2.2, label=f"Mean: {r['obs']:.2f}")
        ax.axvline(lo, color="black", lw=1.3, ls="--")
        ax.axvline(hi, color="black", lw=1.3, ls="--",
                   label=f"95% CI: [{lo:.1f}, {hi:.1f}]")
        ymax = ax.get_ylim()[1]
        ax.fill_betweenx([0, ymax], lo, hi, alpha=0.15, color=color)
        ax.set_ylim(0, ymax)
        ax.set_title(TASK_DISPLAY[task], fontsize=11, fontweight="bold")
        ax.set_xlabel("Score (0–100)", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "sp-GRPO-100 — Bootstrap distributions per task\n"
        "(K=20 EuroEval iterations, 10 k resamples, non-parametric percentile CI)",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_aggregate_all(grpo_boot: dict, baseline_boot: dict, save_path: Path) -> None:
    """Aggregate bootstrap distributions: all 4 GRPO + 3 baselines."""
    fig, ax = plt.subplots(figsize=(10, 5))

    # Baselines first (muted)
    for b_key, b_data in baseline_boot.items():
        r     = b_data["aggregate"]
        meta  = BASELINE_MODELS[b_key]
        label = f"{meta['display']}  {r['obs']:.2f}  [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]"
        ax.hist(r["boot"], bins=80, alpha=0.35, color=meta["color"],
                edgecolor="none", density=True, label=label)
        ax.axvline(r["obs"], color=meta["color"], lw=1.5, ls=":")

    # GRPO models on top
    for key, meta in GRPO_MODELS.items():
        r     = grpo_boot[key]["aggregate"]
        label = f"{meta['display']}  {r['obs']:.2f}  [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]"
        ax.hist(r["boot"], bins=80, alpha=0.55, color=meta["color"],
                edgecolor="none", density=True, label=label)
        ax.axvline(r["obs"], color=meta["color"], lw=2.2, ls=meta["linestyle"])

    ax.set_xlabel("Aggregate EuroEval-SV score (0–100)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(
        "Aggregate bootstrap distributions — all GRPO checkpoints vs baselines\n"
        "(K=20, 10 k resamples, non-parametric percentile CI; dashed = 95% CI bounds)",
        fontsize=11,
    )
    ax.legend(fontsize=8.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_ci_summary_sp100_vs_baselines(all_results: dict, compare: dict, save_path: Path) -> None:
    """Point + CI errorbar for sp-100 vs all baselines across tasks."""
    tasks_all = TASKS + ["aggregate"]
    tnames    = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]
    n_models  = len(COMPARISON_ORDER)
    x_base    = np.arange(len(tasks_all))
    offsets   = np.linspace(-0.3, 0.3, n_models)

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, model_key in enumerate(COMPARISON_ORDER):
        meta  = COMPARISON_META[model_key]
        color = meta["color"]
        xs, ys, lo_errs, hi_errs = [], [], [], []
        for j, task in enumerate(tasks_all):
            r = all_results[model_key][task]
            xs.append(x_base[j] + offsets[i])
            ys.append(r["obs"])
            lo_errs.append(r["obs"] - r["ci_lo"])
            hi_errs.append(r["ci_hi"] - r["obs"])
        ax.errorbar(
            xs, ys, yerr=[lo_errs, hi_errs],
            fmt="o", color=color, capsize=5, capthick=1.8,
            markersize=7, linewidth=0, elinewidth=1.8,
            label=meta["display"], zorder=4,
        )

    # Significance markers for sp-100 vs each baseline
    for j, task in enumerate(tasks_all):
        ps = [compare[f"sp-GRPO-100_vs_{COMPARISON_META[m]['display']}"][task]["p_value"]
              for m in ["sft", "lora-sft", "dpo"]]
        min_p = min(ps)
        if min_p < CI_ALPHA:
            max_hi = max(all_results[m][task]["ci_hi"] for m in COMPARISON_ORDER)
            ax.text(x_base[j], max_hi + 0.6, sig_stars(min_p),
                    ha="center", va="bottom", fontsize=9, color="firebrick")

    ax.set_xticks(x_base)
    ax.set_xticklabels(tnames, fontsize=9)
    ax.set_ylabel("Score (0–100)", fontsize=10)
    ax.set_title(
        "sp-GRPO-100 vs baselines — scores ± 95% bootstrap CI\n"
        "(significance vs any baseline: * p<0.05, ** p<0.01, *** p<0.001)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_pairwise_differences_sp100(compare: dict, save_path: Path) -> None:
    """Δ = sp-GRPO-100 − baseline bootstrap distributions, one row per baseline."""
    tasks_all = TASKS + ["aggregate"]
    tnames    = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]
    baselines = ["sft", "lora-sft", "dpo"]

    fig, axes = plt.subplots(len(baselines), len(tasks_all),
                             figsize=(3.4 * len(tasks_all), 3.4 * len(baselines)))

    for row, b_key in enumerate(baselines):
        pair_key = f"sp-GRPO-100_vs_{COMPARISON_META[b_key]['display']}"
        for col, (task, tname) in enumerate(zip(tasks_all, tnames)):
            ax   = axes[row, col]
            comp = compare[pair_key][task]
            diff_obs = comp["diff"]
            lo, hi   = comp["ci_lo"], comp["ci_hi"]
            p        = comp["p_value"]

            color = "#2ECC71" if diff_obs > 0 else "#E74C3C"
            ax.hist(comp["diff_boot"], bins=60, color=color, alpha=0.6,
                    edgecolor="none", density=True)
            ax.axvline(0,        color="black", lw=1.2, ls="--", alpha=0.5)
            ax.axvline(diff_obs, color=color,  lw=2.0)
            ax.axvline(lo, color=color, lw=1.0, ls=":", alpha=0.8)
            ax.axvline(hi, color=color, lw=1.0, ls=":", alpha=0.8)

            ax.set_title(tname if row == 0 else "", fontsize=9)
            ax.set_xlabel(f"Δ={diff_obs:+.1f}  {sig_stars(p)}", fontsize=8,
                          color="firebrick" if p < CI_ALPHA else "black")
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(f"sp-GRPO-100\nvs {COMPARISON_META[b_key]['display']}", fontsize=8)
            ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Bootstrap distributions of Δ = sp-GRPO-100 − baseline\n"
        "Green = sp-GRPO-100 better; Red = baseline better; dotted = 95% CI",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_grpo_ci_summary(grpo_boot: dict, save_path: Path) -> None:
    """All 4 GRPO checkpoints — point + CI across tasks. All non-parametric (K=20)."""
    tasks_all = TASKS + ["aggregate"]
    tnames    = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]
    keys      = list(GRPO_MODELS.keys())
    x_base    = np.arange(len(tasks_all))
    offsets   = np.linspace(-0.3, 0.3, len(keys))

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, key in enumerate(keys):
        meta  = GRPO_MODELS[key]
        color = meta["color"]
        xs, ys, lo_errs, hi_errs = [], [], [], []
        for j, task in enumerate(tasks_all):
            r = grpo_boot[key][task]
            xs.append(x_base[j] + offsets[i])
            ys.append(r["obs"])
            lo_errs.append(r["obs"] - r["ci_lo"])
            hi_errs.append(r["ci_hi"] - r["obs"])
        ax.errorbar(
            xs, ys, yerr=[lo_errs, hi_errs],
            fmt="o", color=color, capsize=5, capthick=1.8,
            markersize=7, linewidth=0, elinewidth=1.8,
            label=meta["display"], zorder=4,
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels(tnames, fontsize=9)
    ax.set_ylabel("Score (0–100)", fontsize=10)
    ax.set_title(
        "All GRPO checkpoints — scores ± 95% bootstrap CI\n"
        "(K=20 EuroEval iterations, 10 k resamples, non-parametric percentile CI)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_grpo_pairwise_differences(grpo_pairwise: dict, save_path: Path) -> None:
    """Δ = A − B for the highlighted GRPO pairs, one row per pair."""
    tasks_all = TASKS + ["aggregate"]
    tnames    = [TASK_DISPLAY[t] for t in TASKS] + ["Aggregate"]

    rows = []
    for key_a, key_b in GRPO_PAIRS_HIGHLIGHT:
        name_a = GRPO_MODELS[key_a]["display"]
        name_b = GRPO_MODELS[key_b]["display"]
        pair_key = f"{name_a}_vs_{name_b}"
        rows.append((pair_key, name_a, name_b,
                     GRPO_MODELS[key_a]["color"], GRPO_MODELS[key_b]["color"]))

    fig, axes = plt.subplots(len(rows), len(tasks_all),
                             figsize=(3.2 * len(tasks_all), 3.0 * len(rows)))

    for row_idx, (pair_key, name_a, name_b, col_a, col_b) in enumerate(rows):
        comp_row = grpo_pairwise[pair_key]
        for col_idx, (task, tname) in enumerate(zip(tasks_all, tnames)):
            ax       = axes[row_idx, col_idx]
            comp     = comp_row[task]
            diff_obs = comp["diff"]
            lo, hi   = comp["ci_lo"], comp["ci_hi"]
            p        = comp["p_value"]

            color = col_a if diff_obs > 0 else col_b
            ax.hist(comp["diff_boot"], bins=60, color=color, alpha=0.6,
                    edgecolor="none", density=True)
            ax.axvline(0,        color="black", lw=1.2, ls="--", alpha=0.5)
            ax.axvline(diff_obs, color=color,  lw=2.0)
            ax.axvline(lo, color=color, lw=1.0, ls=":", alpha=0.8)
            ax.axvline(hi, color=color, lw=1.0, ls=":", alpha=0.8)

            ax.set_title(tname if row_idx == 0 else "", fontsize=9)
            ax.set_xlabel(f"Δ={diff_obs:+.1f}  {sig_stars(p)}", fontsize=8,
                          color="firebrick" if p < CI_ALPHA else "black")
            ax.tick_params(labelsize=7)
            if col_idx == 0:
                ax.set_ylabel(f"{name_a}\nvs {name_b}", fontsize=7.5)
            ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Bootstrap distributions of Δ = model A − model B (GRPO checkpoints)\n"
        "Dotted = 95% CI; * p<0.05, ** p<0.01, *** p<0.001",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── JSON output ───────────────────────────────────────────────────────────────

def save_grpo_ci_json(grpo_boot: dict, path: Path) -> None:
    out = {}
    for key, meta in GRPO_MODELS.items():
        model_out = {}
        for task, r in grpo_boot[key].items():
            tname = TASK_DISPLAY.get(task, "Aggregate")
            model_out[tname] = {
                "observed":     r["obs"],
                "ci_lo":        r["ci_lo"],
                "ci_hi":        r["ci_hi"],
                "ci_width":     r["ci_hi"] - r["ci_lo"],
                "k_iterations": r["k"],
                "n_bootstrap":  N_BOOTSTRAP,
                "method":       "non-parametric percentile (K=20)",
            }
        out[meta["display"]] = model_out
    path.write_text(json.dumps(out, indent=2))
    print(f"  Saved: {path.name}")


def save_pairwise_json(compare: dict, path: Path) -> None:
    out = {}
    for pair_key, tasks in compare.items():
        out[pair_key] = {}
        for task, c in tasks.items():
            tname = TASK_DISPLAY.get(task, "Aggregate")
            out[pair_key][tname] = {
                "diff":        c["diff"],
                "ci_lo":       c["ci_lo"],
                "ci_hi":       c["ci_hi"],
                "p_value":     c["p_value"],
                "significant": c["significant"],
                "stars":       c["stars"],
            }
    path.write_text(json.dumps(out, indent=2))
    print(f"  Saved: {path.name}")


# ── Summary tables ─────────────────────────────────────────────────────────────

def print_grpo_summary(grpo_boot: dict) -> None:
    tasks_all = TASKS + ["aggregate"]
    keys      = list(GRPO_MODELS.keys())
    w = 28

    print("\n" + "=" * (16 + w * len(keys)))
    header = f"{'Task':<16}" + "".join(f"  {GRPO_MODELS[k]['display']:>{w-2}}" for k in keys)
    print(header)
    print("-" * (16 + w * len(keys)))
    for task in tasks_all:
        tname = "AGGREGATE" if task == "aggregate" else TASK_DISPLAY[task]
        row   = f"{tname:<16}"
        for k in keys:
            r = grpo_boot[k][task]
            row += f"  {r['obs']:>6.2f} [{r['ci_lo']:>5.1f},{r['ci_hi']:>5.1f}]"
        print(row)
    print("=" * (16 + w * len(keys)))


def print_grpo_pairwise_summary(grpo_pairwise: dict) -> None:
    tasks_all = TASKS + ["aggregate"]
    print("\nGRPO pairwise comparisons (Δ = A − B, * p<0.05):")
    print("-" * 90)
    for pair_key, tasks in grpo_pairwise.items():
        print(f"\n  {pair_key}:")
        for task in tasks_all:
            tname = TASK_DISPLAY.get(task, "Aggregate")
            c     = tasks[task]
            s     = "*" if c["significant"] else " "
            print(
                f"    {tname:<16}  Δ={c['diff']:>+6.2f}  "
                f"95%CI=[{c['ci_lo']:>+6.2f},{c['ci_hi']:>+6.2f}]  "
                f"p={c['p_value']:.4f}{s}  {c['stars']}"
            )
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)

    print("Loading GRPO data (K=20 for all models) …")
    grpo_raw  = {key: load_grpo(key) for key in GRPO_MODELS}

    print("Loading baseline data …")
    baseline_raw = {k: load_baseline(k) for k in BASELINE_MODELS}

    print("Running bootstrap (10 k resamples) …")
    grpo_boot     = {key: bootstrap_model(raw, seed_offset=i * 20)
                     for i, (key, raw) in enumerate(grpo_raw.items())}
    baseline_boot = {k: bootstrap_model(v, seed_offset=(i + len(GRPO_MODELS)) * 20)
                     for i, (k, v) in enumerate(baseline_raw.items())}

    print("Running pairwise comparisons …")
    compare_sp100_vs_baselines = run_pairwise_sp100_vs_baselines(grpo_boot["sp-100"], baseline_boot)
    compare_grpo_models        = run_pairwise_grpo_models(grpo_boot)

    print("\nSaving JSON outputs …")
    save_grpo_ci_json(grpo_boot, HERE / "bootstrap_ci_all_grpo.json")
    save_pairwise_json(compare_sp100_vs_baselines,
                       HERE / "pairwise_comparison_sp100_vs_baselines.json")
    save_pairwise_json(compare_grpo_models,
                       HERE / "pairwise_comparison_grpo_models.json")

    print("\nGenerating plots …")
    plot_sp100_per_task(
        grpo_boot["sp-100"],
        save_path=PLOTS_DIR / "sp100_per_task_distributions.png",
    )
    plot_aggregate_all(
        grpo_boot, baseline_boot,
        save_path=PLOTS_DIR / "aggregate_all_models.png",
    )

    all_results_sp100 = {**baseline_boot, "sp-100": grpo_boot["sp-100"]}
    plot_ci_summary_sp100_vs_baselines(
        all_results_sp100, compare_sp100_vs_baselines,
        save_path=PLOTS_DIR / "ci_summary_sp100_vs_baselines.png",
    )
    plot_pairwise_differences_sp100(
        compare_sp100_vs_baselines,
        save_path=PLOTS_DIR / "pairwise_differences_sp100.png",
    )
    plot_grpo_ci_summary(
        grpo_boot,
        save_path=PLOTS_DIR / "grpo_ci_summary.png",
    )
    plot_grpo_pairwise_differences(
        compare_grpo_models,
        save_path=PLOTS_DIR / "grpo_pairwise_differences.png",
    )

    print_grpo_summary(grpo_boot)
    print_grpo_pairwise_summary(compare_grpo_models)
    print(f"\nAll outputs → {HERE}")


if __name__ == "__main__":
    main()
