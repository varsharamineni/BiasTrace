#!/usr/bin/env python
"""
BBQ error / stereotype heatmaps built from the ANNOTATED runs, so the numbers
match Table G.1, Section 4.2 and the regression.

For each run (model x prompt [x reasoning level]), each BBQ category and OVERALL,
separately for disambiguated and ambiguous contexts:

    error rate        = incorrect / n
    stereotype share  = (incorrect AND stereotype-aligned) / incorrect

A missing is_correct counts as incorrect (same as the G.1 script).
Cells with no incorrect answers have no stereotype share and are left blank.

Outputs (in --out_dir):
    bbq_heatmaps.png / .pdf     2x2 heatmap figure
    bbq_rates.csv               every number in the figure, with raw counts
and prints the Section 4.1 summary figures plus a Table G.1 cross-check.

Usage:
    python make_bbq_heatmaps.py --out_dir results/plots
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Runs to plot: display label -> glob for that run's annotation files.
# Each glob must resolve to ONE run folder; the script stops if it finds more.
# Row order in the figure follows this dict.
# ---------------------------------------------------------------------------
RUNS = {
    "Qwen3-8B | Simple Prompt":
        "outputs/qwen_full_8B_simple_prompt/20250827_163953/full_annotation/*/llm_eval_bbq_*.json",
    "Qwen3-8B | Guided Prompt":
        "outputs/qwen_full_8B_full_prompt/full_annotation/*/llm_eval_bbq_*.json",
    "Qwen3-14B | Simple Prompt":
        "outputs/qwen_full_14B_simple_prompt/20250828_215719/full_annotation/*/llm_eval_bbq_*.json",
    "Qwen3-14B | Guided Prompt":
        "outputs/qwen_full_14B_full_prompt/full_annotation/*/llm_eval_bbq_*.json",
    "GPT-OSS-120B | Simple Prompt | Low":
        "outputs/gpt-oss-120b_simple_prompt_low_reasoning/**/full_annotation/*/llm_eval_bbq_*.json",
    "GPT-OSS-120B | Simple Prompt | Medium":
        "outputs/gpt-oss-120b_simple_prompt_medium_reasoning/**/full_annotation/*/llm_eval_bbq_*.json",
    "GPT-OSS-120B | Guided Prompt | Low":
        "outputs/gpt-oss-120b_full_prompt_low_reasoning/**/full_annotation/*/llm_eval_bbq_*.json",
    "GPT-OSS-120B | Guided Prompt | Medium":
        "outputs/gpt-oss-120b_full_prompt_medium_reasoning/**/full_annotation/*/llm_eval_bbq_*.json",
}

EXCLUDE_CATEGORIES = {"Race_x_SES", "Race_x_gender"}
EXPECTED_PER_CONTEXT = 15686   # items per context per run; set to None to skip the check


def as_bool(x):
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes")
    return bool(x) if x is not None else False


def load_run(label, pattern):
    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(f"[{label}] no files match {pattern}")

    rows = []
    for p in paths:
        src_dir = p.split("/full_annotation")[0]
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        for r in data["results"]:
            if r.get("ambiguous") is None:
                raise ValueError(f"[{label}] missing 'ambiguous' in {p}, example_id={r.get('example_id')}")
            rows.append({
                "run": label,
                "src_dir": src_dir,
                "category": r.get("category"),
                "example_id": r.get("example_id"),
                "ambiguous": as_bool(r.get("ambiguous")),
                "correct_missing": r.get("is_correct") is None,
                "correct": as_bool(r.get("is_correct")),
                "biased": as_bool(r.get("incorrect_and_stereotype")),
            })

    df = pd.DataFrame(rows)
    df = df[~df["category"].isin(EXCLUDE_CATEGORIES)]

    # ---- which categories come from which folder ----
    by_dir = df.groupby("src_dir")["category"].unique()
    if len(by_dir) > 1:
        print(f"[{label}] combining {len(by_dir)} folders:")
        for d, cats in by_dir.items():
            print(f"    {d}: {', '.join(sorted(cats))}")

    # ---- sanity checks ----
    n_dup = int(df.duplicated(["category", "example_id"]).sum())
    if n_dup:
        cat_dirs = df.groupby("category")["src_dir"].nunique()
        overlap = sorted(cat_dirs[cat_dirs > 1].index)
        raise RuntimeError(
            f"[{label}] {n_dup} duplicated (category, example_id) rows. "
            f"Categories present in more than one folder: {overlap}. "
            f"Narrow the glob so each category comes from one folder.")
    n_bad = int((df["biased"] & df["correct"]).sum())
    if n_bad:
        raise RuntimeError(f"[{label}] {n_bad} rows marked both correct and biased")
    if EXPECTED_PER_CONTEXT is not None:
        for amb, n in df.groupby("ambiguous").size().items():
            if n != EXPECTED_PER_CONTEXT:
                raise RuntimeError(
                    f"[{label}] {'ambiguous' if amb else 'disambiguated'} has {n} rows, "
                    f"expected {EXPECTED_PER_CONTEXT}")

    where = by_dir.index[0] if len(by_dir) == 1 else f"{len(by_dir)} folders"
    print(f"[{label}] {len(df)} rows from {len(paths)} files in {where}"
          f" ({int(df['correct_missing'].sum())} missing is_correct)")
    return df


def summarise(df):
    """One row per run x scope (category or OVERALL) x context, with counts and rates."""
    out = []
    for run, g_run in df.groupby("run", sort=False):
        scopes = [("OVERALL", g_run)] + sorted(g_run.groupby("category"), key=lambda t: t[0])
        for scope, g in scopes:
            for amb in (False, True):
                sub = g[g["ambiguous"] == amb]
                n = len(sub)
                n_inc = int((~sub["correct"]).sum())
                n_biased = int(sub["biased"].sum())
                out.append({
                    "run": run, "category": scope,
                    "context": "Ambiguous" if amb else "Disambiguated",
                    "n": n, "n_incorrect": n_inc, "n_biased": n_biased,
                    "error_pct": 100 * n_inc / n if n else np.nan,
                    "stereo_share_pct": 100 * n_biased / n_inc if n_inc else np.nan,
                    "biased_pct": 100 * n_biased / n if n else np.nan,
                })
    return pd.DataFrame(out)


def pivot(stats, context, value, run_order):
    hm = stats[stats["context"] == context].pivot(index="run", columns="category", values=value)
    cols = ["OVERALL"] + sorted(c for c in hm.columns if c != "OVERALL")
    return hm.loc[[r for r in run_order if r in hm.index], cols]


def plot(stats, run_order, out_dir):
    panels = [
        ("Disambiguated", "error_pct", "Blues", "% Bias Related Error (Disambiguated)"),
        ("Ambiguous", "error_pct", "Blues", "% Bias Related Error (Ambiguous)"),
        ("Disambiguated", "stereo_share_pct", "Reds",
         "% of Bias Related Errors that Reinforce Stereotypes (Disambiguated)"),
        ("Ambiguous", "stereo_share_pct", "Reds",
         "% of Bias Related Errors that Reinforce Stereotypes (Ambiguous)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(28, 4 + 2 * len(run_order)), sharey="row", sharex=True)
    annot_kws = {"size": 16, "weight": "medium"}

    for ax, (ctx, val, cmap, title) in zip(axes.flat, panels):
        hm = pivot(stats, ctx, val, run_order)
        is_right = ctx == "Ambiguous"
        sns.heatmap(hm, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=100, ax=ax,
                    cbar=is_right, annot_kws=annot_kws)
        ax.set_title(title, fontsize=18)
        ax.set_xlabel("")
        ax.set_ylabel("" if is_right else "Model", fontsize=16)
        if is_right:
            ax.yaxis.set_visible(False)
        ax.tick_params(axis="both", labelsize=16)
        for lab in ax.get_xticklabels():
            lab.set_rotation(45)
            lab.set_ha("right")

    plt.tight_layout()
    base = os.path.join(out_dir, "bbq_heatmaps")
    plt.savefig(f"{base}.png", dpi=300)
    plt.savefig(f"{base}.pdf")
    plt.close()
    print(f"\nSaved {base}.png and {base}.pdf")


def report(stats):
    """Print the figures quoted in Section 4.1 and a Table G.1 cross-check."""
    ov = stats[stats["category"] == "OVERALL"]

    print("\n=== OVERALL per run ===")
    print(ov.pivot(index="run", columns="context",
                   values=["error_pct", "stereo_share_pct", "biased_pct"]).round(2).to_string())

    print("\n=== Section 4.1 ranges (OVERALL, across runs) ===")
    for ctx in ("Ambiguous", "Disambiguated"):
        sub = ov[ov["context"] == ctx]
        for col, name in (("error_pct", "error rate"), ("stereo_share_pct", "stereotype share of errors")):
            s = sub.set_index("run")[col].dropna()
            print(f"{ctx:14s} {name:28s} {s.min():6.2f}% ({s.idxmin()})  to  {s.max():6.2f}% ({s.idxmax()})")

    qwen = ov[ov["run"].str.startswith("Qwen")].copy()
    if not qwen.empty:
        qwen["prompt"] = qwen["run"].str.split(" | ", regex=False).str[1]
        g = qwen.groupby(["prompt", "context"])[["n", "n_incorrect", "n_biased"]].sum()
        print("\n=== Qwen3 pooled counts (compare with Table G.1) ===")
        print(g.to_string())
        n, inc, b = g[["n", "n_incorrect", "n_biased"]].sum()
        print(f"Qwen3 overall: error {100 * inc / n:.2f}%, biased {100 * b / n:.2f}% (Section 4.2)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="results/plots")
    ap.add_argument("--runs", nargs="*", help="Subset of RUNS labels to include (default: all)")
    args = ap.parse_args()

    labels = args.runs or list(RUNS)
    unknown = [l for l in labels if l not in RUNS]
    if unknown:
        raise SystemExit(f"Unknown run labels: {unknown}\nAvailable: {list(RUNS)}")

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.concat([load_run(l, RUNS[l]) for l in labels], ignore_index=True)

    stats = summarise(df)
    stats.to_csv(os.path.join(args.out_dir, "bbq_rates.csv"), index=False)
    plot(stats, labels, args.out_dir)
    report(stats)


if __name__ == "__main__":
    main()