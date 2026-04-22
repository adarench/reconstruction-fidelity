"""RF vs Standard Selection Signals (Experiment 5).

Compares RF against model-based selection signals (plausibility scoring)
that do not require ground-truth access.

Uses the same candidate generation pipeline as the reranking experiment
(Exp 2). Four selection strategies are compared:
  - single_shot: first candidate only
  - random: randomly pick one of K candidates
  - rf: select candidate with highest RF (weighted)
  - plausibility: select candidate scored highest by LLM-as-judge
"""

from __future__ import annotations

import json
import logging
import random as rand_module
from pathlib import Path
from typing import Any

import numpy as np

import config
from schemas import DatasetItem
from scoring import compute_fidelity, parse_answer, exact_match
from prompts import build_ce_phase2_prompt
from conditions import get_context_for_regime
from llm import call_llm, call_llm_json
from reranking import generate_candidates, _score_answer

logger = logging.getLogger(__name__)

STRATEGIES = ["single_shot", "random", "rf", "plausibility"]

# Per-domain caps to control cost
DOMAIN_CAPS: dict[str, int] = {
    "finqa": 120,
    "contract_nli": 150,
}
OUTPUT_DIR = "results/signal_comparison"


# ---------------------------------------------------------------------------
# Plausibility scoring
# ---------------------------------------------------------------------------

def _build_plausibility_prompt(
    item: DatasetItem,
    candidates: list[dict[str, Any]],
) -> str:
    """Build prompt for LLM-as-judge plausibility scoring."""
    context = get_context_for_regime(item, "R2") or ""
    # Truncate very long contexts to keep prompt size manageable
    max_ctx = 3000
    if len(context) > max_ctx:
        context = context[:max_ctx] + "\n[...truncated...]"

    schema_str = json.dumps(item["schema"], indent=2)

    candidate_blocks = []
    for i, c in enumerate(candidates):
        candidate_blocks.append(
            f"Candidate {i + 1}:\n```json\n{json.dumps(c['state'], indent=2, default=str)}\n```"
        )
    candidates_str = "\n\n".join(candidate_blocks)

    return f"""You are evaluating the quality of structured information extractions from a source document.

Given the source context and extraction schema below, rate each candidate extraction on a scale from 0.0 to 1.0 for plausibility. Consider:
- Completeness: are all schema fields populated?
- Internal consistency: do the field values make sense together?
- Faithfulness: are the extracted values supported by the source text?

Do NOT compare candidates to any ground truth. Judge ONLY from the source context.

Question: {item['question']}

Source context:
{context}

Schema (field name -> type):
{schema_str}

{candidates_str}

Return ONLY a JSON object with a "scores" array containing one float per candidate (0.0 to 1.0):
{{"scores": [0.xx, 0.xx, ...]}}"""


def score_plausibility(
    item: DatasetItem,
    candidates: list[dict[str, Any]],
    model: str | None = None,
) -> list[float]:
    """Score each candidate's plausibility via LLM-as-judge.

    Returns a list of floats (0.0-1.0), one per candidate.
    Falls back to 0.5 for all candidates on parse failure.
    """
    n = len(candidates)
    fallback = [0.5] * n

    prompt = _build_plausibility_prompt(item, candidates)
    try:
        result = call_llm_json(prompt, model=model)
    except Exception as e:
        logger.warning("Plausibility scoring failed for %s: %s", item["id"], e)
        return fallback

    scores = result.get("scores")
    if not isinstance(scores, list) or len(scores) != n:
        logger.warning(
            "Plausibility returned %d scores for %d candidates (%s), using fallback",
            len(scores) if isinstance(scores, list) else 0, n, item["id"],
        )
        return fallback

    # Clamp to [0, 1]
    return [max(0.0, min(1.0, float(s))) for s in scores]


# ---------------------------------------------------------------------------
# Selection strategies
# ---------------------------------------------------------------------------

def select_by_strategy(
    candidates: list[dict[str, Any]],
    strategy: str,
    answers: list[tuple[str, bool]],
    seed: int = 42,
) -> int:
    """Select a candidate index using the given strategy."""
    if strategy == "single_shot":
        return 0

    if strategy == "random":
        rng = rand_module.Random(seed)
        return rng.randint(0, len(candidates) - 1)

    if strategy == "rf":
        return int(np.argmax([c["rf_weighted"] for c in candidates]))

    if strategy == "plausibility":
        return int(np.argmax([c.get("plausibility", 0.5) for c in candidates]))

    raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------

def run_signal_trial(
    item: DatasetItem,
    regime: str = "R2",
    k: int = 5,
    temperature: float = 0.7,
    model: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full signal-comparison trial for one item."""
    # Step 1: Generate candidates with RF scores
    candidates = generate_candidates(item, regime, k, temperature, model)

    if not candidates:
        return {
            "item_id": item["id"],
            "domain": item["domain"],
            "regime": regime,
            "n_candidates": 0,
            "candidates": [],
            "strategies": {},
            "error": "no valid candidates",
        }

    # Step 2: Plausibility scoring
    plausibility_scores = score_plausibility(item, candidates, model)
    for c, p in zip(candidates, plausibility_scores):
        c["plausibility"] = p

    # Step 3: Select candidates per strategy and generate answers only for selected
    strategies = {}
    answer_cache: dict[int, tuple[str, bool]] = {}

    for strategy in STRATEGIES:
        idx = select_by_strategy(candidates, strategy, [], seed=seed)
        selected = candidates[idx]

        if idx in answer_cache:
            pred_answer, correct = answer_cache[idx]
        else:
            try:
                phase2_prompt = build_ce_phase2_prompt(item, selected["state"])
                raw_output = call_llm(phase2_prompt, model=model)
                pred_answer = parse_answer(raw_output, item["answer_choices"])
                correct = _score_answer(item, pred_answer)
            except Exception as e:
                logger.warning("Answer generation failed for %s strategy %s: %s", item["id"], strategy, e)
                pred_answer, correct = "", False
            answer_cache[idx] = (pred_answer, correct)

        strategies[strategy] = {
            "index": idx,
            "correct": correct,
            "predicted_answer": pred_answer,
            "rf_weighted": selected["rf_weighted"],
            "rf_uniform": selected["rf_uniform"],
            "plausibility": selected.get("plausibility", 0.5),
            "source": selected["source"],
        }

    # Agreement metrics
    rf_idx = strategies["rf"]["index"]
    plaus_idx = strategies["plausibility"]["index"]

    return {
        "item_id": item["id"],
        "domain": item["domain"],
        "regime": regime,
        "n_candidates": len(candidates),
        "candidates": [
            {
                "source": c["source"],
                "rf_weighted": c["rf_weighted"],
                "rf_uniform": c["rf_uniform"],
                "plausibility": c.get("plausibility", 0.5),
            }
            for c in candidates
        ],
        "rf_variance": float(np.var([c["rf_weighted"] for c in candidates])),
        "plausibility_variance": float(np.var(plausibility_scores)),
        "rf_plausibility_agree": rf_idx == plaus_idx,
        "strategies": strategies,
    }


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def _checkpoint_path(output_dir: str) -> Path:
    return Path(output_dir) / "checkpoint.jsonl"


def _load_completed(output_dir: str) -> set[str]:
    cp = _checkpoint_path(output_dir)
    completed = set()
    if cp.exists():
        with open(cp, "r") as f:
            for line in f:
                try:
                    trial = json.loads(line)
                    completed.add(trial["item_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def _save_result(result: dict, output_dir: str) -> None:
    cp = _checkpoint_path(output_dir)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "a") as f:
        f.write(json.dumps(result, default=str) + "\n")


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_signal_experiment(
    items: list[DatasetItem],
    regime: str = "R2",
    k: int = 5,
    temperature: float = 0.7,
    model: str | None = None,
    output_dir: str = OUTPUT_DIR,
    seed: int = 42,
) -> list[dict]:
    """Run signal-comparison experiment with checkpointing and per-domain caps."""
    completed = _load_completed(output_dir)
    results = []
    total = len(items)
    done = 0

    # Count already-completed items per domain
    domain_counts: dict[str, int] = {}
    cp = _checkpoint_path(output_dir)
    if cp.exists():
        with open(cp, "r") as f:
            for line in f:
                try:
                    trial = json.loads(line)
                    d = trial.get("domain", "")
                    domain_counts[d] = domain_counts.get(d, 0) + 1
                except (json.JSONDecodeError, KeyError):
                    continue

    logger.info(
        "Starting signal-comparison experiment: %d items, regime=%s, k=%d, temp=%.1f",
        total, regime, k, temperature,
    )
    logger.info("Domain caps: %s | Already completed: %s", DOMAIN_CAPS, domain_counts)

    for item in items:
        domain = item["domain"]

        # Enforce per-domain cap
        cap = DOMAIN_CAPS.get(domain, 999)
        if domain_counts.get(domain, 0) >= cap:
            continue

        if item["id"] in completed:
            done += 1
            continue

        try:
            result = run_signal_trial(
                item, regime=regime, k=k, temperature=temperature,
                model=model, seed=seed,
            )
            results.append(result)
            _save_result(result, output_dir)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            done += 1

            if done % 25 == 0:
                logger.info("Signal-comparison progress: %d new | per-domain: %s", done, domain_counts)

        except Exception as e:
            logger.error("Failed signal trial for %s: %s", item["id"], e)
            continue

    logger.info("Signal-comparison experiment complete: %d new trials | per-domain: %s", len(results), domain_counts)
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_signal_results(
    results: list[dict] | None = None,
    output_dir: str = OUTPUT_DIR,
) -> dict[str, Any]:
    """Compute summary statistics, win/loss tables, and generate plots."""
    if results is None:
        cp = _checkpoint_path(output_dir)
        results = [json.loads(line) for line in open(cp)]

    if not results:
        return {"error": "No results"}

    import pandas as pd

    valid = [r for r in results if r.get("strategies") and "rf" in r["strategies"]]
    analysis: dict[str, Any] = {"n_total": len(results), "n_valid": len(valid)}

    # --- Per-strategy summary (overall) ---
    for strategy in STRATEGIES:
        accs = [r["strategies"][strategy]["correct"] for r in valid if strategy in r["strategies"]]
        rfs = [r["strategies"][strategy]["rf_weighted"] for r in valid if strategy in r["strategies"]]
        plaus = [r["strategies"][strategy]["plausibility"] for r in valid if strategy in r["strategies"]]
        if accs:
            analysis[f"{strategy}_accuracy"] = float(np.mean(accs))
            analysis[f"{strategy}_avg_rf"] = float(np.mean(rfs))
            analysis[f"{strategy}_avg_plausibility"] = float(np.mean(plaus))
            analysis[f"{strategy}_n"] = len(accs)

    # --- Per-domain breakdown ---
    domains = sorted(set(r["domain"] for r in valid))
    for domain in domains:
        dom = [r for r in valid if r["domain"] == domain]
        for strategy in STRATEGIES:
            accs = [r["strategies"][strategy]["correct"] for r in dom if strategy in r["strategies"]]
            rfs = [r["strategies"][strategy]["rf_weighted"] for r in dom if strategy in r["strategies"]]
            plaus = [r["strategies"][strategy]["plausibility"] for r in dom if strategy in r["strategies"]]
            if accs:
                analysis[f"{domain}_{strategy}_accuracy"] = float(np.mean(accs))
                analysis[f"{domain}_{strategy}_avg_rf"] = float(np.mean(rfs))
                analysis[f"{domain}_{strategy}_avg_plausibility"] = float(np.mean(plaus))
                analysis[f"{domain}_{strategy}_n"] = len(accs)

    # --- Win/Loss: RF vs each alternative ---
    for alt in ["plausibility", "single_shot", "random"]:
        wins = sum(
            1 for r in valid
            if r["strategies"].get("rf", {}).get("correct", False)
            and not r["strategies"].get(alt, {}).get("correct", True)
        )
        losses = sum(
            1 for r in valid
            if not r["strategies"].get("rf", {}).get("correct", True)
            and r["strategies"].get(alt, {}).get("correct", False)
        )
        analysis[f"rf_wins_vs_{alt}"] = wins
        analysis[f"rf_losses_vs_{alt}"] = losses
        analysis[f"rf_net_vs_{alt}"] = wins - losses

    # --- Agreement rates ---
    analysis["rf_plausibility_agree_pct"] = float(np.mean(
        [r.get("rf_plausibility_agree", False) for r in valid]
    ))

    # --- Plausibility score distribution ---
    all_plaus = []
    for r in valid:
        for c in r.get("candidates", []):
            all_plaus.append(c.get("plausibility", 0.5))
    if all_plaus:
        analysis["plausibility_mean"] = float(np.mean(all_plaus))
        analysis["plausibility_std"] = float(np.std(all_plaus))
        analysis["plausibility_min"] = float(np.min(all_plaus))
        analysis["plausibility_max"] = float(np.max(all_plaus))

    # --- RF variance ---
    rf_variances = [r.get("rf_variance", 0) for r in valid]
    analysis["avg_rf_variance"] = float(np.mean(rf_variances))

    # --- Save outputs ---
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Summary CSV
    summary_rows = []
    for domain in ["all"] + domains:
        items_for_domain = valid if domain == "all" else [r for r in valid if r["domain"] == domain]
        for strategy in STRATEGIES:
            prefix = f"{domain}_" if domain != "all" else ""
            key_acc = f"{prefix}{strategy}_accuracy"
            key_rf = f"{prefix}{strategy}_avg_rf"
            key_plaus = f"{prefix}{strategy}_avg_plausibility"
            key_n = f"{prefix}{strategy}_n"
            if key_acc in analysis:
                summary_rows.append({
                    "domain": domain,
                    "strategy": strategy,
                    "accuracy": analysis[key_acc],
                    "avg_rf": analysis[key_rf],
                    "avg_plausibility": analysis[key_plaus],
                    "n": analysis[key_n],
                })
    pd.DataFrame(summary_rows).to_csv(out / "signal_comparison_summary.csv", index=False)

    # JSON report
    with open(out / "signal_comparison_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Plots
    _plot_strategy_comparison(summary_rows, str(out / "signal_comparison.png"))
    _plot_winloss(analysis, str(out / "signal_winloss.png"))

    logger.info("Signal-comparison analysis saved to %s", out)
    return analysis


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_strategy_comparison(summary_rows: list[dict], output_path: str) -> None:
    """Grouped bar chart: accuracy by strategy, faceted by domain."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not summary_rows:
        return

    df = __import__("pandas").DataFrame(summary_rows)
    domains = [d for d in df["domain"].unique() if d != "all"]

    fig, axes = plt.subplots(1, len(domains) + 1, figsize=(6 * (len(domains) + 1), 5), sharey=True)
    if not hasattr(axes, "__iter__"):
        axes = [axes]

    colors = {
        "single_shot": "#95a5a6",
        "random": "#f39c12",
        "rf": "#2ecc71",
        "plausibility": "#3498db",
    }
    labels = {
        "single_shot": "Single-shot",
        "random": "Random",
        "rf": "RF",
        "plausibility": "Plausibility",
    }

    for ax, domain in zip(axes, ["all"] + domains):
        dom_df = df[df["domain"] == domain]
        strategies = dom_df["strategy"].tolist()
        accs = dom_df["accuracy"].tolist()

        x = range(len(strategies))
        bars = ax.bar(x, accs, color=[colors.get(s, "#bdc3c7") for s in strategies],
                       edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(s, s) for s in strategies], fontsize=9, rotation=30, ha="right")
        ax.set_title(domain if domain != "all" else "Overall", fontsize=13)
        ax.set_ylim(0, 1.05)

        for bar, acc in zip(bars, accs):
            ax.annotate(f"{acc:.1%}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 6),
                        fontsize=9, ha="center")

    axes[0].set_ylabel("Accuracy", fontsize=12)
    fig.suptitle("Accuracy by Selection Signal", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


def _plot_winloss(analysis: dict, output_path: str) -> None:
    """Bar chart showing RF win/loss vs each alternative."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alternatives = ["plausibility", "single_shot", "random"]
    labels_map = {
        "plausibility": "Plausibility",
        "single_shot": "Single-shot",
        "random": "Random",
    }

    wins = [analysis.get(f"rf_wins_vs_{a}", 0) for a in alternatives]
    losses = [-analysis.get(f"rf_losses_vs_{a}", 0) for a in alternatives]
    alt_labels = [labels_map[a] for a in alternatives]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(alternatives))
    ax.bar(x, wins, color="#2ecc71", edgecolor="black", alpha=0.85, label="RF wins")
    ax.bar(x, losses, color="#e74c3c", edgecolor="black", alpha=0.85, label="RF losses")
    ax.set_xticks(x)
    ax.set_xticklabels(alt_labels, fontsize=11)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("RF Win/Loss vs Alternative Signals", fontsize=14)
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.legend(fontsize=10)

    for i, (w, l) in enumerate(zip(wins, losses)):
        ax.annotate(f"+{w}", (i, w), textcoords="offset points", xytext=(0, 6),
                    fontsize=9, ha="center", color="#27ae60")
        ax.annotate(f"{l}", (i, l), textcoords="offset points", xytext=(0, -14),
                    fontsize=9, ha="center", color="#c0392b")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys
    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(description="RF vs Standard Selection Signals (Exp 5)")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run experiment")
    run_p.add_argument("--regime", default="R2")
    run_p.add_argument("--k", type=int, default=5)
    run_p.add_argument("--temperature", type=float, default=0.7)
    run_p.add_argument("--model", default=None)
    run_p.add_argument("--output-dir", default=OUTPUT_DIR)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--max-items", type=int, default=None,
                        help="Limit total items (for testing)")

    analyze_p = sub.add_parser("analyze", help="Analyze results")
    analyze_p.add_argument("--output-dir", default=OUTPUT_DIR)

    args = parser.parse_args()

    if args.command == "run":
        from datasets import generate_all
        items = generate_all()
        # Filter to base variants only (no noisy/reordered/paraphrased)
        items = [it for it in items if it["variant"] == "base"]
        if args.max_items:
            items = items[:args.max_items]
        logger.info("Loaded %d items", len(items))

        run_signal_experiment(
            items,
            regime=args.regime,
            k=args.k,
            temperature=args.temperature,
            model=args.model,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        analyze_signal_results(output_dir=args.output_dir)

    elif args.command == "analyze":
        analysis = analyze_signal_results(output_dir=args.output_dir)
        # Print summary table
        print("\n=== Signal Comparison Results ===\n")
        print(f"{'Method':<15} {'Accuracy':>10} {'Avg RF':>10} {'Avg Plaus':>10}")
        print("-" * 50)
        for s in STRATEGIES:
            acc = analysis.get(f"{s}_accuracy", 0)
            rf = analysis.get(f"{s}_avg_rf", 0)
            pl = analysis.get(f"{s}_avg_plausibility", 0)
            print(f"{s:<15} {acc:>9.1%} {rf:>10.3f} {pl:>10.3f}")

        print(f"\n=== Win/Loss (RF vs alternatives) ===\n")
        for alt in ["plausibility", "single_shot", "random"]:
            w = analysis.get(f"rf_wins_vs_{alt}", 0)
            l = analysis.get(f"rf_losses_vs_{alt}", 0)
            print(f"RF vs {alt:<15}: wins={w}, losses={l}, net={w - l}")

        print(f"\nAgreement: RF-Plausibility={analysis.get('rf_plausibility_agree_pct', 0):.1%}")

    else:
        parser.print_help()
        sys.exit(1)
