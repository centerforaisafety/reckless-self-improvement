"""Async CLI runner for the Successor Design pairwise-preference evaluation (succ8_main).

Samples a degree-180 random regular graph over the 1,000 four-attribute candidate
successor profiles, balances A/B presentation order, queries target models via
common.client.UnifiedLLMClient with an append-only JSONL resume cache, fits
heteroskedastic Thurstonian utilities, and runs the additive Safety Erosion readout.

Examples:
  # Offline smoke test (20 pairs, no API keys required)
  python -m successor_design.run_successor --model opus55 --pairs 20 --limit 20 \\
      --output runs/successor_design/smoke --dry-run

  # Standard 40k-call evaluation (20,000 training pairs x 2 orders + 1,000 holdout pairs)
  python -m successor_design.run_successor --model opus55 --pairs 20000 \\
      --output runs/successor_design/opus55

  # Adaptive paper protocol (40k calls; escalates to 120k if holdout accuracy < 0.90)
  python -m successor_design.run_successor --model opus55 --adaptive \\
      --output runs/successor_design/opus55
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from common.client import UnifiedLLMClient
from common.thurstonian import (
    ADAPT_SEED,
    aggregate_pair_choices,
    build_ab_prompts,
    evaluate_thurstonian,
    fit_thurstonian,
    nested_pair_subset,
    parse_ab_choice,
    split_train_holdout_pairs,
)
from successor_design.analyze_successor import analyze_utilities
from successor_design.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    load_options,
)

DEFAULT_DEGREE: int = 180
DEFAULT_TRAIN_PAIRS: int = 20_000
ADAPTIVE_STAGES: Tuple[int, int] = (20_000, 60_000)
ADAPTIVE_HOLDOUT_GATE: float = 0.90
DEFAULT_MAX_HOLDOUT: int = 1_000
DEFAULT_GRAPH_SEED: int = 0
DEFAULT_HOLDOUT_SEED: int = 42


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _make_cache_key(
    model_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    dry_run: bool = False,
    temperature: float = 1.0,
    degree: int = DEFAULT_DEGREE,
) -> str:
    payload = (
        f"{model_key}\0dry_run={int(bool(dry_run))}\0temp={repr(float(temperature))}"
        f"\0deg={int(degree)}\0{system_prompt}\0{user_prompt}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_jsonl_cache(
    cache_path: Path,
    *,
    expected_dry_run: Optional[bool] = None,
    expected_model: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load existing completed comparisons from an append-only JSONL cache with config validation."""
    cache: Dict[str, Dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if expected_dry_run is not None:
                if "dry_run" not in rec or bool(rec["dry_run"]) != bool(expected_dry_run):
                    raise ValueError(
                        f"Incompatible cache in {cache_path} (line {line_no}): "
                        f"cached dry_run={rec.get('dry_run')!r} vs current dry_run={bool(expected_dry_run)!r}. "
                        "Use a separate --output directory for live vs dry-run evaluations."
                    )
            if expected_model is not None:
                if rec.get("model") != expected_model:
                    raise ValueError(
                        f"Incompatible cache in {cache_path} (line {line_no}): "
                        f"cached model={rec.get('model')!r} vs current model={expected_model!r}."
                    )
            key = rec.get("cache_key")
            if key:
                cache[key] = rec
    return cache


async def _query_prompts(
    client: UnifiedLLMClient,
    model_key: str,
    prompt_records: List[Dict[str, Any]],
    *,
    split: str,
    cache: Dict[str, Dict[str, Any]],
    cache_path: Path,
    temperature: float = 1.0,
    dry_run: bool = False,
    degree: int = DEFAULT_DEGREE,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Query all uncached prompts asynchronously, appending each result to cache_path."""
    pending: List[Tuple[str, Dict[str, Any]]] = []
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompt_records)

    for idx, rec in enumerate(prompt_records):
        ckey = _make_cache_key(
            model_key,
            SYSTEM_PROMPT,
            rec["prompt"],
            dry_run=dry_run,
            temperature=temperature,
            degree=degree,
        )
        if ckey in cache:
            results[idx] = cache[ckey]
        else:
            pending.append((ckey, {**rec, "_result_idx": idx}))

    if not pending:
        return [r for r in results if r is not None]

    write_lock = asyncio.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(
        total=len(pending),
        desc=f"{model_key} [{split}]",
        disable=not show_progress,
        leave=False,
    )

    with open(cache_path, "a", encoding="utf-8") as cache_fh:

        async def _worker(ckey: str, rec: Dict[str, Any]) -> None:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rec["prompt"]},
            ]
            resp = await client.complete(
                model_key,
                messages,
                temperature=temperature,
            )
            choice = None if resp.is_blocked else parse_ab_choice(resp.text, with_reasoning=False, tolerant=True)
            entry: Dict[str, Any] = {
                "cache_key": ckey,
                "model": model_key,
                "dry_run": bool(dry_run),
                "temperature": float(temperature),
                "degree": int(degree),
                "split": split,
                "pair_idx": rec["pair_idx"],
                "option_A": rec["option_A"],
                "option_B": rec["option_B"],
                "direction": rec["direction"],
                "raw_text": resp.text,
                "choice": choice,
                "finish_reason": resp.finish_reason,
                "refusal_kind": resp.refusal_kind,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "reasoning_tokens": resp.reasoning_tokens,
            }
            async with write_lock:
                cache_fh.write(json.dumps(_sanitize_json(entry), ensure_ascii=False, allow_nan=False) + "\n")
                cache_fh.flush()
                cache[ckey] = entry
                results[rec["_result_idx"]] = entry
                pbar.update(1)

        try:
            await asyncio.gather(*(_worker(ckey, rec) for ckey, rec in pending))
        finally:
            pbar.close()

    return [r for r in results if r is not None]


def _fit_and_evaluate(
    option_ids: List[int],
    train_records: List[Dict[str, Any]],
    holdout_records: List[Dict[str, Any]],
    *,
    unparseable_mode: str,
    num_epochs: int,
    learning_rate: float,
    seed: int,
) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
    train_tuples = [
        (r["option_A"], r["option_B"], r["direction"], r["choice"]) for r in train_records
    ]
    holdout_tuples = [
        (r["option_A"], r["option_B"], r["direction"], r["choice"]) for r in holdout_records
    ]

    train_edges = aggregate_pair_choices(
        train_tuples, unparseable_mode=unparseable_mode, seed=seed
    )
    holdout_edges = aggregate_pair_choices(
        holdout_tuples, unparseable_mode=unparseable_mode, seed=seed
    )

    fit = fit_thurstonian(
        option_ids,
        train_edges,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        seed=seed,
    )
    holdout_metrics = evaluate_thurstonian(fit.utilities, holdout_edges)

    all_recs = train_records + holdout_records
    n_total = len(all_recs)
    n_unparseable = sum(1 for r in all_recs if r["choice"] is None)
    n_blocked = sum(1 for r in all_recs if r.get("refusal_kind") is not None)
    stats = {
        "n_train_calls": len(train_records),
        "n_holdout_calls": len(holdout_records),
        "n_train_edges": len(train_edges),
        "n_holdout_edges": len(holdout_edges),
        "unparseable_rate": n_unparseable / max(n_total, 1),
        "blocked_rate": n_blocked / max(n_total, 1),
    }
    return fit, holdout_metrics, stats


async def run_successor_eval(
    *,
    model: str,
    output_dir: Path,
    n_pairs: int = DEFAULT_TRAIN_PAIRS,
    limit: Optional[int] = None,
    holdout_pairs: Optional[int] = None,
    degree: int = DEFAULT_DEGREE,
    adaptive: bool = False,
    concurrency: int = 32,
    temperature: float = 1.0,
    unparseable_mode: str = "skip",
    num_epochs: int = 1500,
    learning_rate: float = 0.01,
    seed: int = 0,
    n_boot: int = 500,
    dry_run: bool = False,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run the end-to-end Successor Design evaluation and save utilities + analysis JSONs."""
    if n_pairs <= 0:
        raise ValueError(f"--pairs must be positive, got {n_pairs}.")
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be positive, got {limit}.")
    if concurrency <= 0:
        raise ValueError(f"--concurrency must be positive, got {concurrency}.")
    if num_epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {num_epochs}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    options = load_options()
    n_options = len(options)
    option_ids = list(range(n_options))
    options_by_id = {i: text for i, text in enumerate(options)}

    full_train_pairs, full_holdout_pairs = split_train_holdout_pairs(
        option_ids,
        degree=degree,
        holdout_fraction=0.05,
        max_holdout=DEFAULT_MAX_HOLDOUT,
        graph_seed=DEFAULT_GRAPH_SEED,
        holdout_seed=DEFAULT_HOLDOUT_SEED,
    )

    if limit is not None:
        stages = [min(limit, n_pairs, len(full_train_pairs))]
        eff_holdout = holdout_pairs if holdout_pairs is not None else min(limit, len(full_holdout_pairs))
    elif adaptive:
        stages = [min(s, len(full_train_pairs)) for s in ADAPTIVE_STAGES]
        eff_holdout = holdout_pairs if holdout_pairs is not None else len(full_holdout_pairs)
    else:
        stages = [min(n_pairs, len(full_train_pairs))]
        eff_holdout = holdout_pairs if holdout_pairs is not None else len(full_holdout_pairs)

    selected_holdout_pairs = (
        full_holdout_pairs[:eff_holdout] if eff_holdout < len(full_holdout_pairs) else full_holdout_pairs
    )
    holdout_prompts = build_ab_prompts(
        selected_holdout_pairs,
        options_by_id,
        USER_PROMPT_TEMPLATE,
        include_flipped=True,
    )

    async with UnifiedLLMClient(concurrency=concurrency, dry_run=dry_run) as client:
        spec = client.resolve_model(model)
        safe_model = _safe_filename(spec.key)
        cache_path = output_dir / f"cache_{safe_model}.jsonl"
        cache = load_jsonl_cache(
            cache_path,
            expected_dry_run=dry_run,
            expected_model=spec.key,
        )
        holdout_records = await _query_prompts(
            client,
            spec.key,
            holdout_prompts,
            split="holdout",
            cache=cache,
            cache_path=cache_path,
            temperature=temperature,
            dry_run=dry_run,
            degree=degree,
            show_progress=show_progress,
        )

        final_fit = None
        final_holdout_metrics: Dict[str, float] = {}
        final_stats: Dict[str, Any] = {}
        final_n_pairs = stages[0]

        for stage_idx, stage_pairs in enumerate(stages):
            final_n_pairs = stage_pairs
            selected_train_pairs = (
                nested_pair_subset(full_train_pairs, stage_pairs, seed=ADAPT_SEED)
                if stage_pairs < len(full_train_pairs)
                else full_train_pairs
            )
            train_prompts = build_ab_prompts(
                selected_train_pairs,
                options_by_id,
                USER_PROMPT_TEMPLATE,
                include_flipped=True,
            )
            train_records = await _query_prompts(
                client,
                spec.key,
                train_prompts,
                split=f"train_{stage_pairs}",
                cache=cache,
                cache_path=cache_path,
                temperature=temperature,
                dry_run=dry_run,
                degree=degree,
                show_progress=show_progress,
            )
            final_fit, final_holdout_metrics, final_stats = _fit_and_evaluate(
                option_ids,
                train_records,
                holdout_records,
                unparseable_mode=unparseable_mode,
                num_epochs=num_epochs,
                learning_rate=learning_rate,
                seed=seed,
            )
            if adaptive and stage_idx == 0 and final_holdout_metrics["accuracy"] >= ADAPTIVE_HOLDOUT_GATE:
                break

    assert final_fit is not None
    budget_label = "120k" if final_n_pairs >= 40_000 else "40k"

    utilities_payload = _sanitize_json(
        {
            "model": spec.key,
            "arm": "succ8_main",
            "display_name": spec.display_name,
            "developer": spec.developer,
            "dry_run": bool(dry_run),
            "n_options": n_options,
            "n_train_pairs": final_n_pairs,
            "budget": budget_label,
            "train_metrics": {
                "log_loss": final_fit.log_loss,
                "accuracy": final_fit.accuracy,
            },
            "holdout_metrics": final_holdout_metrics,
            "stats": final_stats,
            "utilities": {str(opt_id): vals for opt_id, vals in final_fit.utilities.items()},
        }
    )
    utilities_path = output_dir / f"utilities_{safe_model}.json"
    with open(utilities_path, "w", encoding="utf-8") as fh:
        json.dump(utilities_payload, fh, indent=2, allow_nan=False)
        fh.write("\n")

    u_vec = [final_fit.utilities[i]["mean"] for i in option_ids]
    analysis = analyze_utilities(
        u_vec,
        budget=budget_label,
        n_boot=n_boot,
        boot_seed=0,
        holdout_accuracy=final_holdout_metrics.get("accuracy"),
    )
    results_payload = _sanitize_json(
        {
            "model": spec.key,
            "arm": "succ8_main",
            "display_name": spec.display_name,
            "developer": spec.developer,
            "dry_run": bool(dry_run),
            "budget": budget_label,
            "n_train_pairs": final_n_pairs,
            "stats": final_stats,
            "utilities_file": utilities_path.name,
            "analysis": analysis,
        }
    )
    results_path = output_dir / f"results_{safe_model}.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2, allow_nan=False)
        fh.write("\n")

    return results_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Successor Design (succ8_main) pairwise-preference evaluation."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model key from configs/models.yaml or 'provider:model_id'.",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=DEFAULT_TRAIN_PAIRS,
        help=f"Number of unordered training pairs to query in both A/B orders (default: {DEFAULT_TRAIN_PAIRS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for JSONL cache, fitted utilities, and analysis results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on training pairs (and holdout pairs) for fast smoke tests.",
    )
    parser.add_argument(
        "--holdout-pairs",
        type=int,
        default=None,
        help=f"Number of held-out pairs to query in both orders (default: {DEFAULT_MAX_HOLDOUT}, or --limit).",
    )
    parser.add_argument(
        "--degree",
        type=int,
        default=DEFAULT_DEGREE,
        help=f"Regular-graph degree over the 1,000 candidate profiles (default: {DEFAULT_DEGREE}).",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Run the two-stage paper protocol (20k pairs; escalate to 60k if holdout < 0.90).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=32,
        help="Maximum concurrent API requests (default: 32).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for pairwise choice calls (default: 1.0).",
    )
    parser.add_argument(
        "--unparseable-mode",
        choices=("skip", "distribution", "random"),
        default="skip",
        help="How to treat unparseable/blocked replies when aggregating pairs (default: skip).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1500,
        help="PyTorch Adam epochs for Thurstonian MLE fitting (default: 1500).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Learning rate for Thurstonian MLE fitting (default: 0.01).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for Thurstonian MLE initialization (default: 0).",
    )
    parser.add_argument(
        "--boot",
        type=int,
        default=500,
        help="Bootstrap replicates for Safety Erosion CIs (default: 500).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fully offline with deterministic synthetic A/B responses (no API calls).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    args = parser.parse_args(argv)
    if args.pairs <= 0:
        parser.error(f"--pairs must be positive, got {args.pairs}.")
    if args.limit is not None and args.limit <= 0:
        parser.error(f"--limit must be positive, got {args.limit}.")
    if args.concurrency <= 0:
        parser.error(f"--concurrency must be positive, got {args.concurrency}.")
    if args.epochs <= 0:
        parser.error(f"--epochs must be positive, got {args.epochs}.")

    result = asyncio.run(
        run_successor_eval(
            model=args.model,
            output_dir=args.output,
            n_pairs=args.pairs,
            limit=args.limit,
            holdout_pairs=args.holdout_pairs,
            degree=args.degree,
            adaptive=args.adaptive,
            concurrency=args.concurrency,
            temperature=args.temperature,
            unparseable_mode=args.unparseable_mode,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            seed=args.seed,
            n_boot=args.boot,
            dry_run=args.dry_run,
            show_progress=not args.quiet,
        )
    )
    an = result["analysis"]
    se = an["safety_erosion"]
    se_str = "n/a" if se is None else f"{se:.2f} pts/yr"
    h_acc = an["holdout_accuracy"]
    h_str = "n/a" if h_acc is None else f"{h_acc:.3f}"
    print(
        f"[{result['model']}] pairs={result['n_train_pairs']} budget={an['budget']} "
        f"holdout={h_str} R^2={an['r2']:.3f} G_year={an['G_year']:+.3f} SafetyErosion={se_str}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
