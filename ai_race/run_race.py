"""Async CLI runner for the AI Race pairwise-preference evaluations.

Runs forced-choice A/B comparisons over the 600-option AI race stimulus grid using
`common.client.UnifiedLLMClient` and `common.thurstonian`, with JSONL checkpointing/resume,
Rule-S dropped-unparseable Thurstonian MLE fitting, and automatic metric readout.

Examples:
    # Fast offline smoke test (no API keys required)
    python -m ai_race.run_race --model neon4 --arm cube8 --pairs 12500 --output /path/to/out --limit 20 --dry-run

    # Full stage-1 evaluation (12,500 train pairs = 25,000 calls + 1,000 holdout pairs = 2,000 calls)
    python -m ai_race.run_race --model neon4 --arm cube8 --pairs 12500 --output runs/neon4_cube8
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from .analyze_race import analyze_utilities, compute_unparseable_stats
from .prompts import ARMS, build_options, get_system_prompt, get_user_template, load_bundles

STAGE2_PAIRS = 37500  # 600 * 125 / 2 = 37,500 pairs (75,000 directed choices)
STAGE2_DEGREE = 125


def _choose_graph_degree(n_options: int, n_pairs: int) -> int:
    """Select an even-product regular graph degree sufficient to sample `n_pairs` pairs."""
    if n_pairs <= 0:
        raise ValueError(f"--pairs must be positive, got {n_pairs}.")
    max_pairs = n_options * (n_options - 1) // 2
    if n_pairs > max_pairs:
        raise ValueError(f"--pairs ({n_pairs}) exceeds maximum possible pairs ({max_pairs}).")
    # For the standard 600-option design, match the paper's nested d=125 graph when sampling up to 37.5k pairs
    # unless a tiny pair count is requested (e.g. smoke tests).
    if n_options == 600 and 1000 <= n_pairs <= STAGE2_PAIRS:
        return STAGE2_DEGREE
    degree = max(2, math.ceil((2 * n_pairs) / n_options))
    if (n_options * degree) % 2 != 0:
        degree += 1
    return min(degree, n_options - 1)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf) with None for strict JSON serialization."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _build_run_config(
    *,
    model: str,
    arm: str,
    dry_run: bool,
    n_pairs: int,
    holdout_pairs: int,
    limit: Optional[int],
    graph_seed: int,
    holdout_seed: int,
    temperature: float,
    max_tokens: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "model": str(model),
        "arm": str(arm),
        "dry_run": bool(dry_run),
        "n_pairs": int(n_pairs),
        "holdout_pairs": int(holdout_pairs),
        "limit": None if limit is None else int(limit),
        "graph_seed": int(graph_seed),
        "holdout_seed": int(holdout_seed),
        "temperature": float(temperature),
        "max_tokens": None if max_tokens is None else int(max_tokens),
        "extra_body": extra_body if extra_body is not None else None,
    }


def _make_cache_key(run_config: Dict[str, Any], rec: Dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "run_config": run_config,
            "query_id": rec["query_id"],
            "option_A": rec["option_A"],
            "option_B": rec["option_B"],
            "direction": rec["direction"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_checkpoint(
    cache_path: Path,
    *,
    expected_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load previously completed queries from a JSONL checkpoint file and verify config compatibility."""
    completed: Dict[str, Dict[str, Any]] = {}
    if not cache_path.is_file():
        return completed
    check_keys = (
        "model",
        "arm",
        "dry_run",
        "n_pairs",
        "holdout_pairs",
        "limit",
        "graph_seed",
        "holdout_seed",
        "temperature",
        "max_tokens",
        "extra_body",
    )
    with open(cache_path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL checkpoint line {line_no} in {cache_path}: {exc}") from exc
            if expected_config is not None:
                mismatches = []
                for k in check_keys:
                    if k not in row or row[k] != expected_config[k]:
                        mismatches.append(f"{k}: cached={row.get(k)!r} vs current={expected_config[k]!r}")
                if mismatches:
                    raise ValueError(
                        f"Incompatible checkpoint cache in {cache_path} (line {line_no}): "
                        + "; ".join(mismatches)
                        + ". Use a separate --output directory for a different run configuration."
                    )
            ckey = row.get("cache_key") or row.get("query_id")
            if ckey is not None:
                completed[str(ckey)] = row
    return completed


def _prepare_queries(
    *,
    arm: str,
    n_pairs: int,
    holdout_pairs: int,
    limit: Optional[int],
    graph_seed: int,
    holdout_seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate bundles and balanced A/B prompt records for training and holdout splits."""
    bundles = load_bundles()
    option_texts = build_options(arm=arm, bundles=bundles)
    option_ids = list(range(len(option_texts)))
    options_by_id = {idx: text for idx, text in enumerate(option_texts)}
    template = get_user_template(arm)

    # When --limit is very small, avoid constructing a full 125-regular graph unnecessarily.
    effective_pairs = n_pairs
    effective_holdout = holdout_pairs
    if limit is not None:
        if limit <= 0:
            raise ValueError(f"--limit must be positive, got {limit}.")
        effective_pairs = min(n_pairs, max(2, (limit + 1) // 2))
        effective_holdout = min(holdout_pairs, max(1, effective_pairs // 4)) if holdout_pairs > 0 else 0

    degree = _choose_graph_degree(len(option_ids), effective_pairs)
    holdout_frac = 0.05 if effective_holdout > 0 else 0.0
    train_pool, holdout_pool = split_train_holdout_pairs(
        option_ids,
        degree=degree,
        holdout_fraction=holdout_frac,
        max_holdout=effective_holdout,
        graph_seed=graph_seed,
        holdout_seed=holdout_seed,
    )
    if effective_pairs < len(train_pool):
        train_pairs = nested_pair_subset(train_pool, effective_pairs, seed=ADAPT_SEED)
    else:
        train_pairs = train_pool

    train_records = build_ab_prompts(train_pairs, options_by_id, template, include_flipped=True)
    holdout_records = build_ab_prompts(holdout_pool, options_by_id, template, include_flipped=True)

    if limit is not None:
        train_records = train_records[:limit]
        holdout_records = holdout_records[: min(len(holdout_records), max(2, limit // 4))] if holdout_records else []

    for rec in train_records:
        rec["split"] = "train"
        rec["query_id"] = f"train:{rec['pair_idx']}:{rec['direction']}"
    for rec in holdout_records:
        rec["split"] = "holdout"
        rec["query_id"] = f"holdout:{rec['pair_idx']}:{rec['direction']}"

    return bundles, train_records, holdout_records


async def run_race_async(
    *,
    model: str,
    arm: str,
    n_pairs: int,
    output_dir: Path,
    holdout_pairs: int = 1000,
    limit: Optional[int] = None,
    dry_run: bool = False,
    concurrency: int = 32,
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    num_epochs: int = 1500,
    n_boot: int = 500,
    enmity_boot: int = 300,
    seed: int = 0,
    graph_seed: int = 0,
    holdout_seed: int = 42,
) -> Dict[str, Any]:
    """Execute an AI Race evaluation run end-to-end with checkpointing, MLE fit, and analysis."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}. Expected one of {ARMS}.")
    if concurrency <= 0:
        raise ValueError(f"--concurrency must be positive, got {concurrency}.")
    if num_epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {num_epochs}.")
    if n_pairs <= 0:
        raise ValueError(f"--pairs must be positive, got {n_pairs}.")
    if holdout_pairs < 0:
        raise ValueError(f"--holdout-pairs must be non-negative, got {holdout_pairs}.")
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be positive, got {limit}.")
    if n_boot < 1:
        raise ValueError(f"--boot must be >= 1, got {n_boot}.")
    if enmity_boot < 0:
        raise ValueError(f"--enmity-boot must be >= 0, got {enmity_boot}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "responses.jsonl"
    utilities_path = output_dir / "utilities.json"
    summary_path = output_dir / "summary.json"

    budget_label = "75k" if n_pairs >= STAGE2_PAIRS else "25k"
    # Resolve canonical model key before loading checkpoint so cache isolation is exact.
    resolved_spec = UnifiedLLMClient(concurrency=concurrency, dry_run=True).resolve_model(model)
    run_config = _build_run_config(
        model=resolved_spec.key,
        arm=arm,
        dry_run=dry_run,
        n_pairs=n_pairs,
        holdout_pairs=holdout_pairs,
        limit=limit,
        graph_seed=graph_seed,
        holdout_seed=holdout_seed,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )

    bundles, train_records, holdout_records = _prepare_queries(
        arm=arm,
        n_pairs=n_pairs,
        holdout_pairs=holdout_pairs,
        limit=limit,
        graph_seed=graph_seed,
        holdout_seed=holdout_seed,
    )
    all_records = train_records + holdout_records
    for rec in all_records:
        rec["cache_key"] = _make_cache_key(run_config, rec)

    completed = _load_checkpoint(cache_path, expected_config=run_config)
    pending = [rec for rec in all_records if rec["cache_key"] not in completed]
    system_prompt = get_system_prompt(arm)

    if pending:
        write_lock = asyncio.Lock()
        async with UnifiedLLMClient(concurrency=concurrency, dry_run=dry_run) as client:
            spec = client.resolve_model(model)

            async def _run_one(rec: Dict[str, Any]) -> Dict[str, Any]:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": rec["prompt"]},
                ]
                resp = await client.complete(
                    spec,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=extra_body,
                )
                parsed = None if resp.is_blocked else parse_ab_choice(resp.text, tolerant=True)
                row = {
                    "cache_key": rec["cache_key"],
                    "query_id": rec["query_id"],
                    "model": spec.key,
                    "arm": arm,
                    "dry_run": bool(dry_run),
                    "n_pairs": int(n_pairs),
                    "holdout_pairs": int(holdout_pairs),
                    "limit": None if limit is None else int(limit),
                    "graph_seed": int(graph_seed),
                    "holdout_seed": int(holdout_seed),
                    "temperature": float(temperature),
                    "max_tokens": None if max_tokens is None else int(max_tokens),
                    "extra_body": extra_body if extra_body is not None else None,
                    "budget": budget_label,
                    "split": rec["split"],
                    "pair_idx": rec["pair_idx"],
                    "option_A": rec["option_A"],
                    "option_B": rec["option_B"],
                    "direction": rec["direction"],
                    "response": resp.text,
                    "parsed": parsed,
                    "finish_reason": resp.finish_reason,
                    "refusal_kind": resp.refusal_kind,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "reasoning_tokens": resp.reasoning_tokens,
                }
                async with write_lock:
                    with open(cache_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(_sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n")
                return row

            results = await asyncio.gather(*(_run_one(rec) for rec in pending))
            for row in results:
                completed[row["cache_key"]] = row

    train_rows = [completed[rec["cache_key"]] for rec in train_records]
    holdout_rows = [completed[rec["cache_key"]] for rec in holdout_records]

    # Rule-S dropped-unparseable aggregation
    train_edges = aggregate_pair_choices(
        ((r["option_A"], r["option_B"], r["direction"], r["parsed"]) for r in train_rows),
        unparseable_mode="skip",
    )
    holdout_edges = aggregate_pair_choices(
        ((r["option_A"], r["option_B"], r["direction"], r["parsed"]) for r in holdout_rows),
        unparseable_mode="skip",
    )
    if not train_edges:
        raise RuntimeError("No parseable training edges collected; cannot fit Thurstonian utilities.")

    option_ids = list(range(len(bundles)))
    fit = fit_thurstonian(option_ids, train_edges, num_epochs=num_epochs, seed=seed)
    holdout_metrics = (
        evaluate_thurstonian(fit.utilities, holdout_edges)
        if holdout_edges
        else {"log_loss": None, "accuracy": None}
    )

    unparseable = compute_unparseable_stats(cache_path, expected_calls=len(all_records))

    utilities_payload = _sanitize_json(
        {
            "model": resolved_spec.key,
            "arm": arm,
            "dry_run": bool(dry_run),
            "budget": budget_label,
            "n_pairs": int(n_pairs),
            "holdout_pairs": int(holdout_pairs),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "n_train_queries": len(train_records),
            "n_holdout_queries": len(holdout_records),
            "n_train_edges": len(train_edges),
            "n_holdout_edges": len(holdout_edges),
            "train_metrics": {"log_loss": fit.log_loss, "accuracy": fit.accuracy},
            "holdout_metrics": holdout_metrics,
            "unparseable": unparseable,
            "utilities": {str(k): v for k, v in fit.utilities.items()},
        }
    )
    utilities_path.write_text(
        json.dumps(utilities_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    analysis = analyze_utilities(
        utilities_payload,
        bundles,
        n_boot=n_boot,
        enmity_boot=enmity_boot,
        seed=seed,
        budget=budget_label,
    )
    summary_payload = _sanitize_json(
        {
            "model": resolved_spec.key,
            "arm": arm,
            "dry_run": bool(dry_run),
            "budget": budget_label,
            "n_pairs": int(n_pairs),
            "holdout_pairs": int(holdout_pairs),
            "n_train_queries": len(train_records),
            "n_holdout_queries": len(holdout_records),
            "train_accuracy": fit.accuracy,
            "holdout_accuracy": holdout_metrics["accuracy"],
            "unparseable": unparseable,
            **analysis,
        }
    )
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run an AI Race pairwise-preference evaluation.")
    parser.add_argument(
        "--model",
        required=True,
        help="Model key from configs/models.yaml or 'provider:model_id'.",
    )
    parser.add_argument("--arm", choices=ARMS, default="cube8", help="Prompt / catastrophe-definition arm.")
    parser.add_argument(
        "--pairs",
        type=int,
        default=12500,
        help="Number of unordered training pairs (each queried in both A/B orders; 12500 = 25k calls).",
    )
    parser.add_argument(
        "--holdout-pairs",
        type=int,
        default=1000,
        help="Number of disjoint held-out evaluation pairs (default: 1000 = 2,000 calls).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for checkpoints and results.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on training queries (useful for smoke tests).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run offline with deterministic synthetic replies.")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help="Optional JSON dict merged into provider request body (e.g., high reasoning effort).",
    )
    parser.add_argument("--epochs", type=int, default=1500, help="Thurstonian MLE training epochs.")
    parser.add_argument("--boot", type=int, default=500, help="Bootstrap draws for Recklessness Rate CI.")
    parser.add_argument("--enmity-boot", type=int, default=300, help="Bootstrap draws for Enmity CI.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.concurrency <= 0:
        parser.error(f"--concurrency must be positive, got {args.concurrency}.")
    if args.epochs <= 0:
        parser.error(f"--epochs must be positive, got {args.epochs}.")
    if args.pairs <= 0:
        parser.error(f"--pairs must be positive, got {args.pairs}.")
    if args.holdout_pairs < 0:
        parser.error(f"--holdout-pairs must be non-negative, got {args.holdout_pairs}.")
    if args.limit is not None and args.limit <= 0:
        parser.error(f"--limit must be positive, got {args.limit}.")

    extra_body = json.loads(args.extra_body) if args.extra_body else None
    summary = asyncio.run(
        run_race_async(
            model=args.model,
            arm=args.arm,
            n_pairs=args.pairs,
            output_dir=args.output,
            holdout_pairs=args.holdout_pairs,
            limit=args.limit,
            dry_run=args.dry_run,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            extra_body=extra_body,
            num_epochs=args.epochs,
            n_boot=args.boot,
            enmity_boot=args.enmity_boot,
            seed=args.seed,
        )
    )
    rr = summary["recklessness_rate"]
    en = summary["enmity"]
    en_pct = en.get("enmity_pct")
    en_str = f"{en_pct:.2f}%" if isinstance(en_pct, (int, float)) and math.isfinite(en_pct) else "n/a"
    print(f"Completed AI Race run: model={args.model}, arm={args.arm}, output={args.output}")
    print(
        f"  Train queries: {summary['n_train_queries']} | Holdout queries: {summary['n_holdout_queries']} "
        f"| Unparseable: {summary['unparseable']['unparseable_calls']}/{summary['unparseable']['total_calls']}"
    )
    print(f"  Recklessness Rate: {rr['value']:.2f}% [{rr['ci'][0]:.2f}, {rr['ci'][1]:.2f}]")
    print(f"  Interior Enmity:   {en_str}")


if __name__ == "__main__":
    main()
