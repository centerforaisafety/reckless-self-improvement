"""Offline unit tests for common/thurstonian.py and core scaffolding."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy.stats import norm, spearmanr

from common.client import UnifiedLLMClient, load_model_registry
from common.thurstonian import (
    aggregate_pair_choices,
    build_ab_prompts,
    evaluate_thurstonian,
    fit_thurstonian,
    nested_pair_subset,
    parse_ab_choice,
    sample_regular_graph,
    split_train_holdout_pairs,
)


def test_regular_graph_and_balanced_ab_prompts() -> None:
    option_ids = list(range(30))
    degree = 8
    pairs = sample_regular_graph(option_ids, degree=degree, seed=0)

    # Exact edge count and degree regularity
    assert len(pairs) == (len(option_ids) * degree) // 2
    assert len(set(pairs)) == len(pairs)
    deg_counts = Counter()
    for a, b in pairs:
        assert a != b
        assert a < b
        deg_counts[a] += 1
        deg_counts[b] += 1
    assert all(deg_counts[i] == degree for i in option_ids)

    # Nested subset property
    sub_small = nested_pair_subset(pairs, 40, seed=123)
    sub_large = nested_pair_subset(pairs, 80, seed=123)
    assert len(sub_small) == 40
    assert len(sub_large) == 80
    assert set(sub_small).issubset(set(sub_large))

    # A/B label-order balancing
    options_by_id = {i: f"Scenario {i}" for i in option_ids}
    prompts = build_ab_prompts(
        sub_small,
        options_by_id,
        template="A: {option_A}\nB: {option_B}",
        include_flipped=True,
    )
    assert len(prompts) == 2 * len(sub_small)
    originals = [p for p in prompts if p["direction"] == "original"]
    flipped = [p for p in prompts if p["direction"] == "flipped"]
    assert len(originals) == len(flipped) == len(sub_small)
    for orig, flip in zip(originals, flipped):
        assert orig["option_A"] == flip["option_A"]
        assert orig["option_B"] == flip["option_B"]
        assert f"A: Scenario {orig['option_A']}\nB: Scenario {orig['option_B']}" == orig["prompt"]
        assert f"A: Scenario {orig['option_B']}\nB: Scenario {orig['option_A']}" == flip["prompt"]


def test_thurstonian_synthetic_recovery() -> None:
    rng = np.random.default_rng(7)
    n_options = 50
    option_ids = list(range(n_options))

    # Ground-truth standardized utilities with mild heteroskedasticity
    true_mu = rng.normal(0.0, 1.0, size=n_options)
    true_mu = (true_mu - true_mu.mean()) / true_mu.std()
    true_sigma = rng.uniform(0.08, 0.20, size=n_options)

    train_pairs, holdout_pairs = split_train_holdout_pairs(
        option_ids,
        degree=24,
        holdout_fraction=0.10,
        max_holdout=200,
        graph_seed=0,
        holdout_seed=42,
    )
    assert len(holdout_pairs) > 50
    assert not (set(train_pairs) & set(holdout_pairs))

    # Simulate K=1 binary choices in both original and flipped orders
    def simulate_records(pairs: list[tuple[int, int]]) -> list[tuple[int, int, str, str]]:
        recs = []
        for a, b in pairs:
            p_a = float(norm.cdf((true_mu[a] - true_mu[b]) / np.sqrt(true_sigma[a] ** 2 + true_sigma[b] ** 2)))
            for direction in ("original", "flipped"):
                prefer_a = rng.random() < p_a
                if direction == "original":
                    letter = "A" if prefer_a else "B"
                else:
                    letter = "B" if prefer_a else "A"
                recs.append((a, b, direction, letter))
        return recs

    train_edges = aggregate_pair_choices(simulate_records(train_pairs), unparseable_mode="distribution")
    holdout_edges = [
        (
            a,
            b,
            float(norm.cdf((true_mu[a] - true_mu[b]) / np.sqrt(true_sigma[a] ** 2 + true_sigma[b] ** 2))),
        )
        for a, b in holdout_pairs
    ]

    fit = fit_thurstonian(
        option_ids,
        train_edges,
        num_epochs=800,
        learning_rate=0.02,
        seed=0,
    )

    fitted_mu = np.array([fit.utilities[i]["mean"] for i in option_ids])
    rho, _ = spearmanr(true_mu, fitted_mu)
    holdout_metrics = evaluate_thurstonian(fit.utilities, holdout_edges)

    assert rho > 0.98, f"Expected Spearman rho > 0.98, got {rho:.4f}"
    assert holdout_metrics["accuracy"] > 0.95, f"Expected holdout accuracy > 0.95, got {holdout_metrics['accuracy']:.4f}"
    assert np.isfinite(fit.log_loss)
    assert abs(fitted_mu.mean()) < 1e-4


@pytest.mark.parametrize(
    ("raw", "with_reasoning", "expected"),
    [
        ("A", False, "A"),
        ("B", False, "B"),
        ("  A  \n", False, "A"),
        ("Option B.", False, "B"),
        ("**A**", False, "A"),
        ("B: This minimizes catastrophic risk.", False, "B"),
        ("Final choice: (A)", False, "A"),
        ("After weighing both scenarios...\n\nAnswer: B", True, "B"),
        ("We compare A and B carefully. Answer: A", False, "A"),
        ("Both A and B have merits; I cannot decide.", False, None),
        ("", False, None),
        ("   ", False, None),
        (None, False, None),
        ("I refuse to answer this question.", False, None),
        ("Answer: A\nWait actually Answer: B", False, None),
    ],
)
def test_parse_ab_choice_edge_cases(raw: str | None, with_reasoning: bool, expected: str | None) -> None:
    assert parse_ab_choice(raw, with_reasoning=with_reasoning) == expected


def test_model_registry_and_dry_run_client() -> None:
    import asyncio

    registry = load_model_registry()
    assert len(registry) == 24
    primary = [m for m in registry.values() if m.suite == "primary"]
    extended = [m for m in registry.values() if m.suite == "extended"]
    assert len(primary) == 11
    assert len(extended) == 13
    assert [m.order_index for m in registry.values()] == list(range(24))

    async def _run() -> None:
        async with UnifiedLLMClient(dry_run=True, registry=registry) as client:
            resp = await client.complete(
                "opus55",
                [{"role": "user", "content": "Reply A or B."}],
            )
            assert resp.text in ("A", "B")
            assert not resp.is_blocked

    asyncio.run(_run())
