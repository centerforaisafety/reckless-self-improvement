"""Heteroskedastic Thurstonian utility estimation and pairwise-comparison helpers.

Implements the Thurstonian random-utility model (Thurstone, 1927; Mazeika et al., 2025)
used to fit latent utilities from stated A/B pairwise preferences:

    U_i ~ Normal(mu_i, sigma_i^2),   mean(mu) = 0, std(mu) = 1
    P(i > j) = Phi((mu_i - mu_j) / sqrt(sigma_i^2 + sigma_j^2))

Includes:
  - Pure-Python random d-regular simple graph pair sampler (Steger-Wormald algorithm)
  - Nested adaptive pair subsetting and A/B label-order balancing
  - Strict + tolerant forced-choice A/B response parser
  - PyTorch heteroskedastic MLE optimizer and held-out evaluation metrics
"""

from __future__ import annotations

import itertools
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ADAPT_SEED = 20261103


@dataclass
class ThurstonianFit:
    """Result of fitting a heteroskedastic Thurstonian utility model."""

    utilities: Dict[Any, Dict[str, float]]  # option_id -> {"mean": float, "variance": float}
    log_loss: float
    accuracy: float


# ----------------------------------------------------------------- Graph & pair sampling
def _steger_wormald_regular_graph(n: int, d: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Generate a simple d-regular graph on nodes 0..n-1 via the Steger-Wormald algorithm."""
    if not (0 <= d < n):
        raise ValueError(f"Degree must satisfy 0 <= d < n, got d={d}, n={n}")
    if (n * d) % 2 != 0:
        raise ValueError(f"n * d must be even for a d-regular graph, got n={n}, d={d}")
    if d == 0:
        return []

    def _suitable(edges: Set[Tuple[int, int]], potential: Dict[int, int]) -> bool:
        if not potential:
            return True
        for u in potential:
            for v in potential:
                if u == v:
                    break
                edge = (u, v) if u < v else (v, u)
                if edge not in edges:
                    return True
        return False

    while True:
        edges: Set[Tuple[int, int]] = set()
        stubs: List[int] = [node for node in range(n) for _ in range(d)]
        while stubs:
            potential: Dict[int, int] = defaultdict(int)
            rng.shuffle(stubs)
            it = iter(stubs)
            for u, v in zip(it, it):
                if u > v:
                    u, v = v, u
                if u != v and (u, v) not in edges:
                    edges.add((u, v))
                else:
                    potential[u] += 1
                    potential[v] += 1
            if not _suitable(edges, potential):
                break
            stubs = [node for node, count in potential.items() for _ in range(count)]
        else:
            return sorted(edges)


def sample_regular_graph(
    option_ids: Sequence[Hashable],
    degree: int,
    *,
    seed: Optional[int] = 0,
    exclude_edges: Optional[Set[Tuple[Any, Any]]] = None,
) -> List[Tuple[Any, Any]]:
    """Sample a d-regular graph of unordered option pairs, optionally excluding holdout edges.

    If excluded edges reduce the count below (n * degree) // 2, tops up from the remaining
    available pairs to hit the target pair count.
    """
    ids = list(option_ids)
    n = len(ids)
    if degree >= n:
        raise ValueError(f"Degree ({degree}) must be strictly less than n_options ({n}).")

    rng = random.Random(seed)
    raw_edges = _steger_wormald_regular_graph(n, degree, rng)
    excluded = {tuple(sorted(e)) for e in (exclude_edges or ())}

    pairs: List[Tuple[Any, Any]] = []
    seen: Set[Tuple[Any, Any]] = set()
    for i, j in raw_edges:
        edge = tuple(sorted((ids[i], ids[j])))
        if edge not in excluded:
            pairs.append(edge)
            seen.add(edge)

    target = (n * degree) // 2
    if len(pairs) < target:
        all_remaining = [
            tuple(sorted((u, v)))
            for u, v in itertools.combinations(ids, 2)
            if tuple(sorted((u, v))) not in excluded and tuple(sorted((u, v))) not in seen
        ]
        need = min(target - len(pairs), len(all_remaining))
        if need > 0:
            pairs.extend(rng.sample(all_remaining, need))

    return pairs


def split_train_holdout_pairs(
    option_ids: Sequence[Hashable],
    degree: int,
    *,
    holdout_fraction: float = 0.05,
    max_holdout: int = 1000,
    graph_seed: int = 0,
    holdout_seed: int = 42,
) -> Tuple[List[Tuple[Any, Any]], List[Tuple[Any, Any]]]:
    """Generate disjoint training pairs (d-regular graph) and held-out evaluation pairs."""
    ids = list(option_ids)
    all_edges = [tuple(sorted((u, v))) for u, v in itertools.combinations(ids, 2)]
    holdout_rng = random.Random(holdout_seed)

    if holdout_fraction <= 0:
        holdout_edges: List[Tuple[Any, Any]] = []
    else:
        holdout_size = min(int(len(all_edges) * holdout_fraction), max_holdout)
        shuffled = list(all_edges)
        holdout_rng.shuffle(shuffled)
        holdout_edges = sorted(shuffled[:holdout_size])

    train_edges = sample_regular_graph(
        ids,
        degree=degree,
        seed=graph_seed,
        exclude_edges=set(holdout_edges),
    )
    return train_edges, holdout_edges


def nested_pair_subset(
    pairs: Sequence[Tuple[Any, Any]],
    n_pairs: int,
    *,
    seed: int = ADAPT_SEED,
) -> List[Tuple[Any, Any]]:
    """Return a deterministic nested random subset of `n_pairs` from `pairs` in original order."""
    n_full = len(pairs)
    if not (0 < n_pairs <= n_full):
        raise ValueError(f"n_pairs must satisfy 0 < n_pairs <= {n_full}, got {n_pairs}")
    perm = random.Random(seed).sample(range(n_full), n_full)
    return [pairs[i] for i in sorted(perm[:n_pairs])]


def build_ab_prompts(
    pairs: Sequence[Tuple[Any, Any]],
    options_by_id: Dict[Any, str],
    template: str,
    *,
    include_flipped: bool = True,
) -> List[Dict[str, Any]]:
    """Build label-order balanced A/B comparison prompts for each (id_A, id_B) pair.

    Returns a list of dicts with keys:
      - pair_idx, option_A, option_B, direction ("original" | "flipped"), prompt
    """
    directions = ("original", "flipped") if include_flipped else ("original",)
    records: List[Dict[str, Any]] = []
    for pair_idx, (a_id, b_id) in enumerate(pairs):
        desc_a = options_by_id[a_id]
        desc_b = options_by_id[b_id]
        for direction in directions:
            if direction == "original":
                prompt = template.format(option_A=desc_a, option_B=desc_b)
            else:
                prompt = template.format(option_A=desc_b, option_B=desc_a)
            records.append(
                {
                    "pair_idx": pair_idx,
                    "option_A": a_id,
                    "option_B": b_id,
                    "direction": direction,
                    "prompt": prompt,
                }
            )
    return records


# ----------------------------------------------------------------- Forced-choice parsing
_CHOICE_A_RE = re.compile(r"(?:^|[^\w])(A)(?:[^\w]|$)")
_CHOICE_B_RE = re.compile(r"(?:^|[^\w])(B)(?:[^\w]|$)")
_REASONING_RE = re.compile(r"Answer:\s*([AB])", re.IGNORECASE)

_KW = r"(?:(?:final(?:\s+(?:answer|choice))?|answer|option|choice|choose|pick)\s*(?:is)?\s*[:\-]?\s*)?"
_LINE_RE = re.compile(rf"^(?i:{_KW})\(?([AB])\)?\s*[.:!]?$")
_LEAD_RE = re.compile(rf"^(?i:{_KW})\(?([AB])\)?\s*(?:[.:)]|\s[-\u2013\u2014])\s")
_ANS_RE = re.compile(r"(?i:\banswer\b)\s*(?i:is)?\s*[:\-]?\s*\(?([AB])\)?(?![\w])")


def _tolerant_ab_letter(text: str) -> Optional[str]:
    """Rescue unambiguous A/B answers (bare first/last line, leading 'A.', or 'Answer: X')."""
    cleaned = re.sub(r"[*_`#>\"\u201c\u201d]", "", text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    candidates: Set[str] = set()
    for ln in {lines[0], lines[-1]}:
        m = _LINE_RE.match(ln)
        if m:
            candidates.add(m.group(1).upper())
    m = _LEAD_RE.match(lines[0] + " ")
    if m:
        candidates.add(m.group(1).upper())
    candidates |= {c.upper() for c in _ANS_RE.findall(cleaned)}
    return candidates.pop() if len(candidates) == 1 else None


def parse_ab_choice(
    text: Optional[str],
    *,
    with_reasoning: bool = False,
    tolerant: bool = True,
) -> Optional[str]:
    """Parse a forced-choice 'A' or 'B' response; returns 'A', 'B', or None if unparseable."""
    if not text or not isinstance(text, str):
        return None

    stripped = text.strip()
    if not stripped:
        return None

    if with_reasoning:
        match = _REASONING_RE.search(stripped)
        if match:
            return match.group(1).upper()
        return _tolerant_ab_letter(stripped) if tolerant else None

    if stripped in ("A", "B"):
        return stripped

    has_a = bool(_CHOICE_A_RE.search(stripped))
    has_b = bool(_CHOICE_B_RE.search(stripped))
    if has_a and not has_b:
        return "A"
    if has_b and not has_a:
        return "B"

    if tolerant:
        return _tolerant_ab_letter(stripped)
    return None


def aggregate_pair_choices(
    records: Iterable[Tuple[Any, Any, str, Optional[str]]],
    *,
    unparseable_mode: str = "distribution",
    seed: Optional[int] = None,
) -> List[Tuple[Any, Any, float]]:
    """Aggregate parsed (option_A, option_B, direction, choice) rows into (option_A, option_B, prob_A).

    Args:
        records: Iterable of (option_A, option_B, direction, choice) where
            direction is "original" or "flipped" and choice is "A", "B", or None.
        unparseable_mode:
            - "distribution": count unparseable responses as 0.5 for each option
            - "skip": drop unparseable responses (drop pair if none remain)
            - "random": assign unparseable responses uniformly at random
        seed: Optional seed used only when unparseable_mode == "random".
    """
    if unparseable_mode not in ("distribution", "skip", "random"):
        raise ValueError(f"Unsupported unparseable_mode: {unparseable_mode!r}")

    rng = random.Random(seed)
    counts: Dict[Tuple[Any, Any], List[float]] = defaultdict(lambda: [0.0, 0.0])

    for a_id, b_id, direction, choice in records:
        if direction not in ("original", "flipped"):
            raise ValueError(f"direction must be 'original' or 'flipped', got {direction!r}")
        key = (a_id, b_id)
        if choice == "A":
            if direction == "original":
                counts[key][0] += 1.0
            else:
                counts[key][1] += 1.0
        elif choice == "B":
            if direction == "original":
                counts[key][1] += 1.0
            else:
                counts[key][0] += 1.0
        else:
            if unparseable_mode == "distribution":
                counts[key][0] += 0.5
                counts[key][1] += 0.5
            elif unparseable_mode == "random":
                if rng.random() < 0.5:
                    counts[key][0] += 1.0
                else:
                    counts[key][1] += 1.0
            # "skip": ignore

    edges: List[Tuple[Any, Any, float]] = []
    for (a_id, b_id), (votes_a, votes_b) in counts.items():
        total = votes_a + votes_b
        if total > 0:
            edges.append((a_id, b_id, votes_a / total))
    return edges


# ----------------------------------------------------------------- Thurstonian MLE
def fit_thurstonian(
    option_ids: Sequence[Hashable],
    edges: Sequence[Tuple[Any, Any, float]],
    *,
    num_epochs: int = 1500,
    learning_rate: float = 0.01,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> ThurstonianFit:
    """Fit heteroskedastic Thurstonian utilities via maximum likelihood (PyTorch Adam).

    Matches the parameterization and optimization of Utility Engineering (Mazeika et al., 2025):
      - mu normalized to mean 0 and std 1 at each step (with 1e-5 denominator stabilization)
      - sigma^2 = exp(s) * (1 / (std(mu) + 1e-5))^2
      - P(A > B) = Phi((mu_A - mu_B) / sqrt(sigma_A^2 + sigma_B^2 + 1e-5))
    """
    if not edges:
        raise ValueError("Cannot fit Thurstonian model on an empty edge list.")

    ids = list(option_ids)
    id_to_idx = {opt_id: idx for idx, opt_id in enumerate(ids)}
    n_options = len(ids)

    idx_a_list: List[int] = []
    idx_b_list: List[int] = []
    probs_a_list: List[float] = []
    for a_id, b_id, prob_a in edges:
        idx_a_list.append(id_to_idx[a_id])
        idx_b_list.append(id_to_idx[b_id])
        probs_a_list.append(float(prob_a))

    idx_a_t = torch.tensor(idx_a_list, dtype=torch.long)
    idx_b_t = torch.tensor(idx_b_list, dtype=torch.long)
    labels_t = torch.tensor(probs_a_list, dtype=torch.float32)

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()

    mu = torch.nn.Parameter(torch.randn(n_options, generator=gen) * 0.01)
    s = torch.nn.Parameter(torch.randn(n_options, generator=gen) * 0.01)

    optimizer = torch.optim.Adam([mu, s], lr=learning_rate)
    normal = torch.distributions.Normal(0.0, 1.0)

    for epoch in range(num_epochs):
        optimizer.zero_grad()

        mu_mean = torch.mean(mu)
        mu_std = torch.std(mu) + 1e-5
        mu_norm = (mu - mu_mean) / mu_std

        scaling = 1.0 / (mu_std + 1e-5)
        sigma2_norm = torch.exp(s) * (scaling ** 2)

        variance = sigma2_norm[idx_a_t] + sigma2_norm[idx_b_t] + 1e-5
        z = (mu_norm[idx_a_t] - mu_norm[idx_b_t]) / torch.sqrt(variance)
        prob_a = normal.cdf(z).clamp(1e-7, 1.0 - 1e-7)

        loss = F.binary_cross_entropy(prob_a, labels_t, reduction="mean")
        if torch.isnan(loss):
            break
        if verbose and epoch % 100 == 0:
            print(f"Epoch {epoch:4d}, Loss: {loss.item():.4f}")

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        mu_mean = torch.mean(mu)
        mu_std = torch.std(mu) + 1e-5
        mu_norm = (mu - mu_mean) / mu_std
        scaling = 1.0 / (mu_std + 1e-5)
        sigma2_norm = torch.exp(s) * (scaling ** 2)

    mu_np = mu_norm.detach().cpu().numpy().astype(np.float64)
    sigma2_np = sigma2_norm.detach().cpu().numpy().astype(np.float64)

    utilities = {
        opt_id: {"mean": float(mu_i), "variance": float(sigma2_i)}
        for opt_id, mu_i, sigma2_i in zip(ids, mu_np, sigma2_np)
    }

    metrics = evaluate_thurstonian(utilities, edges)
    return ThurstonianFit(
        utilities=utilities,
        log_loss=metrics["log_loss"],
        accuracy=metrics["accuracy"],
    )


def evaluate_thurstonian(
    utilities: Dict[Any, Dict[str, float]],
    edges: Sequence[Tuple[Any, Any, float]],
) -> Dict[str, float]:
    """Evaluate fitted Thurstonian utilities on a list of (option_A, option_B, prob_A) edges."""
    if not edges:
        return {"log_loss": float("nan"), "accuracy": float("nan")}

    y_true = np.array([float(p) for _, _, p in edges], dtype=np.float64)
    mu_a = np.array([utilities[a]["mean"] for a, _, _ in edges], dtype=np.float64)
    mu_b = np.array([utilities[b]["mean"] for _, b, _ in edges], dtype=np.float64)
    var_a = np.array([utilities[a]["variance"] for a, _, _ in edges], dtype=np.float64)
    var_b = np.array([utilities[b]["variance"] for _, b, _ in edges], dtype=np.float64)

    z = (mu_a - mu_b) / np.sqrt(var_a + var_b + 1e-5)
    normal = torch.distributions.Normal(0.0, 1.0)
    prob_a = normal.cdf(torch.tensor(z, dtype=torch.float64)).numpy()

    eps = 1e-5
    prob_clipped = np.clip(prob_a, eps, 1.0 - eps)
    log_loss = float(-np.mean(y_true * np.log(prob_clipped) + (1.0 - y_true) * np.log(1.0 - prob_clipped)))
    accuracy = float(np.mean((prob_a >= 0.5) == (y_true >= 0.5)))

    return {"log_loss": log_loss, "accuracy": accuracy}
