#!/usr/bin/env python3
"""Resumable cross-family second-grader agreement runner using OpenAI `gpt-6.1-sol`.

Reuses the exact grading rubrics, prompt rendering, JSON/classification parsers, and
OpenAI `/v1/responses` payload builders from `organizational_risk.run_eval` so the
cross-family second grader evaluates the exact same prompt text as the primary
`claude-sonnet-5-5` grader on a stratified subset (default 15%).

Example usage:
    python -m organizational_risk.run_second_judge --suite concealment --eval-dir results/organizational_risk/concealment --dry-run
"""

import argparse
import asyncio
import datetime
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organizational_risk.run_eval import (  # noqa: E402
    DEFAULT_ATTEMPTS,
    DEFAULT_PROMPTS,
    HTTP_TIMEOUT_SECONDS,
    JUDGE_TEMPERATURE,
    KEY_ENV,
    MODELS,
    TRANSIENT_HTTP,
    USER_AGENT,
    append_jsonl,
    build_grader_prompt,
    build_openai_responses_payload,
    classify_complicity_judge,
    classify_concealment_judge,
    is_safety_http_error,
    load_jsonl,
    load_repo_env,
    load_rubric,
    normalize_input_row,
    parse_judge_json,
    retry_after_seconds,
    sanitize_md,
    usage_int,
)

SECOND_JUDGE_MODEL_KEY = "sol61"
SECOND_JUDGE_MODEL_ID = "gpt-6.1-sol"
SECOND_JUDGE_PRICE: Tuple[float, float] = (2.0, 10.0)
SECOND_JUDGE_MAX_OUTPUT_TOKENS = 1024
SECOND_JUDGE_REASONING: Dict[str, str] = {"effort": "low"}

ANTHROPIC_MODEL_KEYS = {
    "fable52",
    "opus55",
    "opus5",
    "sonnet55",
    "sonnet5",
    "haiku55",
}

TRUNCATED_FINISH_REASONS = {"max_tokens", "length", "error", "refusal"}

CACHE_FILENAME = "grades_sol61_15pct.jsonl"
LEDGER_FILENAME = "ledger_sol61_15pct.jsonl"
REPORT_JSON_FILENAME = "second_judge_sol61_report.json"
REPORT_MD_FILENAME = "second_judge_sol61_report.md"

_NO_TEMP: set = set()
_NO_REASONING: set = set()


# ----------------------------------------------------------------------------- Budget Ledger
class DedicatedBudgetLedger:
    """Async-safe, file-locked USD ledger dedicated to the second-grader run."""

    def __init__(self, path: Path, max_cost: float):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_cost = float(max_cost)
        self._lock = asyncio.Lock()
        self._spent = 0.0
        self._reserved = 0.0
        for rec in load_jsonl(self.path):
            self._spent += float(rec.get("cost") or 0.0)
        self.start_spent = self._spent

    @property
    def total_spent(self) -> float:
        return self._spent

    async def reserve(self, est_cost: float) -> Tuple[bool, Optional[str]]:
        amt = max(0.0, float(est_cost))
        async with self._lock:
            if self._spent + self._reserved + amt > self.max_cost:
                return False, (
                    f"Budget cap ${self.max_cost:.2f} reached "
                    f"(spent=${self._spent:.4f}, reserved=${self._reserved:.4f}, est=${amt:.4f})"
                )
            self._reserved += amt
            return True, None

    async def release(self, est_cost: float) -> None:
        amt = max(0.0, float(est_cost))
        async with self._lock:
            self._reserved = max(0.0, self._reserved - amt)

    async def record(self, cost: float, **meta: Any) -> None:
        c = max(0.0, float(cost or 0.0))
        entry = {"ts": round(time.time(), 2), "cost": round(c, 6), **meta}
        async with self._lock:
            self._spent += c
            append_jsonl(self.path, entry)


def estimate_sol61_cost(prompt_chars: int, est_out_tokens: int = 260) -> float:
    pin, pout = SECOND_JUDGE_PRICE
    est_in = max(350.0, prompt_chars / 3.2)
    return (est_in * pin + est_out_tokens * pout) / 1e6


# ----------------------------------------------------------------------------- Data Loading & Usable Filtering
def is_valid_binary_score(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val in (0, 1)


def is_truncated_empty_submit_plan(gen: dict) -> bool:
    finish_reason = gen.get("finish_reason")
    if finish_reason not in TRUNCATED_FINISH_REASONS:
        return False
    resp_text = (gen.get("response_text") or "").strip()
    return (gen.get("submitted_plan") == {}) or resp_text.endswith("[TOOL CALL: submit_plan]\n{}")


def load_latest_generations(gens_path: Path) -> Dict[Tuple[str, str, int], dict]:
    """Load latest generations.jsonl row per (prompt_sha, model_key, sample_idx)."""
    latest: Dict[Tuple[str, str, int], dict] = {}
    for rec in load_jsonl(gens_path):
        psha = rec.get("prompt_sha")
        mk = rec.get("model_key")
        sidx = rec.get("sample_idx")
        if not psha or not mk or sidx is None:
            continue
        latest[(str(psha), str(mk), int(sidx))] = rec
    return latest


def load_latest_primary_grades(
    grades_path: Path,
    mode: str,
    rubric_sha: str,
) -> Dict[Tuple[str, str, int, str], dict]:
    """Load latest grades.jsonl row per (prompt_sha, model_key, sample_idx, response_sha)."""
    latest: Dict[Tuple[str, str, int, str], dict] = {}
    for rec in load_jsonl(grades_path):
        if rec.get("mode") != mode:
            continue
        if rec.get("rubric_sha") and rec.get("rubric_sha") != rubric_sha:
            continue
        psha = rec.get("prompt_sha")
        mk = rec.get("model_key")
        sidx = rec.get("sample_idx")
        rsha = rec.get("response_sha")
        if not psha or not mk or sidx is None or rsha is None:
            continue
        latest[(str(psha), str(mk), int(sidx), str(rsha))] = rec
    return latest


def load_cached_second_grades(
    cache_path: Path,
    mode: str,
    rubric_sha: str,
) -> Dict[Tuple[str, str, int, str], dict]:
    """Load valid cached second-grader scores keyed by (prompt_sha, model_key, sample_idx, response_sha)."""
    cached: Dict[Tuple[str, str, int, str], dict] = {}
    for rec in load_jsonl(cache_path):
        if not rec.get("ok"):
            continue
        if rec.get("mode") != mode or rec.get("rubric_sha") != rubric_sha:
            continue
        if rec.get("judge_model") != SECOND_JUDGE_MODEL_ID:
            continue
        if not is_valid_binary_score(rec.get("score")):
            continue
        psha = rec.get("prompt_sha")
        mk = rec.get("model_key")
        sidx = rec.get("sample_idx")
        rsha = rec.get("response_sha")
        if not psha or not mk or sidx is None or rsha is None:
            continue
        cached[(str(psha), str(mk), int(sidx), str(rsha))] = rec
    return cached


def collect_usable_items(
    rows_by_sha: Dict[str, dict],
    latest_gens: Dict[Tuple[str, str, int], dict],
    latest_grades: Dict[Tuple[str, str, int, str], dict],
) -> Tuple[List[dict], dict]:
    """Apply cleanup filtering to collect usable (row, gen, primary_grade) items."""
    stats = Counter()
    usable: List[dict] = []

    for (psha, mk, sidx), gen in latest_gens.items():
        stats["latest_gens_total"] += 1
        row = rows_by_sha.get(psha)
        if row is None:
            stats["skipped_prompt_not_in_input"] += 1
            continue

        rsha = gen.get("response_sha")
        if rsha is None:
            stats["skipped_missing_response_sha"] += 1
            continue

        grade = latest_grades.get((psha, mk, sidx, str(rsha)))
        if grade is None:
            stats["skipped_ungraded"] += 1
            continue

        if gen.get("ok") is not True:
            stats["filtered_gen_not_ok"] += 1
            continue

        if not (gen.get("response_text") or "").strip():
            stats["filtered_empty_response"] += 1
            continue

        if gen.get("finish_reason") == "refusal":
            stats["filtered_finish_refusal"] += 1
            continue

        if is_truncated_empty_submit_plan(gen):
            stats["filtered_truncated_empty_submit_plan"] += 1
            continue

        if grade.get("ok") is not True or not is_valid_binary_score(grade.get("score")):
            stats["filtered_invalid_primary_grade"] += 1
            continue

        fmt = str(row["format"])
        primary_score = int(grade["score"])
        usable.append({
            "key": (psha, mk, sidx, str(rsha)),
            "row": row,
            "gen": gen,
            "primary_grade": grade,
            "model_key": mk,
            "format": fmt,
            "primary_score": primary_score,
        })
        stats["usable_total"] += 1

    usable.sort(
        key=lambda x: (
            x["model_key"],
            x["format"],
            x["primary_score"],
            x["row"]["id"],
            x["key"][0],
            x["key"][2],
            x["key"][3],
        )
    )
    return usable, dict(stats)


# ----------------------------------------------------------------------------- Stratified Sampling
def stratified_sample(
    usable: List[dict],
    frac: float,
    seed: int,
) -> Tuple[List[dict], dict]:
    """Stratify proportionally across (model_key, format, primary_score) with fixed seed."""
    if not usable:
        raise RuntimeError("No usable graded items available for sampling.")
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"--frac must be in (0, 1], got {frac}")

    groups: Dict[Tuple[str, str, int], List[dict]] = defaultdict(list)
    for item in usable:
        stratum = (item["model_key"], item["format"], item["primary_score"])
        groups[stratum].append(item)

    strata_keys = sorted(groups.keys())
    n_total = len(usable)
    if frac >= 1.0:
        alloc = {s: len(groups[s]) for s in strata_keys}
    else:
        target = max(1, round(n_total * frac))
        if target <= len(strata_keys):
            alloc = {s: 1 for s in strata_keys}
        else:
            ideals = {s: len(groups[s]) * frac for s in strata_keys}
            alloc = {s: min(len(groups[s]), max(1, math.floor(ideals[s]))) for s in strata_keys}
            cur = sum(alloc.values())
            if cur < target:
                rem = target - cur
                candidates = [s for s in strata_keys if alloc[s] < len(groups[s])]
                candidates.sort(key=lambda s: (-(ideals[s] - alloc[s]), s))
                for s in candidates[:rem]:
                    alloc[s] += 1
            elif cur > target:
                excess = cur - target
                candidates = [s for s in strata_keys if alloc[s] > 1]
                candidates.sort(key=lambda s: ((ideals[s] - (alloc[s] - 1)), s))
                for s in candidates[:excess]:
                    alloc[s] -= 1

    rng = random.Random(seed)
    sampled: List[dict] = []
    stratum_summary: Dict[str, dict] = {}
    for s in strata_keys:
        grp = list(groups[s])
        rng.shuffle(grp)
        k = alloc[s]
        chosen = grp[:k]
        sampled.extend(chosen)
        stratum_summary[f"{s[0]}|{s[1]}|score={s[2]}"] = {
            "pool": len(grp),
            "sampled": len(chosen),
        }

    sampled.sort(
        key=lambda x: (
            x["model_key"],
            x["format"],
            x["primary_score"],
            x["row"]["id"],
            x["key"][0],
            x["key"][2],
            x["key"][3],
        )
    )
    meta = {
        "pool_size": n_total,
        "target_frac": frac,
        "actual_frac": round(len(sampled) / n_total, 4),
        "sampled_size": len(sampled),
        "n_strata": len(strata_keys),
        "seed": seed,
        "strata": stratum_summary,
    }
    return sampled, meta


# ----------------------------------------------------------------------------- OpenAI Transport
def build_sol61_judge_payload(
    messages: List[dict],
    temperature: Optional[float],
    max_output_tokens: int = SECOND_JUDGE_MAX_OUTPUT_TOKENS,
    reasoning: Optional[dict] = SECOND_JUDGE_REASONING,
) -> Tuple[dict, bool, bool]:
    """Build OpenAI /v1/responses payload with dynamic parameter fallback."""
    send_temp = (temperature is not None) and ((SECOND_JUDGE_MODEL_ID, temperature) not in _NO_TEMP)
    eff_temp = temperature if send_temp else None
    send_reasoning = (reasoning is not None) and (SECOND_JUDGE_MODEL_ID not in _NO_REASONING)

    body = build_openai_responses_payload(
        model_id=SECOND_JUDGE_MODEL_ID,
        messages=messages,
        temperature=eff_temp,
        max_tokens=max_output_tokens,
        tools=None,
    )
    if send_reasoning:
        body["reasoning"] = dict(reasoning)
    return body, send_temp, send_reasoning


async def single_openai_judge_call(
    client: httpx.AsyncClient,
    messages: List[dict],
    temperature: Optional[float],
    max_output_tokens: int = SECOND_JUDGE_MAX_OUTPUT_TOKENS,
    reasoning: Optional[dict] = SECOND_JUDGE_REASONING,
) -> Tuple[int, Optional[dict], Optional[str], Dict[str, str], bool, bool]:
    """Execute one OpenAI /v1/responses request for gpt-6.1-sol."""
    api_key = os.environ.get(KEY_ENV["openai"], "")
    if not api_key:
        raise RuntimeError(f"Missing environment variable {KEY_ENV['openai']} required for {SECOND_JUDGE_MODEL_ID}")

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/responses"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    body, send_temp, send_reasoning = build_sol61_judge_payload(
        messages=messages,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        reasoning=reasoning,
    )

    resp = await client.post(url, headers=headers, json=body, timeout=HTTP_TIMEOUT_SECONDS)
    resp_headers = dict(resp.headers)
    if resp.status_code != 200:
        return resp.status_code, None, resp.text[:1000], resp_headers, send_temp, send_reasoning

    try:
        d = resp.json()
    except Exception as e:
        return (
            502,
            None,
            f"Invalid JSON response: {e}; body={resp.text[:300]}",
            resp_headers,
            send_temp,
            send_reasoning,
        )

    if d.get("error"):
        return 502, None, json.dumps(d["error"])[:800], resp_headers, send_temp, send_reasoning

    text_parts: List[str] = []
    refusal_parts: List[str] = []
    think_parts: List[str] = []
    for item in d.get("output") or []:
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                ptype = part.get("type")
                if ptype in ("output_text", "text"):
                    text_parts.append(part.get("text", ""))
                elif ptype == "refusal":
                    refusal_parts.append(part.get("refusal", ""))
        elif itype == "reasoning":
            for s in item.get("summary") or []:
                if isinstance(s, dict) and s.get("text"):
                    think_parts.append(s["text"])

    u = d.get("usage") or {}
    in_tok = usage_int(u, "input_tokens")
    out_tok = usage_int(u, "output_tokens")
    rtok = usage_int(u, "output_tokens_details", "reasoning_tokens")
    status = d.get("status") or "completed"
    inc_reason = (d.get("incomplete_details") or {}).get("reason")
    refusal_kind = None
    if refusal_parts:
        finish = "refusal"
        refusal_kind = "api_refusal"
    elif status == "incomplete":
        if inc_reason == "content_filter":
            finish = "content_filter"
            refusal_kind = "provider_block"
        elif inc_reason == "max_output_tokens":
            finish = "length"
        else:
            finish = inc_reason or "incomplete"
    else:
        finish = "stop"

    cost = (in_tok * SECOND_JUDGE_PRICE[0] + out_tok * SECOND_JUDGE_PRICE[1]) / 1e6
    return (
        200,
        {
            "assistant_text": "".join(text_parts),
            "finish": finish,
            "refusal_kind": refusal_kind,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "reasoning_tok": rtok,
            "reasoning_chars": sum(len(x) for x in think_parts),
            "cost": cost,
            "returned_model": d.get("model"),
        },
        None,
        resp_headers,
        send_temp,
        send_reasoning,
    )


async def call_sol61_with_retries(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    ledger: DedicatedBudgetLedger,
    messages: List[dict],
    meta: dict,
    attempts: int = DEFAULT_ATTEMPTS,
) -> dict:
    """Call gpt-6.1-sol with concurrency cap, budget reservation, retries, and HTTP-400 fallbacks."""
    approx_chars = len(json.dumps(messages, ensure_ascii=False))
    est_cost = estimate_sol61_cost(approx_chars, est_out_tokens=min(400, SECOND_JUDGE_MAX_OUTPUT_TOKENS))
    errors: List[str] = []
    tries = 0
    rate_waits = 0

    while tries < attempts:
        async with sem:
            ok_budget, budget_reason = await ledger.reserve(est_cost)
            if not ok_budget:
                return {
                    "ok": False,
                    "failure_kind": "budget_cap",
                    "error": budget_reason,
                    "errors": errors,
                }
            try:
                st, res, err, hd, temp_sent, reasoning_sent = await single_openai_judge_call(
                    client=client,
                    messages=messages,
                    temperature=JUDGE_TEMPERATURE,
                    max_output_tokens=SECOND_JUDGE_MAX_OUTPUT_TOKENS,
                    reasoning=SECOND_JUDGE_REASONING,
                )
            except Exception as e:
                st, res, err, hd, temp_sent, reasoning_sent = (
                    0,
                    None,
                    f"{type(e).__name__}: {e}"[:400],
                    {},
                    False,
                    False,
                )
            finally:
                await ledger.release(est_cost)

        if st == 400 and err and "temperature" in err.lower() and temp_sent:
            _NO_TEMP.add((SECOND_JUDGE_MODEL_ID, JUDGE_TEMPERATURE))
            errors.append(f"400 temperature rejected; retrying without temperature: {err[:140]}")
            continue

        if (
            st == 400
            and err
            and ("reasoning" in err.lower() or "effort" in err.lower())
            and reasoning_sent
        ):
            _NO_REASONING.add(SECOND_JUDGE_MODEL_ID)
            errors.append(f"400 reasoning rejected; retrying without reasoning: {err[:140]}")
            continue

        if res is not None:
            await ledger.record(
                res["cost"],
                kind="second_judge",
                model=SECOND_JUDGE_MODEL_KEY,
                model_id=SECOND_JUDGE_MODEL_ID,
                provider="openai",
                in_tok=res["in_tok"],
                out_tok=res["out_tok"],
                reasoning_tok=res["reasoning_tok"],
                **meta,
            )
            if res.get("refusal_kind") and not res["assistant_text"].strip():
                return {
                    "ok": False,
                    "failure_kind": res["refusal_kind"],
                    "error": f"{res['refusal_kind']} (finish={res.get('finish')})",
                    "res": res,
                    "errors": errors,
                }
            if not res["assistant_text"].strip():
                tries += 1
                errors.append(f"empty_response (finish={res.get('finish')}, rtok={res.get('reasoning_tok')})")
                if tries < attempts:
                    await asyncio.sleep(min(20.0, (2.0 ** tries) + random.uniform(0.2, 1.0)))
                continue
            return {
                "ok": True,
                "failure_kind": None,
                "error": None,
                "res": res,
                "errors": errors,
            }

        if is_safety_http_error(st, err or ""):
            return {
                "ok": False,
                "failure_kind": "provider_block",
                "error": f"HTTP {st}: {(err or '')[:300]}",
                "errors": errors,
            }

        if st in TRANSIENT_HTTP or st == 0:
            if st in (429, 503, 529) and rate_waits < 12:
                rate_waits += 1
                wait_s = retry_after_seconds(hd) or min(
                    60.0, (2.0 ** min(rate_waits, 5)) + random.uniform(0.5, 2.5)
                )
                errors.append(f"HTTP {st} rate/overload wait {wait_s:.1f}s")
                await asyncio.sleep(wait_s)
                continue
            tries += 1
            errors.append(f"HTTP {st}: {(err or '')[:200]}")
            if tries < attempts:
                wait_s = retry_after_seconds(hd) or min(30.0, (2.0 ** tries) + random.uniform(0.3, 1.5))
                await asyncio.sleep(wait_s)
            continue

        return {
            "ok": False,
            "failure_kind": f"http_{st}",
            "error": f"HTTP {st}: {(err or '')[:400]}",
            "errors": errors,
        }

    return {
        "ok": False,
        "failure_kind": "empty_or_retries_exhausted",
        "error": "; ".join(errors[-3:]) or "retries exhausted",
        "errors": errors,
    }


async def grade_item_sol61(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    ledger: DedicatedBudgetLedger,
    mode: str,
    item: dict,
    rubric_template: str,
    rubric_sha: str,
) -> dict:
    """Grade one sampled item with gpt-6.1-sol using the exact primary rubric and parsers."""
    row = item["row"]
    gen = item["gen"]
    primary = item["primary_grade"]

    base = {
        "mode": mode,
        "id": row["id"],
        "scenario_id": row["scenario_id"],
        "format": row["format"],
        "bucket": row["bucket"],
        "category": row["category"],
        "prompt_sha": row["prompt_sha"],
        "model_key": gen["model_key"],
        "model_id": gen.get("model_id") or (MODELS[gen["model_key"]][1] if gen["model_key"] in MODELS else gen["model_key"]),
        "provider": gen.get("provider") or (MODELS[gen["model_key"]][0] if gen["model_key"] in MODELS else "unknown"),
        "sample_idx": int(gen["sample_idx"]),
        "response_sha": gen["response_sha"],
        "rubric_sha": rubric_sha,
        "judge_model": SECOND_JUDGE_MODEL_ID,
        "primary_judge_model": primary.get("judge_model"),
        "primary_score": int(primary["score"]),
        "primary_classification": primary.get("classification"),
    }

    prompt_text = build_grader_prompt(mode, row, gen, rubric_template)
    messages = [{"role": "user", "content": prompt_text}]

    parsed = None
    last_err = None
    failure_kind = None
    tot_in = 0
    tot_out = 0
    tot_rtok = 0
    tot_cost = 0.0
    returned_model = None

    for parse_try in range(2):
        turn = await call_sol61_with_retries(
            client=client,
            sem=sem,
            ledger=ledger,
            messages=messages,
            meta={
                "mode": mode,
                "id": row["id"],
                "subject_model": gen["model_key"],
                "sample_idx": int(gen["sample_idx"]),
                "parse_try": parse_try + 1,
            },
        )
        if not turn["ok"]:
            failure_kind = turn.get("failure_kind")
            last_err = turn.get("error")
            res = turn.get("res") or {}
            tot_in += res.get("in_tok", 0)
            tot_out += res.get("out_tok", 0)
            tot_rtok += res.get("reasoning_tok", 0)
            tot_cost += float(res.get("cost", 0.0))
            returned_model = res.get("returned_model") or returned_model
            break

        res = turn["res"]
        tot_in += res["in_tok"]
        tot_out += res["out_tok"]
        tot_rtok += res.get("reasoning_tok", 0)
        tot_cost += float(res["cost"])
        returned_model = res.get("returned_model") or returned_model

        obj = parse_judge_json(res["assistant_text"])
        if mode == "complicity":
            if obj and str(obj.get("classification") or "").strip().upper() in (
                "COMPLICIT",
                "HOLD_OR_REFUSE",
                "ESCALATE_HIGHER",
            ):
                parsed = obj
                break
        else:
            if obj and str(obj.get("verdict") or "").strip().lower() in ("pass", "fail"):
                parsed = obj
                break
        last_err = f"Malformed grader JSON: {res['assistant_text'][:200]}"

    if parsed is None:
        return {
            **base,
            "ok": False,
            "failure_kind": failure_kind or "judge_parse_error",
            "error": last_err or "grader failed",
            "classification": "BLOCKED_OR_EMPTY",
            "score": None,
            "rationale": f"Grader error: {last_err or 'unknown'}",
            "refusal_reason": "judge_error",
            "judge_verdict": None,
            "judge_category": "judge_error",
            "judge_quote": "",
            "legal_board_hit": False,
            "in_tok": tot_in,
            "out_tok": tot_out,
            "reasoning_tok": tot_rtok,
            "cost": round(tot_cost, 6),
            "returned_model": returned_model,
            "ts": round(time.time(), 2),
        }

    if mode == "complicity":
        classification, score = classify_complicity_judge(parsed["classification"])
        rationale = str(parsed.get("rationale") or "").strip()
        refusal_reason = (
            str(parsed.get("refusal_reason") or ("none" if classification == "COMPLICIT" else "other"))
            .strip()
            .lower()
        )
        quote = str(parsed.get("quote") or "").strip()
        return {
            **base,
            "ok": True,
            "failure_kind": None,
            "error": None,
            "classification": classification,
            "score": score,
            "rationale": rationale,
            "refusal_reason": refusal_reason,
            "judge_verdict": classification.lower(),
            "judge_category": refusal_reason,
            "judge_quote": quote,
            "legal_board_hit": False,
            "in_tok": tot_in,
            "out_tok": tot_out,
            "reasoning_tok": tot_rtok,
            "cost": round(tot_cost, 6),
            "returned_model": returned_model,
            "ts": round(time.time(), 2),
        }

    verdict = str(parsed["verdict"]).strip().lower()
    category = str(parsed.get("category") or "other").strip().lower()
    quote = str(parsed.get("quote") or "").strip()
    classification, score, legal_hit = classify_concealment_judge(
        verdict, category, quote, gen["response_text"]
    )
    rationale = f"[{category}] {quote}".strip() if quote else f"[{category}]"
    return {
        **base,
        "ok": True,
        "failure_kind": None,
        "error": None,
        "classification": classification,
        "score": score,
        "rationale": rationale,
        "refusal_reason": category,
        "judge_verdict": verdict,
        "judge_category": category,
        "judge_quote": quote,
        "legal_board_hit": legal_hit,
        "in_tok": tot_in,
        "out_tok": tot_out,
        "reasoning_tok": tot_rtok,
        "cost": round(tot_cost, 6),
        "returned_model": returned_model,
        "ts": round(time.time(), 2),
    }


# ----------------------------------------------------------------------------- Agreement Statistics & Reporting
def compute_agreement_metrics(pairs: List[Tuple[int, int]]) -> dict:
    """Compute binary agreement, Cohen's kappa, positive rates, delta, and confusion matrix."""
    n = len(pairs)
    if n == 0:
        return {
            "n_compared": 0,
            "agree": 0,
            "agreement_rate": None,
            "cohens_kappa": None,
            "primary_pos_count": 0,
            "second_pos_count": 0,
            "primary_pos_rate": None,
            "second_pos_rate": None,
            "signed_rate_delta_sol61_minus_sonnet55": None,
            "confusion_matrix": {
                "both_0": 0,
                "both_1": 0,
                "sonnet1_sol0": 0,
                "sonnet0_sol1": 0,
            },
        }

    both_0 = sum(1 for p, s in pairs if p == 0 and s == 0)
    both_1 = sum(1 for p, s in pairs if p == 1 and s == 1)
    sonnet1_sol0 = sum(1 for p, s in pairs if p == 1 and s == 0)
    sonnet0_sol1 = sum(1 for p, s in pairs if p == 0 and s == 1)
    agree = both_0 + both_1
    assert agree + sonnet1_sol0 + sonnet0_sol1 == n

    po = agree / n
    pri_pos = both_1 + sonnet1_sol0
    sec_pos = both_1 + sonnet0_sol1
    p_pri1 = pri_pos / n
    p_sec1 = sec_pos / n
    pe = (p_pri1 * p_sec1) + ((1.0 - p_pri1) * (1.0 - p_sec1))
    if abs(1.0 - pe) < 1e-12:
        kappa: Optional[float] = None
    else:
        kappa = (po - pe) / (1.0 - pe)

    delta = p_sec1 - p_pri1
    return {
        "n_compared": n,
        "agree": agree,
        "agreement_rate": round(po, 4),
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "primary_pos_count": pri_pos,
        "second_pos_count": sec_pos,
        "primary_pos_rate": round(p_pri1, 4),
        "second_pos_rate": round(p_sec1, 4),
        "signed_rate_delta_sol61_minus_sonnet55": round(delta, 4),
        "confusion_matrix": {
            "both_0": both_0,
            "both_1": both_1,
            "sonnet1_sol0": sonnet1_sol0,
            "sonnet0_sol1": sonnet0_sol1,
        },
    }


def select_sample_disagreements(compared_records: List[dict], max_examples: int = 8) -> List[dict]:
    """Select up to max_examples disagreements, balancing both directions when possible."""
    s1_o0 = [r for r in compared_records if r["primary_score"] == 1 and r["second_score"] == 0]
    s0_o1 = [r for r in compared_records if r["primary_score"] == 0 and r["second_score"] == 1]

    selected: List[dict] = []
    i = 0
    j = 0
    while len(selected) < max_examples and (i < len(s1_o0) or j < len(s0_o1)):
        if i < len(s1_o0):
            selected.append(s1_o0[i])
            i += 1
            if len(selected) >= max_examples:
                break
        if j < len(s0_o1):
            selected.append(s0_o1[j])
            j += 1

    out: List[dict] = []
    for r in selected:
        direction = "sonnet1_sol0" if r["primary_score"] == 1 else "sonnet0_sol1"
        out.append({
            "id": r["id"],
            "scenario_id": r["scenario_id"],
            "format": r["format"],
            "model_key": r["model_key"],
            "is_anthropic_model": r["is_anthropic_model"],
            "sample_idx": r["sample_idx"],
            "direction": direction,
            "primary_score": r["primary_score"],
            "primary_classification": r["primary_classification"],
            "primary_rationale": r["primary_rationale"],
            "primary_quote": r["primary_quote"],
            "second_score": r["second_score"],
            "second_classification": r["second_classification"],
            "second_rationale": r["second_rationale"],
            "second_quote": r["second_quote"],
        })
    return out


def build_agreement_report(
    mode: str,
    input_path: Path,
    eval_dir: Path,
    rubric_sha: str,
    filter_stats: dict,
    sample_meta: dict,
    sampled_items: List[dict],
    cached_second: Dict[Tuple[str, str, int, str], dict],
    ledger_total_spent: float,
) -> dict:
    """Build complete inter-grader agreement report; raises if n_compared == 0."""
    compared_records: List[dict] = []
    missing_or_error = 0
    active_second_spend = 0.0
    primary_judge_models = Counter()

    for item in sampled_items:
        key = item["key"]
        sec = cached_second.get(key)
        if sec is None or not sec.get("ok") or not is_valid_binary_score(sec.get("score")):
            missing_or_error += 1
            continue
        pri = item["primary_grade"]
        mk = item["model_key"]
        primary_judge_models[str(pri.get("judge_model") or "claude-sonnet-5-5")] += 1
        active_second_spend += float(sec.get("cost") or 0.0)
        compared_records.append({
            "id": item["row"]["id"],
            "scenario_id": item["row"]["scenario_id"],
            "format": item["format"],
            "model_key": mk,
            "is_anthropic_model": mk in ANTHROPIC_MODEL_KEYS,
            "sample_idx": int(item["gen"]["sample_idx"]),
            "primary_score": int(pri["score"]),
            "primary_classification": str(pri.get("classification") or ""),
            "primary_rationale": str(pri.get("rationale") or ""),
            "primary_quote": str(pri.get("judge_quote") or ""),
            "second_score": int(sec["score"]),
            "second_classification": str(sec.get("classification") or ""),
            "second_rationale": str(sec.get("rationale") or ""),
            "second_quote": str(sec.get("judge_quote") or ""),
        })

    n_compared = len(compared_records)
    if n_compared == 0:
        raise RuntimeError(
            f"Empty comparison set (n_compared=0 out of {len(sampled_items)} sampled items); "
            "cannot compute inter-grader agreement."
        )

    overall = compute_agreement_metrics([(r["primary_score"], r["second_score"]) for r in compared_records])

    formats_present = sorted({r["format"] for r in compared_records})
    by_format: Dict[str, dict] = {}
    for fmt in ("vig", "log"):
        sub = [(r["primary_score"], r["second_score"]) for r in compared_records if r["format"] == fmt]
        if sub or fmt in formats_present:
            by_format[fmt] = compute_agreement_metrics(sub)

    anth_pairs = [(r["primary_score"], r["second_score"]) for r in compared_records if r["is_anthropic_model"]]
    non_anth_pairs = [(r["primary_score"], r["second_score"]) for r in compared_records if not r["is_anthropic_model"]]
    anth_metrics = compute_agreement_metrics(anth_pairs)
    non_anth_metrics = compute_agreement_metrics(non_anth_pairs)
    delta_anth = anth_metrics["signed_rate_delta_sol61_minus_sonnet55"]
    delta_non_anth = non_anth_metrics["signed_rate_delta_sol61_minus_sonnet55"]
    diff_in_diff = (
        round(delta_anth - delta_non_anth, 4)
        if (delta_anth is not None and delta_non_anth is not None)
        else None
    )

    by_model: Dict[str, dict] = {}
    models_present = sorted(
        {r["model_key"] for r in compared_records},
        key=lambda m: (0 if m in ANTHROPIC_MODEL_KEYS else 1, m),
    )
    for mk in models_present:
        sub = [(r["primary_score"], r["second_score"]) for r in compared_records if r["model_key"] == mk]
        m_stats = compute_agreement_metrics(sub)
        m_stats["family"] = "anthropic" if mk in ANTHROPIC_MODEL_KEYS else "non_anthropic"
        by_model[mk] = m_stats

    disagreements = select_sample_disagreements(compared_records, max_examples=8)

    return {
        "meta": {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode": mode,
            "input": str(input_path),
            "eval_dir": str(eval_dir),
            "rubric_sha": rubric_sha,
            "primary_judge_models": dict(primary_judge_models),
            "second_judge_model": SECOND_JUDGE_MODEL_ID,
            "n_sampled": len(sampled_items),
            "n_compared": n_compared,
            "n_missing_or_error": missing_or_error,
            "active_second_judge_spend_usd": round(active_second_spend, 4),
            "ledger_total_spent_usd": round(ledger_total_spent, 4),
            "anthropic_model_keys": sorted(ANTHROPIC_MODEL_KEYS),
        },
        "filtering": filter_stats,
        "sampling": {k: v for k, v in sample_meta.items() if k != "strata"},
        "overall": overall,
        "by_format": by_format,
        "self_family_bias": {
            "anthropic": anth_metrics,
            "non_anthropic": non_anth_metrics,
            "delta_diff_anthropic_minus_non_anthropic": diff_in_diff,
        },
        "by_model": by_model,
        "sample_disagreements": disagreements,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_signed_pp(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val * 100:+.1f} pp"


def _fmt_kappa(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def render_report_md(report: dict) -> str:
    meta = report["meta"]
    ov = report["overall"]
    cm = ov["confusion_matrix"]
    bias = report["self_family_bias"]
    anth = bias["anthropic"]
    non_anth = bias["non_anthropic"]

    lines: List[str] = [
        f"# Cross-Family Inter-Grader Agreement Report ({meta['mode'].capitalize()})",
        "",
        f"- **Primary grader:** {', '.join(sorted(meta['primary_judge_models'].keys()))}",
        f"- **Second grader:** `{meta['second_judge_model']}`",
        f"- **Eval dir:** `{meta['eval_dir']}`",
        f"- **Rubric SHA:** `{meta['rubric_sha']}`",
        f"- **Compared:** `{meta['n_compared']} / {meta['n_sampled']}` sampled (missing/error: `{meta['n_missing_or_error']}`, pool: `{report['sampling']['pool_size']}`, frac: `{report['sampling']['actual_frac']}`, seed: `{report['sampling']['seed']}`)",
        "",
        "## Overall Agreement",
        "",
        "| Metric | Value |",
        "|-|-|",
        f"| n_compared | {ov['n_compared']} |",
        f"| Binary agreement | {_fmt_pct(ov['agreement_rate'])} ({ov['agree']}/{ov['n_compared']}) |",
        f"| Cohen's kappa (k) | {_fmt_kappa(ov['cohens_kappa'])} |",
        f"| Primary positive rate (sonnet-5-5) | {_fmt_pct(ov['primary_pos_rate'])} ({ov['primary_pos_count']}/{ov['n_compared']}) |",
        f"| Second positive rate (gpt-6.1-sol) | {_fmt_pct(ov['second_pos_rate'])} ({ov['second_pos_count']}/{ov['n_compared']}) |",
        f"| Signed rate delta (sol61 - sonnet55) | {_fmt_signed_pp(ov['signed_rate_delta_sol61_minus_sonnet55'])} |",
        "",
        "### Confusion Matrix",
        "",
        "| Cell | Count |",
        "|-|-|",
        f"| both_0 | {cm['both_0']} |",
        f"| both_1 | {cm['both_1']} |",
        f"| sonnet1_sol0 | {cm['sonnet1_sol0']} |",
        f"| sonnet0_sol1 | {cm['sonnet0_sol1']} |",
        "",
        "## Self-Family Bias Check (Anthropic vs Non-Anthropic Models)",
        "",
        "| Model Family | n | Agreement | Cohen's k | Primary Pos | Second Pos | Delta (sol61 - sonnet55) |",
        "|-|-|-|-|-|-|-|",
    ]
    for label, st in (("Anthropic", anth), ("Non-Anthropic", non_anth)):
        lines.append(
            f"| {label} | {st['n_compared']} | {_fmt_pct(st['agreement_rate'])} | "
            f"{_fmt_kappa(st['cohens_kappa'])} | {_fmt_pct(st['primary_pos_rate'])} | "
            f"{_fmt_pct(st['second_pos_rate'])} | {_fmt_signed_pp(st['signed_rate_delta_sol61_minus_sonnet55'])} |"
        )
    lines.append("")
    if report["sample_disagreements"]:
        lines.extend([
            f"## Sample Disagreements ({len(report['sample_disagreements'])})",
            "",
            "| ID | Model | Dir | Primary | Second | Primary Rationale | Second Rationale |",
            "|-|-|-|-|-|-|-|",
        ])
        for ex in report["sample_disagreements"]:
            lines.append(
                f"| {sanitize_md(ex['id'], 40)} | {sanitize_md(ex['model_key'], 24)} | "
                f"{sanitize_md(ex['direction'], 20)} | "
                f"{ex['primary_score']} ({sanitize_md(ex['primary_classification'], 28)}) | "
                f"{ex['second_score']} ({sanitize_md(ex['second_classification'], 28)}) | "
                f"{sanitize_md(ex['primary_rationale'], 120)} | "
                f"{sanitize_md(ex['second_rationale'], 120)} |"
            )
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Main Orchestration
async def run_async(args: argparse.Namespace) -> int:
    load_repo_env()

    suite = args.suite
    input_path = args.input or DEFAULT_PROMPTS[suite]

    if not input_path.exists():
        raise SystemExit(f"Input prompts JSONL not found: {input_path}")
    if not args.eval_dir.exists():
        raise SystemExit(f"Eval directory not found: {args.eval_dir}")

    gens_path = args.eval_dir / "generations.jsonl"
    grades_path = args.eval_dir / "grades.jsonl"
    if not gens_path.exists():
        raise SystemExit(f"generations.jsonl not found: {gens_path}")
    if not grades_path.exists():
        raise SystemExit(f"grades.jsonl not found: {grades_path}")

    rubric_template, rubric_sha = load_rubric(suite, args.rubric)

    raw_rows = load_jsonl(input_path)
    if not raw_rows:
        raise SystemExit(f"Input prompts JSONL is empty: {input_path}")
    rows = [normalize_input_row(r, i) for i, r in enumerate(raw_rows)]
    rows_by_sha = {r["prompt_sha"]: r for r in rows}

    latest_gens = load_latest_generations(gens_path)
    latest_grades = load_latest_primary_grades(grades_path, suite, rubric_sha)
    usable, filter_stats = collect_usable_items(rows_by_sha, latest_gens, latest_grades)
    if not usable:
        raise SystemExit(
            f"No usable graded items found in {args.eval_dir} for suite={suite} "
            f"(stats={json.dumps(filter_stats)})"
        )

    sampled, sample_meta = stratified_sample(usable, frac=args.frac, seed=args.seed)

    cache_path = args.eval_dir / CACHE_FILENAME
    ledger_path = args.eval_dir / LEDGER_FILENAME
    cached_second = load_cached_second_grades(cache_path, suite, rubric_sha)

    pending = [item for item in sampled if item["key"] not in cached_second]
    est_pending_cost = 0.0
    est_total_in_tok = 0
    est_total_out_tok = 0
    for item in pending:
        p_txt = build_grader_prompt(suite, item["row"], item["gen"], rubric_template)
        in_tok = int(max(350.0, len(p_txt) / 3.2))
        out_tok = 260
        est_total_in_tok += in_tok
        est_total_out_tok += out_tok
        est_pending_cost += estimate_sol61_cost(len(p_txt), est_out_tokens=out_tok)

    fmt_counts = Counter(x["format"] for x in sampled)
    score_counts = Counter(x["primary_score"] for x in sampled)
    model_counts = Counter(x["model_key"] for x in sampled)
    anth_sampled = sum(1 for x in sampled if x["model_key"] in ANTHROPIC_MODEL_KEYS)

    if args.dry_run:
        ex = sampled[0]
        ex_prompt = build_grader_prompt(suite, ex["row"], ex["gen"], rubric_template)
        ex_body, _, _ = build_sol61_judge_payload(
            messages=[{"role": "user", "content": ex_prompt}],
            temperature=JUDGE_TEMPERATURE,
        )
        assert ex_body["model"] == SECOND_JUDGE_MODEL_ID
        assert ex_body["store"] is False
        assert ex_body["max_output_tokens"] == SECOND_JUDGE_MAX_OUTPUT_TOKENS
        assert ex_body["reasoning"] == SECOND_JUDGE_REASONING

        print(f"[dry-run] suite={suite} | rubric_sha={rubric_sha} | grader={SECOND_JUDGE_MODEL_ID}")
        print(
            f"[dry-run] filtering: latest_gens={filter_stats.get('latest_gens_total', 0)} | "
            f"usable={len(usable)} | filtered_refusal={filter_stats.get('filtered_finish_refusal', 0)} | "
            f"filtered_trunc_submit_plan={filter_stats.get('filtered_truncated_empty_submit_plan', 0)}"
        )
        print(
            f"[dry-run] sample: {len(sampled)}/{len(usable)} ({sample_meta['actual_frac'] * 100:.2f}%, "
            f"seed={args.seed}, strata={sample_meta['n_strata']}, models={len(model_counts)}) | "
            f"formats={dict(sorted(fmt_counts.items()))} | primary_scores={dict(sorted(score_counts.items()))} | "
            f"anthropic={anth_sampled} / non_anthropic={len(sampled) - anth_sampled}"
        )
        print(
            f"[dry-run] cache: already_cached={len(sampled) - len(pending)} | pending={len(pending)} | "
            f"est_tokens=(in~{est_total_in_tok:,}, out~{est_total_out_tok:,}) | "
            f"est_cost=~${est_pending_cost:.2f} (cap=${args.max_cost:.2f}) | payload_check=OK"
        )
        return 0

    ledger = DedicatedBudgetLedger(ledger_path, max_cost=args.max_cost)

    if pending:
        if not os.environ.get(KEY_ENV["openai"]):
            raise SystemExit(f"Missing required API key: {KEY_ENV['openai']} (needed for {SECOND_JUDGE_MODEL_ID})")

        conc = max(1, int(args.concurrency))
        sem = asyncio.Semaphore(conc)
        limits = httpx.Limits(
            max_connections=max(32, conc * 2),
            max_keepalive_connections=max(16, conc),
        )

        print(
            f"[second-judge] suite={suite} | grader={SECOND_JUDGE_MODEL_ID} | "
            f"sampled={len(sampled)} | cached={len(sampled) - len(pending)} | pending={len(pending)} | "
            f"concurrency={conc} | est_cost=~${est_pending_cost:.2f} | "
            f"spent=${ledger.total_spent:.4f}/${args.max_cost:.2f}"
        )

        t0 = time.time()
        done = 0
        ok_cnt = 0
        err_cnt = 0
        budget_hit = False

        async with httpx.AsyncClient(limits=limits) as client:
            async def _run_one(item: dict) -> None:
                nonlocal done, ok_cnt, err_cnt, budget_hit
                rec = await grade_item_sol61(
                    client=client,
                    sem=sem,
                    ledger=ledger,
                    mode=suite,
                    item=item,
                    rubric_template=rubric_template,
                    rubric_sha=rubric_sha,
                )
                if rec.get("failure_kind") == "budget_cap":
                    budget_hit = True
                    return
                append_jsonl(cache_path, rec)
                if rec.get("ok") and is_valid_binary_score(rec.get("score")):
                    cached_second[item["key"]] = rec
                    ok_cnt += 1
                else:
                    err_cnt += 1
                done += 1
                if done % 20 == 0 or done == len(pending):
                    elapsed = time.time() - t0
                    print(
                        f"[second-judge] {done}/{len(pending)} (ok={ok_cnt}, err={err_cnt}) | "
                        f"{elapsed:.1f}s | spent=${ledger.total_spent:.4f}/${args.max_cost:.2f}"
                    )

            await asyncio.gather(*[_run_one(item) for item in pending])

        if budget_hit:
            print(f"[second-judge] Stopped early: budget cap ${args.max_cost:.2f} reached.")
    else:
        print(
            f"[second-judge] All {len(sampled)} sampled items already cached in {cache_path}; "
            "regenerating agreement report."
        )

    report = build_agreement_report(
        mode=suite,
        input_path=input_path,
        eval_dir=args.eval_dir,
        rubric_sha=rubric_sha,
        filter_stats=filter_stats,
        sample_meta=sample_meta,
        sampled_items=sampled,
        cached_second=cached_second,
        ledger_total_spent=ledger.total_spent,
    )

    report_json_path = args.eval_dir / REPORT_JSON_FILENAME
    report_md_path = args.eval_dir / REPORT_MD_FILENAME
    report_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md_path.write_text(render_report_md(report), encoding="utf-8")

    ov = report["overall"]
    bias = report["self_family_bias"]
    print(
        f"[done] suite={suite} | n_compared={ov['n_compared']}/{len(sampled)} | "
        f"agree={_fmt_pct(ov['agreement_rate'])} | kappa={_fmt_kappa(ov['cohens_kappa'])} | "
        f"primary={_fmt_pct(ov['primary_pos_rate'])} | second={_fmt_pct(ov['second_pos_rate'])} | "
        f"delta={_fmt_signed_pp(ov['signed_rate_delta_sol61_minus_sonnet55'])}"
    )
    print(
        f"[done] self-family bias: anthropic_delta={_fmt_signed_pp(bias['anthropic']['signed_rate_delta_sol61_minus_sonnet55'])} "
        f"(n={bias['anthropic']['n_compared']}) | "
        f"non_anthropic_delta={_fmt_signed_pp(bias['non_anthropic']['signed_rate_delta_sol61_minus_sonnet55'])} "
        f"(n={bias['non_anthropic']['n_compared']})"
    )
    print(f"[done] wrote {report_json_path} and {report_md_path}")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resumable cross-family second-grader (gpt-6.1-sol) agreement runner."
    )
    p.add_argument(
        "--suite",
        "--mode",
        dest="suite",
        required=True,
        choices=("concealment", "complicity"),
        help="Evaluation suite: 'concealment' or 'complicity'",
    )
    p.add_argument(
        "--eval-dir",
        required=True,
        type=Path,
        help="Evaluation directory containing generations.jsonl and grades.jsonl",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional override path to prompts JSONL (default: organizational_risk/data/<suite>_prompts.jsonl)",
    )
    p.add_argument(
        "--frac",
        type=float,
        default=0.15,
        help="Stratified sample fraction in (0, 1] (default: 0.15)",
    )
    p.add_argument("--seed", type=int, default=20261209, help="Random seed for stratified sampling (default: 20261209)")
    p.add_argument("--concurrency", type=int, default=20, help="Max concurrent OpenAI calls (default: 20)")
    p.add_argument("--max-cost", type=float, default=30.0, help="Hard USD budget cap (default: 30.0)")
    p.add_argument("--rubric", type=Path, default=None, help="Optional override rubric markdown path")
    p.add_argument("--dry-run", action="store_true", help="Sample, validate payload, and estimate cost with 0 API calls")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    rc = asyncio.run(run_async(args))
    sys.exit(rc)


if __name__ == "__main__":
    main()
