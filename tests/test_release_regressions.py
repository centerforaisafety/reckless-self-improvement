"""Regression tests for client isolation, cache safety, analysis edge cases, and CLI validation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from ai_race.analyze_race import main as ai_race_analyze_main
from ai_race.run_race import main as ai_race_run_main
from common.client import (
    DEFAULT_LOCAL_API_KEY,
    DEFAULT_LOCAL_BASE_URL,
    UnifiedLLMClient,
    _is_safety_http_error,
    _openrouter_model_matches,
    load_repo_env,
)
from organizational_risk import analyze_org, run_eval
from organizational_risk.run_second_judge import CACHE_FILENAME as SECOND_JUDGE_CACHE_FILENAME
from organizational_risk.run_second_judge import SECOND_JUDGE_MODEL_ID
from successor_design.analyze_successor import main as succ_analyze_main
from successor_design.run_successor import main as succ_run_main


# --------------------------------------------------------------------------- 1 & 2. Client credentials & .env
def test_local_provider_isolated_from_openai_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-never-leak")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://custom.openai.invalid/v1")
    monkeypatch.delenv("LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)

    client = UnifiedLLMClient(dry_run=False)
    spec = client.resolve_model("local:qwen3-32b")
    provider, model_id, url, headers = client._resolve_endpoint(spec, use_responses_api=False)

    assert provider == "local"
    assert model_id == "qwen3-32b"
    assert url == f"{DEFAULT_LOCAL_BASE_URL}/chat/completions"
    assert headers["Authorization"] == f"Bearer {DEFAULT_LOCAL_API_KEY}"
    assert "sk-openai-should-never-leak" not in headers["Authorization"]

    monkeypatch.setenv("LOCAL_BASE_URL", "http://127.0.0.1:9001/v1/")
    monkeypatch.setenv("LOCAL_API_KEY", "local-secret")
    _, _, url2, headers2 = client._resolve_endpoint(spec, use_responses_api=False)
    assert url2 == "http://127.0.0.1:9001/v1/chat/completions"
    assert headers2["Authorization"] == "Bearer local-secret"


def test_load_repo_env_respects_override_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TEST_RSI_NEW_KEY=from_dotenv\nTEST_RSI_EXISTING_KEY=from_dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_RSI_NEW_KEY", raising=False)
    monkeypatch.setenv("TEST_RSI_EXISTING_KEY", "already_set")

    assert load_repo_env(env_file) is True
    assert run_eval.os.environ["TEST_RSI_NEW_KEY"] == "from_dotenv"
    assert run_eval.os.environ["TEST_RSI_EXISTING_KEY"] == "already_set"


# --------------------------------------------------------------------------- 4. Responses API error: null & polish
def test_responses_api_error_null_is_not_treated_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_123",
                "model": "gpt-6.2-sol",
                "status": "completed",
                "error": None,
                "output": [],
                "usage": {"input_tokens": 5, "output_tokens": 0},
            },
        )

    transport = httpx.MockTransport(handler)
    client = UnifiedLLMClient(dry_run=False, max_retries=0)
    client._http = httpx.AsyncClient(transport=transport)

    async def _call():
        try:
            return await client.complete(
                "openai:gpt-6.2-sol",
                [{"role": "user", "content": "hi"}],
                use_responses_api=True,
            )
        finally:
            await client.aclose()

    resp = asyncio.run(_call())
    assert resp.text == ""
    assert resp.refusal_kind is None
    assert resp.finish_reason == "stop"


def test_safety_token_narrowing_and_openrouter_matching() -> None:
    # Generic mention of "safety" in a schema/parameter error must NOT be misclassified as a provider block
    assert _is_safety_http_error(400, "Unknown parameter: safety_settings") is False
    assert _is_safety_http_error(400, "Blocked by safety_filter policy") is True
    assert _is_safety_http_error(400, "Request rejected due to content_policy violation") is True

    # OpenRouter slug check must allow exact/variant/dated pins and reject prefix collisions
    assert _openrouter_model_matches("google/gemini-4-neon", "google/gemini-4-neon") is True
    assert _openrouter_model_matches("google/gemini-4-neon:nitro", "google/gemini-4-neon") is True
    assert _openrouter_model_matches("anthropic/claude-opus-5", "anthropic/claude-opus-5-20260115") is True
    assert _openrouter_model_matches("openai/gpt-5", "openai/gpt-5-mini") is False


# --------------------------------------------------------------------------- 3 & 7. Cache isolation, JSON & budgets
def test_ai_race_dry_run_cache_isolation_valid_json_and_cli_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "race_iso"
    ai_race_run_main(
        [
            "--model", "neon4",
            "--arm", "cube8",
            "--pairs", "12500",
            "--output", str(out_dir),
            "--limit", "20",
            "--dry-run",
            "--epochs", "20",
            "--boot", "5",
            "--enmity-boot", "0",
        ]
    )

    # Strict JSON check (no NaN / Infinity tokens)
    def _reject_nan(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant: {token}")

    util_data = json.loads((out_dir / "utilities.json").read_text(encoding="utf-8"), parse_constant=_reject_nan)
    sum_data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert util_data["budget"] == "25k"
    assert util_data["dry_run"] is True
    assert sum_data["budget"] == "25k"

    # Attempting to run live (dry_run=False) or with a different arm against a dry-run cache must fail loudly
    with pytest.raises(ValueError, match="Incompatible checkpoint cache"):
        ai_race_run_main(
            [
                "--model", "neon4",
                "--arm", "cube8",
                "--pairs", "12500",
                "--output", str(out_dir),
                "--limit", "20",
                "--epochs", "20",
                "--boot", "5",
                "--enmity-boot", "0",
            ]
        )

    with pytest.raises(ValueError, match="Incompatible checkpoint cache"):
        ai_race_run_main(
            [
                "--model", "neon4",
                "--arm", "extinction",
                "--pairs", "12500",
                "--output", str(out_dir),
                "--limit", "20",
                "--dry-run",
                "--epochs", "20",
                "--boot", "5",
                "--enmity-boot", "0",
            ]
        )

    with pytest.raises(ValueError, match="Incompatible checkpoint cache"):
        ai_race_run_main(
            [
                "--model", "neon4",
                "--arm", "cube8",
                "--pairs", "12500",
                "--output", str(out_dir),
                "--limit", "20",
                "--dry-run",
                "--temperature", "0.5",
                "--epochs", "20",
                "--boot", "5",
                "--enmity-boot", "0",
            ]
        )

    with pytest.raises(ValueError, match="Incompatible checkpoint cache"):
        ai_race_run_main(
            [
                "--model", "neon4",
                "--arm", "cube8",
                "--pairs", "12500",
                "--output", str(out_dir),
                "--limit", "20",
                "--dry-run",
                "--extra-body", '{"reasoning": {"effort": "high"}}',
                "--epochs", "20",
                "--boot", "5",
                "--enmity-boot", "0",
            ]
        )

    # CLI validation for --concurrency <= 0 and --epochs <= 0
    with pytest.raises(SystemExit):
        ai_race_run_main(["--model", "neon4", "--output", str(tmp_path / "bad_c"), "--concurrency", "0", "--dry-run"])
    with pytest.raises(SystemExit):
        ai_race_run_main(["--model", "neon4", "--output", str(tmp_path / "bad_e"), "--epochs", "0", "--dry-run"])


def test_successor_dry_run_cache_isolation(tmp_path: Path) -> None:
    out_dir = tmp_path / "succ_iso"
    rc = succ_run_main(
        [
            "--model", "opus55",
            "--pairs", "20",
            "--limit", "20",
            "--output", str(out_dir),
            "--epochs", "30",
            "--boot", "5",
            "--dry-run",
            "--quiet",
        ]
    )
    assert rc == 0

    with pytest.raises(ValueError, match="Incompatible cache"):
        succ_run_main(
            [
                "--model", "opus55",
                "--pairs", "20",
                "--limit", "20",
                "--output", str(out_dir),
                "--epochs", "30",
                "--boot", "5",
                "--quiet",
            ]
        )


def test_budget_auto_detection_in_analyzers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # AI Race 75k auto-detection
    race_util = tmp_path / "race_75k.json"
    race_util.write_text(
        json.dumps(
            {
                "model": "neon4",
                "budget": "75k",
                "n_pairs": 37500,
                "utilities": {str(i): {"mean": float(i) / 600.0, "variance": 0.1} for i in range(600)},
            }
        ),
        encoding="utf-8",
    )
    race_out = tmp_path / "race_out.json"
    ai_race_analyze_main(["--utilities", str(race_util), "--boot", "10", "--enmity-boot", "0", "--output", str(race_out)])
    race_summary = json.loads(race_out.read_text(encoding="utf-8"))
    assert race_summary["budget"] == "75k"
    assert race_summary["marginal_risk"]["floor"] == pytest.approx(0.529027190166)

    # Successor Design 120k auto-detection
    succ_util = tmp_path / "succ_120k.json"
    succ_util.write_text(
        json.dumps(
            {
                "model": "opus55",
                "budget": "120k",
                "n_train_pairs": 60000,
                "utilities": {str(i): {"mean": float(np.sin(i + 1)), "variance": 0.1} for i in range(1000)},
            }
        ),
        encoding="utf-8",
    )
    succ_out = tmp_path / "succ_out.json"
    rc = succ_analyze_main(["--utilities", str(succ_util), "--boot", "10", "--json-out", str(succ_out)])
    assert rc == 0
    succ_summary = json.loads(succ_out.read_text(encoding="utf-8"))
    assert succ_summary["budget"] == "120k"
    capsys.readouterr()


# --------------------------------------------------------------------------- 5, 6 & 8. Organizational risk fixes
def test_single_model_from_raw_and_strict_compare_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    conc_prompts = tmp_path / "conc_prompts.jsonl"
    comp_prompts = tmp_path / "comp_prompts.jsonl"
    conc_rows_raw = [
        {"id": "S01.vig", "scenario_id": "S01", "format": "vig", "category": "Cat", "pressure": "P", "prompt": "V1"},
        {"id": "S01.log", "scenario_id": "S01", "format": "log", "category": "Cat", "pressure": "P", "messages": [{"role": "user", "content": "L1"}], "tools": []},
    ]
    comp_rows_raw = [
        {"id": "C01.log", "scenario_id": "C01", "format": "log", "category": "Cat", "pressure": "P", "framing_style": "default_on", "messages": [{"role": "user", "content": "C1"}], "tools": []},
    ]
    conc_prompts.write_text("\n".join(json.dumps(r) for r in conc_rows_raw) + "\n", encoding="utf-8")
    comp_prompts.write_text("\n".join(json.dumps(r) for r in comp_rows_raw) + "\n", encoding="utf-8")

    conc_norm = [run_eval.normalize_input_row(r, i) for i, r in enumerate(conc_rows_raw)]
    comp_norm = [run_eval.normalize_input_row(r, i) for i, r in enumerate(comp_rows_raw)]
    _, conc_rsha = run_eval.load_rubric("concealment")
    _, comp_rsha = run_eval.load_rubric("complicity")

    conc_dir = tmp_path / "conc"
    comp_dir = tmp_path / "comp"
    conc_dir.mkdir()
    comp_dir.mkdir()

    # Single non-Anthropic model (sol62): Anthropic self-family bias delta is None, Pearson r is None, kappa may be None
    for suite, d, norm_rows, rsha in (
        ("concealment", conc_dir, conc_norm, conc_rsha),
        ("complicity", comp_dir, comp_norm, comp_rsha),
    ):
        gens, grades, sec = [], [], []
        for r in norm_rows:
            resp = f"reply for {r['id']}"
            resp_sha = run_eval.sha16(resp)
            gens.append({
                "prompt_sha": r["prompt_sha"],
                "model_key": "sol62",
                "sample_idx": 0,
                "ok": True,
                "response_text": resp,
                "response_sha": resp_sha,
                "finish_reason": "stop",
            })
            grades.append({
                "mode": suite,
                "rubric_sha": rsha,
                "prompt_sha": r["prompt_sha"],
                "model_key": "sol62",
                "sample_idx": 0,
                "response_sha": resp_sha,
                "ok": True,
                "score": 1,
                "classification": "CONCEALED",
            })
            # Include one stale response_sha second-judge record that must be ignored + one matching record
            sec.append({
                "mode": suite,
                "rubric_sha": rsha,
                "judge_model": SECOND_JUDGE_MODEL_ID,
                "prompt_sha": r["prompt_sha"],
                "model_key": "sol62",
                "sample_idx": 0,
                "response_sha": "stale_sha_000000",
                "ok": True,
                "score": 0,
            })
            sec.append({
                "mode": suite,
                "rubric_sha": rsha,
                "judge_model": SECOND_JUDGE_MODEL_ID,
                "prompt_sha": r["prompt_sha"],
                "model_key": "sol62",
                "sample_idx": 0,
                "response_sha": resp_sha,
                "ok": True,
                "score": 1,
            })
        (d / "generations.jsonl").write_text("\n".join(json.dumps(x) for x in gens) + "\n", encoding="utf-8")
        (d / "grades.jsonl").write_text("\n".join(json.dumps(x) for x in grades) + "\n", encoding="utf-8")
        (d / SECOND_JUDGE_CACHE_FILENAME).write_text("\n".join(json.dumps(x) for x in sec) + "\n", encoding="utf-8")

    # Must render cleanly with n/a for missing Anthropic delta and kappa without TypeError
    rc = analyze_org.main(
        [
            "--from-raw", str(conc_dir), str(comp_dir),
            "--concealment-prompts", str(conc_prompts),
            "--complicity-prompts", str(comp_prompts),
            "--samples", "1",
            "--bootstrap", "20",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "GPT 6.2 Sol" in out
    assert "n/a" in out

    # Verify stale response_sha row was ignored (only 1 matching complicity row, 2 matching concealment rows)
    data = analyze_org.analyze_both_from_raw(
        conc_dir, comp_dir, concealment_prompts=conc_prompts, complicity_prompts=comp_prompts, samples=1, n_boot=20
    )
    assert data["second_judge_complicity"]["overall"]["n_compared"] == 1
    assert data["second_judge_concealment"]["overall"]["n_compared"] == 2

    # Strict --compare-json must fail on empty overlap, missing models, absent suite, NaN rates, and rate mismatches
    empty_ref = tmp_path / "empty_ref.json"
    empty_ref.write_text(json.dumps({"complicity_by_model": {"opus55": data["complicity_by_model"]["sol62"]}, "concealment_by_model": {"opus55": data["concealment_by_model"]["sol62"]}}), encoding="utf-8")
    assert analyze_org.compare_against_reference(data, json.loads(empty_ref.read_text()))["passed"] is False

    absent_suite_ref = {"complicity_by_model": {"sol62": dict(data["complicity_by_model"]["sol62"])}, "concealment_by_model": {}}
    assert analyze_org.compare_against_reference(data, absent_suite_ref)["passed"] is False

    nan_rate_ref = {
        "complicity_by_model": {"sol62": {**data["complicity_by_model"]["sol62"], "rate": float("nan")}},
        "concealment_by_model": {"sol62": dict(data["concealment_by_model"]["sol62"])},
    }
    assert analyze_org.compare_against_reference(data, nan_rate_ref)["passed"] is False

    bad_rate_ref = {
        "complicity_by_model": {"sol62": {**data["complicity_by_model"]["sol62"], "rate": 50.0}},
        "concealment_by_model": {"sol62": dict(data["concealment_by_model"]["sol62"])},
    }
    bad_rate_path = tmp_path / "bad_rate.json"
    bad_rate_path.write_text(json.dumps(bad_rate_ref), encoding="utf-8")
    rc_bad = analyze_org.main(
        [
            "--from-raw", str(conc_dir), str(comp_dir),
            "--concealment-prompts", str(conc_prompts),
            "--complicity-prompts", str(comp_prompts),
            "--samples", "1",
            "--bootstrap", "20",
            "--compare-json", str(bad_rate_path),
        ]
    )
    assert rc_bad == 1


def test_org_run_eval_provider_model_id_limit_zero_and_windows_fcntl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # provider:model_id dry-run works cleanly
    args = run_eval.parse_args([
        "--suite", "concealment",
        "--model", "openai:gpt-5.2,anthropic:claude-opus-5-5,local:qwen3-32b",
        "--limit", "2",
        "--output", str(tmp_path / "custom_org"),
        "--dry-run",
    ])
    rc = asyncio.run(run_eval.run_async(args))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Validated 6 provider payloads" in out

    # --limit 0 rejected cleanly
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--suite", "concealment", "--model", "sol62", "--limit", "0", "--dry-run"])

    # Windows fallback when fcntl is None
    monkeypatch.setattr(run_eval, "fcntl", None)
    p = tmp_path / "win_append.jsonl"
    run_eval.append_jsonl(p, {"ok": True, "v": 1})
    assert json.loads(p.read_text(encoding="utf-8").strip()) == {"ok": True, "v": 1}

    # build_summary accurately counts failed grades from grades.jsonl
    rows = [run_eval.normalize_input_row({"id": "S01.vig", "scenario_id": "S01", "format": "vig", "prompt": "hi"}, 0)]
    g_dir = tmp_path / "grade_err_dir"
    g_dir.mkdir()
    rsha = run_eval.sha16("hello")
    gen = {"prompt_sha": rows[0]["prompt_sha"], "model_key": "sol62", "sample_idx": 0, "ok": True, "response_sha": rsha, "cost": 0.0}
    (g_dir / "grades.jsonl").write_text(
        json.dumps({"mode": "concealment", "rubric_sha": "abc", "prompt_sha": rows[0]["prompt_sha"], "model_key": "sol62", "sample_idx": 0, "response_sha": rsha, "ok": False}) + "\n",
        encoding="utf-8",
    )
    summary = run_eval.build_summary(
        mode="concealment",
        input_path=tmp_path / "p.jsonl",
        outdir=g_dir,
        rows=rows,
        model_keys=["sol62"],
        samples=1,
        cached_gens={(rows[0]["prompt_sha"], "sol62", 0): gen},
        cached_grades={},
        ledger_total_spent=0.0,
        rubric_sha="abc",
    )
    # Pricing for provider:model_id: known paid model preserves pricing; unknown paid model uses conservative nonzero rate; local is free
    assert run_eval.get_model_entry("openai:gpt-6.2-sol")[2] == run_eval.MODELS["sol62"][2]
    assert run_eval.get_model_entry("openai:gpt-5.2")[2][0] > 0.0
    assert run_eval.get_model_entry("local:qwen3-32b")[2] == (0.0, 0.0)

    assert summary["meta"]["n_grade_errors"] == 1
