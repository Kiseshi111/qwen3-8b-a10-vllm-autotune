#!/usr/bin/env python3
"""Run fixed chat quality prompts against a local vLLM OpenAI API."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


TSV_HEADER = (
    "label\tmode\tn_total\tpass_rate\texact_match\tjson_valid\t"
    "repeat_fail\tempty_fail\tavg_latency_s\tnote\n"
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS = ROOT_DIR / "prompts" / "quality_prompts.jsonl"
DEFAULT_QUALITY_TSV = ROOT_DIR / "results" / "tables" / "results_quality.tsv"


def load_prompts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def extract_json_blob(text: str) -> Any | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    start_arr = text.find("[")
    if start_arr != -1 and (start == -1 or start_arr < start):
        start = start_arr
    if start == -1:
        return None
    snippet = text[start:]
    for end in range(len(snippet), 0, -1):
        try:
            return json.loads(snippet[:end])
        except json.JSONDecodeError:
            continue
    return None


def is_repetitive(text: str) -> bool:
    if len(text) < 80:
        return False
    # Same 30-char chunk repeated 4+ times
    for width in (20, 30, 40):
        if len(text) < width * 4:
            continue
        for i in range(0, len(text) - width * 3):
            chunk = text[i : i + width]
            if text.count(chunk) >= 4:
                return True
    return False


def normalize_number(s: str) -> str:
    return re.sub(r"[\s,，]", "", s)


def check_case(content: str, case: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Returns (passed, exact_match, json_valid)."""
    checker = case.get("checker", "contains")
    expected = str(case.get("expected", ""))
    alts: list[str] = list(case.get("expected_alt") or [])
    if expected and expected not in alts:
        alts.insert(0, expected)

    content_stripped = content.strip()
    exact = False
    json_valid = False

    if checker == "strip_equals":
        exact = content_stripped == expected or content_stripped in alts
        return exact, exact, False

    if checker == "contains_number":
        nums = re.findall(r"-?\d+\.?\d*", normalize_number(content_stripped))
        passed = any(normalize_number(a) in nums or a in content_stripped for a in alts)
        exact = passed and len(nums) == 1 and normalize_number(nums[0]) == normalize_number(expected)
        return passed, exact, False

    if checker == "contains_any":
        passed = any(a in content_stripped for a in alts)
        exact = content_stripped in alts
        return passed, exact, False

    if checker == "contains":
        passed = any(a in content_stripped for a in alts)
        exact = content_stripped in alts
        return passed, exact, False

    if checker in ("json_field", "json_array_len", "json_nested"):
        parsed = extract_json_blob(content_stripped)
        json_valid = parsed is not None
        if not json_valid:
            return False, False, False
        if checker == "json_field":
            field = case["json_field"]
            want = case["json_value"]
            got = parsed.get(field) if isinstance(parsed, dict) else None
            passed = got == want
            exact = passed
            return passed, exact, True
        if checker == "json_array_len":
            want_len = int(case["json_len"])
            passed = isinstance(parsed, list) and len(parsed) == want_len
            exact = passed
            return passed, exact, True
        if checker == "json_nested":
            path = case["json_path"]
            want = case["json_value"]
            cur: Any = parsed
            for part in path.split("."):
                if isinstance(cur, list):
                    cur = cur[int(part)]
                elif isinstance(cur, dict):
                    cur = cur[part]
                else:
                    cur = None
                    break
            passed = cur == want
            exact = passed
            return passed, exact, True

    passed = expected in content_stripped
    return passed, passed, False


def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool,
    temperature: float,
    presence_penalty: float | None,
    max_tokens: int,
    timeout_s: int,
) -> tuple[str, float]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty choices: {body}")
    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()
    return content, elapsed


def append_tsv(path: Path, row: dict[str, str]) -> None:
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(TSV_HEADER, encoding="utf-8")
    elif not path.read_text(encoding="utf-8").startswith("label\t"):
        path.write_text(TSV_HEADER + path.read_text(encoding="utf-8"), encoding="utf-8")
    line = "\t".join(
        [
            row["label"],
            row["mode"],
            row["n_total"],
            row["pass_rate"],
            row["exact_match"],
            row["json_valid"],
            row["repeat_fail"],
            row["empty_fail"],
            row["avg_latency_s"],
            row["note"],
        ]
    )
    with path.open("a+", encoding="utf-8") as f:
        f.seek(0, 2)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                f.seek(0, 2)
                f.write("\n")
        f.write(line + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Quality eval via vLLM chat API")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--label", required=True, help="Row label, e.g. awq_nonthink")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout-s", type=int, default=120)
    parser.add_argument("--out", type=Path, required=True, help="Per-case JSONL results")
    parser.add_argument(
        "--append",
        type=Path,
        default=None,
        help=f"Append summary TSV (typical: {DEFAULT_QUALITY_TSV.relative_to(ROOT_DIR)})",
    )
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    import os

    base_url = args.base_url or os.environ.get("BASE_URL", "http://127.0.0.1:8000")
    model = args.model or os.environ.get("SERVED_MODEL_NAME", "qwen3-8b")
    mode = "thinking" if args.enable_thinking else "nonthink"

    cases = load_prompts(args.prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    n_pass = 0
    n_exact = 0
    n_json_cases = 0
    n_json_valid = 0
    empty_fail = 0
    repeat_fail = 0
    latencies: list[float] = []

    with args.out.open("w", encoding="utf-8") as out_f:
        for case in cases:
            cid = case["id"]
            messages = case["messages"]
            record: dict[str, Any] = {
                "id": cid,
                "category": case.get("category"),
                "label": args.label,
            }
            try:
                content, elapsed = chat_completion(
                    base_url,
                    model,
                    messages,
                    enable_thinking=args.enable_thinking,
                    temperature=args.temperature,
                    presence_penalty=args.presence_penalty,
                    max_tokens=args.max_tokens,
                    timeout_s=args.timeout_s,
                )
                record["content"] = content
                record["latency_s"] = round(elapsed, 3)
                latencies.append(elapsed)

                if not content:
                    empty_fail += 1
                    record["pass"] = False
                    record["error"] = "empty_content"
                elif is_repetitive(content):
                    repeat_fail += 1
                    record["pass"] = False
                    record["error"] = "repetitive"
                else:
                    passed, exact, jvalid = check_case(content, case)
                    record["pass"] = passed
                    record["exact"] = exact
                    if case.get("category") == "json" or case.get("checker", "").startswith("json"):
                        n_json_cases += 1
                        if jvalid:
                            n_json_valid += 1
                    if passed:
                        n_pass += 1
                    if exact:
                        n_exact += 1
            except (urllib.error.URLError, RuntimeError, TimeoutError) as exc:
                record["pass"] = False
                record["error"] = str(exc)
                empty_fail += 1

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            status = "OK" if record.get("pass") else "FAIL"
            print(f"[{status}] {cid} ({record.get('latency_s', '-')}s)")

    n_total = len(cases)
    pass_rate = n_pass / n_total if n_total else 0.0
    exact_rate = n_exact / n_total if n_total else 0.0
    json_rate = n_json_valid / n_json_cases if n_json_cases else 0.0
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

    summary = {
        "label": args.label,
        "mode": mode,
        "n_total": str(n_total),
        "pass_rate": f"{pass_rate:.3f}",
        "exact_match": f"{exact_rate:.3f}",
        "json_valid": f"{json_rate:.3f}",
        "repeat_fail": str(repeat_fail),
        "empty_fail": str(empty_fail),
        "avg_latency_s": f"{avg_lat:.3f}",
        "note": args.note,
    }
    print(
        f"\n=== {args.label} === pass_rate={summary['pass_rate']} "
        f"json_valid={summary['json_valid']} empty={empty_fail} repeat={repeat_fail}"
    )

    if args.append:
        append_tsv(args.append, summary)
        print(f"[OK] appended to {args.append}")

    return 0 if n_pass == n_total and empty_fail == 0 and repeat_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())