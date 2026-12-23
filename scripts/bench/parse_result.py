#!/usr/bin/env python3
"""Parse vllm bench serve JSON output into a results.tsv row."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TSV_HEADER = "round\tstatus\tparent\tknob_changed\tgoodput_rps\tttft_p99_ms\ttpot_p99_ms\tkv_util\tnote\n"


def get_first(data: dict, *keys, default=None):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def fmt_num(val, digits: int = 2) -> str:
    if val is None or val == "":
        return "-"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def decide_status(
    ttft_p99: float | None,
    tpot_p99: float | None,
    goodput: float | None,
    slo_ttft: float,
    slo_tpot: float,
    baseline_goodput: float | None,
    noise_pct: float,
) -> tuple[str, str]:
    if ttft_p99 is None or tpot_p99 is None or goodput is None:
        return "crash", "缺失关键指标"
    if ttft_p99 > slo_ttft:
        return "discard", f"TTFT p99 超红线({ttft_p99:.1f}>{slo_ttft:.0f})"
    if tpot_p99 > slo_tpot:
        return "discard", f"TPOT p99 超红线({tpot_p99:.1f}>{slo_tpot:.0f})"
    if baseline_goodput is not None and baseline_goodput > 0:
        gain_pct = (goodput - baseline_goodput) / baseline_goodput * 100.0
        if gain_pct > noise_pct:
            return "keep", f"达标且提升 {gain_pct:.1f}%"
        return "discard", f"达标但收益 {gain_pct:.1f}% 未超噪声阈值 {noise_pct:.1f}%"
    return "keep", "达标"


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse vllm bench serve JSON into results.tsv")
    parser.add_argument("json_path", type=Path, help="Path to benchmark JSON output")
    parser.add_argument("--round", required=True, help="Round index, e.g. 0, 1, 2")
    parser.add_argument("--parent", default="0", help="Parent round index")
    parser.add_argument("--knob", required=True, help="Single knob changed in this round")
    parser.add_argument("--status", choices=("keep", "discard", "crash"), default=None)
    parser.add_argument("--kv-util", default="-", help="Observed KV cache utilization from server log")
    parser.add_argument("--note", default="", help="Extra note")
    parser.add_argument("--slo-ttft", type=float, default=2000.0)
    parser.add_argument("--slo-tpot", type=float, default=80.0)
    parser.add_argument("--noise-pct", type=float, default=3.0)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--append", type=Path, default=None, help="Append row to results.tsv")
    args = parser.parse_args()

    data = json.loads(args.json_path.read_text(encoding="utf-8-sig"))
    ttft_p99 = get_first(data, "p99_ttft_ms", "ttft_p99_ms")
    tpot_p99 = get_first(data, "p99_tpot_ms", "tpot_p99_ms")
    goodput = get_first(data, "request_goodput", "request_throughput")

    baseline_goodput = None
    if args.baseline_json and args.baseline_json.exists():
        bdata = json.loads(args.baseline_json.read_text(encoding="utf-8-sig"))
        val = get_first(bdata, "request_goodput", "request_throughput")
        if val is not None:
            baseline_goodput = float(val)

    auto_status, auto_reason = decide_status(
        float(ttft_p99) if ttft_p99 is not None else None,
        float(tpot_p99) if tpot_p99 is not None else None,
        float(goodput) if goodput is not None else None,
        args.slo_ttft,
        args.slo_tpot,
        baseline_goodput,
        args.noise_pct,
    )
    status = args.status or auto_status
    note = args.note.strip() or auto_reason

    row = "\t".join([
        str(args.round),
        status,
        str(args.parent),
        args.knob,
        fmt_num(goodput, 3),
        fmt_num(ttft_p99, 1),
        fmt_num(tpot_p99, 1),
        str(args.kv_util),
        note,
    ]) + "\n"

    sys.stdout.write(TSV_HEADER + row)

    if args.append:
        if not args.append.exists() or args.append.stat().st_size == 0:
            args.append.write_text(TSV_HEADER, encoding="utf-8")
        with args.append.open("a", encoding="utf-8") as fh:
            fh.write(row)
        print(f"[OK] appended to {args.append}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
