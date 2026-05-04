from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from benchmark import _prepare_config, load_config, run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled SANT benchmark matrix and emit report.")
    parser.add_argument("--config", type=str, default="configs/sant_mvp.yaml")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--amp", type=str, choices=["none", "bf16", "fp16"], default="bf16")
    parser.add_argument("--tf32", action="store_true")
    return parser.parse_args()


def _slug_case(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def _estimate_memory_scaling(rows: list[dict[str, Any]]) -> str:
    soft_rows = [r for r in rows if r["status"] == "ok" and r["mode"] == "soft" and r["kind"] == "event_rate_scaling"]
    if len(soft_rows) < 2:
        return "数据不足，无法判断（建议补充更多 event-rate 点位）。"
    ent = [r.get("effective_event_count") for r in soft_rows if r.get("effective_event_count") is not None]
    time = [r["step_ms"] for r in soft_rows if r.get("effective_event_count") is not None and r.get("step_ms") is not None]
    if len(ent) < 2 or len(time) < 2:
        return "缺少有效事件计数，无法估计。"
    growth_event = (max(ent) + 1e-6) / (min(ent) + 1e-6)
    growth_time = (max(time) + 1e-6) / (min(time) + 1e-6)
    if growth_time <= growth_event * 1.3:
        return "更接近 O(E)（时间增长与有效事件数近似线性）。"
    return "更接近 O(E^2)（时间增长显著快于有效事件数）。"


def _attention_bottleneck_hint(rows: list[dict[str, Any]]) -> str:
    ev_rows = [r for r in rows if r["status"] == "ok" and r["kind"] == "event_rate_scaling"]
    if len(ev_rows) < 2:
        return "证据不足，需更多 event-rate 结果。"
    ev_rows = sorted(ev_rows, key=lambda r: r["target_events_per_second"])
    first = ev_rows[0]["step_ms"]
    last = ev_rows[-1]["step_ms"]
    if first is None or last is None:
        return "证据不足，需更多成功样本。"
    ratio = last / max(first, 1e-6)
    if ratio > 1.8:
        return "是，提升事件率时 step 时间明显上涨，注意力层可能成为瓶颈。"
    return "暂未明显成为瓶颈。"


def _largest_stable(rows: list[dict[str, Any]]) -> str:
    ok_rows = [r for r in rows if r["status"] == "ok"]
    if not ok_rows:
        return "无稳定配置（全部失败或 OOM）。"
    ok_rows.sort(key=lambda r: (r["seconds"] * r["batch_size"], r["batch_size"], r["seconds"]), reverse=True)
    r = ok_rows[0]
    return f"mode={r['mode']}, batch_size={r['batch_size']}, seconds={r['seconds']}, target_eps={r['target_events_per_second']}"


def _recommended_optimization(rows: list[dict[str, Any]]) -> str:
    oom_rows = [r for r in rows if r["status"] == "oom"]
    if oom_rows:
        return "优先做 activation checkpointing，并对 soft assignment/attention 做分块计算。"
    return "优先优化 soft 路径中的 assignment 与 attention kernel（可尝试 flash attention 或块稀疏策略）。"


def _table_md(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [f"### {title}", "", "| status | mode | seconds | batch | target_eps | step_ms | samples/s | eff_events | entropy | overlap | mono_violation | json |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(
            "| {status} | {mode} | {seconds} | {batch_size} | {target_events_per_second} | {step_ms} | {samples_per_second} | {effective_event_count} | {assignment_entropy_mean} | {assignment_overlap_mean} | {monotonic_violation_rate} | `{json_name}` |".format(
                status=r["status"],
                mode=r["mode"],
                seconds=r["seconds"],
                batch_size=r["batch_size"],
                target_events_per_second=r["target_events_per_second"],
                step_ms="-" if r["step_ms"] is None else f"{r['step_ms']:.2f}",
                samples_per_second="-" if r["samples_per_second"] is None else f"{r['samples_per_second']:.2f}",
                effective_event_count="-" if r["effective_event_count"] is None else f"{r['effective_event_count']:.2f}",
                assignment_entropy_mean="-" if r["assignment_entropy_mean"] is None else f"{r['assignment_entropy_mean']:.3f}",
                assignment_overlap_mean="-" if r["assignment_overlap_mean"] is None else f"{r['assignment_overlap_mean']:.3f}",
                monotonic_violation_rate="-" if r["monotonic_violation_rate"] is None else f"{r['monotonic_violation_rate']:.3f}",
                json_name=r["json_name"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def _to_row(
    kind: str,
    mode: str,
    seconds: float,
    batch_size: int,
    target_events_per_second: float,
    status: str,
    json_name: str,
    result: dict[str, Any] | None,
    error: str | None,
) -> dict[str, Any]:
    timing = result.get("timing", {}) if result else {}
    throughput = result.get("throughput", {}) if result else {}
    diagnostics = result.get("segmentation_diagnostics", {}) if result else {}
    return {
        "kind": kind,
        "status": status,
        "error": error or "",
        "mode": mode,
        "seconds": seconds,
        "batch_size": batch_size,
        "target_events_per_second": target_events_per_second,
        "step_ms": timing.get("step_total_ms", {}).get("mean_ms"),
        "samples_per_second": throughput.get("samples_per_second"),
        "audio_seconds_per_second": throughput.get("audio_seconds_per_second"),
        "effective_event_count": diagnostics.get("effective_event_count"),
        "assignment_entropy_mean": diagnostics.get("assignment_entropy_mean"),
        "assignment_overlap_mean": diagnostics.get("assignment_overlap_mean"),
        "monotonic_violation_rate": diagnostics.get("monotonic_violation_rate"),
        "json_name": json_name,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    report_path = out_dir / "report.md"
    if csv_path.exists():
        csv_path.unlink()

    base_cfg = load_config(args.config)
    if torch.cuda.is_available():
        base_cfg["device"] = "cuda"
    else:
        base_cfg["device"] = "cpu"

    cases: list[dict[str, Any]] = []
    for mode in ["hard", "soft"]:
        cases.append({"kind": "hard_vs_soft", "mode": mode, "seconds": 2.0, "batch_size": 8, "target_events_per_second": 40.0})
    for bs in [1, 2, 4, 8, 16, 24, 32]:
        cases.append({"kind": "batch_scaling", "mode": "soft", "seconds": 2.0, "batch_size": bs, "target_events_per_second": 40.0})
    for sec in [1, 2, 4, 8, 12, 16]:
        cases.append({"kind": "length_scaling", "mode": "soft", "seconds": float(sec), "batch_size": 4, "target_events_per_second": 40.0})
    for eps in [20, 40, 80, 120]:
        cases.append({"kind": "event_rate_scaling", "mode": "soft", "seconds": 4.0, "batch_size": 4, "target_events_per_second": float(eps)})

    rows: list[dict[str, Any]] = []
    csv_fieldnames: list[str] | None = None
    csv_written_header = False
    for idx, case in enumerate(cases):
        json_name = f"{idx:02d}_{case['kind']}_{_slug_case(case['mode'])}_s{case['seconds']}_b{case['batch_size']}_e{case['target_events_per_second']}.json"
        json_path = out_dir / json_name
        cfg = _prepare_config(
            cfg=base_cfg,
            mode=case["mode"],
            batch_size=case["batch_size"],
            seconds=case["seconds"],
            target_events_per_second=case["target_events_per_second"],
        )
        status = "ok"
        result: dict[str, Any] | None = None
        error = ""
        try:
            result = run_benchmark(
                cfg=cfg,
                config_path=str(args.config),
                steps=int(args.steps),
                warmup=int(args.warmup),
                amp=str(args.amp),
                tf32=bool(args.tf32),
                train=True,
                input_source="synthetic",
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "out of memory" in msg.lower():
                status = "oom"
            else:
                status = "failed"
            error = msg
            result = {"error": msg}
        except Exception as exc:  # pylint: disable=broad-except
            status = "failed"
            error = str(exc)
            result = {"error": str(exc)}

        json_path.write_text(json.dumps({"status": status, "case": case, "result": result}, indent=2), encoding="utf-8")
        row = _to_row(
            kind=case["kind"],
            mode=case["mode"],
            seconds=case["seconds"],
            batch_size=case["batch_size"],
            target_events_per_second=case["target_events_per_second"],
            status=status,
            json_name=json_name,
            result=result if status == "ok" else None,
            error=error,
        )
        rows.append(row)
        if csv_fieldnames is None:
            csv_fieldnames = list(row.keys())
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
            if not csv_written_header:
                writer.writeheader()
                csv_written_header = True
            writer.writerow(row)

    by_kind = {
        "hard_vs_soft": [r for r in rows if r["kind"] == "hard_vs_soft"],
        "batch_scaling": [r for r in rows if r["kind"] == "batch_scaling"],
        "length_scaling": [r for r in rows if r["kind"] == "length_scaling"],
        "event_rate_scaling": [r for r in rows if r["kind"] == "event_rate_scaling"],
    }
    soft_ok = [r for r in by_kind["hard_vs_soft"] if r["mode"] == "soft" and r["status"] == "ok"]
    hard_ok = [r for r in by_kind["hard_vs_soft"] if r["mode"] == "hard" and r["status"] == "ok"]
    if soft_ok and hard_ok and hard_ok[0]["step_ms"] and soft_ok[0]["step_ms"]:
        overhead = (soft_ok[0]["step_ms"] / max(hard_ok[0]["step_ms"], 1e-8)) - 1.0
        overhead_text = f"soft 相比 hard 的 step 时间开销约 {overhead * 100:.1f}%。"
    else:
        overhead_text = "hard/soft 对比样本不足，无法量化 soft 开销。"

    report = [
        "# SANT 4090 Benchmark Report",
        "",
        f"- config: `{args.config}`",
        f"- output_dir: `{out_dir}`",
        f"- device_requested: `{'cuda' if torch.cuda.is_available() else 'cpu'}`",
        "",
        _table_md("Hard vs Soft", by_kind["hard_vs_soft"]),
        _table_md("Batch Scaling", by_kind["batch_scaling"]),
        _table_md("Length Scaling", by_kind["length_scaling"]),
        _table_md("Event-rate Scaling", by_kind["event_rate_scaling"]),
        "## Interpretation",
        "",
        f"- soft overhead 是否可接受：{overhead_text}",
        f"- 内存/复杂度趋势：{_estimate_memory_scaling(rows)}",
        f"- 注意力是否可能成为瓶颈：{_attention_bottleneck_hint(rows)}",
        f"- 最大稳定配置：{_largest_stable(rows)}",
        f"- 推荐下一步优化：{_recommended_optimization(rows)}",
        "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"saved={csv_path}")
    print(f"saved={report_path}")


if __name__ == "__main__":
    main()
