"""Протокол вимірювання затримки ONNX Runtime на CPU."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from eval_metrics import make_ort_session
from export_quant import file_size_info


def _time_variant(session, feed: dict[str, np.ndarray], warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        session.run(["logits"], feed)

    samples_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(["logits"], feed)
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)
    return samples_ms


def _summarize(samples_by_round: list[list[float]]) -> dict:
    all_samples = [ms for rnd in samples_by_round for ms in rnd]
    round_p50 = [float(np.percentile(rnd, 50)) for rnd in samples_by_round]
    round_p95 = [float(np.percentile(rnd, 95)) for rnd in samples_by_round]
    return {
        "p50_ms": float(np.percentile(all_samples, 50)),
        "p95_ms": float(np.percentile(all_samples, 95)),
        "round_p50_ms": round_p50,
        "round_p95_ms": round_p95,
        "round_p50_min_ms": min(round_p50),
        "round_p50_max_ms": max(round_p50),
        "samples_ms": all_samples,
    }


def benchmark_latency(
    fp32_path: Path,
    int8_path: Path,
    first_test_image: np.ndarray,
    rounds: int = 3,
    warmup: int = 20,
    runs: int = 100,
) -> dict:
    # Сесії й вхідний тензор готуємо до початку вимірювань.
    sess_fp32 = make_ort_session(fp32_path)
    sess_int8 = make_ort_session(int8_path)
    feed = {"input": np.ascontiguousarray(first_test_image[None, ...], dtype=np.float32)}

    fp32_rounds: list[list[float]] = []
    int8_rounds: list[list[float]] = []

    for _ in range(rounds):
        fp32_rounds.append(_time_variant(sess_fp32, feed, warmup, runs))
        int8_rounds.append(_time_variant(sess_int8, feed, warmup, runs))

    fp32_stats = _summarize(fp32_rounds)
    int8_stats = _summarize(int8_rounds)

    fp32_size = file_size_info(fp32_path)
    int8_size = file_size_info(int8_path)

    intervals_disjoint = (
        int8_stats["round_p50_max_ms"] < fp32_stats["round_p50_min_ms"]
        or fp32_stats["round_p50_max_ms"] < int8_stats["round_p50_min_ms"]
    )

    return {
        "protocol": {
            "batch_size": 1,
            "threads": 1,
            "rounds": rounds,
            "warmup_per_round": warmup,
            "runs_per_round": runs,
            "total_runs_per_variant": rounds * runs,
            "order_per_round": ["FP32", "INT8"],
        },
        "fp32": {
            "file_size": fp32_size,
            **fp32_stats,
        },
        "int8": {
            "file_size": int8_size,
            **int8_stats,
        },
        "size_ratio_fp32_over_int8": fp32_size["bytes"] / int8_size["bytes"],
        "speedup_p50": fp32_stats["p50_ms"] / int8_stats["p50_ms"],
        "speedup_p95": fp32_stats["p95_ms"] / int8_stats["p95_ms"],
        "round_p50_intervals_disjoint": intervals_disjoint,
    }
