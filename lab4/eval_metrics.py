"""Оцінка якості, перевірка відповідності експорту, парне порівняння й діапазони каналів."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from sklearn.metrics import f1_score
from torch import nn


def make_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


@torch.no_grad()
def predict_pytorch(model: nn.Module, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start : start + batch_size])
        chunks.append(model(batch).numpy())
    return np.concatenate(chunks, axis=0)


def predict_onnx(session: ort.InferenceSession, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    chunks = []
    for start in range(0, len(x), batch_size):
        batch = np.ascontiguousarray(x[start : start + batch_size], dtype=np.float32)
        logits = session.run(["logits"], {"input": batch})[0]
        chunks.append(logits)
    return np.concatenate(chunks, axis=0)


def check_export_equivalence(
    z_torch: np.ndarray, z_onnx: np.ndarray, y_true: np.ndarray
) -> dict:
    max_abs_diff = float(np.max(np.abs(z_onnx - z_torch)))
    pred_torch = z_torch.argmax(axis=1)
    pred_onnx = z_onnx.argmax(axis=1)
    class_agreement = float(np.mean(pred_onnx == pred_torch))
    f1_torch = float(f1_score(y_true, pred_torch, average="macro"))
    f1_onnx = float(f1_score(y_true, pred_onnx, average="macro"))

    if max_abs_diff >= 1e-3 or class_agreement != 1.0:
        raise RuntimeError(
            f"Експорт не пройшов перевірку: max|Δz|={max_abs_diff:.3e}, збіг={class_agreement:.4f}."
        )

    return {
        "max_abs_logit_diff": max_abs_diff,
        "class_agreement": class_agreement,
        "macro_f1_pytorch": f1_torch,
        "macro_f1_onnx_fp32": f1_onnx,
    }


def evaluate_against_fp32(
    z_variant: np.ndarray, z_fp32: np.ndarray, y_true: np.ndarray
) -> dict:
    n = int(len(y_true))
    pred_v = z_variant.argmax(axis=1)
    pred_f = z_fp32.argmax(axis=1)

    macro_f1 = float(f1_score(y_true, pred_v, average="macro"))
    accuracy = float(np.mean(pred_v == y_true))
    agreement = float(np.mean(pred_v == pred_f))

    # b – INT8 правильний, FP32 помиляється; c – навпаки.
    correct_v = pred_v == y_true
    correct_f = pred_f == y_true
    b = int(np.sum(correct_v & ~correct_f))
    c = int(np.sum(~correct_v & correct_f))

    delta_acc = (b - c) / n
    se_delta = math.sqrt(b + c) / n
    abs_diff = abs(b - c)
    noise_bound = 2.0 * math.sqrt(b + c)
    differs_from_noise = abs_diff > noise_bound
    single_model_se = math.sqrt(accuracy * (1.0 - accuracy) / n)

    if not differs_from_noise:
        verdict = "не відрізняється від шуму"
    elif b > c:
        verdict = "відрізняється від шуму (вище за FP32)"
    else:
        verdict = "відрізняється від шуму (нижче за FP32)"

    return {
        "n": n,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "agreement_with_fp32": agreement,
        "disagreements_total": int(np.sum(pred_v != pred_f)),
        "b": b,
        "c": c,
        "delta_acc": delta_acc,
        "se_delta_acc": se_delta,
        "abs_b_minus_c": abs_diff,
        "two_sqrt_b_plus_c": noise_bound,
        "differs_from_noise": differs_from_noise,
        "verdict": verdict,
        "single_model_se": single_model_se,
    }


def analyze_conv_channel_ranges(fp32_path: Path) -> dict:
    graph = onnx.load(str(fp32_path)).graph
    inits = {init.name: init for init in graph.initializer}

    convs = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[node.input[1]])
        # Форма ваг Conv: (C_out, C_in, kH, kW).
        alpha = np.max(np.abs(w), axis=(1, 2, 3))
        max_alpha = float(np.max(alpha))
        median_alpha = float(np.median(alpha))
        r = max_alpha / median_alpha
        convs.append({
            "name": node.name,
            "weight_name": node.input[1],
            "shape": list(w.shape),
            "max_alpha": max_alpha,
            "median_alpha": median_alpha,
            "min_alpha": float(np.min(alpha)),
            "r": r,
            "bits_lost_median": math.log2(r),
        })

    convs_by_r = sorted(convs, key=lambda item: item["r"], reverse=True)
    median_r = float(np.median([item["r"] for item in convs]))

    return {
        "num_convs": len(convs),
        "top3": convs_by_r[:3],
        "median_r": median_r,
        "median_bits_lost": math.log2(median_r),
        "all_convs": convs_by_r,
    }
