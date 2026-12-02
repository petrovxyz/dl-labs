"""Єдина команда запуску ЛР4: експорт, квантизація, якість, дослід і затримка."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import PIL
import sklearn
import torch
import torchvision

from benchmark import benchmark_latency
from data import build_calibration_rows, load_arrays, read_and_check_split
from eval_metrics import (
    analyze_conv_channel_ranges,
    check_export_equivalence,
    evaluate_against_fp32,
    make_ort_session,
    predict_onnx,
    predict_pytorch,
)
from export_quant import (
    export_fp32_onnx,
    load_lab3_model,
    preprocess_for_quant,
    quantize_int8_static,
)
from plots import generate_all_plots


def _cmd_output(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def collect_environment() -> dict:
    cpu = _cmd_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or platform.machine()
    mac_ver = _cmd_output(["sw_vers", "-productVersion"])
    os_name = f"macOS {mac_ver}" if mac_ver else platform.platform()

    return {
        "cpu": cpu,
        "machine": platform.machine(),
        "os": os_name,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "threads": 1,
        "batch_size_eval": 64,
        "batch_size_latency": 1,
    }


def parse_args() -> argparse.Namespace:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ЛР4. FP32 проти INT8")
    parser.add_argument("--model", type=Path, default=lab_dir.parent / "lab3" / "lab3_model.pt")
    parser.add_argument("--split", type=Path, default=lab_dir.parent / "lab3" / "split.csv")
    parser.add_argument("--data", type=Path, required=True, help="Шлях до розпакованого Intel Image Classification")
    parser.add_argument("--out", type=Path, default=lab_dir / "lab4_results.json")
    parser.add_argument("--fig-dir", type=Path, default=lab_dir / "figures")
    parser.add_argument("--onnx-dir", type=Path, default=lab_dir)
    parser.add_argument(
        "--only-prep-and-ranges",
        action="store_true",
        help="Виконати лише експорт FP32, перевірку відповідності й аналіз діапазонів каналів (до прогнозу п. 4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    env = collect_environment()
    model, model_meta = load_lab3_model(args.model)
    img_size = model_meta["img_size"]

    train_rows, test_rows, split_summary = read_and_check_split(args.split)
    calib_rows, calib_summary = build_calibration_rows(train_rows)

    x_test, y_test = load_arrays(args.data, test_rows, img_size)

    fp32_path = args.onnx_dir / "lab4_fp32.onnx"
    prep_path = args.onnx_dir / "lab4_fp32_prep.onnx"
    int8_path = args.onnx_dir / "lab4_int8.onnx"
    int8_pt_path = args.onnx_dir / "lab4_int8_per_tensor.onnx"

    # 1. Експорт і перевірка відповідності
    export_info = export_fp32_onnx(model, img_size, fp32_path)
    z_torch = predict_pytorch(model, x_test, batch_size=64)
    sess_fp32 = make_ort_session(fp32_path)
    z_fp32 = predict_onnx(sess_fp32, x_test, batch_size=64)
    export_check = check_export_equivalence(z_torch, z_fp32, y_test)
    del sess_fp32

    # 4a. Діапазони каналів Conv у FP32-графі
    channel_ranges = analyze_conv_channel_ranges(fp32_path)

    print(
        f"[1] Експорт FP32: {export_info['file_size']['mb']:.2f} МБ, "
        f"Conv={export_info['conv_nodes']}, BN={export_info['bn_nodes']}, "
        f"max|Δz|={export_check['max_abs_logit_diff']:.2e}, "
        f"збіг={export_check['class_agreement']:.4f}, "
        f"macro-F1={export_check['macro_f1_onnx_fp32']:.4f} "
        f"({export_info['export_time_sec']:.2f} с)"
    )
    print(f"[4a] Медіана r по {channel_ranges['num_convs']} згортках: "
          f"{channel_ranges['median_r']:.2f} ({channel_ranges['median_bits_lost']:.2f} біта)")
    for item in channel_ranges["top3"]:
        print(f"     top Conv: {item['name']} -> r={item['r']:.2f} ({item['bits_lost_median']:.2f} біта)")

    if args.only_prep_and_ranges:
        return

    # 2. Калібрування й квантизація (per-channel)
    x_calib, _ = load_arrays(args.data, calib_rows, img_size)
    prep_time_sec = preprocess_for_quant(fp32_path, prep_path)
    quant_info = quantize_int8_static(prep_path, int8_path, x_calib, per_channel=True)

    print(
        f"[2] Квантизація INT8 (per-channel): {quant_info['file_size']['mb']:.2f} МБ, "
        f"prep={prep_time_sec:.2f} с, quant={quant_info['quant_time_sec']:.2f} с"
    )

    # 3. Якість FP32 та INT8 (per-channel)
    sess_int8 = make_ort_session(int8_path)
    z_int8 = predict_onnx(sess_int8, x_test, batch_size=64)
    del sess_int8

    quality_fp32 = evaluate_against_fp32(z_fp32, z_fp32, y_test)
    quality_int8 = evaluate_against_fp32(z_int8, z_fp32, y_test)
    print(
        f"[3] INT8: macro-F1={quality_int8['macro_f1']:.4f}, acc={quality_int8['accuracy']:.4f}, "
        f"згода={quality_int8['agreement_with_fp32']:.4f}, b={quality_int8['b']}, c={quality_int8['c']}, "
        f"Δacc={quality_int8['delta_acc']:+.4f} ± {quality_int8['se_delta_acc']:.4f} ({quality_int8['verdict']})"
    )

    # 4b. Дослід із потензорними вагами (per_channel=False)
    quant_pt_info = quantize_int8_static(prep_path, int8_pt_path, x_calib, per_channel=False)
    sess_int8_pt = make_ort_session(int8_pt_path)
    z_int8_pt = predict_onnx(sess_int8_pt, x_test, batch_size=64)
    del sess_int8_pt

    quality_int8_pt = evaluate_against_fp32(z_int8_pt, z_fp32, y_test)
    print(
        f"[4b] INT8 per-tensor: macro-F1={quality_int8_pt['macro_f1']:.4f}, "
        f"acc={quality_int8_pt['accuracy']:.4f}, згода={quality_int8_pt['agreement_with_fp32']:.4f}, "
        f"b={quality_int8_pt['b']}, c={quality_int8_pt['c']}, "
        f"Δacc={quality_int8_pt['delta_acc']:+.4f} ± {quality_int8_pt['se_delta_acc']:.4f} "
        f"({quality_int8_pt['verdict']})"
    )

    # 5. Затримка (FP32 проти INT8 per-channel)
    latency = benchmark_latency(
        fp32_path=fp32_path,
        int8_path=int8_path,
        first_test_image=x_test[0],
        rounds=3,
        warmup=20,
        runs=100,
    )
    print(
        f"[5] Затримка (B=1, 1 потік): "
        f"FP32 p50={latency['fp32']['p50_ms']:.2f} мс (p95={latency['fp32']['p95_ms']:.2f}), "
        f"INT8 p50={latency['int8']['p50_ms']:.2f} мс (p95={latency['int8']['p95_ms']:.2f}), "
        f"прискорення={latency['speedup_p50']:.2f}x, "
        f"відрізки не перетинаються={latency['round_p50_intervals_disjoint']}"
    )

    results = {
        "environment": env,
        "model": model_meta,
        "split": split_summary,
        "calibration": calib_summary,
        "export": {
            **export_info,
            **export_check,
        },
        "quantization": {
            "preprocess_time_sec": prep_time_sec,
            "per_channel": quant_info,
            "per_tensor": quant_pt_info,
        },
        "quality": {
            "fp32": quality_fp32,
            "int8_per_channel": quality_int8,
            "int8_per_tensor": quality_int8_pt,
        },
        "conv_channel_ranges": channel_ranges,
        "latency": latency,
        "first_test_image": test_rows[0],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    generate_all_plots(results, args.fig_dir)
    print(f"Збережено: {args.out}, графіки в {args.fig_dir}")


if __name__ == "__main__":
    main()
