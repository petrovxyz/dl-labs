"""Завантаження моделі, експорт ONNX FP32 і статична квантизація INT8."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from torch import nn
from torchvision.models import resnet18

from data import CLASSES, SingleImageCalibrationReader


def file_size_info(path: Path) -> dict:
    size_bytes = path.stat().st_size
    return {
        "bytes": size_bytes,
        "mb": size_bytes / 1e6,
    }


def load_lab3_model(model_path: Path) -> tuple[nn.Module, dict]:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    expected_keys = {"state_dict", "regime", "seed", "classes", "img_size"}
    if not expected_keys.issubset(ckpt.keys()):
        raise RuntimeError(f"У {model_path} бракує ключів: {expected_keys - set(ckpt.keys())}")
    if list(ckpt["classes"]) != CLASSES:
        raise RuntimeError(f"Порядок класів не збігається: {ckpt['classes']} != {CLASSES}")

    model = resnet18(weights=None)
    model.fc = nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    meta = {
        "regime": ckpt["regime"],
        "seed": int(ckpt["seed"]),
        "img_size": int(ckpt["img_size"]),
        "classes": list(ckpt["classes"]),
    }
    return model, meta


def export_fp32_onnx(model: nn.Module, img_size: int, out_path: Path) -> dict:
    model.eval()
    dummy = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)

    t0 = time.perf_counter()
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    export_time_sec = time.perf_counter() - t0

    graph = onnx.load(str(out_path)).graph
    op_types = [node.op_type for node in graph.node]
    conv_nodes = op_types.count("Conv")
    bn_nodes = op_types.count("BatchNormalization")
    if conv_nodes != 20 or bn_nodes != 0:
        raise RuntimeError(f"Очікувано 20 Conv і 0 BatchNormalization, отримано {conv_nodes} і {bn_nodes}.")

    return {
        "path": out_path.name,
        "export_time_sec": export_time_sec,
        "conv_nodes": conv_nodes,
        "bn_nodes": bn_nodes,
        "file_size": file_size_info(out_path),
    }


def preprocess_for_quant(fp32_path: Path, prep_path: Path) -> float:
    t0 = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    return time.perf_counter() - t0


def quantize_int8_static(
    prep_path: Path,
    out_path: Path,
    calib_images: np.ndarray,
    per_channel: bool,
) -> dict:
    reader = SingleImageCalibrationReader(calib_images, input_name="input")
    t0 = time.perf_counter()
    quantize_static(
        model_input=str(prep_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    quant_time_sec = time.perf_counter() - t0
    return {
        "path": out_path.name,
        "per_channel": per_channel,
        "quant_time_sec": quant_time_sec,
        "file_size": file_size_info(out_path),
    }
