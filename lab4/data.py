"""Дані, контроль поділу й калібрувальної вибірки, перетворення зображень."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SPLIT_CONTROL = {
    "train": (1200, 11_993_084),
    "test": (1502, 33_351_444),
}
CALIB_SIZE = 200
CALIB_CONTROL_SUM = 1_921_470
CALIB_CONTROL_CLASSES = {
    "buildings": 40,
    "forest": 35,
    "glacier": 36,
    "mountain": 33,
    "sea": 29,
    "street": 27,
}


def _name_sum(rows: list[dict]) -> int:
    return sum(int(Path(r["file"]).stem) for r in rows)


def read_and_check_split(split_csv: Path) -> tuple[list[dict], list[dict], dict]:
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    train_rows = [r for r in rows if r["part"] == "train"]
    test_rows = [r for r in rows if r["part"] == "test"]

    summary = {}
    for part, part_rows in (("train", train_rows), ("test", test_rows)):
        count = len(part_rows)
        nsum = _name_sum(part_rows)
        exp_count, exp_sum = SPLIT_CONTROL[part]
        if (count, nsum) != (exp_count, exp_sum):
            raise RuntimeError(
                f"Розбіжність поділу для {part}: отримано ({count}, {nsum}), "
                f"очікувано ({exp_count}, {exp_sum})."
            )
        summary[part] = {"count": count, "name_sum": nsum}

    return train_rows, test_rows, summary


def build_calibration_rows(train_rows: list[dict]) -> tuple[list[dict], dict]:
    sorted_train = sorted(train_rows, key=lambda r: r["file"])
    idx = np.random.default_rng(0).permutation(len(sorted_train))[:CALIB_SIZE]
    calib_rows = [sorted_train[int(i)] for i in idx]

    nsum = _name_sum(calib_rows)
    counts = dict(sorted(Counter(r["label"] for r in calib_rows).items()))
    if len(calib_rows) != CALIB_SIZE or nsum != CALIB_CONTROL_SUM or counts != CALIB_CONTROL_CLASSES:
        raise RuntimeError(
            f"Розбіжність калібрувальної вибірки: n={len(calib_rows)}, sum={nsum}, classes={counts}."
        )

    return calib_rows, {
        "count": len(calib_rows),
        "name_sum": nsum,
        "class_counts": counts,
    }


def build_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def image_path(data_root: Path, row: dict) -> Path:
    sub = "seg_train" if row["part"] == "train" else "seg_test"
    return data_root / sub / sub / row["label"] / row["file"]


def load_image_array(path: Path, tf: transforms.Compose) -> np.ndarray:
    with Image.open(path) as img:
        tensor = tf(img.convert("RGB"))
    return np.ascontiguousarray(tensor.numpy(), dtype=np.float32)


def load_arrays(
    data_root: Path, rows: list[dict], img_size: int
) -> tuple[np.ndarray, np.ndarray]:
    tf = build_transform(img_size)
    arrays = [load_image_array(image_path(data_root, r), tf) for r in rows]
    labels = np.array([CLASS_TO_IDX[r["label"]] for r in rows], dtype=np.int64)
    return np.stack(arrays, axis=0), labels


class SingleImageCalibrationReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному з формою (1, 3, H, W)."""

    def __init__(self, images: np.ndarray, input_name: str = "input"):
        self._images = images
        self._input_name = input_name
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._images):
            return None
        sample = np.ascontiguousarray(self._images[self._index : self._index + 1], dtype=np.float32)
        self._index += 1
        return {self._input_name: sample}

    def rewind(self) -> None:
        self._index = 0
