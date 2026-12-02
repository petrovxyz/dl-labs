"""Мінімалістичні графіки за результатами lab4_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_FP32 = "#7FA6C9"
COLOR_INT8 = "#7FB89E"
COLOR_ACCENT = "#D98A6C"
COLOR_TEXT = "#111111"
COLOR_GRID = "#E6E6E6"


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "axes.labelcolor": COLOR_TEXT,
        "text.color": COLOR_TEXT,
        "xtick.color": COLOR_TEXT,
        "ytick.color": COLOR_TEXT,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _short_conv_name(name: str) -> str:
    clean = name.strip("/")
    parts = [p for p in clean.split("/") if p != "Conv"]
    # Прибираємо дублювання на кшталт layer3/layer3.1 -> layer3.1.
    compact: list[str] = []
    for p in parts:
        if compact and p.startswith(compact[-1] + "."):
            compact[-1] = p
        elif compact and p == "downsample":
            continue
        else:
            compact.append(p)
    return ".".join(compact).replace("downsample.0", "down")


def plot_channel_ranges(results: dict, out_path: Path) -> None:
    _apply_style()
    convs = results["conv_channel_ranges"]["all_convs"]
    median_r = results["conv_channel_ranges"]["median_r"]
    median_bits = results["conv_channel_ranges"]["median_bits_lost"]

    # Сортуємо так, щоб найбільше r було вгорі діаграми.
    convs_ordered = list(reversed(convs))
    labels = [_short_conv_name(c["name"]) for c in convs_ordered]
    values = [c["r"] for c in convs_ordered]
    bits = [c["bits_lost_median"] for c in convs_ordered]
    n = len(values)
    colors = [COLOR_ACCENT if i >= n - 3 else COLOR_FP32 for i in range(n)]

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=200)
    y = np.arange(n)
    ax.barh(y, values, height=0.68, color=colors, edgecolor="none")
    ax.axvline(median_r, color="#333333", linestyle="--", linewidth=0.9)

    ax.text(
        median_r + 0.12,
        1.1,
        f"медіана r = {median_r:.2f} ({median_bits:.2f} біта)",
        fontsize=7.6,
        color=COLOR_TEXT,
        va="center",
    )

    for idx, (val, b) in enumerate(zip(values, bits)):
        text = f"{val:.2f} ({b:.2f} біта)" if idx >= n - 3 else f"{val:.2f}"
        ax.text(
            val + 0.08,
            idx,
            text,
            va="center",
            ha="left",
            fontsize=7.2,
            color=COLOR_TEXT,
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.6, "alpha": 0.9},
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Відношення діапазонів каналів r = max αc / median αc")
    ax.set_ylabel("Згортковий шар")
    ax.set_title("Розкид діапазонів вихідних каналів у 20 згортках FP32 (топ-3 виділено)")
    ax.set_xlim(0, max(values) * 1.24)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_latency_distribution(results: dict, out_path: Path) -> None:
    _apply_style()
    lat = results["latency"]
    fp32 = lat["fp32"]
    int8 = lat["int8"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 3.2), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # (а) Розподіл 300 вимірів
    bins_int8 = np.linspace(min(int8["samples_ms"]) - 0.1, max(int8["samples_ms"]) + 0.1, 22)
    bins_fp32 = np.linspace(min(fp32["samples_ms"]) - 0.1, max(fp32["samples_ms"]) + 0.1, 22)

    ax1.hist(int8["samples_ms"], bins=bins_int8, color=COLOR_INT8, alpha=0.82, label="INT8 (300 вимірів)")
    ax1.hist(fp32["samples_ms"], bins=bins_fp32, color=COLOR_FP32, alpha=0.82, label="FP32 (300 вимірів)")

    for stats, col in ((int8, "#2F6B51"), (fp32, "#2E5B88")):
        ax1.axvline(stats["p50_ms"], color=col, linestyle="-", linewidth=1.1)
        ax1.axvline(stats["p95_ms"], color=col, linestyle="--", linewidth=0.9)

    ymax = ax1.get_ylim()[1]
    ax1.set_ylim(0, ymax * 1.16)
    ax1.text(
        int8["p95_ms"] + 0.3,
        ymax * 0.68,
        f"p50 = {int8['p50_ms']:.2f} мс\np95 = {int8['p95_ms']:.2f} мс",
        fontsize=7.4,
        color=COLOR_TEXT,
        ha="left",
        va="top",
    )
    ax1.text(
        fp32["p50_ms"] - 0.55,
        ymax * 0.68,
        f"p50 = {fp32['p50_ms']:.2f} мс\np95 = {fp32['p95_ms']:.2f} мс",
        fontsize=7.4,
        color=COLOR_TEXT,
        ha="right",
        va="top",
    )

    ax1.set_xlabel("Затримка одного виклику, мс")
    ax1.set_ylabel("Кількість вимірів")
    ax1.set_title("(а) Розподіл затримки (суцільна – p50, пунктир – p95)")
    ax1.grid(axis="y", color=COLOR_GRID, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper center")

    # (б) p50 за раундами й інтервали [min, max]
    rounds = np.array([1, 2, 3])
    ax2.axhspan(fp32["round_p50_min_ms"], fp32["round_p50_max_ms"], color=COLOR_FP32, alpha=0.22)
    ax2.axhspan(int8["round_p50_min_ms"], int8["round_p50_max_ms"], color=COLOR_INT8, alpha=0.22)
    ax2.plot(rounds, fp32["round_p50_ms"], "-o", color=COLOR_FP32, markersize=4.5, linewidth=1.3, label="FP32")
    ax2.plot(rounds, int8["round_p50_ms"], "-o", color=COLOR_INT8, markersize=4.5, linewidth=1.3, label="INT8")

    for r_i, v in zip(rounds, fp32["round_p50_ms"]):
        ax2.text(r_i, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    for r_i, v in zip(rounds, int8["round_p50_ms"]):
        ax2.text(r_i, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(rounds)
    ax2.set_xlim(0.65, 3.35)
    ax2.set_ylim(0, fp32["round_p50_max_ms"] * 1.18)
    ax2.set_xlabel("Номер раунду")
    ax2.set_ylabel("Медіанна затримка p50, мс")
    ax2.set_title(f"(б) p50 за раундами (×{lat['speedup_p50']:.2f})")
    ax2.grid(axis="y", color=COLOR_GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="center right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots(results: dict, fig_dir: Path) -> list[Path]:
    p1 = fig_dir / "channel_ranges.png"
    p2 = fig_dir / "latency_distribution.png"
    plot_channel_ranges(results, p1)
    plot_latency_distribution(results, p2)
    return [p1, p2]


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Побудова графіків із lab4_results.json")
    parser.add_argument("--results", type=Path, default=lab_dir / "lab4_results.json")
    parser.add_argument("--fig-dir", type=Path, default=lab_dir / "figures")
    args = parser.parse_args()

    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)
    paths = generate_all_plots(results, args.fig_dir)
    print("Збережено графіки:", ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
