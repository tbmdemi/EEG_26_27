"""Vẽ lại F3, F4, F5b theo khung ngang, chữ to, để chiếu trên slide 16:9.

Chỉ đọc kết quả đã lưu, không train hay chạy lại mô hình:
    results/aggregation/F3_subject_scores.csv          (từ scripts/08_aggregate_results.py)
    results/explain/eegnet_cross_full_tgt_std_saliency.npz  (từ scripts/05_explain_dl.py)
Ghi ra figures/slides/S3_balanced_accuracy, S4_paired_classical_vs_dl, S5b_ig_timecourse (.pdf và .png).

Usage: python scripts/11_slide_figures.py
"""

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eegproj.config import find_root, load_config
from eegproj.evaluation.aggregate import F3_MODELS
from eegproj.explain.plots import LATE_S, MOTOR_ROI, P300_ROI

FONT = 15
BLUE, ORANGE, NAVY = "#2F5FB3", "#B8641C", "#14213D"
FAMILY_COLOR = {"classical": "#9DB7E8", "dl": "#E8B07A"}
PANELS = [("within", "full"), ("within", "early"), ("cross", "full"), ("cross", "early")]
SETTING_NAME = {"within": "Within a person", "cross": "Across people"}
WINDOW_NAME = {"full": "0 to 800 ms", "early": "0 to 450 ms"}
MODEL_NAME = {
    "lda_tw": "LDA",
    "xdawn_rg": "xDAWN",
    "eegnet": "EEGNet",
    "shallow": "Shallow",
    "eeginception": "Inception",
}
# shortcut: RT trung vị lấy từ report (F5b, 536 ms); tính lại cần nạp epoch như 05_explain_dl.py
RT_MEDIAN_MS = 536


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {stem}.pdf/.png")


def panel_title(setting, window):
    return f"{SETTING_NAME[setting]}\n{window} ({WINDOW_NAME[window]})"


def plot_s3(scores, stem):
    """Một hàng 4 ô: hộp và chấm cho từng mô hình, mỗi chấm là một người."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), sharey=True, layout="constrained")
    for ax, (setting, window) in zip(axes, PANELS):
        group = scores[scores["setting"].eq(setting) & scores["window"].eq(window)]
        data = [group.loc[group["model"].eq(m), "bal_acc"].to_numpy() for m in F3_MODELS]
        boxes = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops={"color": NAVY})
        for i, (model, values, patch) in enumerate(zip(F3_MODELS, data, boxes["boxes"]), start=1):
            patch.set_facecolor(FAMILY_COLOR[F3_MODELS[model]])
            ax.scatter(i + np.linspace(-0.18, 0.18, len(values)), values, s=10, c=NAVY, alpha=0.5, zorder=3)
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set_xticks(range(1, len(F3_MODELS) + 1), [MODEL_NAME[m] for m in F3_MODELS], rotation=40, ha="right")
        ax.set_title(panel_title(setting, window))
        ax.set_ylim(0.3, 1.02)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Balanced accuracy")
    save(fig, stem)


def plot_s4(scores, stem):
    """Một hàng 4 ô: mỗi đường nối điểm xDAWN và EEGNet của một người."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), sharey=True, layout="constrained")
    for ax, (setting, window) in zip(axes, PANELS):
        group = scores[scores["setting"].eq(setting) & scores["window"].eq(window)]
        pair = group.pivot(index="subject", columns="model", values="bal_acc")[["xdawn_rg", "eegnet"]].dropna()
        for xd, en in pair.to_numpy():
            ax.plot([0, 1], [xd, en], color=ORANGE if en > xd else "gray", alpha=0.6, lw=1.2)
        ax.plot([0, 1], pair.median().to_numpy(), color=NAVY, lw=3, marker="D", ms=9)
        n_up = int((pair["eegnet"] > pair["xdawn_rg"]).sum())
        ax.text(0.5, 0.33, f"EEGNet higher: {n_up} of {len(pair)}", ha="center", color=NAVY)
        ax.set_xticks([0, 1], ["xDAWN", "EEGNet"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(panel_title(setting, window))
        ax.set_ylim(0.3, 1.02)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Balanced accuracy")
    save(fig, stem)


def plot_s5b(npz_path, stem):
    """Đường thời gian |IG| ở vùng P300 và vùng vận động trái (EEGNet, across people, full)."""
    res = np.load(npz_path, allow_pickle=True)
    ch = list(res["ch_names"])
    times_ms = res["times"] * 1000
    ig = res["ig_abs"].astype(np.float64)
    n = ig.shape[0]
    fig, ax = plt.subplots(figsize=(13, 5.6), layout="constrained")
    for label, channels, color in [
        ("P300 area (Pz, CPz, POz, ...)", P300_ROI, ORANGE),
        ("Left motor area (C3, C1, C5, ...)", MOTOR_ROI, BLUE),
        ("All channels", ch, "gray"),
    ]:
        per_subject = ig[:, [ch.index(c) for c in channels]].mean(1)
        mean, sem = per_subject.mean(0), per_subject.std(0, ddof=1) / np.sqrt(n)
        ax.plot(times_ms, mean, color=color, lw=2.5, label=label)
        ax.fill_between(times_ms, mean - sem, mean + sem, color=color, alpha=0.2)
    ax.axvline(LATE_S * 1000, color="gray", ls="--", lw=1.2, label="end of early window (450 ms)")
    ax.axvline(RT_MEDIAN_MS, color=NAVY, ls=":", lw=1.8, label=f"median key press ({RT_MEDIAN_MS} ms)")
    ax.set_xlim(0, 800)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Time after the picture (ms)", ylabel="Importance |IG| per channel")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    save(fig, stem)


def main():
    root = find_root(Path(__file__).resolve().parent)
    config = load_config(root)
    out = root / config["paths"]["figures"] / "slides"
    scores = pd.read_csv(root / "results" / "aggregation" / "F3_subject_scores.csv")
    scores = scores[scores["task"].eq("tgt_std")]
    # Mỗi ô phải đủ 35 người, nếu thiếu thì dừng thay vì vẽ hình sai
    counts = scores.groupby(["setting", "window", "model"])["subject"].nunique()
    assert counts.eq(35).all(), counts[counts.ne(35)]
    with plt.rc_context({"font.size": FONT, "pdf.fonttype": 42}):
        plot_s3(scores, out / "S3_balanced_accuracy")
        plot_s4(scores, out / "S4_paired_classical_vs_dl")
        plot_s5b(root / "results" / "explain" / "eegnet_cross_full_tgt_std_saliency.npz", out / "S5b_ig_timecourse")


if __name__ == "__main__":
    main()
