"""R1: Kiểm tra rò rỉ dữ liệu và nhiễu vận động không dựa vào cắt cửa sổ (trả lời phản biện ngày 2026-11-27).

Dùng `lda_tw` within-subject, CV 5 đoạn liên tiếp như protocol mục 4, nhưng đoạn chia trên mọi trial (cả 3 lớp) để
chấm được distractor trên cùng fold test:
  1. Rò rỉ: cửa sổ baseline -200 đến 0 ms, và train với nhãn xáo trộn (test trên nhãn thật). Kỳ vọng AUC 0.5.
  2. Chuyển task: train tgt_std hoặc dis_std (distractor không bấm nút), test trên cả 3 cặp lớp.
  3. Theo RT: target nhanh / chậm (chia tại trung vị RT của từng người) so với standard.
  4. Đối xứng: trung bình cặp kênh trái/phải (giữ P300 đường giữa, bỏ LRP) và hiệu trái trừ phải (chỉ phần lệch bên).

Cách chạy:
    python scripts/09_control_tests.py            # 35 subject, khoảng 10 đến 15 phút trên CPU

Đầu ra (gitignored):
    results/control/control_tests.csv   cột subject, window, features, train, test, auc (trung bình 5 fold)
"""

import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from eegproj.config import find_root, load_config
from eegproj.evaluation.splits import epochs_path, load_valid_subjects
from eegproj.models.classical import build_lda_tw

# (cửa sổ, bộ kênh, dữ liệu train); "tgt_std_perm" = tgt_std với nhãn train bị xáo trộn
RUNS = [
    ("baseline", "all", "tgt_std"),
    ("full", "all", "tgt_std_perm"),
    *[(w, f, t) for w in ("full", "early") for f, t in [("all", "tgt_std"), ("all", "dis_std"), ("sym", "tgt_std")]],
    *[(w, "lat", t) for w in ("full", "early") for t in ("tgt_std", "dis_std")],
]


def channel_pairs(ch_names):
    """Chỉ số kênh trái (số lẻ), kênh phải đối xứng (số chẵn kế tiếp, vd C3-C4, FCC3h-FCC4h) và kênh đường giữa."""
    idx = {c: i for i, c in enumerate(ch_names)}
    left, right, mid = [], [], []
    for c in ch_names:
        m = re.fullmatch(r"([A-Za-z]+?)(\d+)(h?)", c)
        if m is None:
            mid.append(idx[c])
        elif int(m.group(2)) % 2:
            left.append(idx[c])
            right.append(idx[f"{m.group(1)}{int(m.group(2)) + 1}{m.group(3)}"])
    # mỗi kênh phải thuộc đúng một nhóm, nếu không thì montage có kênh lệch bên không có cặp
    assert len(mid) + 2 * len(left) == len(ch_names), "có kênh lệch bên không có cặp đối xứng"
    return np.array(left), np.array(right), np.array(mid)


def auc(pos_scores, neg_scores):
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return roc_auc_score(y, np.r_[pos_scores, neg_scores])


def run_subject(root, config, subject):
    epochs = mne.read_epochs(epochs_path(root, config, subject), preload=True, verbose=False)
    inv = {v: k for k, v in epochs.event_id.items()}
    cond = np.array([inv[c] for c in epochs.events[:, 2]])
    tgt, std, dis = cond == "target", cond == "standard", cond == "distractor"
    rt = epochs.metadata["rt"].to_numpy()
    fast = tgt & (rt <= np.nanmedian(rt[tgt]))
    slow = tgt & ~fast
    seg = np.empty(len(cond), int)
    for k, ii in enumerate(np.array_split(np.arange(len(cond)), 5)):
        seg[ii] = k
    left, right, mid = channel_pairs(epochs.ch_names)
    windows = {"baseline": (epochs.tmin, 0.0), **config["classification"]["windows"]}
    rng = np.random.default_rng(config["seed"])

    rows = []
    for wname, fname, train in RUNS:
        ep = epochs.copy().crop(*windows[wname], include_tmax=True)
        X = ep.get_data() * 1e6  # V -> uV như R4
        if fname == "sym":
            X = np.concatenate([(X[:, left] + X[:, right]) / 2, X[:, mid]], axis=1)
        elif fname == "lat":
            X = (X[:, left] - X[:, right]) / 2
        pos = dis if train == "dis_std" else tgt
        scores = {}
        for k in range(5):
            tr, te = (seg != k) & (pos | std), seg == k
            y = pos[tr].astype(int)
            if train == "tgt_std_perm":
                y = rng.permutation(y)
            sc = build_lda_tw(ep.times, config).fit(X[tr], y).decision_function(X[te])
            s = {
                name: sc[mask[te]]
                for name, mask in [("tgt", tgt), ("std", std), ("dis", dis), ("fast", fast), ("slow", slow)]
            }
            pairs = {"tgt_vs_std": ("tgt", "std"), "dis_vs_std": ("dis", "std"), "tgt_vs_dis": ("tgt", "dis")}
            if (wname, fname, train) in [(w, "all", "tgt_std") for w in ("full", "early")]:
                pairs.update(fast_vs_std=("fast", "std"), slow_vs_std=("slow", "std"))
            for test, (a, b) in pairs.items():
                scores.setdefault(test, []).append(auc(s[a], s[b]))
        for test, values in scores.items():
            rows.append(
                {
                    "subject": subject,
                    "window": wname,
                    "features": fname,
                    "train": train,
                    "test": test,
                    "auc": np.nanmean(values),
                }
            )
    return rows


def main():
    root = find_root(Path(__file__).resolve().parent)
    config = load_config(root)
    subjects = load_valid_subjects(root, config)
    # n_jobs=2: mỗi worker giữ epoch của một subject (khoảng 0.5 GB)
    rows = Parallel(n_jobs=2, verbose=5)(delayed(run_subject)(root, config, s) for s in subjects)
    df = pd.DataFrame([r for sub in rows for r in sub])
    out = root / "results" / "control" / "control_tests.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    keys = ["window", "features", "train", "test"]
    print(df.groupby(keys, sort=False).auc.agg(["median", "mean", "min"]).round(3).to_string())
    print("Saved:", out)


if __name__ == "__main__":
    main()
