"""R4 supplementary audit for leakage, overfitting, ACC control, bp_svm, and spatial ablation.

Complements the benchmark runner (`scripts/02_run_classical_ml.py`) without altering any
official metrics in `results/metrics/` or model definitions in `src/eegproj/`.
Outputs (summary CSVs) are written to a gitignored directory (`results/diagnostics/` by default).

Examples
--------
    python scripts/10_r4_overfit_and_ablation_audit.py
    python scripts/10_r4_overfit_and_ablation_audit.py --suites all
    python scripts/10_r4_overfit_and_ablation_audit.py --suites bp_svm control_ba_auc --subjects 01 03 --n-jobs 2
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import mne
import numpy as np
import pandas as pd
import torch
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eegproj.config import find_root, load_config
from eegproj.evaluation.folds import cross_subject_folds, within_cv_metadata
from eegproj.evaluation.metrics import compute_binary_metrics, metrics_csv_path
from eegproj.evaluation.splits import epochs_path, iter_within_folds, load_valid_subjects
from eegproj.features.time_windows import TimeWindowAverager
from eegproj.models.classical import _RankSafeXdawnEstimator, build_classical_model, build_lda_tw
from eegproj.models.dl import load_checkpoint
from eegproj.models.dl_runner import align_channels, load_dl_subject, window_mask
from eegproj.models.runner import _align_eeg_channels

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

BANDS_HZ: tuple[tuple[float, float], ...] = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0))
DEFAULT_SUITES: tuple[str, ...] = ("within_ablation", "cross_ablation", "bp_svm", "control_ba_auc")
ALL_SUITE_NAMES: tuple[str, ...] = (*DEFAULT_SUITES, "dl_checkpoints")
SLOW_RT_MIN_S = 0.60

CONTROL_RUNS: tuple[tuple[str, str, str], ...] = (
    ("baseline", "all", "tgt_std"),
    ("full", "all", "tgt_std_perm_global"),
    ("full", "all", "tgt_std_perm_train"),
    ("full", "all", "tgt_std"),
    ("early", "all", "tgt_std"),
    ("full", "all", "dis_std"),
    ("early", "all", "dis_std"),
    ("full", "sym", "tgt_std"),
    ("early", "sym", "tgt_std"),
    ("full", "lat", "tgt_std"),
    ("early", "lat", "tgt_std"),
    ("full", "lat", "dis_std"),
    ("early", "lat", "dis_std"),
)
CONTROL_XDAWN_RUNS: set[tuple[str, str, str]] = {
    ("baseline", "all", "tgt_std"),
    ("full", "all", "tgt_std_perm_train"),
    ("full", "all", "tgt_std"),
    ("early", "all", "tgt_std"),
    ("full", "all", "dis_std"),
    ("early", "all", "dis_std"),
}


# ------------------------------------------------------------------------------------------------ helpers


def _reference_channels(root: Path, config: dict, subject: str) -> list[str]:
    """Return ordered EEG channel names from a reference subject file."""
    ep = mne.read_epochs(epochs_path(root, config, subject), preload=False, verbose="error")
    picks = mne.pick_types(ep.info, eeg=True)
    return [ep.ch_names[i] for i in picks]


def _channel_subsets(ch_names: list[str]) -> dict[str, list[int]]:
    """Return EEG channel index subsets isolating parietal-occipital P300 vs sensorimotor/CNV regions."""
    posterior = [i for i, c in enumerate(ch_names) if c.startswith(("P", "O")) or c == "Iz"]
    sensorimotor_cnv = [
        i
        for i, c in enumerate(ch_names)
        if c in {"Cz", "FCz"}
        or c.startswith(("FC", "FCC", "CCP"))
        or (c.startswith("C") and not c.startswith(("CP", "CPP")))
    ]
    return {
        "All_127": list(range(len(ch_names))),
        "Posterior_P300_Only": posterior,
        "Sensorimotor_CNV_Only": sensorimotor_cnv,
    }


def _channel_pairs(ch_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition EEG channel names into mirrored left (odd), right (even), and midline indices."""
    idx = {c: i for i, c in enumerate(ch_names)}
    left, right, mid = [], [], []
    for c in ch_names:
        match = re.fullmatch(r"([A-Za-z]+?)(\d+)(h?)", c)
        if match is None:
            mid.append(idx[c])
        elif int(match.group(2)) % 2:
            left.append(idx[c])
            right.append(idx[f"{match.group(1)}{int(match.group(2)) + 1}{match.group(3)}"])
    if len(mid) + 2 * len(left) != len(ch_names):
        raise AssertionError("Channel montage contains unpaired lateralized electrode names.")
    return np.array(left, dtype=int), np.array(right, dtype=int), np.array(mid, dtype=int)


def _apply_channel_subset(
    X_uv: np.ndarray,
    ch_set_name: str,
    ch_sets: dict[str, list[int]],
    tp9_idx: int,
    tp10_idx: int,
) -> np.ndarray:
    """Slice `X_uv` (µV) to `ch_set_name` and optionally re-reference to `(TP9 + TP10) / 2`."""
    if ch_set_name == "All_127":
        return X_uv
    if ch_set_name == "Posterior_TP9_TP10_Ref":
        mastoid_ref = 0.5 * (X_uv[:, [tp9_idx], :] + X_uv[:, [tp10_idx], :])
        return np.ascontiguousarray((X_uv - mastoid_ref)[:, ch_sets["Posterior_P300_Only"], :])
    return np.ascontiguousarray(X_uv[:, ch_sets[ch_set_name], :])


def _inner_blocked_splits(y_tr: np.ndarray, n_inner: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build contiguous inner CV splits within the training fold, dropping degenerate single-class folds."""
    chunks = np.array_split(np.arange(len(y_tr)), n_inner)
    splits = []
    for k in range(n_inner):
        va = chunks[k]
        tr = np.concatenate([chunks[j] for j in range(n_inner) if j != k])
        if len(np.unique(y_tr[tr])) == 2 and len(np.unique(y_tr[va])) == 2:
            splits.append((tr, va))
    return splits


def _make_lda_2d(shrinkage: str | float = "auto", use_pca: bool = False) -> Pipeline:
    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    steps.append(("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage, priors=[0.5, 0.5])))
    return Pipeline(steps)


def _make_xdawn(nfilter: int = 4, c_val: float = 1.0, seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            (
                "xdawn_cov",
                XdawnCovariances(
                    nfilter=nfilter,
                    estimator="lwf",
                    xdawn_estimator=_RankSafeXdawnEstimator(estimator="lwf"),
                ),
            ),
            ("tangent", TangentSpace(metric="riemann")),
            ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )


def _fit_lda_100ms_nested_2d(Z_tr: np.ndarray, y_tr: np.ndarray) -> Pipeline:
    """Tune shrinkage via inner blocked CV using the Woodbury dual identity for speed."""
    splits = _inner_blocked_splits(y_tr, n_inner=3)
    best_sh = 0.5
    if splits:
        candidates = (0.1, 0.3, 0.5, 0.7, 0.9)
        scores: dict[float, list[float]] = {sh: [] for sh in candidates}
        for itr, iva in splits:
            scaler = StandardScaler()
            X_itr = scaler.fit_transform(Z_tr[itr])
            X_iva = scaler.transform(Z_tr[iva])
            y_itr, y_iva = y_tr[itr], y_tr[iva]

            m0, m1 = X_itr[y_itr == 0].mean(0), X_itr[y_itr == 1].mean(0)
            means = np.vstack([m0, m1])
            U = np.vstack([X_itr[y_itr == 0] - m0, X_itr[y_itr == 1] - m1])
            n_samp, n_feat = U.shape
            mu = float(np.sum(U * U) / (n_samp * n_feat))
            G = U @ U.T
            MT = means.T
            UMT = U @ MT
            eye_n = np.eye(n_samp)

            for sh in candidates:
                alpha = max(sh * mu, 1e-12)
                beta = (1.0 - sh) / n_samp
                WT = (MT - beta * (U.T @ np.linalg.solve(eye_n * alpha + beta * G, UMT))) / alpha
                coef = WT[:, 1] - WT[:, 0]
                intercept = -0.5 * (np.dot(m1, WT[:, 1]) - np.dot(m0, WT[:, 0]))
                logits = X_iva @ coef + intercept
                prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
                pred = (logits >= 0.0).astype(np.int64)
                scores[sh].append(float(compute_binary_metrics(y_iva, prob, pred)["bal_acc"]))
        best_sh = max(candidates, key=lambda sh: float(np.mean(scores[sh])))
    pipe = _make_lda_2d(shrinkage=best_sh)
    pipe.fit(Z_tr, y_tr)
    return pipe


def _fit_xdawn_n2_nested(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> Pipeline:
    """Tune logistic regularization `C` on fixed `nfilter=2` xDAWN tangent features via inner blocked CV."""
    splits = _inner_blocked_splits(y_tr, n_inner=3)
    best_c = 0.1
    if splits:
        candidates = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
        scores: dict[float, list[float]] = {c: [] for c in candidates}
        for itr, iva in splits:
            feat_pipe = Pipeline(
                [
                    (
                        "xdawn_cov",
                        XdawnCovariances(
                            nfilter=2,
                            estimator="lwf",
                            xdawn_estimator=_RankSafeXdawnEstimator(estimator="lwf"),
                        ),
                    ),
                    ("tangent", TangentSpace(metric="riemann")),
                ]
            )
            Z_itr = feat_pipe.fit_transform(X_tr[itr], y_tr[itr])
            Z_iva = feat_pipe.transform(X_tr[iva])
            for c_val in candidates:
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
                clf.fit(Z_itr, y_tr[itr])
                prob = clf.predict_proba(Z_iva)[:, 1]
                pred = clf.predict(Z_iva)
                scores[c_val].append(float(compute_binary_metrics(y_tr[iva], prob, pred)["bal_acc"]))
        best_c = max(candidates, key=lambda c: float(np.mean(scores[c])))
    pipe = _make_xdawn(nfilter=2, c_val=best_c, seed=seed)
    pipe.fit(X_tr, y_tr)
    return pipe


def _score_clf(clf: object, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict[str, float]:
    """Compute train and test `bal_acc` and `auc` consistently via `decision_function` or `predict_proba`."""
    if hasattr(clf, "decision_function"):
        sc_tr = clf.decision_function(X_tr)
        sc_te = clf.decision_function(X_te)
        pred_tr = (sc_tr > 0.0).astype(np.int64)
        pred_te = (sc_te > 0.0).astype(np.int64)
    else:
        sc_tr = clf.predict_proba(X_tr)[:, 1]
        sc_te = clf.predict_proba(X_te)[:, 1]
        pred_tr = (sc_tr > 0.5).astype(np.int64)
        pred_te = (sc_te > 0.5).astype(np.int64)
    m_tr = compute_binary_metrics(y_tr, sc_tr, pred_tr)
    m_te = compute_binary_metrics(y_te, sc_te, pred_te)
    return {
        "train_ba": float(m_tr["bal_acc"]),
        "test_ba": float(m_te["bal_acc"]),
        "train_auc": float(m_tr["auc"]),
        "test_auc": float(m_te["auc"]),
    }


def _agg_train_test_stats(rows: list[dict], group_cols: list[str], *, include_best_epoch: bool = False) -> pd.DataFrame:
    """Aggregate fold scores to subject means first (protocol §8), then report group medians and means."""
    df = pd.DataFrame(rows)
    metric_cols = ["train_ba", "test_ba", "train_auc", "test_auc"]
    if include_best_epoch:
        metric_cols.append("best_epoch")
    sub = df.groupby([*group_cols, "subject"], as_index=False)[metric_cols].mean()
    sub["gap_ba"] = sub["train_ba"] - sub["test_ba"]
    sub["gap_auc"] = sub["train_auc"] - sub["test_auc"]

    out = []
    for keys, grp in sub.groupby(group_cols, sort=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        rec = dict(zip(group_cols, key_tuple))
        rec.update(
            n_subjects=len(grp),
            train_ba_med=float(grp["train_ba"].median()),
            test_ba_med=float(grp["test_ba"].median()),
            test_ba_mean=float(grp["test_ba"].mean()),
            gap_ba_med=float(grp["gap_ba"].median()),
            gap_ba_mean=float(grp["gap_ba"].mean()),
            train_auc_med=float(grp["train_auc"].median()),
            test_auc_med=float(grp["test_auc"].median()),
            gap_auc_med=float(grp["gap_auc"].median()),
        )
        if include_best_epoch:
            rec["best_epoch_med"] = float(grp["best_epoch"].median())
        out.append(rec)
    return pd.DataFrame(out)


def _record_ablation_eval(
    b2_rows: list[dict],
    setting: str,
    task_name: str,
    win_name: str,
    model_name: str,
    ch_set_name: str,
    subject: str,
    fold_idx: int,
    y_te: np.ndarray,
    rt_te: np.ndarray,
    prob_te: np.ndarray,
    pred_te: np.ndarray,
) -> None:
    """Append `all_trials` and `slow_rt_ge_600ms` (for `tgt_std`) rows for spatial ablation."""
    m_all = compute_binary_metrics(y_te, prob_te, pred_te)
    base = {
        "setting": setting,
        "task": task_name,
        "window": win_name,
        "model": model_name,
        "channel_set": ch_set_name,
        "subject": subject,
        "fold": fold_idx,
    }
    b2_rows.append({**base, "subset": "all_trials", "bal_acc": float(m_all["bal_acc"]), "auc": float(m_all["auc"])})
    if task_name == "tgt_std":
        slow_mask = (y_te == 0) | (rt_te >= SLOW_RT_MIN_S)
        if len(np.unique(y_te[slow_mask])) == 2:
            m_slow = compute_binary_metrics(y_te[slow_mask], prob_te[slow_mask], pred_te[slow_mask])
            b2_rows.append(
                {**base, "subset": "slow_rt_ge_600ms", "bal_acc": float(m_slow["bal_acc"]), "auc": float(m_slow["auc"])}
            )


def _aggregate_b2_summary(b2_rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(b2_rows)
    sub = df.groupby(["setting", "task", "window", "model", "channel_set", "subset", "subject"], as_index=False)[
        ["bal_acc", "auc"]
    ].mean()
    return sub.groupby(["setting", "task", "window", "model", "channel_set", "subset"], as_index=False).agg(
        n_subjects=("subject", "count"),
        bal_acc_med=("bal_acc", "median"),
        bal_acc_mean=("bal_acc", "mean"),
        auc_med=("auc", "median"),
        auc_mean=("auc", "mean"),
    )


# ---------------------------------------------------------------------------- Suite 1: within ablation


def _within_ablation_worker(args: tuple) -> tuple[list[dict], list[dict], list[dict]]:
    sub, root_str, ref_ch, perm_seed, reuse_official = args
    mne.set_log_level("ERROR")
    root = Path(root_str)
    cfg = load_config(root)
    seed = int(cfg["seed"])
    ch_sets = _channel_subsets(ref_ch)
    tp9_idx, tp10_idx = ref_ch.index("TP9"), ref_ch.index("TP10")

    a1_rows: list[dict] = []
    b1_rows: list[dict] = []
    b2_rows: list[dict] = []

    ep_raw = mne.read_epochs(epochs_path(root, cfg, sub), preload=True, verbose="error")
    picks = mne.pick_types(ep_raw.info, eeg=True)
    ch_names = [ep_raw.ch_names[i] for i in picks]

    for task_name in ("tgt_std", "dis_std", "tgt_dis"):
        spec = cfg["classification"]["tasks"][task_name]
        pos_name, neg_name = spec["positive"], spec["negative"]
        ep_task = ep_raw[[neg_name, pos_name]].copy()
        X_full_uv = _align_eeg_channels(ep_task.get_data(picks="eeg") * 1e6, ch_names, ref_ch, sub)
        y = (ep_task.events[:, 2] == ep_task.event_id[pos_name]).astype(np.int64)
        meta = within_cv_metadata(ep_task.metadata, cfg)
        ep_task.metadata = meta
        folds_w = list(iter_within_folds(ep_task, y, config=cfg))
        rt_arr = meta["rt"].to_numpy(dtype=float)

        for win_name in ("full", "early"):
            tmin, tmax = (float(v) for v in cfg["classification"]["windows"][win_name])
            tmask = (ep_task.times >= tmin - 1e-9) & (ep_task.times <= tmax + 1e-9)
            X_uv = np.ascontiguousarray(X_full_uv[:, :, tmask])
            times = ep_task.times[tmask]

            Z_50_all = TimeWindowAverager(times=times, bin_ms=50.0).fit_transform(X_uv)
            Z_100_all = TimeWindowAverager(times=times, bin_ms=100.0).fit_transform(X_uv)

            xd_all_preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            lda_all_preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            if task_name == "tgt_std":
                for fold_idx, tr, te in folds_w:
                    p_lda = _make_lda_2d(shrinkage="auto")
                    p_lda.fit(Z_50_all[tr], y[tr])
                    lda_all_preds[fold_idx] = (p_lda.predict_proba(Z_50_all[te])[:, 1], p_lda.predict(Z_50_all[te]))
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "lda_tw_base",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_lda, Z_50_all[tr], y[tr], Z_50_all[te], y[te]),
                        }
                    )

                    p_lda100 = _fit_lda_100ms_nested_2d(Z_100_all[tr], y[tr])
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "lda_tw_100ms_nested",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_lda100, Z_100_all[tr], y[tr], Z_100_all[te], y[te]),
                        }
                    )

                    p_pca = _make_lda_2d(shrinkage="auto", use_pca=True)
                    p_pca.fit(Z_50_all[tr], y[tr])
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "lda_tw_pca95",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_pca, Z_50_all[tr], y[tr], Z_50_all[te], y[te]),
                        }
                    )

                    p_xd = build_classical_model("xdawn_rg", cfg, times)
                    p_xd.fit(X_uv[tr], y[tr])
                    xd_all_preds[fold_idx] = (p_xd.predict_proba(X_uv[te])[:, 1], p_xd.predict(X_uv[te]))
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "xdawn_rg_base",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_xd, X_uv[tr], y[tr], X_uv[te], y[te]),
                        }
                    )

                    p_xd01 = _make_xdawn(nfilter=2, c_val=0.1, seed=seed)
                    p_xd01.fit(X_uv[tr], y[tr])
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "xdawn_rg_n2_c01",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_xd01, X_uv[tr], y[tr], X_uv[te], y[te]),
                        }
                    )

                    p_xdn = _fit_xdawn_n2_nested(X_uv[tr], y[tr], seed=seed)
                    a1_rows.append(
                        {
                            "window": win_name,
                            "variant": "xdawn_rg_n2_nested",
                            "subject": sub,
                            "fold": fold_idx,
                            **_score_clf(p_xdn, X_uv[tr], y[tr], X_uv[te], y[te]),
                        }
                    )

                if win_name == "full":
                    y_perm = np.random.default_rng(perm_seed).permutation(y)
                    for fold_idx, tr, te in folds_w:
                        p_lp = _make_lda_2d(shrinkage="auto")
                        p_lp.fit(Z_50_all[tr], y_perm[tr])
                        b1_rows.append(
                            {
                                "model": "lda_tw_base",
                                "subject": sub,
                                "fold": fold_idx,
                                **_score_clf(p_lp, Z_50_all[tr], y_perm[tr], Z_50_all[te], y_perm[te]),
                            }
                        )
                        p_xp = build_classical_model("xdawn_rg", cfg, times)
                        p_xp.fit(X_uv[tr], y_perm[tr])
                        b1_rows.append(
                            {
                                "model": "xdawn_rg_base",
                                "subject": sub,
                                "fold": fold_idx,
                                **_score_clf(p_xp, X_uv[tr], y_perm[tr], X_uv[te], y_perm[te]),
                            }
                        )

            for ch_set_name in ("All_127", "Posterior_P300_Only", "Posterior_TP9_TP10_Ref", "Sensorimotor_CNV_Only"):
                if reuse_official and ch_set_name == "All_127" and task_name != "tgt_std":
                    continue
                X_sub = _apply_channel_subset(X_uv, ch_set_name, ch_sets, tp9_idx, tp10_idx)

                if ch_set_name == "All_127" and task_name == "tgt_std":
                    for fold_idx, _, te in folds_w:
                        prob_te, pred_te = lda_all_preds[fold_idx]
                        _record_ablation_eval(
                            b2_rows,
                            "within",
                            task_name,
                            win_name,
                            "lda_tw",
                            ch_set_name,
                            sub,
                            fold_idx,
                            y[te],
                            rt_arr[te],
                            prob_te,
                            pred_te,
                        )
                else:
                    Z_sub = TimeWindowAverager(times=times, bin_ms=50.0).fit_transform(X_sub)
                    for fold_idx, tr, te in folds_w:
                        p_l = _make_lda_2d(shrinkage="auto")
                        p_l.fit(Z_sub[tr], y[tr])
                        _record_ablation_eval(
                            b2_rows,
                            "within",
                            task_name,
                            win_name,
                            "lda_tw",
                            ch_set_name,
                            sub,
                            fold_idx,
                            y[te],
                            rt_arr[te],
                            p_l.predict_proba(Z_sub[te])[:, 1],
                            p_l.predict(Z_sub[te]),
                        )

                for fold_idx, tr, te in folds_w:
                    if ch_set_name == "All_127" and task_name == "tgt_std":
                        prob_te, pred_te = xd_all_preds[fold_idx]
                    else:
                        p_x = build_classical_model("xdawn_rg", cfg, times)
                        p_x.fit(X_sub[tr], y[tr])
                        prob_te, pred_te = p_x.predict_proba(X_sub[te])[:, 1], p_x.predict(X_sub[te])
                    _record_ablation_eval(
                        b2_rows,
                        "within",
                        task_name,
                        win_name,
                        "xdawn_rg",
                        ch_set_name,
                        sub,
                        fold_idx,
                        y[te],
                        rt_arr[te],
                        prob_te,
                        pred_te,
                    )

    return a1_rows, b1_rows, b2_rows


def run_within_ablation(
    root: Path,
    cfg: dict,
    subjects: list[str],
    ref_ch: list[str],
    out_dir: Path,
    n_jobs: int,
    *,
    is_subset: bool,
) -> list[dict]:
    """Run within-subject overfitting controls, label permutation, and spatial channel ablation."""
    t0 = time.perf_counter()
    print(f"\n=== within_ablation (N={len(subjects)}) ===", flush=True)
    reuse_official = not is_subset and all(
        metrics_csv_path(root, cfg, model_name, "within", win_name, task_name).exists()
        for model_name in ("lda_tw", "xdawn_rg")
        for task_name in ("dis_std", "tgt_dis")
        for win_name in ("full", "early")
    )
    seed = int(cfg["seed"])
    tasks = [(sub, str(root), ref_ch, seed + i, reuse_official) for i, sub in enumerate(subjects)]
    a1_all, b1_all, b2_within_all = [], [], []

    n_workers = min(n_jobs, max(1, len(subjects)))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, (a1_r, b1_r, b2_r) in enumerate(pool.map(_within_ablation_worker, tasks), 1):
            a1_all.extend(a1_r)
            b1_all.extend(b1_r)
            b2_within_all.extend(b2_r)
            if idx % 5 == 0 or idx == len(subjects):
                print(f"  progress: {idx}/{len(subjects)} subjects ({time.perf_counter() - t0:.1f}s)", flush=True)

    if reuse_official:
        for model_name in ("lda_tw", "xdawn_rg"):
            for task_name in ("dis_std", "tgt_dis"):
                for win_name in ("full", "early"):
                    df_off = pd.read_csv(metrics_csv_path(root, cfg, model_name, "within", win_name, task_name))
                    for _, row in df_off.iterrows():
                        b2_within_all.append(
                            {
                                "setting": "within",
                                "task": task_name,
                                "window": win_name,
                                "model": model_name,
                                "channel_set": "All_127",
                                "subset": "all_trials",
                                "subject": str(row["subject"]).removeprefix("sub-"),
                                "fold": int(row["fold"]),
                                "bal_acc": float(row["bal_acc"]),
                                "auc": float(row["auc"]),
                            }
                        )

    a1_df = _agg_train_test_stats(a1_all, ["window", "variant"])
    b1_df = _agg_train_test_stats(b1_all, ["model"])
    a1_df.to_csv(out_dir / "suite_a1_within_overfit.csv", index=False)
    b1_df.to_csv(out_dir / "suite_b1_label_permutation.csv", index=False)
    print(f"Saved suite_a1_within_overfit.csv & suite_b1_label_permutation.csv ({time.perf_counter() - t0:.1f}s)")
    return b2_within_all


# ----------------------------------------------------------------------------- Suite 2: cross ablation


def run_cross_ablation(
    root: Path,
    cfg: dict,
    subjects: list[str],
    ref_ch: list[str],
    out_dir: Path,
    *,
    is_subset: bool,
) -> list[dict]:
    """Run cross-subject regularization, strictly causal tangent re-centering, and `lda_tw` spatial ablation."""
    t0 = time.perf_counter()
    print(f"\n=== cross_ablation (N={len(subjects)}) ===", flush=True)
    folds = cross_subject_folds(root, cfg, subjects, allow_fewer_splits=is_subset, use_file=not is_subset)
    seed = int(cfg["seed"])
    ch_sets = _channel_subsets(ref_ch)
    tp9_idx, tp10_idx = ref_ch.index("TP9"), ref_ch.index("TP10")
    reuse_official = not is_subset and all(
        metrics_csv_path(root, cfg, "lda_tw", "cross", win_name, task_name).exists()
        for task_name in ("dis_std", "tgt_dis")
        for win_name in ("full", "early")
    )

    a2_rows: list[dict] = []
    b2_cross_rows: list[dict] = []

    for task_name in ("tgt_std", "dis_std", "tgt_dis"):
        spec = cfg["classification"]["tasks"][task_name]
        pos_name, neg_name = spec["positive"], spec["negative"]
        sdata: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        times_base = None
        for sub in subjects:
            ep = mne.read_epochs(epochs_path(root, cfg, sub), preload=True, verbose="error")[
                [neg_name, pos_name]
            ].copy()
            picks = mne.pick_types(ep.info, eeg=True)
            chs = [ep.ch_names[i] for i in picks]
            X = _align_eeg_channels(ep.get_data(picks="eeg") * 1e6, chs, ref_ch, sub).astype(np.float32)
            if times_base is None:
                times_base = ep.times.copy()
            y = (ep.events[:, 2] == ep.event_id[pos_name]).astype(np.int64)
            rt = ep.metadata["rt"].to_numpy(dtype=float) if "rt" in ep.metadata.columns else np.full(len(y), np.nan)
            sdata[sub] = (X, y, rt)

        for win_name in ("full", "early"):
            tmin, tmax = (float(v) for v in cfg["classification"]["windows"][win_name])
            tmask = (times_base >= tmin - 1e-9) & (times_base <= tmax + 1e-9)
            times = times_base[tmask]

            for ch_set_name in ("All_127", "Posterior_P300_Only", "Posterior_TP9_TP10_Ref", "Sensorimotor_CNV_Only"):
                if reuse_official and ch_set_name == "All_127" and task_name != "tgt_std":
                    continue
                tw = TimeWindowAverager(times=times, bin_ms=50.0)
                z_sub = {
                    s: tw.fit_transform(
                        _apply_channel_subset(
                            sdata[s][0][:, :, tmask].astype(np.float64), ch_set_name, ch_sets, tp9_idx, tp10_idx
                        )
                    )
                    for s in subjects
                }
                for fold_idx, tr_subs, te_subs in folds:
                    Z_tr = np.concatenate([z_sub[s] for s in tr_subs], axis=0)
                    y_tr = np.concatenate([sdata[s][1] for s in tr_subs], axis=0)
                    pipe = _make_lda_2d(shrinkage="auto")
                    pipe.fit(Z_tr, y_tr)
                    m_tr = compute_binary_metrics(y_tr, pipe.predict_proba(Z_tr)[:, 1], pipe.predict(Z_tr))
                    for ts in te_subs:
                        y_te, rt_te = sdata[ts][1], sdata[ts][2]
                        prob_te, pred_te = pipe.predict_proba(z_sub[ts])[:, 1], pipe.predict(z_sub[ts])
                        _record_ablation_eval(
                            b2_cross_rows,
                            "cross",
                            task_name,
                            win_name,
                            "lda_tw",
                            ch_set_name,
                            ts,
                            fold_idx,
                            y_te,
                            rt_te,
                            prob_te,
                            pred_te,
                        )
                        if task_name == "tgt_std" and ch_set_name == "All_127":
                            m_te = compute_binary_metrics(y_te, prob_te, pred_te)
                            a2_rows.append(
                                {
                                    "window": win_name,
                                    "variant": "lda_tw_base",
                                    "subject": ts,
                                    "fold": fold_idx,
                                    "train_ba": float(m_tr["bal_acc"]),
                                    "test_ba": float(m_te["bal_acc"]),
                                    "train_auc": float(m_tr["auc"]),
                                    "test_auc": float(m_te["auc"]),
                                }
                            )

            if task_name == "tgt_std":
                tw100 = TimeWindowAverager(times=times, bin_ms=100.0)
                z100_sub = {s: tw100.fit_transform(sdata[s][0][:, :, tmask].astype(np.float64)) for s in subjects}
                for fold_idx, tr_subs, te_subs in folds:
                    Z_tr100 = np.concatenate([z100_sub[s] for s in tr_subs], axis=0)
                    y_tr = np.concatenate([sdata[s][1] for s in tr_subs], axis=0)
                    p_l100 = _make_lda_2d(shrinkage=0.5)
                    p_l100.fit(Z_tr100, y_tr)
                    for ts in te_subs:
                        a2_rows.append(
                            {
                                "window": win_name,
                                "variant": "lda_tw_100ms_reg05",
                                "subject": ts,
                                "fold": fold_idx,
                                **_score_clf(p_l100, Z_tr100, y_tr, z100_sub[ts], sdata[ts][1]),
                            }
                        )

                    X_tr = np.concatenate([sdata[s][0][:, :, tmask].astype(np.float64) for s in tr_subs], axis=0)
                    feat_pipe = Pipeline(
                        [
                            (
                                "xdawn_cov",
                                XdawnCovariances(
                                    nfilter=4,
                                    estimator="lwf",
                                    xdawn_estimator=_RankSafeXdawnEstimator(estimator="lwf"),
                                ),
                            ),
                            ("tangent", TangentSpace(metric="riemann")),
                        ]
                    )
                    feat_pipe.fit(X_tr, y_tr)
                    del X_tr
                    gc.collect()

                    z_tr_list, z_tr_cent_list, y_tr_list = [], [], []
                    for s in tr_subs:
                        zs = feat_pipe.transform(sdata[s][0][:, :, tmask].astype(np.float64))
                        z_tr_list.append(zs)
                        z_tr_cent_list.append(zs - zs.mean(axis=0, keepdims=True))
                        y_tr_list.append(sdata[s][1])
                    Z_tr = np.concatenate(z_tr_list, axis=0)
                    Z_tr_cent = np.concatenate(z_tr_cent_list, axis=0)
                    y_tr_cat = np.concatenate(y_tr_list, axis=0)

                    clf_base = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
                    clf_base.fit(Z_tr, y_tr_cat)
                    m_tr_xb = compute_binary_metrics(
                        y_tr_cat, clf_base.predict_proba(Z_tr)[:, 1], clf_base.predict(Z_tr)
                    )

                    clf_cent = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
                    clf_cent.fit(Z_tr_cent, y_tr_cat)
                    m_tr_xc = compute_binary_metrics(
                        y_tr_cat, clf_cent.predict_proba(Z_tr_cent)[:, 1], clf_cent.predict(Z_tr_cent)
                    )

                    for ts in te_subs:
                        y_te = sdata[ts][1]
                        Z_te = feat_pipe.transform(sdata[ts][0][:, :, tmask].astype(np.float64))

                        mb = compute_binary_metrics(y_te, clf_base.predict_proba(Z_te)[:, 1], clf_base.predict(Z_te))
                        a2_rows.append(
                            {
                                "window": win_name,
                                "variant": "xdawn_rg_base",
                                "subject": ts,
                                "fold": fold_idx,
                                "train_ba": float(m_tr_xb["bal_acc"]),
                                "test_ba": float(mb["bal_acc"]),
                                "train_auc": float(m_tr_xb["auc"]),
                                "test_auc": float(mb["auc"]),
                            }
                        )

                        # Causal expanding mean over prior trials Z_te[:t] only (no current/future trials or labels)
                        csum_inc = np.cumsum(Z_te, axis=0)
                        csum_prev = np.vstack([np.zeros((1, Z_te.shape[1])), csum_inc[:-1]])
                        prior_counts = np.arange(len(Z_te))[:, None]
                        Z_te_causal = Z_te - (csum_prev / (prior_counts + 10.0))
                        mc = compute_binary_metrics(
                            y_te, clf_cent.predict_proba(Z_te_causal)[:, 1], clf_cent.predict(Z_te_causal)
                        )
                        a2_rows.append(
                            {
                                "window": win_name,
                                "variant": "xdawn_rg_causal_center",
                                "subject": ts,
                                "fold": fold_idx,
                                "train_ba": float(m_tr_xc["bal_acc"]),
                                "test_ba": float(mc["bal_acc"]),
                                "train_auc": float(m_tr_xc["auc"]),
                                "test_auc": float(mc["auc"]),
                            }
                        )

                        Z_te_sess = Z_te - Z_te.mean(axis=0, keepdims=True)
                        ms = compute_binary_metrics(
                            y_te, clf_cent.predict_proba(Z_te_sess)[:, 1], clf_cent.predict(Z_te_sess)
                        )
                        a2_rows.append(
                            {
                                "window": win_name,
                                "variant": "xdawn_rg_session_center",
                                "subject": ts,
                                "fold": fold_idx,
                                "train_ba": float(m_tr_xc["bal_acc"]),
                                "test_ba": float(ms["bal_acc"]),
                                "train_auc": float(m_tr_xc["auc"]),
                                "test_auc": float(ms["auc"]),
                            }
                        )

                    del feat_pipe, Z_tr, Z_tr_cent, z_tr_list, z_tr_cent_list
                    gc.collect()

        del sdata
        gc.collect()

    if reuse_official:
        for task_name in ("dis_std", "tgt_dis"):
            for win_name in ("full", "early"):
                df_off = pd.read_csv(metrics_csv_path(root, cfg, "lda_tw", "cross", win_name, task_name))
                for _, row in df_off.iterrows():
                    b2_cross_rows.append(
                        {
                            "setting": "cross",
                            "task": task_name,
                            "window": win_name,
                            "model": "lda_tw",
                            "channel_set": "All_127",
                            "subset": "all_trials",
                            "subject": str(row["subject"]).removeprefix("sub-"),
                            "fold": int(row["fold"]),
                            "bal_acc": float(row["bal_acc"]),
                            "auc": float(row["auc"]),
                        }
                    )

    a2_df = _agg_train_test_stats(a2_rows, ["window", "variant"])
    a2_df.to_csv(out_dir / "suite_a2_cross_overfit.csv", index=False)
    print(f"Saved suite_a2_cross_overfit.csv ({time.perf_counter() - t0:.1f}s)")
    return b2_cross_rows


# --------------------------------------------------------------------------------- Suite 3: bp_svm / rf


def _extract_bandpower(X_uv: np.ndarray, sfreq: float = 250.0) -> np.ndarray:
    """Compute log10 Welch PSD bandpower across delta/theta/alpha/beta -> `(n_trials, n_ch * 4)`."""
    nperseg = min(128, X_uv.shape[-1])
    freqs, psd = welch(X_uv, fs=sfreq, nperseg=nperseg, axis=-1)
    feats = []
    for lo, hi in BANDS_HZ:
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            raise ValueError(f"No FFT frequency bins in band [{lo}, {hi}) Hz for nperseg={nperseg}.")
        feats.append(np.log10(psd[..., mask].mean(axis=-1) + 1e-12))
    return np.ascontiguousarray(np.concatenate(feats, axis=1), dtype=np.float32)


def _bp_within_models(seed: int) -> dict[str, object]:
    return {
        "bp_svm_rbf_c1": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed)
        ),
        "bp_svm_rbf_c01": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=0.1, class_weight="balanced", random_state=seed)
        ),
        "bp_svm_lin_c01": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)
        ),
        "bp_rf_default": RandomForestClassifier(
            n_estimators=200, max_depth=None, class_weight="balanced_subsample", random_state=seed
        ),
        "bp_rf_reg_d5": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=5, class_weight="balanced_subsample", random_state=seed
        ),
    }


def _bp_cross_models(seed: int, n_train: int) -> dict[str, object]:
    n_comp = min(500, n_train)
    return {
        "bp_svm_nystroem_c1": make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=n_comp, random_state=seed),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "bp_svm_nystroem_c01": make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=n_comp, random_state=seed),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "bp_svm_lin_c01": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)
        ),
        "bp_rf_default": RandomForestClassifier(
            n_estimators=200, max_depth=None, class_weight="balanced_subsample", n_jobs=2, random_state=seed
        ),
        "bp_rf_reg_d5": RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        ),
    }


def _bp_within_worker(args: tuple) -> tuple[str, list[dict], dict[str, np.ndarray], np.ndarray]:
    sub, root_str, ref_ch = args
    mne.set_log_level("ERROR")
    cfg = load_config(Path(root_str))
    seed = int(cfg["seed"])
    spec = cfg["classification"]["tasks"]["tgt_std"]
    pos_name, neg_name = spec["positive"], spec["negative"]

    ep = mne.read_epochs(epochs_path(Path(root_str), cfg, sub), preload=True, verbose="error")[
        [neg_name, pos_name]
    ].copy()
    picks = mne.pick_types(ep.info, eeg=True)
    chs = [ep.ch_names[i] for i in picks]
    X_full_uv = _align_eeg_channels(ep.get_data(picks="eeg") * 1e6, chs, ref_ch, sub)
    y = (ep.events[:, 2] == ep.event_id[pos_name]).astype(np.int64)
    ep.metadata = within_cv_metadata(ep.metadata, cfg)
    folds = list(iter_within_folds(ep, y, config=cfg))

    rows: list[dict] = []
    feats_by_win: dict[str, np.ndarray] = {}
    for win_name in ("full", "early"):
        tmin, tmax = (float(v) for v in cfg["classification"]["windows"][win_name])
        tmask = (ep.times >= tmin - 1e-9) & (ep.times <= tmax + 1e-9)
        F_win = _extract_bandpower(np.ascontiguousarray(X_full_uv[:, :, tmask]), sfreq=float(ep.info["sfreq"]))
        feats_by_win[win_name] = F_win
        for fold_idx, tr, te in folds:
            for variant, clf in _bp_within_models(seed).items():
                clf.fit(F_win[tr], y[tr])
                rows.append(
                    {
                        "setting": "within",
                        "window": win_name,
                        "variant": variant,
                        "subject": sub,
                        "fold": fold_idx,
                        **_score_clf(clf, F_win[tr], y[tr], F_win[te], y[te]),
                    }
                )
    return sub, rows, feats_by_win, y


def _bp_cross_worker(args: tuple) -> list[dict]:
    fold_idx, tr_subs, te_subs, cache_feats, cache_y, seed = args
    rows: list[dict] = []
    y_tr = np.concatenate([cache_y[s] for s in tr_subs])
    for win_name in ("full", "early"):
        X_tr = np.concatenate([cache_feats[s][win_name] for s in tr_subs])
        for variant, clf in _bp_cross_models(seed, X_tr.shape[0]).items():
            clf.fit(X_tr, y_tr)
            for ts in te_subs:
                rows.append(
                    {
                        "setting": "cross",
                        "window": win_name,
                        "variant": variant,
                        "subject": ts,
                        "fold": fold_idx,
                        **_score_clf(clf, X_tr, y_tr, cache_feats[ts][win_name], cache_y[ts]),
                    }
                )
    return rows


def run_bp_svm(
    root: Path,
    cfg: dict,
    subjects: list[str],
    ref_ch: list[str],
    out_dir: Path,
    n_jobs: int,
    *,
    is_subset: bool,
) -> None:
    """Audit protocol §6 optional `bp_svm` / Random Forest spectral baselines for overfitting and ACC."""
    t0 = time.perf_counter()
    print(f"\n=== bp_svm (N={len(subjects)}) ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_jobs, max(1, len(subjects)))) as pool:
        within_out = list(pool.map(_bp_within_worker, [(s, str(root), ref_ch) for s in subjects]))

    all_rows: list[dict] = []
    cache_feats: dict[str, dict[str, np.ndarray]] = {}
    cache_y: dict[str, np.ndarray] = {}
    for sub, w_rows, f_win, y_arr in within_out:
        all_rows.extend(w_rows)
        cache_feats[sub] = f_win
        cache_y[sub] = y_arr

    folds_cross = cross_subject_folds(root, cfg, subjects, allow_fewer_splits=is_subset, use_file=not is_subset)
    seed = int(cfg["seed"])
    cross_tasks = [(f_idx, tr_s, te_s, cache_feats, cache_y, seed) for f_idx, tr_s, te_s in folds_cross]
    with ProcessPoolExecutor(max_workers=min(5, len(cross_tasks))) as pool:
        for chunk in pool.map(_bp_cross_worker, cross_tasks):
            all_rows.extend(chunk)

    out_df = _agg_train_test_stats(all_rows, ["setting", "window", "variant"])
    out_path = out_dir / "suite_c1_bpsvm_overfit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)")


# --------------------------------------------------------------------------- Suite 4: control_ba_auc


def _pair_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Return `(bal_acc at threshold 0.0, roc_auc)`."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan, np.nan
    y = np.r_[np.ones(len(pos_scores), dtype=np.int64), np.zeros(len(neg_scores), dtype=np.int64)]
    sc = np.r_[pos_scores, neg_scores]
    return float(balanced_accuracy_score(y, (sc > 0.0).astype(np.int64))), float(roc_auc_score(y, sc))


def _control_worker(args: tuple) -> list[dict]:
    sub, root_str, ref_ch = args
    mne.set_log_level("ERROR")
    cfg = load_config(Path(root_str))
    seed = int(cfg["seed"])
    ep = mne.read_epochs(epochs_path(Path(root_str), cfg, sub), preload=True, verbose="error")
    if not ep.metadata["onset_s"].is_monotonic_increasing:
        raise ValueError(f"Subject {sub} epochs are not chronological.")
    picks = mne.pick_types(ep.info, eeg=True)
    chs = [ep.ch_names[i] for i in picks]

    inv = {v: k for k, v in ep.event_id.items()}
    cond = np.array([inv[c] for c in ep.events[:, 2]])
    tgt, std, dis = cond == "target", cond == "standard", cond == "distractor"
    rt = ep.metadata["rt"].to_numpy(dtype=float)

    X_raw_uv = _align_eeg_channels(ep.get_data(picks="eeg") * 1e6, chs, ref_ch, sub)
    left, right, mid = _channel_pairs(ref_ch)

    seg = np.empty(len(cond), dtype=int)
    for k, ii in enumerate(np.array_split(np.arange(len(cond)), 5)):
        seg[ii] = k

    windows = {
        "baseline": (float(ep.tmin), 0.0),
        **{k: tuple(float(v) for v in val) for k, val in cfg["classification"]["windows"].items()},
    }
    win_cache = {
        wname: (
            np.ascontiguousarray(X_raw_uv[:, :, (ep.times >= lo - 1e-9) & (ep.times <= hi + 1e-9)]),
            ep.times[(ep.times >= lo - 1e-9) & (ep.times <= hi + 1e-9)],
        )
        for wname, (lo, hi) in windows.items()
    }

    rng_global = np.random.default_rng(seed)
    rng_fold = np.random.default_rng(seed + 100)
    tgt_perm_global = tgt.copy()
    ts_idx = np.flatnonzero(tgt | std)
    tgt_perm_global[ts_idx] = rng_global.permutation(tgt[ts_idx])

    rows: list[dict] = []
    for wname, fname, train_mode in CONTROL_RUNS:
        X_base, times = win_cache[wname]
        if fname == "all":
            X_feat = X_base
        elif fname == "sym":
            X_feat = np.ascontiguousarray(
                np.concatenate([(X_base[:, left] + X_base[:, right]) / 2.0, X_base[:, mid]], axis=1)
            )
        else:
            X_feat = np.ascontiguousarray((X_base[:, left] - X_base[:, right]) / 2.0)

        pos = dis if train_mode == "dis_std" else tgt
        models = (
            ["lda_tw_base", "xdawn_rg_n2_c01"] if (wname, fname, train_mode) in CONTROL_XDAWN_RUNS else ["lda_tw_base"]
        )

        for model_name in models:
            fold_recs: dict[str, list[tuple[float, float, float]]] = {}
            for k in range(5):
                if train_mode == "tgt_std_perm_global":
                    tr_mask = (seg != k) & (tgt | std)
                    y_tr = tgt_perm_global[tr_mask].astype(np.int64)
                else:
                    tr_mask = (seg != k) & (pos | std)
                    y_tr = pos[tr_mask].astype(np.int64)
                    if train_mode == "tgt_std_perm_train":
                        y_tr = rng_fold.permutation(y_tr)

                te_mask = seg == k
                clf = build_lda_tw(times, cfg) if model_name == "lda_tw_base" else _make_xdawn(2, 0.1, seed)
                clf.fit(X_feat[tr_mask], y_tr)
                sc_tr = clf.decision_function(X_feat[tr_mask])
                tr_ba = float(balanced_accuracy_score(y_tr, (sc_tr > 0.0).astype(np.int64)))

                sc_te = clf.decision_function(X_feat[te_mask])
                tr_tgt = tr_mask & tgt
                rt_med_tr = float(np.nanmedian(rt[tr_tgt])) if np.any(tr_tgt) else float(np.nanmedian(rt[tgt]))
                fast_mask = tgt & (rt <= rt_med_tr)
                slow_mask = tgt & ~fast_mask

                sc_by_cls = {
                    name: sc_te[mask[te_mask]]
                    for name, mask in (
                        ("tgt", tgt),
                        ("std", std),
                        ("dis", dis),
                        ("fast", fast_mask),
                        ("slow", slow_mask),
                    )
                }
                if fname == "lat":
                    pairs = {"tgt_vs_dis": ("tgt", "dis"), "tgt_vs_std": ("tgt", "std"), "dis_vs_std": ("dis", "std")}
                elif (
                    train_mode in ("tgt_std_perm_global", "tgt_std_perm_train") or wname == "baseline" or fname == "sym"
                ):
                    pairs = {"tgt_vs_std": ("tgt", "std")}
                elif train_mode == "dis_std":
                    pairs = {"dis_vs_std": ("dis", "std"), "tgt_vs_std": ("tgt", "std"), "tgt_vs_dis": ("tgt", "dis")}
                else:
                    pairs = {
                        "tgt_vs_std": ("tgt", "std"),
                        "fast_vs_std": ("fast", "std"),
                        "slow_vs_std": ("slow", "std"),
                        "dis_vs_std": ("dis", "std"),
                        "tgt_vs_dis": ("tgt", "dis"),
                    }

                for test_name, (pos_k, neg_k) in pairs.items():
                    te_ba, te_auc = _pair_metrics(sc_by_cls[pos_k], sc_by_cls[neg_k])
                    fold_recs.setdefault(test_name, []).append((tr_ba, te_ba, te_auc))

            for test_name, vals in fold_recs.items():
                arr = np.asarray(vals, dtype=float)
                rows.append(
                    {
                        "model": model_name,
                        "window": wname,
                        "features": fname,
                        "train": train_mode,
                        "test": test_name,
                        "subject": sub,
                        "train_ba": float(np.nanmean(arr[:, 0])),
                        "test_ba": float(np.nanmean(arr[:, 1])),
                        "test_auc": float(np.nanmean(arr[:, 2])),
                    }
                )
    return rows


def run_control_ba_auc(root: Path, subjects: list[str], ref_ch: list[str], out_dir: Path, n_jobs: int) -> None:
    """Run all-class 5-segment leakage & motor-confound controls reporting both `bal_acc` and `auc`."""
    t0 = time.perf_counter()
    print(f"\n=== control_ba_auc (N={len(subjects)}) ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_jobs, max(1, len(subjects)))) as pool:
        worker_out = list(pool.map(_control_worker, [(s, str(root), ref_ch) for s in subjects]))

    df = pd.DataFrame([r for chunk in worker_out for r in chunk])
    df["gap_ba"] = df["train_ba"] - df["test_ba"]
    keys = ["model", "window", "features", "train", "test"]
    summary = []
    for key_vals, grp in df.groupby(keys, sort=False):
        rec = dict(zip(keys, key_vals))
        rec.update(
            n_subjects=len(grp),
            train_ba_med=float(grp["train_ba"].median()),
            test_ba_med=float(grp["test_ba"].median()),
            test_ba_mean=float(grp["test_ba"].mean()),
            gap_ba_med=float(grp["gap_ba"].median()),
            test_auc_med=float(grp["test_auc"].median()),
            test_auc_mean=float(grp["test_auc"].mean()),
        )
        summary.append(rec)

    out_path = out_dir / "suite_c3_r1_control_ba_vs_auc.csv"
    pd.DataFrame(summary).to_csv(out_path, index=False)
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)")


# --------------------------------------------------------------------------- Suite 5: dl_checkpoints


def _dl_within_ckpt_worker(args: tuple) -> tuple[str, list[dict], np.ndarray, np.ndarray]:
    sub, root_str, ref_ch = args
    mne.set_log_level("ERROR")
    torch.set_num_threads(1)
    root = Path(root_str)
    cfg = load_config(root)

    d = load_dl_subject(root, cfg, sub, "tgt_std")
    if d["ch_names"] != ref_ch:
        align_channels(d, ref_ch)
    times = d["times"]
    cv_meta = within_cv_metadata(d["metadata"], cfg)
    folds = list(iter_within_folds(_TrialTableStub(cv_meta), d["y"], config=cfg))

    rows: list[dict] = []
    for win_name in ("full", "early"):
        tmask = window_mask(times, cfg, win_name)
        X = np.ascontiguousarray(d["X"][:, :, tmask], dtype=np.float32)
        y = d["y"]
        for fold_idx, tr, te in folds:
            for model_name in ("eegnet", "shallow"):
                ckpt = (
                    root
                    / "results"
                    / "checkpoints"
                    / model_name
                    / f"within_{win_name}_tgt_std"
                    / f"sub-{sub}_fold-{fold_idx}.pt"
                )
                if not ckpt.exists():
                    continue
                clf, _ = load_checkpoint(ckpt, device="cpu")
                rows.append(
                    {
                        "setting": "within",
                        "window": win_name,
                        "model": model_name,
                        "n_params": sum(p.numel() for p in clf.net_.parameters()),
                        "subject": sub,
                        "fold": fold_idx,
                        **_score_clf(clf, X[tr], y[tr], X[te], y[te]),
                        "best_epoch": int(clf.best_epoch_),
                    }
                )
    return sub, rows, d["X"], d["y"]


class _TrialTableStub:
    """Minimal Epochs-like wrapper providing `.metadata` and `__len__` for `iter_within_folds`."""

    def __init__(self, metadata: pd.DataFrame) -> None:
        self.metadata = metadata.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.metadata)


def run_dl_checkpoints(
    root: Path,
    cfg: dict,
    subjects: list[str],
    ref_ch: list[str],
    out_dir: Path,
    n_jobs: int,
    *,
    is_subset: bool,
) -> None:
    """Evaluate Train vs Test overfitting gaps across existing R5 DL checkpoints."""
    t0 = time.perf_counter()
    print(f"\n=== dl_checkpoints (N={len(subjects)}) ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_jobs, max(1, len(subjects)))) as pool:
        w_out = list(pool.map(_dl_within_ckpt_worker, [(s, str(root), ref_ch) for s in subjects]))

    rows: list[dict] = []
    dl_x: dict[str, np.ndarray] = {}
    dl_y: dict[str, np.ndarray] = {}
    for sub, w_rows, x_arr, y_arr in w_out:
        rows.extend(w_rows)
        dl_x[sub] = x_arr
        dl_y[sub] = y_arr

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    d_ref = load_dl_subject(root, cfg, subjects[0], "tgt_std")
    times = d_ref["times"]
    if not is_subset:
        folds_cross = cross_subject_folds(root, cfg, subjects, use_file=True)
        for win_name in ("full", "early"):
            tmask = window_mask(times, cfg, win_name)
            for model_name in ("eegnet", "shallow"):
                for fold_idx, tr_subs, te_subs in folds_cross:
                    ckpt = (
                        root
                        / "results"
                        / "checkpoints"
                        / model_name
                        / f"cross_{win_name}_tgt_std"
                        / f"fold-{fold_idx}.pt"
                    )
                    if not ckpt.exists():
                        continue
                    clf, _ = load_checkpoint(ckpt, device="cpu")
                    n_params = sum(p.numel() for p in clf.net_.parameters())
                    X_tr = np.concatenate([dl_x[s][:, :, tmask] for s in tr_subs])
                    y_tr = np.concatenate([dl_y[s] for s in tr_subs])
                    prob_tr = clf.predict_proba(X_tr)[:, 1]
                    m_tr = compute_binary_metrics(y_tr, prob_tr, (prob_tr > 0.5).astype(np.int64))
                    for ts in te_subs:
                        X_te = np.ascontiguousarray(dl_x[ts][:, :, tmask], dtype=np.float32)
                        prob_te = clf.predict_proba(X_te)[:, 1]
                        m_te = compute_binary_metrics(dl_y[ts], prob_te, (prob_te > 0.5).astype(np.int64))
                        rows.append(
                            {
                                "setting": "cross",
                                "window": win_name,
                                "model": model_name,
                                "n_params": n_params,
                                "subject": ts,
                                "fold": fold_idx,
                                "train_ba": float(m_tr["bal_acc"]),
                                "test_ba": float(m_te["bal_acc"]),
                                "train_auc": float(m_tr["auc"]),
                                "test_auc": float(m_te["auc"]),
                                "best_epoch": int(clf.best_epoch_),
                            }
                        )

    if not rows:
        print("Warning: no saved DL checkpoints found under results/checkpoints/; skipping output CSV.", flush=True)
        return
    out_df = _agg_train_test_stats(rows, ["setting", "window", "model", "n_params"], include_best_epoch=True)
    out_path = out_dir / "suite_c2_dl_checkpoints_overfit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)")


# -------------------------------------------------------------------------------------------------- CLI


def main() -> None:
    """Parse CLI options and run selected R4 supplementary diagnostic suites."""
    root = find_root(Path(__file__).resolve().parent)
    cfg = load_config(root)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--suites",
        nargs="+",
        default=list(DEFAULT_SUITES),
        choices=["all", *ALL_SUITE_NAMES],
        help=f"diagnostic suites to run (default: {list(DEFAULT_SUITES)})",
    )
    parser.add_argument("-s", "--subjects", nargs="+", default=None, help="optional subject subset for smoke runs")
    parser.add_argument("--out-dir", type=Path, default=None, help="output directory (default: results/diagnostics)")
    parser.add_argument("--n-jobs", type=int, default=10, help="max parallel worker processes (default: 10)")
    args = parser.parse_args()

    suites = list(ALL_SUITE_NAMES) if "all" in args.suites else list(dict.fromkeys(args.suites))
    all_valid = load_valid_subjects(root, cfg)
    subjects = load_valid_subjects(root, cfg, subjects=args.subjects)
    is_subset = subjects != all_valid
    out_dir = args.out_dir if args.out_dir is not None else (root / "results" / "diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_ch = _reference_channels(root, cfg, subjects[0])

    b2_rows: list[dict] = []
    has_within = "within_ablation" in suites
    has_cross = "cross_ablation" in suites

    if has_within:
        b2_rows.extend(run_within_ablation(root, cfg, subjects, ref_ch, out_dir, args.n_jobs, is_subset=is_subset))
    if has_cross:
        b2_rows.extend(run_cross_ablation(root, cfg, subjects, ref_ch, out_dir, is_subset=is_subset))
    if b2_rows:
        suffix = "" if (has_within and has_cross) else ("_within" if has_within else "_cross")
        b2_path = out_dir / f"suite_b2_spatial_ablation{suffix}.csv"
        _aggregate_b2_summary(b2_rows).to_csv(b2_path, index=False)
        print(f"Saved {b2_path.name}")

    if "bp_svm" in suites:
        run_bp_svm(root, cfg, subjects, ref_ch, out_dir, args.n_jobs, is_subset=is_subset)
    if "control_ba_auc" in suites:
        run_control_ba_auc(root, subjects, ref_ch, out_dir, args.n_jobs)
    if "dl_checkpoints" in suites:
        run_dl_checkpoints(root, cfg, subjects, ref_ch, out_dir, args.n_jobs, is_subset=is_subset)


if __name__ == "__main__":
    main()
