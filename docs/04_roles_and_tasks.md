# 04. Roles & tasks

Mỗi vai có **owner** chịu trách nhiệm chính, nhưng mọi người phải hiểu toàn bộ pipeline (ai cũng bị hỏi khi thuyết trình).

Theo dõi tiến độ bằng **GitHub Issues** (mỗi checkbox = 1 issue, gán đúng người, gắn label vai trò) và **GitHub Project board** (To do / In progress / Review / Done). Ghi việc đã xong vào `reports/contribution_log.md`.

---

## R1. Project Manager + Explainability
**Owner:** Minh (Trịnh Bình Minh, 24022413, [@tbmdemi](https://github.com/tbmdemi))

- [x] Tạo Issues/Project board từ file này; bật branch protection cho `main`
- [ ] Review PR liên quan đến protocol/config
- [x] Explainability: spatial pattern EEGNet, Integrated Gradients, LDA patterns (protocol mục 9)
- [x] Phân tích đối chứng nhiễu vận động (`early` vs `full`, task `dis_std`, `tgt_dis`; `scripts/09_control_tests.py`)
- [x] Mô hình bổ sung `eeginception` và phân tích độ nhạy RQ2 (protocol, Changelog 2026-11-27)
- [x] Hình F1, F5 (F5a, F5b, F5c): đã đưa vào report
- [ ] Ghép report (`reports/latex/`, bản EN và VI): nội dung các vai và % đóng góp đã đủ. Ngày trên trang bìa: 7/12/2026. Còn: duyệt hình F2 cuối, tạo tag `report-final`, gửi email đúng hạn

**Đầu ra:** `src/eegproj/explain/`, `scripts/05_explain_dl.py`, `06_explain_lda.py`, `07_plot_pipeline.py`, `09_control_tests.py`, `figures/F1*`, `figures/F5*`, nháp `reports/explain_dl_draft.md`, report hoàn chỉnh.

## R2. Signal Preprocessing
**Owner:** Long (Đỗ Hoàng Long, 24022389, [@dhlong138](https://github.com/dhlong138))

- [x] Pipeline tiền xử lý theo protocol mục 1, đọc tham số từ config (v1: sub-01 đến 05, 2026-11-13)
- [x] Pipeline v2: lọc trial đúng hành vi, loại/gắn cờ subject, đánh dấu chỗ nối recording, chế độ `--download --delete-raw` (2026-11-17)
- [x] Chạy `python scripts/01_preprocess.py --download --delete-raw` cho **toàn bộ subject** (42 subject, 35 dùng được; phát hành `preproc_v2_20261118.zip`)
- [x] Visual summary QC đủ 35 subject dùng được; ghi reviewer/scope/findings vào log, cập nhật manual OI1h (sub-10) và AFF1h (sub-13), chạy lại hai candidate từ raw thật. Đây không phải duyệt tương tác toàn bộ raw; candidate chưa thay v2. Xem `reports/r2_qc_and_handoff.md`.
- [x] Upload `preproc_v2_20261118.zip` lên Drive `EEG_26_27/release/` (**không** qua Git), cập nhật `RELEASE` trong `scripts/00_get_data.py` (2026-11-18)
- [x] Commit code R2 và log QC (`fbc41f4`). Bản v2 lịch sử tham chiếu `6fccfc2`; không khẳng định đây là revision chính xác của job sinh ZIP.
- [x] Mở Issue **[Data v2 ready #6](https://github.com/tbmdemi/EEG_26_27/issues/6)**. Hai candidate vẫn chờ quyết định phát hành.
- [x] Viết *Methods: Preprocessing* v2 cho report; bảng đủ 42 subject và accounting epoch tại `reports/r2_subject_epoch_table.md`. Report dùng v2 (20.600 epoch), tách khỏi candidate.

**Đầu ra:** release v2; notebook `01_preprocess.ipynb`, code `scripts/r2_*.py`, CLI `scripts/02_r2.py`; candidate `.fif`/log/QC riêng. Bản phát hành v2 không bị ghi đè.

## R3. ERP & Visualization
**Owner:** Bảo (Nguyễn Xuân Bảo, 24022266, [@baohoccode-web](https://github.com/baohoccode-web))

- [x] ERP Pz/CPz/Cz (mean và SEM qua subject), difference wave và topomap: đã kiểm chứng trên 35 subject v2.
- [x] Ứng viên P300 theo subject, bảng và phân bố: quy tắc mô tả PM duyệt 2026-11-22; thống kê Pz và xử lý cờ đã đưa vào LaTeX.
- [x] Bảng hành vi nhóm 39/35 và đối chiếu Table 5 theo subject.
- [ ] Hình PSD trước/sau lọc và ví dụ IC loại: còn phụ thuộc R2 cung cấp file, không tạo thay thế.
- [x] Module/CLI tổng hợp F3 và tests: đã audit 44 CSV (4.620 dòng); F3 dùng 20 CSV chính của năm mô hình, xuất 700 subject scores và 60 summary rows; đối chiếu cross folds với GroupKFold và số liệu hình/bảng.
- [x] F2 PNG 300 dpi/PDF và caption: đã qua kiểm tra kỹ thuật và trực quan (gói 04/12); chờ PM duyệt hình cuối.
- [x] F3 `tgt_std` PNG 300 dpi/PDF, bảng và SHA256 nguồn: đã kiểm chứng, cập nhật LaTeX.
- [x] Results ERP/P300 và tài liệu bàn giao đã đồng bộ.

**Bàn giao duy nhất:** [R3](../reports/r3_review_and_handoff.md), gồm [P300](../reports/r3_review_and_handoff.md#p300), [F3](../reports/r3_review_and_handoff.md#f3), hướng dẫn chạy, kiểm chứng, ZIP/hash và các phụ thuộc. Gói review 04/12 đã được PM tiếp nhận và giải nén vào repo ngày 06/12/2026 (metadata gói tại `outputs/r3_handoff/r3_20261204_review_v2/`).

## R4. Classical ML (+ Feature Extraction)
**Owner:** Trung (Trần Đức Trung, 24022477, [@TrungDev2431](https://github.com/TrungDev2431))

- [x] Module chia CV dùng chung (`src/eegproj/evaluation/splits.py`: lọc 35 subject v2, tương thích `within_cv_metadata` `equal_segments` và `results/cv_cross_subject_folds.csv` cùng R5)
- [x] Module metric dùng chung và ghi CSV đúng định dạng protocol mục 7 (`src/eegproj/evaluation/metrics.py`)
- [x] `lda_tw`, `xdawn_rg` (gồm `_RankSafeXdawnEstimator` và `extract_lda_haufe_patterns` cho R1; căn chỉnh tên điện cực cho `sub-13`/`sub-42`)
- [x] Chạy đủ 24 tổ hợp trên 35 subject v2 (2 mô hình, 2 setting, 2 cửa sổ, 3 task = 2.520 dòng, không NaN; `scripts/02_run_classical_ml.py`)
- [x] Thống kê RQ2 (Wilcoxon theo subject, Holm, rank-biserial; `scripts/03_stats_rq2.py`) đối chiếu `xdawn_rg` vs `eegnet` và hình F4 (`figures/F4_paired_classical_vs_dl.{png,pdf}`)
- [x] Kiểm tra bổ sung: overfitting và regularization, `bp_svm`, bỏ kênh theo vùng (`scripts/10_r4_overfit_and_ablation_audit.py`, protocol Changelog 2026-12-06)
- [x] Báo cáo kiểm định/bàn giao (`reports/r4_evaluation_review.md`), tests (`tests/test_r4_ml.py`)

**Đầu ra:** `src/eegproj/features/`, `src/eegproj/models/{classical,runner}.py`, `src/eegproj/evaluation/{splits,metrics,stats}.py`, `scripts/02_run_classical_ml.py`, `03_stats_rq2.py`, `10_r4_overfit_and_ablation_audit.py`, `tests/test_r4_ml.py`, `reports/r4_evaluation_review.md`.

## R5. Deep Learning
**Owner:** Giang (Trần Bùi Hà Giang, 24022314)

- [x] Dataloader từ epoch `.fif` v2 (`models/dl_runner.load_dl_subject`): resample cả epoch 250 sang 128 Hz rồi mới cắt cửa sổ; chuẩn hóa z-score theo kênh với thống kê **chỉ từ phần fit của train** (2026-11-19)
- [x] `eegnet` (EEGNet-8,2), `shallow` (ShallowFBCSPNet) viết bằng PyTorch thuần theo kiến trúc braindecode, các lớp đặt tên rõ để R1 đọc spatial filter và chạy IG. Dùng nguyên `evaluation/splits.py` và `metrics.py` của R4, file fold cố định `results/cv_cross_subject_folds.csv` (`evaluation/folds.py`), within chia 5 đoạn liên tiếp đều nhau. `conformer` (tùy chọn): không làm
- [x] Early stopping trên validation tách từ train (within: 20% cuối của mỗi đoạn train; cross: 20% subject train), khôi phục trọng số tốt nhất; class weight cân bằng; hyperparameter trong `models.dl` của config
- [x] Chạy đủ trên 35 subject: 2 setting, 2 cửa sổ, task `tgt_std` cho `eegnet` và `shallow` (2026-11-20, RTX 4060 Laptop, 4.6 giờ). Task đối chứng chỉ chạy cho `eegnet` (R1, 2026-11-21, Kaggle T4, cùng code và fold)
- [x] Lưu checkpoint (gitignored) cho R1: `results/checkpoints/<model>/<setting>_<window>_<task>/*.pt`, đọc bằng `eegproj.models.dl.load_checkpoint`; kèm dự đoán từng trial `results/predictions/*.csv.gz` và log huấn luyện `results/dl_runs/*.json`
- [x] Chia sẻ outputs qua Drive (`r5_dl_results_20261120_fc0cfaf.zip`), tải bằng `python scripts/04_get_dl_results.py` (2026-11-20)
- [x] Bản nháp *Methods: Deep Learning*, bảng kết quả DL và so sánh EEGNet vs Shallow (`reports/methods_dl_draft.md`)

**Đầu ra:** `src/eegproj/models/dl.py`, `src/eegproj/models/dl_runner.py`, `src/eegproj/evaluation/folds.py`, `scripts/04_train_dl.py`, `tests/test_r5_dl.py`, CSV kết quả, checkpoints, `reports/methods_dl_draft.md`.

---

## Ma trận phụ thuộc

```
R2 Preprocessing --> R3 ERP ---------------------------> F2
        |
        +--> R4 Classical ML --+
        |      (CV + metric)   +--> R3 tổng hợp --> F3, F4 --> Report
        +--> R5 Deep Learning -+                                 ^
                    |                                            |
                    +--> R1 Explainability --> F5 ---------------+
```

## Phân bổ thuyết trình (10 phút)

| Phần | Thời lượng | Người trình bày |
|---|---|---|
| Bối cảnh, dữ liệu, câu hỏi | 1.5 phút | R1 |
| Tiền xử lý và ERP | 2 phút | R2, R3 |
| Kết quả RQ1/RQ2 | 3 phút | R4, R5 |
| Giải thích mô hình (RQ3) và nhiễu vận động | 2.5 phút | R1 |
| Kết luận | 1 phút | R1 |
