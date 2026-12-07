# R2: Preprocessing, QC và bàn giao

Người phụ trách: Long (Đỗ Hoàng Long). Cập nhật nội dung: 2026-11-19. File này gộp hướng dẫn chạy R2, Methods tiền xử lý chi tiết của v2, kết quả QC và candidate. Bảng đủ 42 subject và accounting epoch theo từng bước: [r2_subject_epoch_table.md](r2_subject_epoch_table.md).

**Tóm tắt.** Release chính thức là `preproc_v2_20261118.zip` (35 subject, 20.600 epoch). Đã QC tóm tắt bằng mắt cho cả 35 subject. Hai candidate đã sửa (sub-10, sub-13) chờ nhóm quyết định; file FIF của v2 không bị thay. Issue công bố dữ liệu: [Data v2 ready #6](https://github.com/tbmdemi/EEG_26_27/issues/6) (2026-11-19).

## 1. Chạy

```bash
python scripts/02_r2.py                                # chỉ audit release v2 và tạo hình QC
python scripts/02_r2.py --process --download -s 10 13  # chủ động tạo candidate, chỉ tải file oddball cần thiết
python -m unittest tests.test_r2 -v
python -m ruff check scripts/r2_*.py scripts/02_r2.py tests/test_r2.py
```

Notebook `notebooks/01_preprocess.ipynb` (kernel **EEG oddball (Python 3.11)**, Restart Kernel and Run All) là giao diện review mặc định. Mặc định `RUN_PREPROCESS`, `DOWNLOAD_RAW`, `RUN_SYNTHETIC_TESTS` đều False, nên Run All chỉ audit v2 và tạo QC. Muốn tạo candidate thì bật `RUN_PREPROCESS=True` và `DOWNLOAD_RAW=True`. `SUBJECTS=None` là 42 ID trong config; `[]` là không làm gì.

Code nằm trong `scripts/r2_preprocessing.py` (xử lý), `r2_validation.py` (kiểm tra release), `r2_qc.py` (hình QC), `r2_checks.py` (kiểm tra tích hợp); notebook chỉ gọi các hàm này. `pybv` chỉ cần cho dữ liệu giả lập trong test.

| Đầu vào / đầu ra | Đường dẫn |
|---|---|
| Release v2 (không bị ghi đè) | `data/derivatives/preproc/` |
| Bảng sự kiện gốc của 42 subject | `data/validation/ds004621/` |
| Candidate | `data/derivatives/preproc/_candidate/`, log `results/r2_candidate/`, hình `figures/preprocessing/candidate/` |
| Bằng chứng audit | `results/v2_audit/` (`verification.json`, `behaviour_42.json`, `release_integrity.json`, `candidate_comparison.json`, `montage_sources.json`, `test_suite.json`) |

## 2. Methods tiền xử lý (v2, bản chi tiết)

Bản rút gọn nằm trong report LaTeX (mục Methods). Bản đầy đủ:

The team-provided preprocessing release `preproc_v2_20261118.zip` was used, with archive integrity verified by SHA-256. All 42 participants were considered for the oddball task. Participants sub-02, sub-14 and sub-17 were excluded a priori because they misunderstood the response instructions. Behavioural correctness was determined from the BIDS `event_type` and onset columns: targets required a response 100-1400 ms after stimulus onset, whereas standards and distractors required no response within that interval. Only correct trials were retained, and the first target-response latency was stored in epoch metadata. Participants with fewer than 40 correct targets were ineligible; hit rate below 80% was a review flag rather than an exclusion criterion.

The 127 recorded EEG channels were used without adding a fictitious FCz channel. Subject-specific CapTrak electrode positions were used where available. In the retained cohort, sub-12 and sub-24 used the corresponding subject-specific BrainVision `.bvef` files, read in head coordinates with MNE's default head-size normalization. These coordinates were independently matched to the released FIF files. Non-EEG channels were excluded. Bad channels were detected using robust z-scores of log channel standard deviation (absolute z > 5) and a flat-channel threshold of 0.01 microvolt; detected channels were interpolated using spherical splines before average referencing. Recorded `New Segment` joins after time zero were marked BAD with 0.5 s padding on each side, preventing affected data from entering filtering segments, ICA fitting and accepted epochs.

Signals were filtered at 0.1-40 Hz using zero-phase FIR filters and re-referenced to the common average. No separate 50-Hz notch was applied because the notch frequency lay outside the 40-Hz passband. Extended Infomax ICA was fitted to a copy high-pass filtered at 1 Hz, retaining principal components explaining 99% of variance, with decimation by four, seed 42, a maximum of 512 iterations and a weight-change threshold of 1e-7. ICA was fitted to each participant's complete unlabelled recording. Components assigned eye-blink or muscle-artifact probabilities of at least 0.8 by ICLabel were excluded, and the decomposition was applied to the 0.1-Hz data. ICA on the complete recording is an unsupervised transductive preprocessing choice; ICLabel's training band differs from the 1-40 Hz input and is a limitation.

After ICA, data and event samples were resampled to 250 Hz. Epochs extended from -200 to 800 ms relative to stimulus onset and were baseline corrected over -200 to 0 ms, yielding 251 samples per epoch. Epochs exceeding 150 microvolts peak-to-peak in any EEG channel or overlapping BAD intervals were rejected. Participants retaining fewer than 50% of their behaviourally correct target trials were excluded. All three stimulus classes were saved, together with participant, original onset, block and target RT metadata, to support the main and control tasks.

The released cohort contains 35 participants and 20,600 epochs (15,744 standard, 2,477 target and 2,379 distractor). Reloaded FIFs passed automatic checks of dimensions, finite samples/electrode positions, sampling rate, baseline, average reference, amplitude, class counts and metadata. Retained events and behavioural summaries were matched to source event tables for all relevant participants. Summary amplitude maps, Pz averages, retained-epoch spectra and representative high-amplitude-channel traces were visually inspected for all 35 participants; this does not constitute exhaustive interactive inspection of every raw channel. Residual channel noise in sub-10/OI1h and sub-13/AFF1h triggered separate candidate reprocessing and prevents describing the released data as artifact-free. Candidate results are not substituted for the versioned group release.

## 3. Phạm vi QC và quyết định

- Xét cả 42 người: 35 giữ lại, 3 loại từ trước, 4 loại vì giữ dưới 50% target.
- Với mỗi subject giữ lại đã xem: bản đồ PTP của epoch giữ lại, trung bình Pz theo lớp, phổ trung bình và tín hiệu của 5 kênh biên độ lớn nhất (9 gallery biên độ/ERP và 9 gallery phổ/tín hiệu).
- Đây là QC tóm tắt bằng mắt, không phải duyệt tương tác toàn bộ kênh raw. Vẫn còn hoạt động trán/sau đầu; không khẳng định dữ liệu sạch hoàn toàn.
- Sub-10/OI1h và sub-13/AFF1h có biên độ băng rộng tăng kéo dài ở một kênh. Hai kênh này được đánh dấu thủ công **chỉ cho candidate**; quyết định ghi trong `configs/config.yaml`.
- Các hoạt động còn lại khác (sub-07, 16, 30, 31, 37) chỉ ghi chú trong CSV, không thêm ngưỡng loại chưa được nhóm đồng ý.
- `results/preproc_log.csv` ghi phạm vi, ngày, người review và phát hiện. Số liệu, lý do loại và cohort khớp archive gốc; archive CSV và FIF không đổi.

## 4. Candidate đã sửa (sub-10, sub-13)

| Subject / kênh đánh dấu | Epoch trong v2 | Epoch candidate | PTP trung vị cũ | PTP trung vị candidate |
|---|---:|---:|---:|---:|
| sub-10 / OI1h | 269 | 591 | 134.53 uV | 38.61 uV |
| sub-13 / AFF1h | 510 | 648 | 106.39 uV | 17.63 uV |

Hai candidate được tạo từ BrainVision gốc với ICA và ICLabel thật, qua các kiểm tra hình dạng, tần số lấy mẫu, dữ liệu hữu hạn, baseline, tham chiếu trung bình, PTP, số đếm và metadata sự kiện. Đây là sửa có mục tiêu, không phải chạy lại cả 42 người.

**Không trộn candidate vào v2.** Nếu nhóm thay cả hai subject, cohort vẫn 35 người nhưng có 21.060 epoch (16.116 standard, 2.521 target, 2.423 distractor). Đây chỉ là số dự kiến, không phải số chính thức. Khi đó phải phát hành phiên bản mới, R3 chạy lại ERP/F2/P300 và mọi mô hình dùng cùng phiên bản.

## 5. Bằng chứng cho R3

- `results/v2_audit/montage_sources.json`: URL và SHA-256 của file `.bvef` từ OpenNeuro cho sub-12/sub-24; vị trí lưu khớp dưới 1e-8 m. 33 subject còn lại dùng CapTrak.
- `figures/preprocessing/v2/review/sub-13_task-oddball_matched_raw_clean_psd.{png,pdf}`: so phổ 50 epoch đầu trước và sau tiền xử lý (Welch 1 Hz). Cho thấy giảm nhiễu lưới và tần số cao, AFF1h vẫn còn nhiễu trong dải.
- `sub-13_task-oddball_excluded_ics_0.{png,pdf}`: các IC bị loại; chỉ số IC trong `raw_psd_example.json`. Xác suất ICLabel không có trong release nên không ghi.
- `sub-10_candidate_comparison.png`, `sub-13_candidate_comparison.png`: hình trước/sau của hai candidate.

## 6. Kiểm chứng và nguồn gốc

- Notebook chạy trong kernel Jupyter thật, qua toàn bộ kiểm tra 35 FIF và 42 bảng sự kiện. Ruff check/format đạt. 11 test hồi quy đạt khi tắt mạng.
- Bộ đọc giữ nguyên byte raw, giải mã sidecar Latin-1 trong bản nhìn tạm và căn metadata kênh theo tên (sub-13 có thứ tự FFT8h/FCC6h khác); không sửa raw.
- Nguồn gốc v2: commit `6fccfc2` (PR #4). Đây là tham chiếu Git đã kiểm tra, **không** chứng minh đúng revision của job tạo ZIP (ZIP không ghi lại).
- Commit code R2 và QC: `fbc41f4`. Gói review local (không phải release): `data/r2_candidate_review_20261119.zip`, SHA-256 `23eaca7486e623ddb7511ca4a356f273272c803d236d20378d0fe9c8974136f8`.

## 7. Còn lại

- Quyết định giữ v2 (đã nêu rõ hạn chế) hay phát hành v3 dùng hai candidate. Chưa có v3. Report hiện dùng v2.
