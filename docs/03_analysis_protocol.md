# 03. Analysis protocol (bắt buộc tuân theo)

Mục đích: mọi người dùng **cùng một bộ quyết định**, để kết quả ML và DL so sánh được với nhau và report nhất quán.
Tất cả tham số số học nằm trong [`configs/config.yaml`](../configs/config.yaml). **Không hard-code tham số trong code.** Muốn đổi thì mở Issue, cả nhóm đồng ý, sửa config và ghi vào mục *Changelog* cuối file này.

Dữ liệu chính thức cho mọi phân tích: `preproc_v2_20261118.zip` (35 subject, 20.600 epoch), xem [`02_dataset.md`](02_dataset.md). Không dùng candidate sub-10/sub-13 hoặc dữ liệu từ nguồn xử lý khác cho kết quả report trước khi nhóm duyệt và phát hành phiên bản mới.

---

## 1. Tiền xử lý (Preprocessing)

| Bước | Quyết định |
|---|---|
| Phạm vi | **Toàn bộ 42 subject** trừ các subject bị loại (`dataset.exclude`, xem [`02_dataset.md`](02_dataset.md)) |
| Lọc hành vi | **Chỉ giữ trial đúng hành vi**, tính từ `*_events.tsv`: target có bấm trong 100 đến 1400 ms; standard và distractor không bấm trong cửa sổ đó (config `behaviour`). Trial sai bị bỏ trước khi epoch; RT của target lưu trong metadata |
| Đọc dữ liệu | `mne_bids.read_raw_bids` (giữ thông tin kênh/sự kiện chuẩn BIDS); annotation dựng lại từ cột `event_type`; montage riêng từng subject: ưu tiên **CapTrak `.bvct`**, fallback **BrainVision `.bvef`** khi không có `.bvct`. Với `.bvef`, dùng `mne.channels.read_custom_montage(..., coord_frame="head")` và chuẩn hóa head size mặc định của MNE; ghi nguồn trong summary |
| Kênh | 127 kênh EEG có trong file (FCz là tham chiếu online, không có trong file); bỏ kênh không phải EEG khỏi phân tích |
| Chỗ nối recording | Marker `New Segment` sau t = 0 (sub-37, sub-38): đánh dấu 0.5 s trước và sau là `BAD_ACQ_SKIP`, bỏ qua khi lọc, fit ICA và epoch |
| Lọc | Band-pass **0.1 đến 40 Hz** (FIR, zero-phase); notch **50 Hz** nếu còn nhiễu lưới |
| Kênh hỏng | Phát hiện tự động (độ lệch/biên độ bất thường) và kiểm tra mắt; **nội suy** (spherical spline), ghi danh sách vào log |
| Tham chiếu lại | **Average reference** (sau khi nội suy kênh hỏng) |
| ICA | Extended Infomax (99% phương sai), fit trên **bản sao lọc high-pass 1 Hz**, rồi áp dụng lên dữ liệu 0.1 Hz. Phân loại component bằng **ICLabel**; loại component `eye blink` và `muscle` có xác suất từ 0.8 trở lên. Ghi số component bị loại cho từng subject |
| Resample | **250 Hz** (sau lọc, trước khi lưu) |
| Epoch | **-200 đến 800 ms** quanh onset kích thích; baseline **-200 đến 0 ms** |
| Loại epoch | Peak-to-peak lớn hơn **150 µV** sau ICA, hoặc chạm vùng BAD thì loại. Báo tỉ lệ epoch giữ lại theo lớp |
| Loại subject | (a) Loại trước theo bài báo: sub-02, 14, 17 (hiểu sai nhiệm vụ). (b) Dưới **40** target đúng. (c) Giữ dưới **50%** target đúng sau khi loại epoch. Ghi lý do vào log. Hit rate dưới 80% hoặc số kích thích khác 660 chỉ **gắn cờ** (cột `flags`) để kiểm tra bằng mắt |
| Đầu ra | `data/derivatives/preproc/sub-XX_task-oddball_epo.fif` (trial đúng của cả 3 loại sự kiện; metadata `subject`, `onset_s`, `block`, `rt`) và `results/preproc_log.csv` (hành vi, kênh hỏng, IC loại, số epoch theo lớp, cờ, lý do loại) |

ICA được fit trên toàn bộ recording của từng subject (không dùng nhãn): chấp nhận được, nhưng **phải nêu rõ trong report**.

v2 được tạo bằng `scripts/01_preprocess.py`. Quy trình R2 hiện tại dùng `scripts/02_r2.py`: mặc định chỉ audit v2; chỉ tạo dữ liệu mới khi bật `--process`, ghi riêng vào `_candidate/`.

## 2. Bài toán phân loại

- **Bài toán chính:** `target (S6) = 1` vs `standard (S5) = 0`. Chỉ dùng trial đúng hành vi (mục 1).
- Mất cân bằng lớp khoảng 1:6 (thường 60 đến 81 target đúng và 480 đến 498 standard đúng mỗi người).
- **Bài toán đối chứng** (dùng cho RQ3 và kiểm tra nhiễu vận động):
  - `distractor (S7)` vs `standard (S5)`: sự kiện hiếm nhưng **không bấm nút**
  - `target (S6)` vs `distractor (S7)`: cùng hiếm, khác nhau ở chỗ **có bấm nút / là mục tiêu**

## 3. Cửa sổ thời gian và nhiễu vận động

Sau khi lọc hành vi, **mọi** trial target đều có bấm nút và **không** trial standard/distractor nào có, nên mô hình có thể học **tín hiệu vận động** thay vì P300. Vì vậy mọi mô hình chạy trên 2 cửa sổ:

| Tên | Cửa sổ | Ý nghĩa |
|---|---|---|
| `full` | 0 đến 800 ms | Kết quả chính (RQ1) |
| `early` | 0 đến 450 ms | Kết thúc trước phần lớn thời điểm bấm (RT trung bình trừ 1.5 SD, khoảng 444 ms) |

Nếu hiệu năng giảm mạnh từ `full` sang `early`, hoặc saliency tập trung ở vùng vận động sau khoảng 450 ms, cần bàn kỹ trong report.

Cửa sổ `early` chỉ **giảm**, không loại được nhiễu vận động: chuẩn bị vận động (MRCP/LRP, CNV) bắt đầu trước lúc bấm nên một phần nằm trong 0 đến 450 ms. Vì vậy kết luận về nhiễu vận động dựa thêm vào các kiểm tra không cắt cửa sổ trong `scripts/09_control_tests.py` (xem Changelog 2026-11-27).

## 4. Thiết lập đánh giá

| Thiết lập | Cách chia | Ghi chú |
|---|---|---|
| **Within-subject** | 5-fold **theo khối thời gian liên tục**: chia recording thành 5 đoạn liên tiếp có số trial gần bằng nhau (`evaluation.within.split: equal_segments`, hàm `eegproj.evaluation.folds.within_cv_metadata`), không xáo trộn trial. Block gốc theo lần nghỉ `S 10` giữ ở cột `s10_block` | Tránh trial liền kề (tương quan) rơi vào cả train và test. Không chia theo block `S 10` vì block cuối chỉ có 0 đến 4 target (Changelog 2026-11-19) |
| **Cross-subject** | **GroupKFold 5 fold theo subject** trên 35 subject dùng được (mỗi fold 7 người test, 28 người train) | Không subject nào xuất hiện ở cả train và test. Phân chia fold cố định (seed trong config) và **lưu ra `results/cv_cross_subject_folds.csv`** để mọi mô hình dùng đúng cùng một phân chia |

Quy tắc chống rò rỉ dữ liệu (data leakage):
1. Mọi bước **học từ dữ liệu** (scaler, xDAWN, CSP, PCA, chọn đặc trưng, chọn ngưỡng, early stopping, tuning) chỉ fit trên **train**.
2. Tuning hyperparameter: dùng **nested CV** hoặc tách validation từ phần train. **Không bao giờ** nhìn test fold để chọn tham số.
3. Cân bằng lớp bằng **class weight** (hoặc undersample *chỉ trong train*). Không oversample trước khi chia.
4. Cố định random seed: `seed` trong config.

## 5. Metric

- **Chính:** **balanced accuracy** và **ROC-AUC**.
- Phụ: F1 của lớp target, confusion matrix.
- **Không** báo accuracy thô làm metric chính (đoán toàn "standard" đã được khoảng 86%).
- Chance level: balanced accuracy = 0.5; AUC = 0.5. Có thể kiểm định thêm bằng permutation test cho mô hình tốt nhất.

## 6. Mô hình

### ML truyền thống (bắt buộc ít nhất 2)
| Tên mã | Mô tả |
|---|---|
| `lda_tw` | Trung bình biên độ theo cửa sổ 50 ms cho mọi kênh, rồi **shrinkage LDA** |
| `xdawn_rg` | **xDAWN covariances, tangent space, Logistic Regression** (`pyriemann`) |
| `bp_svm` (tùy chọn) | Band power (delta/theta/alpha/beta) hoặc wavelet, rồi SVM / Random Forest. Chỉ chạy như kiểm tra bổ sung (Changelog 2026-12-06) |

### Deep Learning (bắt buộc ít nhất 2)
| Tên mã | Mô tả |
|---|---|
| `eegnet` | EEGNet-8,2, viết bằng PyTorch thuần theo kiến trúc gốc (Changelog 2026-11-19) |
| `shallow` | ShallowFBCSPNet (ShallowConvNet), PyTorch thuần |
| `eeginception` (bổ sung) | EEG-Inception (Santamaria-Vazquez et al. 2020); thêm sau khi có kết quả, không dùng để chọn DL-best cho RQ2 (Changelog 2026-11-27) |
| `conformer` (tùy chọn) | EEG-Conformer, chưa làm |

Đầu vào DL: resample cả epoch về **128 Hz** rồi mới cắt cửa sổ; chuẩn hóa z-score theo kênh, thống kê tính trên phần fit của train.

Khối lượng tính toán DL với bản v2: `within` = 35 subject x 5 fold mỗi mô hình và cửa sổ; `cross` = 5 lần train trên khoảng 28 người mỗi lần. Task chính `tgt_std` chạy đủ 2 setting và 2 cửa sổ; task đối chứng cho DL chỉ chạy `eegnet` (classical chạy đủ cả 3 task).

## 7. Định dạng kết quả (bắt buộc, để ghép bảng/thống kê tự động)

Mỗi lần chạy ghi **một file** `results/metrics/<model>_<setting>_<window>_<task>.csv` với các cột:

```
subject, fold, model, family, setting, window, task, bal_acc, auc, f1_target, n_train, n_test, seed
```

- `family` là `classical` hoặc `dl`; `setting` là `within` hoặc `cross`; `window` là `full` hoặc `early`; `task` là `tgt_std`, `dis_std` hoặc `tgt_dis`.
- Với `within`, mỗi (subject, fold) là một dòng. Với `cross`, cột `subject` = subject trong test fold (tính metric **theo từng subject** trong fold đó), nên mỗi subject có đúng một dòng cho mỗi mô hình.

## 8. Thống kê cho RQ2

- Đơn vị thống kê là **subject** (một giá trị mỗi người; 35 cặp với bản v2, kiểm tra đủ kết quả theo subject):
  - `within`: trung bình metric của 5 fold trong từng subject;
  - `cross`: metric trên subject đó khi nó nằm trong test fold.
- So sánh **mô hình classical tốt nhất vs DL tốt nhất** (chọn theo trung vị balanced accuracy, cửa sổ `full`) bằng **Wilcoxon signed-rank** (two-sided), ghép cặp theo subject, riêng cho từng setting (`within`, `cross`).
- Chỉ chọn best trong các mô hình đăng ký trước (`evaluation.stats.rq2_models`: `lda_tw`, `xdawn_rg`, `eegnet`, `shallow`). `eeginception` chỉ báo như phân tích độ nhạy (`--models lda_tw xdawn_rg eeginception`, ra `results/rq2_sensitivity_eeginception*.csv`).
- Không dùng (subject, fold) làm đơn vị: các fold cùng một người không độc lập.
- Nhiều phép so sánh thì hiệu chỉnh **Holm**.
- Báo kèm: trung vị chênh lệch và effect size (rank-biserial).

## 9. Giải thích mô hình (RQ3)

1. **ERP tham chiếu:** grand-average ERP trên toàn bộ subject dùng được (Pz, CPz, Cz), difference wave target trừ standard và topomap 250 đến 600 ms. Đo latency đỉnh P300 thực tế trước khi chốt cửa sổ diễn giải (P3b ở task này có thể muộn, khoảng 400 đến 600 ms, vì 3 ký tự rất giống nhau).
2. **EEGNet:** vẽ pattern của spatial filter (depthwise conv) thành topomap; so với topomap P300.
3. **Saliency:** Integrated Gradients, ra bản đồ kênh theo thời gian, trung bình trên trial target đoán đúng.
4. **Classical:** patterns của LDA (Haufe et al. 2014, chuyển weights thành patterns) để so sánh công bằng với DL.
5. Kết luận dựa trên: đặc trưng nằm ở P300 (đỉnh-trung tâm, khoảng 300 đến 600 ms) hay vận động (C3/vùng trung tâm trái, sau khoảng 450 ms)?

Chi tiết triển khai mục 9.2 đến 9.5 (pattern Haufe, IG, vùng và khoảng thời gian) nằm trong Changelog 2026-11-20 và 2026-11-21.

**Hình ERP (R3):** các giá trị hiển thị nằm trong mục `erp` của config. Topomap gồm trung bình thời gian 250 đến 600 ms và các lát cắt minh họa tại 300/400/500/600 ms. Ghép dữ liệu theo **tên điện cực** trước khi trung bình qua subject (sub-13 và sub-42 có thứ tự kênh khác); dùng vị trí điện cực trung bình trong hệ tọa độ đầu để vẽ hình nhóm và ghi rõ trong caption. Khoảng vẽ topomap không phải cửa sổ đo đỉnh P300 theo subject.

**Đo đỉnh P300 (đã duyệt 2026-11-22):** lấy cực đại có dấu tại Pz trong 300 đến 600 ms, riêng target và distractor (tham số `erp.p300`; CPz và Cz là bổ sung, không gộp với Pz). Báo median [Q1, Q3] qua subject, giữ cả ứng viên có cờ (biên cửa sổ 20 ms, giá trị không dương, trùng giá trị, không qua kiểm tra cực đại cục bộ) và nêu số ca có cờ. Đây là phép đo mô tả: không tự loại thêm subject và không khẳng định từng cực đại là P300. Output giữ tên `candidate`. Chi tiết ở [bàn giao R3, mục P300](../reports/r3_review_and_handoff.md#p300).

## 10. Hình bắt buộc cho report

| # | Hình | Người phụ trách |
|---|---|---|
| F1 | Sơ đồ pipeline | PM (R1) |
| F2 | ERP target/standard/distractor tại Pz và topomap | Visualization (R3) |
| F3 | Boxplot balanced accuracy theo mô hình, setting và window (5 mô hình, task `tgt_std`) | Visualization (R3) |
| F4 | Paired plot classical-best vs DL-best theo subject (within: trung bình fold trong mỗi người; cross: điểm test của người đó), nhất quán với mục 8 | Classical ML (R4) và DL (R5) |
| F5 | F5a: topomap spatial pattern EEGNet; F5b: saliency (IG) theo kênh và thời gian; F5c: pattern LDA (mục 9.4). Hình của task đối chứng có hậu tố `_dis_std`, `_tgt_dis` | Explainability (R1) |

Quy ước hình: lưu `figures/F<số>_<mô-tả>.png` (300 dpi) và `.pdf`; font từ 10 pt trở lên; có đơn vị trục.

---

## Changelog

Mới nhất ở trên. Trạng thái "chờ review" là trạng thái lúc ghi; các thay đổi này đã được áp dụng cho kết quả trong report.

| Ngày | Thay đổi | Lý do | Người đề xuất |
|---|---|---|---|
| 2026-12-06 | **R4 - Kiểm tra bổ sung sau kết quả chính** (`scripts/10_r4_overfit_and_ablation_audit.py`, output `results/diagnostics/`). (1) Bỏ kênh theo vùng: chỉ giữ 35 kênh đỉnh-chẩm, tham chiếu lại về trung bình TP9/TP10, và chỉ giữ target có RT từ 600 ms; ngược lại chỉ dùng 25 kênh cảm giác-vận động. (2) Overfitting: so balanced accuracy train và test; thử regularization mạnh hơn (`lda_tw` bin 100 ms, `xdawn_rg` 2 filter và C = 0.1, C chọn bằng CV lồng 3 fold) và re-centring nhân quả cho `xdawn_rg` cross-subject. (3) `bp_svm` (Welch log power 4 dải, SVM hoặc random forest). Không đổi config, CV, metric hay mô hình chính; `results/metrics/` giữ nguyên | Trả lời câu hỏi overfitting và nhiễu vận động bằng kiểm tra không phụ thuộc cửa sổ thời gian. Các thiết lập chọn sau khi biết kết quả nên chỉ là bổ sung | R4 (Trung) |
| 2026-11-27 | **RQ2 chỉ chọn best trong mô hình đăng ký trước** (`evaluation.stats.rq2_models` trong config, `scripts/03_stats_rq2.py --models`). `eeginception` không được xét làm DL-best; so sánh `eeginception` với `xdawn_rg` là phân tích độ nhạy. F3 và bảng RQ1 thêm `eeginception` (đánh dấu bổ sung). RQ3 vẫn giải thích EEGNet | EEG-Inception thêm sau khi đã có kết quả và chỉ hơn EEGNet khoảng 0.01 bal_acc, không có ý nghĩa sau Holm; chọn nó làm DL-best sẽ là lựa chọn mô hình sau khi xem kết quả và làm RQ2 lệch với RQ3 | PM (Minh) |
| 2026-11-27 | **Thêm mô hình DL `eeginception`** (EEG-Inception, Santamaria-Vazquez et al. 2020) viết bằng PyTorch thuần trong `src/eegproj/models/dl.py`, theo code Keras gốc của tác giả: 3 nhánh temporal 0.5/0.25/0.125 s, depthwise spatial x2 với max-norm 1, dropout 0.25, ELU; với 8 kênh và 128 mẫu có đúng 14926 tham số như bài báo. Tham số ở `models.dl.eeginception`. Huấn luyện giống EEGNet/Shallow (Adam 1e-3, batch 64, cross-entropy có trọng số lớp, early stopping, cùng fold), task `tgt_std`, cả 2 setting và 2 cửa sổ | Thêm một mạng thiết kế riêng cho ERP để so sánh với EEGNet; không đổi tham số của các mô hình khác | PM (Minh) |
| 2026-11-27 | **R1 - Kiểm tra rò rỉ và nhiễu vận động** (`scripts/09_control_tests.py`, `lda_tw` within, 5 đoạn liên tiếp chia trên mọi trial cả 3 lớp để chấm được distractor trên cùng fold test). (1) Rò rỉ: cửa sổ baseline -200 đến 0 ms; train với nhãn xáo trộn. (2) Chuyển task: train `dis_std` (không lớp nào bấm nút) rồi test `tgt_std`. (3) Target RT nhanh/chậm (chia tại trung vị RT từng người). (4) Kênh đối xứng: trung bình cặp kênh trái/phải (bỏ phần lệch bên, tức LRP) và hiệu trái trừ phải. Sửa tiêu đề mục 3: cửa sổ `early` không loại hẳn nhiễu vận động. Không đổi config, CV hay metric của các mô hình chính | Phản biện của giám khảo: cửa sổ `early` không loại được MRCP/CNV, cần soát rò rỉ và overfitting | R1 (Minh) |
| 2026-11-22 | Duyệt quy tắc mô tả đỉnh P300 tại Pz: median [IQR] cho target và distractor; giữ và báo số ứng viên có cờ; không gán danh tính P300 cho mọi cực đại | Chốt cách báo cáo các ứng viên P300 mà không loại người hoặc diễn giải quá mức | PM |
| 2026-11-21 | **R1 - Explainability (mục 9.4, 9.5, bài toán đối chứng mục 2).** (1) Mục 9.4: pattern LDA (Haufe 2014) tính cho `lda_tw` fit lại trên đúng 5 fold cross-subject, trên đặc trưng bin 50 ms, lấy trung bình qua fold (fit lại khớp đúng bal_acc/AUC của R4); hình F5c. (2) Bài toán đối chứng `dis_std`, `tgt_dis`: chỉ train `eegnet` (DL tốt nhất), cùng code R5, fold và hyperparameter, chạy trên Kaggle T4; giải thích bằng IG như task chính, trên trial lớp dương đoán đúng. (3) Mục 9.5: dùng enrichment vùng vận động của `dis_std` (không lớp nào bấm nút) làm mức nền khi đánh giá nhiễu vận động. Hình và file của task đối chứng có hậu tố `_<task>` | Hoàn thành mục 9 và trả lời câu hỏi nhiễu vận động; không đổi tham số config, CV hay metric | R1 (Minh), chờ nhóm review |
| 2026-11-20 | **R1 - Explainability (mục 9.2, 9.3, 9.5).** (1) Mục 9.2: vẽ **pattern** của spatial filter EEGNet (Haufe 2014, tính từ hiệp phương sai đầu ra của temporal filter tương ứng, đổi về đơn vị uV) thay cho trọng số thô; trọng số vẫn lưu trong `results/explain/*_patterns.csv`. Dấu của pattern được lật cho cùng chiều với bản đồ target trừ standard trong khoảng 250-600 ms. Mức quan trọng của filter = AUC test giảm bao nhiêu khi thay đầu ra filter bằng giá trị trung bình lúc train. (2) Mục 9.3: Integrated Gradients của logit(target) trừ logit(standard), baseline = trung bình train của từng kênh, 64 bước, trên các trial target đoán đúng ở fold test (cross: mô hình của fold có subject đó trong tập test; within: 5 mô hình của chính subject). Hình dùng trị tuyệt đối của IG; IG có dấu lưu trong file `.npz`. (3) Mục 9.5: vùng P300 = Pz, CPz, POz, CP1, CP2, P1, P2; vùng vận động trái = C3, C1, C5, FC3, CP3; các khoảng thời gian 0-250, 250-450, 450-600, 600-800 ms; so sánh bằng Wilcoxon theo subject (chỉ mô tả, chưa hiệu chỉnh). Các giá trị này là hằng số trong `src/eegproj/explain/dl.py`, **không** thêm vào config. (4) Hình F5 tách thành `F5a_eegnet_spatial_patterns` và `F5b_eegnet_saliency_{cross,within}` | (1) Trọng số filter không đọc được như bản đồ da đầu, còn pattern thì đọc được (Haufe 2014). (2) Giải thích đúng mô hình và đúng trial đã dùng để báo cáo kết quả; IG có dấu của các kênh cạnh nhau hay ngược dấu nên khó đọc. (3) Người tham gia bấm nút bằng tay phải (docs/02_dataset.md) nên vùng vận động nằm bên trái; 450 ms là cuối cửa sổ `early` (mục 3). (4) Gộp vào một hình thì quá nhiều panel | R1, chờ nhóm review |
| 2026-11-19 | **Within-subject CV: 5 đoạn liên tiếp đều nhau** (`evaluation.within.split: equal_segments`) thay cho 5 block giữa các lần nghỉ `S 10`. Trial vẫn theo thứ tự ghi, không xáo trộn; mỗi đoạn có số trial gần bằng nhau. Block gốc giữ ở cột `s10_block`. Dùng `eegproj.evaluation.folds.within_cv_metadata` trước `iter_within_folds` | Các block `S 10` lệch nhau nhiều: block cuối ở mọi subject chỉ có khoảng 40 đến 50 trial và 0 đến 4 target (sub-13: 0 target nên fold không xác định, code dừng; sub-07/10/11: 1 target nên balanced accuracy của fold gần như ngẫu nhiên). Mục 4 cho phép "5 đoạn liên tiếp"; với cách chia mới, cả 35 subject và 3 task đều có đủ 2 lớp ở mọi fold. **R4 cần dùng cùng cách chia** để RQ2 ghép cặp đúng | R5, chờ nhóm review |
| 2026-11-19 | **R5 - Deep Learning.** (1) Thêm hyperparameter DL vào `models.dl` (kernel/pooling tính theo giây, `min_delta`); giá trị cũ giữ nguyên. (2) Validation cho early stopping: `within` = 20% trial cuối của mỗi block train; `cross` = 20% subject train (seed + fold). (3) EEGNet/ShallowConvNet viết bằng PyTorch thuần theo đúng kiến trúc gốc thay vì import braindecode `EEGNetv4`. (4) Resample cả epoch 250 sang 128 Hz rồi mới cắt cửa sổ. (5) Ghi `results/cv_cross_subject_folds.csv` từ `iter_cross_folds` của R4 và mọi lần chạy sau đọc lại file này. (6) Cột `seed` = seed config; mô hình fold k khởi tạo bằng seed + k | (2) Validation tách theo thời gian/subject giống cấu trúc test, tránh trial liền kề ở cả fit và validation; trên sub-01 cho kết quả tương đương chia ngẫu nhiên phân tầng (0.723 vs 0.734 bal. acc.). (3) Kiểm soát được tên lớp và đọc trọng số cho explainability, không phụ thuộc phiên bản braindecode. (4) Tránh hiệu ứng biên khi resample. (5) Mục 4 yêu cầu lưu fold | R5, chờ nhóm review |
| 2026-11-18 | Review sau `b97a0684`: ghi đúng cohort hiện hành 35/42; làm rõ F4 dùng đơn vị subject theo mục 8; bổ sung kiểm tra cohort và metadata v2 trong code R3 | Sửa kiểm tra đầu vào và mô tả; giữ nguyên mọi tham số config, CV/metric và trạng thái P300/QC | R3 |
| 2026-11-18 | Bổ sung số tham chiếu hành vi từ Table 5 vào `erp.behaviour_reference`; bảng R3 tách nhóm trước loại EEG và nhóm ERP, dùng mean và sample SD qua subject, số đếm hành vi trước loại epoch | Đối chiếu mô tả đúng cỡ mẫu/đơn vị; không đổi quy tắc lọc hành vi, tiền xử lý hay phân loại | R3, commit `b97a0684` |
| 2026-11-18 | Chuẩn bị đề xuất thăm dò `erp.p300`: ứng viên cực đại có dấu trong 300 đến 600 ms, Pz chính, CPz/Cz bổ sung, target/distractor riêng; cờ biên 20 ms và kiểm tra cực đại. Được duyệt ngày 2026-11-22 | Bước tiếp theo sau ERP/topomap, tạo bảng để xem xét phương pháp và các trường hợp có cờ | R3, commit `b97a0684` |
| 2026-11-18 | Cấu hình hóa phần hiển thị ERP ở mục 9 và 10 (`erp` trong config): Pz/CPz/Cz, topomap 250 đến 600 ms, lát cắt 300/400/500/600 ms, PNG 300 dpi. Ghi rõ ghép theo tên điện cực và hình nhóm dùng vị trí điện cực trung bình | Triển khai hình F2; không thay đổi tiền xử lý, mô hình hay cửa sổ đo đỉnh P300 | R3, commit `b97a0684` |
| 2026-11-17 | **Pipeline v2.** (1) Dùng **toàn bộ 42 subject**, loại trước sub-02/14/17 theo bài báo, gắn cờ sub-13/23/24/37/38. (2) **Chỉ giữ trial đúng hành vi** (cửa sổ phản hồi 100 đến 1400 ms), lưu `rt` vào metadata. (3) Loại subject nếu dưới 40 target đúng; hit rate dưới 80% chỉ gắn cờ. (4) Đánh dấu BAD quanh chỗ nối recording. (5) Cross-subject: GroupKFold 5 fold theo subject, lưu phân chia fold. (6) Thống kê RQ2 theo **subject** thay vì (subject, fold). Dữ liệu v1 (sub-01 đến 05, mọi trial) không dùng nữa | 2 subject không đủ để trả lời RQ1/RQ2; đề bài yêu cầu chỉ dùng trial phản hồi đúng; 3 subject hiểu sai nhiệm vụ làm nhiễu nhãn | PM |
| 2026-11-17 | Chỉ dùng **sub-01, sub-03**; cross-subject 2 fold; Wilcoxon theo (subject, fold) | Thu hẹp phạm vi; Wilcoxon theo subject vô nghĩa với n nhỏ | PM, **đã thay bằng dòng Pipeline v2 ở trên** |
