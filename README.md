# Single-trial EEG Classification: Frequent vs Target (Visual Oddball)

Mini project môn học: Neuroimaging EEG (Guy Nagels).
Dữ liệu: **Nencki-Symfonia EEG/ERP dataset** (GigaDB 10.5524/100990, OpenNeuro `ds004621`), task **3-stimulus visual oddball**, **chỉ các trial có phản hồi hành vi đúng**. Bản v2 hiện hành có **35 subject hợp lệ từ 42 người** (20.600 epoch): loại trước sub-02/14/17, rồi loại thêm sub-08/23/35/41 theo tiêu chí pipeline; danh sách nằm trong `results/preproc_log.csv`.

## Câu hỏi nghiên cứu

| ID | Câu hỏi |
|---|---|
| RQ1 | Kết quả phân loại single-trial tốt nhất cho *frequent* vs *target* là bao nhiêu? |
| RQ2 | Deep Learning có tốt hơn ML truyền thống (dựa trên evoked response) cho single-trial classification không? |
| RQ3 | Các đặc trưng mà mô hình DL học được có giải thích được không? |

## Tài liệu

1. [`docs/01_project_brief.md`](docs/01_project_brief.md): đề bài, deliverables, cách chấm điểm, câu hỏi tự luyện
2. [`docs/02_dataset.md`](docs/02_dataset.md): mô tả dữ liệu và cách tải
3. [`docs/03_analysis_protocol.md`](docs/03_analysis_protocol.md): **các quyết định phân tích đã chốt, mọi người PHẢI theo**, kèm Changelog
4. [`docs/04_roles_and_tasks.md`](docs/04_roles_and_tasks.md): phân vai, checklist, đầu ra từng vai
5. [`CONTRIBUTING.md`](CONTRIBUTING.md): quy trình Git, quy ước code, cách ghi nhận đóng góp
6. [`reports/latex/`](reports/latex/README.md): report (EN `main.tex`, VI `main_vi.tex`); chi tiết dự phòng cho hỏi đáp ở [`reports/qa_backup.md`](reports/qa_backup.md)

## Cài đặt nhanh

```bash
git clone https://github.com/tbmdemi/EEG_26_27.git
cd EEG_26_27
# Dùng môi trường Python >= 3.10 của riêng bạn (venv, conda, ...), ví dụ:
#   python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # gồm cả `pip install -e .` cho package eegproj
nbstripout --install              # tự xóa output notebook khi commit
python scripts/00_get_data.py     # tải release preproc_v2_20261118.zip, kiểm tra sha256, giải nén
```

Không cần tải raw. Chỉ dùng subject hợp lệ trong `results/preproc_log.csv`, hoặc gọi `eegproj.preprocessing.usable_subjects(root, config)`. Chi tiết ở [dataset guide](docs/02_dataset.md).

## Lệnh chạy theo vai

| Vai | Lệnh chính |
|---|---|
| Tải dữ liệu v2 | `python scripts/00_get_data.py` |
| R2, audit release | `python scripts/02_r2.py` (thêm `--process --download` để tạo candidate) |
| R3, ERP | Chạy notebook `02` đến `06` trong `notebooks/` theo thứ tự |
| R3, tổng hợp F3 | `python scripts/08_aggregate_results.py` |
| R4, classical ML | `python scripts/02_run_classical_ml.py` |
| R4, thống kê RQ2 | `python scripts/03_stats_rq2.py --metric bal_acc` |
| R4, kiểm tra bổ sung | `python scripts/10_r4_overfit_and_ablation_audit.py` |
| R5, deep learning | `python scripts/04_train_dl.py` hoặc tải kết quả có sẵn: `python scripts/04_get_dl_results.py` |
| R1, giải thích | `python scripts/05_explain_dl.py` (thêm `--task dis_std` hoặc `--task tgt_dis`) và `python scripts/06_explain_lda.py` |
| R1, kiểm tra rò rỉ và nhiễu vận động | `python scripts/09_control_tests.py` |
| R1, hình pipeline F1 | `python scripts/07_plot_pipeline.py` |

Kiểm tra code:

```bash
python -m unittest discover -s tests -v       # tất cả; từng vai: tests.test_r1_explain, test_r2, test_r3, test_r3_aggregate, test_r4_ml, test_r5_dl
python -m ruff check <đường dẫn>
python -m ruff format --check <đường dẫn>
```

Tham số phân tích chỉ lấy từ [config.yaml](configs/config.yaml); quy tắc đã chốt nằm trong [analysis protocol](docs/03_analysis_protocol.md).

## Chi tiết từng vai

### R2: Preprocessing
Release v2 là dữ liệu chính thức. `scripts/02_r2.py` mặc định chỉ audit; `--process --download` tạo candidate riêng trong `_candidate/`, không thay v2. Candidate sub-10/sub-13 chưa được duyệt. Bàn giao: [`reports/r2_qc_and_handoff.md`](reports/r2_qc_and_handoff.md). Colab preprocessing là [tài liệu lịch sử](https://colab.research.google.com/drive/1nqyGmEw7IiSgC1svfK4Oud3w8JP8NLi3?usp=sharing), không thuộc luồng phân tích hiện tại.

### R3: ERP và tổng hợp kết quả
ERP/P300/hành vi và F3 (năm mô hình) đã triển khai và kiểm chứng trên release v2. F2 đã qua kiểm tra kỹ thuật và trực quan, còn chờ PM duyệt hình cuối. Gói output review 04/12 đã được tiếp nhận và giải nén vào repo ngày 06/12/2026. [Bàn giao R3](reports/r3_review_and_handoff.md) gồm phương pháp, lệnh tái lập, kiểm chứng, ZIP/SHA256 và [mục F3](reports/r3_review_and_handoff.md#f3).

### R4: Classical ML và RQ2
`lda_tw` (bin 50 ms, shrinkage LDA, kèm `extract_lda_haufe_patterns` cho R1) và `xdawn_rg` (xDAWN rank-safe, Riemannian tangent space, balanced Logistic Regression). Căn thứ tự 127 kênh theo tên điện cực (`sub-13`, `sub-42`), dùng chung cách chia CV với R5.

```bash
python scripts/02_run_classical_ml.py                # 2 mô hình, 2 setting, 2 cửa sổ, 3 task (24 CSV)
python scripts/03_stats_rq2.py --metric bal_acc      # thống kê RQ2 và hình F4 (cần CSV của R5)
python scripts/03_stats_rq2.py --metric auc --out-csv results/rq2_wilcoxon_holm_auc.csv --fig-stem figures/F4_paired_classical_vs_dl_auc
# phân tích độ nhạy: EEG-Inception (thêm sau) thay cho DL đăng ký trước
python scripts/03_stats_rq2.py --models lda_tw xdawn_rg eeginception --out-csv results/rq2_sensitivity_eeginception.csv --fig-stem figures/F4_sensitivity_eeginception
python scripts/10_r4_overfit_and_ablation_audit.py   # kiểm tra bổ sung, ra results/diagnostics/, không đổi results/metrics/
```

Bàn giao: [`reports/r4_evaluation_review.md`](reports/r4_evaluation_review.md).

### R5: Deep Learning
EEGNet, ShallowConvNet và EEG-Inception (bổ sung) trên **đúng** phân chia CV của R4, ghi CSV theo protocol mục 7.

```bash
python scripts/04_train_dl.py                                    # mọi mạng, within + cross, full + early, task tgt_std
python scripts/04_train_dl.py --models eegnet --settings cross   # chạy từng phần
python scripts/04_train_dl.py --tasks dis_std tgt_dis            # task đối chứng
python scripts/04_train_dl.py --subjects 01 03 --settings within # chạy thử nhanh, ra results/dev/ (không dùng cho report)
```

- Tự dùng GPU nếu có (`--device cuda|cpu`). Với `eegnet` và `shallow`: CPU 4 đến 8 nhân khoảng 4 đến 9 giờ cho cả lưới chính; GPU (ví dụ Colab T4) dưới 1 giờ. Bị ngắt giữa chừng thì chạy lại đúng lệnh: phần đã xong được bỏ qua, phần dở dang chạy tiếp từ fold cuối.
- Đầu ra (gitignored): `results/metrics/<model>_*.csv`, `results/cv_cross_subject_folds.csv` (phân chia subject cố định dùng chung với R4), `results/predictions/*.csv.gz` (điểm từng trial), `results/dl_runs/*.json` (hyperparameter, số epoch, thời gian từng fold), `results/checkpoints/` (mô hình cho R1, đọc bằng `eegproj.models.dl.load_checkpoint`).
- Không cần train lại: `python scripts/04_get_dl_results.py` tải outputs đã chạy (285 MB, Google Drive) vào `results/`, kiểm tra sha256, không ghi đè file bạn tự train (trừ khi có `--force`).

Phương pháp: [`reports/methods_dl_draft.md`](reports/methods_dl_draft.md).

### R1: Explainability (RQ3)
Giải thích EEGNet bằng spatial pattern và Integrated Gradients, so với pattern LDA; kiểm tra rò rỉ và nhiễu vận động bằng `scripts/09_control_tests.py`. Nháp: [`reports/explain_dl_draft.md`](reports/explain_dl_draft.md).

## Cấu trúc

| Thư mục | Vai trò |
|---|---|
| `configs/` | Tham số dùng chung |
| `data/` | Dữ liệu cục bộ, không commit |
| `docs/` | Đề bài, dataset, protocol và phân vai |
| `notebooks/` | Khám phá dữ liệu và phân tích ERP |
| `src/eegproj/` | Code tái sử dụng: preprocessing, features, models, evaluation, explain |
| `scripts/` | Lệnh chạy pipeline theo bước, đánh số theo thứ tự |
| `results/`, `figures/`, `outputs/` | Kết quả sinh ra, không commit |
| `reports/` | Bản nháp, bàn giao và report LaTeX |
| `tests/` | Test theo từng vai |

## Output và Git

Commit code `.py` và notebook `.ipynb` (sau khi `nbstripout` loại output nhúng). Không commit dữ liệu, checkpoint, hình hay kết quả: các file sinh ra nằm trong `figures/`, `results/`, `outputs/`, `notebooks/outputs/`, `scripts/outputs/` và đã được gitignore. Ngoại lệ duy nhất là `results/preproc_log.csv`, log bàn giao dữ liệu. Chia sẻ hình và bảng kết quả qua thư mục chung của nhóm. Nhật ký đóng góp: [`reports/contribution_log.md`](reports/contribution_log.md).

## Thành viên

| Họ tên | MSSV | Vai trò chính | GitHub |
|---|---|---|---|
| Trịnh Bình Minh | 24022413 | Project Manager + Explainability (R1) | [@tbmdemi](https://github.com/tbmdemi) |
| Đỗ Hoàng Long | 24022389 | Signal Preprocessing (R2) | [@dhlong138](https://github.com/dhlong138) |
| Nguyễn Xuân Bảo | 24022266 | ERP & Visualization (R3) | [@baohoccode-web](https://github.com/baohoccode-web) |
| Trần Đức Trung | 24022477 | Classical ML (R4) | [@TrungDev2431](https://github.com/TrungDev2431) |
| Trần Bùi Hà Giang | 24022314 | Deep Learning (R5) | |
