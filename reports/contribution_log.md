# Contribution log

Ghi **ngay sau khi xong mỗi việc**. Đây là căn cứ để chốt % đóng góp trong report (điểm cá nhân được điều chỉnh theo đóng góp).
Mỗi dòng 1 đến 2 câu: việc đã giao nộp và trạng thái còn chờ (nếu có). Chi tiết kỹ thuật để trong PR hoặc commit, cột cuối là link tới đó.

| Ngày | Thành viên | Vai | Việc đã làm | Link PR / Issue / commit |
|---|---|---|---|---|
| 2026-11-14 | Trung | R4 Classical ML | Module chia CV dùng chung (`evaluation/splits.py`) và ghi/kiểm tra metric 13 cột (`evaluation/metrics.py`); R5 dùng lại nguyên bản. | `2f1f7f6`, `0c83883` (nhánh `Trung`) |
| 2026-11-18 | Bảo | R3 ERP | Notebook 02 đến 06: ERP và SEM, difference wave, topomap F2, ứng viên P300, bảng hành vi nhóm 39/35; kiểm tra cohort v2, 8 test. | [#5](https://github.com/tbmdemi/EEG_26_27/pull/5) |
| 2026-11-19 | Bảo | R3 ERP | Chạy lại notebook 02 đến 06 (26/26 ô đạt), nháp Results ERP và bàn giao. Quy tắc P300 và F3 còn chờ. | [#5](https://github.com/tbmdemi/EEG_26_27/pull/5) |
| 2026-11-19 | Đỗ Hoàng Long | R2 Preprocessing | Pipeline R2 dạng module, audit sự kiện và FIF, QC tóm tắt 35 subject, candidate sửa sub-10/sub-13, Methods và bảng subject/epoch, 11 test. Chưa chốt có dùng candidate không. | [#9](https://github.com/tbmdemi/EEG_26_27/pull/9), [Issue #6](https://github.com/tbmdemi/EEG_26_27/issues/6) |
| 2026-11-19 | Giang | R5 Deep Learning | EEGNet và ShallowConvNet, runner có resume, file fold cố định, sắp kênh theo tên, chia within thành 5 đoạn đều nhau, 12 test, nháp Methods DL. | [#7](https://github.com/tbmdemi/EEG_26_27/pull/7) |
| 2026-11-20 | Giang | R5 Deep Learning | Chạy đủ 8 tổ hợp DL trên 35 subject (4.6 giờ GPU), bảng kết quả và so sánh EEGNet với Shallow; EEGNet là DL tốt nhất; chia sẻ checkpoint qua Drive. | [#7](https://github.com/tbmdemi/EEG_26_27/pull/7) |
| 2026-11-20 | Đỗ Hoàng Long | R2 Preprocessing | Cập nhật hướng dẫn audit/candidate và ghép main mới; dữ liệu candidate để riêng khỏi v2. | [#9](https://github.com/tbmdemi/EEG_26_27/pull/9) |
| 2026-11-20 | Trung | R4 Classical ML | `lda_tw`, `xdawn_rg`, hàm Haufe pattern cho R1, runner căn kênh theo tên; chạy 24 tổ hợp trên 35 subject; thống kê RQ2 và hình F4; 6 test; báo cáo bàn giao và nháp Methods/Results. | [#10](https://github.com/tbmdemi/EEG_26_27/pull/10) |
| 2026-11-20 | Minh | R1 Explainability | Giải thích EEGNet: spatial pattern, độ quan trọng filter, Integrated Gradients, bảng vùng P300 và vùng vận động; hình F5a/F5b; 5 test; nháp RQ3; ghi quyết định vào changelog protocol. | [#8](https://github.com/tbmdemi/EEG_26_27/pull/8) |
| 2026-11-20 | Minh | R1 Explainability | LDA patterns (fit lại khớp đúng kết quả R4), hình F5c; hình F1 sơ đồ pipeline. | `ac98248` (nhánh `tbm`) |
| 2026-11-21 | Minh | R1 Explainability | Đối chứng nhiễu vận động: train EEGNet cho `dis_std`, `tgt_dis` (Kaggle T4), IG cho 3 task. Kết luận: P300 là nguồn chính, có thêm phần nhỏ từ chuẩn bị vận động. | `ac98248` (nhánh `tbm`) |
| 2026-11-22 | Minh | R1 PM | Ghép report LaTeX: viết phần R1 (mở đầu, phương pháp giải thích, RQ3, thảo luận, kết luận, availability), chuyển nháp R2 đến R5 vào các chương, bảng số liệu sinh từ `results/`, kiểm tra DOI tài liệu tham khảo; rút report còn 15 trang, chi tiết chuyển sang `reports/qa_backup.md` cho phần hỏi đáp. Duyệt quy tắc đo P300. Còn chờ: thông tin thành viên, % đóng góp, F3. | nhánh `tbm` |
| 2026-11-23 | Bảo | R3 Visualization | Chuẩn bị module tổng hợp/vẽ F3, CLI và unit tests giả lập; tái sử dụng evaluation R4, kiểm tra schema/cohort/fold và quy tắc subject. Chưa có CSV thật trên máy nên chưa xuất F3 chính thức hoặc sửa số liệu LaTeX. | nhánh `feat/erp-f3-aggregation`, [bàn giao](r3_review_and_handoff.md#f3) |
| 2026-11-23 | Bảo | R3 Visualization | Audit 32 CSV R4/R5 thật (3.360 dòng, 35 subject), xác minh cross folds từ metrics khớp GroupKFold hiện tại khi thiếu manifest gốc; xuất F3 PNG 300 dpi/PDF và bảng theo subject, đối chiếu hình/CSV, cập nhật caption/nhận xét LaTeX và bổ sung tests. Không huấn luyện lại hoặc sửa CSV gốc. | nhánh `feat/erp-f3-aggregation`, [bàn giao](r3_review_and_handoff.md#f3) |
| 2026-11-23 | Bảo | R3 ERP & Visualization | Hoàn thiện Methods/bảng P300 LaTeX theo quy tắc PM duyệt, tính lại median [Q1, Q3] từ CSV thật và giữ 5 target/1 distractor có cờ; kiểm tra/khôi phục F2, ERP, hành vi từ backup và chuẩn bị ZIP review kèm inventory/SHA256. Giữ nguyên output notebook trong HEAD; F2 cuối, hình QC R2 và upload Drive còn chờ người phụ trách. | nhánh `feat/erp-f3-aggregation`, [bàn giao R3](r3_review_and_handoff.md) |
| 2026-11-27 | Minh | R1 Explainability | Kiểm tra rò rỉ và nhiễu vận động không dựa vào cắt cửa sổ (`scripts/09_control_tests.py`, 35 subject): baseline và xáo nhãn ở mức ngẫu nhiên, train `dis_std` rồi test `tgt_std` đạt AUC 0.944 so với 0.984. Hoàn thiện report EN/VI: bảng kiểm tra, hình F5c, mục đóng góp, bỏ nhãn draft của F2. | nhánh `tbm` |
| 2026-12-06 | Trung | R4 Classical ML | Thêm `scripts/10_r4_overfit_and_ablation_audit.py` kiểm định rò rỉ, overfitting (`Train–Test` gap), `bp_svm`, causal tangent re-centering và ablation không gian `TP9/TP10` + `RT >= 600 ms` trên 35 subject; cập nhật `reports/r4_evaluation_review.md` mục 7. | nhánh `Trung` |
| 2026-12-06 | Minh | PM, tiếp nhận R3 | Tiếp nhận gói R3 review 04/12 (`17ec3b4`): kiểm tra SHA-256, giải nén hình F2/F3, bảng ERP/P300/hành vi, tổng hợp F3 và bằng chứng kiểm chứng vào repo; cập nhật bàn giao R3, checklist R3 và README. F2 còn chờ duyệt hình cuối. | nhánh `tbm`, [bàn giao R3](r3_review_and_handoff.md) |

## Tổng kết % đóng góp (chốt ở mốc M6)

| Thành viên | Vai trò | Đóng góp chính | % |
|---|---|---|---|
| Trịnh Bình Minh | R1 PM, Explainability | Protocol, giải thích EEGNet và LDA, task đối chứng, kiểm tra rò rỉ và nhiễu vận động, F1, F5, ghép report | 20 |
| Đỗ Hoàng Long | R2 Preprocessing | Pipeline tiền xử lý, release v2, QC, candidate sub-10/sub-13 | 20 |
| Nguyễn Xuân Bảo | R3 ERP và Visualization | ERP, F2, đo đỉnh P300, so sánh hành vi, tổng hợp F3 | 20 |
| Trần Đức Trung | R4 Classical ML | CV và metric dùng chung, `lda_tw`, `xdawn_rg`, thống kê RQ2, F4 | 20 |
| Trần Bùi Hà Giang | R5 Deep Learning | EEGNet, ShallowConvNet, runner huấn luyện, file fold cố định | 20 |
| **Tổng** | | | **100%** |

Cả nhóm xác nhận (ghi tên + ngày):
