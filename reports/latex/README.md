# Báo cáo môn học (LaTeX)

Report môn Neuroimaging: EEG, hai bản có cùng số liệu:

- `main.tex`: bản tiếng Anh, bản nộp chính thức.
- `main_vi.tex`: bản tiếng Việt, dịch từ bản tiếng Anh; chương nằm trong `vi/`.

Hai bản dùng chung `preamble.tex` (gói, macro, cách chèn hình) và `references.bib`. Sửa nội dung ở một bản thì sửa cả bản kia.

## Compile

Cần XeLaTeX (dùng `fontspec` để hiện tên tiếng Việt và µV), không dùng pdfLaTeX. Chạy trong thư mục `reports/latex/`:

- `tectonic main.tex` và `tectonic main_vi.tex`, hoặc `latexmk main.tex` (`latexmkrc` đã chọn XeLaTeX).
- Overleaf: tải cả folder lên, Menu > Compiler chọn XeLaTeX. Chép các hình cần dùng vào `figures/` của project rồi sửa `\figdir` trong `preamble.tex` thành `figures`.

`main.pdf` bị gitignore; `main_vi.pdf` được commit để xem nhanh.

## Hình

Hình lấy từ `figures/` của repo qua `\figdir` (`../../figures`), dùng bản `.pdf`. Hình chưa có sẽ hiện khung `Missing figure`, là khung giữ chỗ, không có nghĩa là report đã đủ hình. Hình và bảng là output nên không commit; lấy bằng cách chạy lại script của từng vai (xem README gốc) hoặc từ thư mục chung.

| Hình | Nguồn |
|---|---|
| F1 `F1_pipeline.pdf` | R1, `scripts/07_plot_pipeline.py` |
| F2 `F2_erp_topomap.pdf` | R3, notebook ERP; gói review 04/12 đã giải nén vào `figures/` ([bàn giao R3](../r3_review_and_handoff.md)) |
| F3 `F3_balanced_accuracy.pdf` | R3, `scripts/08_aggregate_results.py` |
| F4 `F4_paired_classical_vs_dl.pdf` | R4, `scripts/03_stats_rq2.py` |
| F5a/b/c `F5*_*.pdf` | R1, `scripts/05_explain_dl.py`, `scripts/06_explain_lda.py` |

## Cấu trúc

| File (bản VI cùng tên trong `vi/`) | Nội dung | Phụ trách |
|---|---|---|
| `frontmatter/titlepage.tex` | Trang bìa, thành viên | R1 |
| `frontmatter/abstract.tex` | Tóm tắt, từ khoá | R1 |
| `chapters/01_introduction.tex` | Bối cảnh, RQ | R1 |
| `chapters/02_data.tex` | Dữ liệu, loại subject, hành vi | R2, R3 |
| `chapters/03_methods.tex` | Tiền xử lý, ERP, mô hình, đánh giá, giải thích, kiểm tra nhiễu vận động | Cả nhóm |
| `chapters/04_results.tex` | ERP, RQ1, RQ2, RQ3 | Cả nhóm |
| `chapters/05_discussion.tex` | Thảo luận, hạn chế | R1 và cả nhóm |
| `chapters/06_conclusion.tex` | Trả lời RQ1 đến RQ3 | R1 |
| `chapters/07_contributions.tex` | Vai trò và % đóng góp (tổng 100%) | R1 |
| `chapters/08_availability.tex` | Code, dữ liệu, tag `report-final` | R1 |
| `references.bib` | Tài liệu tham khảo | Cả nhóm |

## Còn lại trước khi nộp

- PM duyệt hình F2 cuối.
- Tạo tag ở commit nộp bài: `git tag report-final && git push origin report-final`.

## Quy ước khi sửa

- Số liệu lấy từ `results/` (`metrics/`, `rq2_wilcoxon_holm*.csv`, `explain/`, `erp/`, `diagnostics/`) và các file nháp trong `reports/`, không gõ từ trí nhớ. Chạy lại phân tích thì cập nhật lại bảng.
- Report giữ ngắn (class `article`, hiện khoảng 20 trang tính cả hình), văn phong đơn giản, dễ đọc: câu ngắn, các bước và kiểm tra viết thành danh sách, không tô màu. Chi tiết đã bỏ ra và câu trả lời cho phần hỏi đáp nằm ở `reports/qa_backup.md`.
- Trích dẫn bằng `\citep{key}` hoặc `\citet{key}`; bibtex chỉ in tài liệu được trích.
- Tên file và tên mô hình có dấu gạch dưới dùng `\code{...}`; đường dẫn dùng `\src{...}`.
