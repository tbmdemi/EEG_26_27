# 01. Project brief

Tóm tắt từ slide "More information about the mini project" (bài giảng *Neuroimaging: EEG*, Guy Nagels).

## Nội dung

- Xử lý dữ liệu EEG
- Hiểu chức năng não qua việc ánh xạ hoạt động
- Bài toán phân loại: **hai loại kích thích** (frequent vs target)
- So sánh **ML truyền thống trên phân tích evoked response** với **Deep Learning**

## Phạm vi dữ liệu (chốt cho nhóm)

- Bộ dữ liệu Nencki-Symfonia (OpenNeuro `ds004621`), **chỉ task oddball**, **toàn bộ subject dùng được** (42 trừ các subject bị loại).
- **Chỉ giữ các trial có phản hồi hành vi đúng** (target có bấm, standard/distractor không bấm).
- Chi tiết: [`02_dataset.md`](02_dataset.md); quyết định phân tích: [`03_analysis_protocol.md`](03_analysis_protocol.md).

## Công cụ được gợi ý

- Python
- MNE-Python: https://mne.tools/stable/
- osl-ephys: https://osl-ephys.readthedocs.io/en/latest/
- osl-dynamics: https://osl-dynamics.readthedocs.io/en/latest/

## Câu hỏi nghiên cứu

- **RQ1.** Kết quả phân loại single-trial tốt nhất cho frequent vs target?
- **RQ2.** Deep Learning có tốt hơn kỹ thuật ML tiêu chuẩn cho single-trial classification?
- **RQ3.** Đặc trưng mà mô hình DL khám phá có giải thích được không?

## Deliverables

### Report (tiếng Anh)
- Mô tả **đóng góp của từng thành viên** (ví dụ vai trò: Signal Preprocessing, Feature Extraction, Machine Learning, Visualization, Documentation, Project Manager).
- Ghi **phần trăm đóng góp** của từng người; **tổng = 100%**.
- Gửi **ít nhất 1 tuần trước** buổi thuyết trình tới:
  - guy.nagels@vub.be
  - Mr Tran Quoc Sang
  - Mr Nguyen Tien Dung

Report nằm ở [`reports/latex/`](../reports/latex/README.md) (bản tiếng Anh `main.tex`, bản tiếng Việt `main_vi.tex`).

### Presentation (tiếng Anh)
- **Tối đa 10 phút.**
- Tập trung vào **phát hiện chính**: chúng là gì và giải thích chúng thế nào.
- **Tất cả thành viên phải có mặt; tất cả đều bị hỏi** (TA có thể dịch câu hỏi sang tiếng Việt).

Phân bổ thời lượng trình bày nằm trong [`04_roles_and_tasks.md`](04_roles_and_tasks.md#phân-bổ-thuyết-trình-10-phút).

## Chấm điểm

- Nhóm nhận một điểm khoa học chung làm cơ sở.
- Điểm cuối của từng người **được điều chỉnh theo đóng góp cá nhân và mức độ hiểu bài thể hiện ra**.
- Tham gia project là điều kiện để qua môn.
- Ai **không chứng minh được đóng góp thực chất** có thể trượt phần này, bất kể bài nhóm tốt đến đâu.

Hệ quả cho nhóm: mỗi người phải (1) có commit/PR mang tên mình, (2) ghi `reports/contribution_log.md` đều đặn, (3) hiểu và trả lời được câu hỏi về **toàn bộ** pipeline, không chỉ phần của mình.

## Câu hỏi mỗi người phải trả lời được (tự luyện)

1. P300 là gì, xuất hiện ở đâu/khi nào, vì sao target gây ra P300 lớn hơn standard?
2. Vì sao dùng balanced accuracy thay vì accuracy?
3. Vì sao chỉ giữ trial đúng hành vi, và vì sao loại sub-02/14/17? Việc lọc này làm nhiễu vận động mạnh hơn ra sao?
4. Vì sao chia CV theo khối thời gian / theo subject? Data leakage là gì, nhóm tránh thế nào?
5. Nhiễu vận động (motor confound) là gì và nhóm kiểm soát ra sao?
6. Vì sao DL thắng/thua ML truyền thống trong kết quả của nhóm?
7. Mô hình DL dựa vào kênh nào, thời điểm nào? Điều đó có hợp lý về sinh lý không?
8. Phần mình làm: đã quyết định gì, vì sao, nếu làm lại sẽ đổi gì?

Câu trả lời mẫu và các chi tiết đã bỏ khỏi report: [`reports/qa_backup.md`](../reports/qa_backup.md).
