# Báo cáo trạng thái dự án EEG single-trial

**Mốc cập nhật:** 2026-11-26  
**Phạm vi:** tiến độ R1-R5, kết quả đã sinh từ release v2 và các việc còn chờ review hoặc quyết định.

> Đây là lời trình bày tiến độ, chưa phải kết luận cuối cùng. Số liệu hiện tại dùng `preproc_v2_20261118.zip` và cohort (*nhóm người được đưa vào phân tích*) gồm 35 subject (*người tham gia*). Nếu nhóm đổi phiên bản dữ liệu, các đầu ra liên quan phải được chạy lại trước khi chốt báo cáo.
>
> Số liệu phân loại là median [Q1, Q3] trên 35 subject, trừ khi ghi khác: median là trung vị, Q1 và Q3 là tứ phân vị thứ nhất và thứ ba. `full` là cửa sổ EEG 0-800 ms sau kích thích; `early` là cửa sổ 0-450 ms.

---

## Slide 1. Trạng thái dự án tại ngày 26-11-2026

**Lời trình bày**

Kính thưa thầy/cô, hôm nay nhóm em xin báo cáo tiến độ dự án phân loại EEG (*điện não đồ*) single-trial (*phân loại từng lượt EEG riêng, không lấy trung bình nhiều lượt trước khi dự đoán*) trong tác vụ visual oddball (*thí nghiệm thị giác có standard thường xuyên không cần phản hồi, xen kẽ target hiếm cần phản hồi và distractor hiếm không cần phản hồi*). Nhóm đang sử dụng dataset Nencki-Symfonia (*bộ dữ liệu EEG*), release tiền xử lý v2 (*phiên bản dữ liệu đã xử lý và phát hành*) với 35 trên 42 subject và 20.600 epoch (*đoạn EEG cắt quanh một lần kích thích*) đúng hành vi sau QC (*kiểm tra chất lượng dữ liệu*). Các nhánh tiền xử lý, ERP (*đáp ứng EEG gắn với một sự kiện*), machine learning (*ML, phương pháp máy học truyền thống*), deep learning (*DL, mô hình học nhiều lớp*) và explainability (*phân tích để hiểu mô hình dựa vào tín hiệu nào*) đều đã có đầu ra. Tuy nhiên, một số hình vẫn chờ nhóm review (*rà soát*), quyết định về candidate dữ liệu (*phiên bản/kết quả đề xuất đang được xem xét*) chưa được đưa ra và báo cáo chưa được chốt, nên hôm nay nhóm em chỉ trình bày trạng thái và kết quả hiện có.

![Sơ đồ pipeline hiện tại](figures/F1_pipeline.png)

---

## Slide 2. Tiến độ theo vai trò

**Lời trình bày**

Về tiến độ từng vai, R2 là vai tiền xử lý dữ liệu, đã phát hành release v2 và hoàn thành rà soát summary QC cho 35 subject. R3 phụ trách ERP và trực quan hóa, đã tạo F2 (*nhóm hình ERP*) và F3 (*hình balanced accuracy*). R4 phụ trách classical ML, đã chạy hai mô hình bắt buộc và thống kê RQ2 (*câu hỏi nghiên cứu thứ hai*). R5 phụ trách deep learning, đã chạy EEGNet và ShallowConvNet cho task chính; EEGNet cũng đã được chạy cho hai task đối chứng (*bài toán phụ dùng để kiểm tra một khả năng khác*). R1 phụ trách quản lý dự án và explainability, đã ghép nội dung report thành bản LaTeX (*hệ thống định dạng tài liệu*) khoảng 15 trang. Phần đang mở chủ yếu là rà soát hình, chốt dữ liệu có dùng candidate hay không, và hoàn tất thông tin nhóm cùng tỷ lệ đóng góp.

| Vai trò | Đã làm đến hiện tại | Còn mở |
|---|---|---|
| R1 Explainability (*giải thích mô hình*) / PM (*quản lý dự án*) | Spatial patterns (*bản đồ kênh EEG liên quan đến đặc trưng mô hình học*), Integrated Gradients (*ước lượng phần tín hiệu đóng góp vào dự đoán*), LDA patterns (*bản đồ tín hiệu liên quan đến đầu ra LDA, một bộ phân loại tuyến tính*); task đối chứng (*bài toán phụ để kiểm tra giải thích khác*); ghép report | Review F1/F5 (*mã hình: F1 pipeline, F2 ERP, F3 balanced accuracy, F4 so sánh mô hình, F5 giải thích*); thông tin nhóm và tỷ lệ đóng góp |
| R2 Preprocessing (*tiền xử lý*) | Phát hành v2; rà soát summary QC cho 35 subject; tạo candidate riêng sub-10/sub-13 | Chưa quyết định có thay release v2 hay không |
| R3 ERP / Visualization (*trực quan hóa*) | Notebook (*tài liệu kết hợp mã và kết quả chạy*) 02-06, kết quả F2/F3, P300 (*một thành phần ERP thường xuất hiện vài trăm mili giây sau kích thích*) candidates, bảng hành vi; 38 test tổng và 11 test R3 đạt theo handoff (*tài liệu bàn giao*) | Review hình; xác nhận evidence PSD (*mật độ phổ công suất*) với R2 |
| R4 Classical ML (*máy học truyền thống*) | `lda_tw`, `xdawn_rg`, 24 tổ hợp; thống kê RQ2 (*câu hỏi nghiên cứu thứ hai*) và F4 | `bp_svm` (*mô hình support vector machine, một bộ phân loại, dùng đặc trưng công suất dải tần*) là tùy chọn, chưa triển khai |
| R5 Deep Learning (*học sâu*) | EEGNet (*mạng tích chập nhỏ gọn cho EEG*) và ShallowConvNet (*mạng tích chập EEG dùng phép biến đổi tín hiệu*) cho task chính; EEGNet cho hai task đối chứng | ShallowConvNet chưa chạy task đối chứng |

![Pipeline và các nhánh phân tích](figures/F1_pipeline.png)

---

## Slide 3. Dữ liệu đang dùng và tình trạng QC

**Lời trình bày**

Về cohort, ban đầu có 42 người. Ba người bị loại trước do hiểu sai yêu cầu phản hồi; thêm bốn người bị loại theo tiêu chí giữ target sau tiền xử lý. Vì vậy, release v2 hiện có 35 subject. Trong cohort này có 20.600 epoch: 15.744 standard, 2.477 target và 2.379 distractor. Trước khi loại epoch nhiễu có 22.751 trial đúng hành vi; khoảng 90,5% còn lại sau bước QC. Nhóm đã rà soát summary QC cho các subject được giữ, nhưng phạm vi này không đồng nghĩa với việc mọi kênh và mọi đoạn raw (*tín hiệu ghi ban đầu, chưa xử lý*) đều đã được kiểm tra tương tác.

- Loại trước: sub-02, sub-14, sub-17.
- Loại theo tiêu chí pipeline: sub-08, sub-23, sub-35, sub-41.
- Hit rate (*tỷ lệ target được phản hồi đúng*) trung bình trong nhóm ERP: **94,39%**.
- RT (*reaction time, thời gian phản ứng*) target trung bình: **543,79 ms**, SD (*độ lệch chuẩn, mức phân tán quanh trung bình*) **61,33 ms**.

![Sơ đồ dữ liệu qua pipeline](figures/F1_pipeline.png)

**Nguồn:** [results/preproc_log.csv](results/preproc_log.csv), [reports/r2_qc_and_handoff.md](reports/r2_qc_and_handoff.md), [reports/r3_review_and_handoff.md](reports/r3_review_and_handoff.md).

---

## Slide 4. Quy trình xử lý đã chạy trên release v2

**Lời trình bày**

Ở bước tiền xử lý, nhóm dùng 127 kênh EEG, lọc 0,1 đến 40 Hz, average reference (*tham chiếu lại tín hiệu bằng trung bình các kênh*), ICA Extended Infomax (*phân tích thành phần độc lập để tách nguồn nhiễu*) và ICLabel (*công cụ gán nhãn các thành phần ICA, chẳng hạn nhiễu mắt hoặc cơ*). Epoch kéo dài từ 200 ms trước đến 800 ms sau kích thích, baseline (*khoảng tham chiếu trước kích thích*) lấy từ -200 đến 0 ms, sampling rate (*số mẫu ghi mỗi giây*) 250 Hz (*250 mẫu mỗi giây*). Nhóm chỉ giữ trial đúng hành vi. Đánh giá within-subject (*huấn luyện và kiểm tra trên các đoạn khác nhau của cùng một người*) chia dữ liệu thành năm đoạn liên tục theo thời gian; đánh giá cross-subject (*kiểm tra trên người không có trong tập huấn luyện*) dùng GroupKFold (*cách chia fold theo nhóm subject*) năm fold, tức năm lượt chia train/test, để subject test không xuất hiện trong train. Các bước học từ dữ liệu chỉ được fit (*học và tính tham số mô hình*) trên phần train.

- Epoch có peak-to-peak (*độ chênh giữa biên độ cao nhất và thấp nhất*) trên **150 uV** (*microvolt, đơn vị đo điện thế*) hoặc chạm vùng BAD (*đoạn dữ liệu bị đánh dấu lỗi*) bị loại.
- Target cần phản hồi trong **100-1.400 ms** (*millisecond, một phần nghìn giây*); standard và distractor không phản hồi trong cửa sổ đó.
- Các phân fold được R4 và R5 dùng chung.
- Kết quả đang báo cáo vẫn giữ nguyên release v2, chưa thay bằng candidate.

![Sơ đồ tiền xử lý và đánh giá](figures/F1_pipeline.png)

---

## Slide 5. R3: ERP và P300 candidates

**Lời trình bày**

Về ERP, nhóm đã chạy lại notebook 02 đến 06, tạo grand-average (*trung bình ERP qua các lượt trong từng người rồi qua các subject*), difference wave (*sóng sai khác giữa hai điều kiện; ở đây target trừ standard*), topomap F2 (*bản đồ màu theo vị trí điện cực trên da đầu*) và bảng hành vi trên 35 subject. Handoff (*tài liệu bàn giao*) ghi nhận 26 trên 26 ô notebook chạy đạt và các phép tính ERP cùng topomap đã được đối chiếu độc lập. Tại Pz (*điện cực đường giữa phía sau-đỉnh đầu*), grand-average target đạt đỉnh 9,46 uV (*microvolt, đơn vị đo điện thế*) ở 484 ms, SEM (*sai số chuẩn của trung bình*) 0,50 uV. Chênh lệch target-standard tại 500 ms là 8,61 uV, SEM 0,48 uV. Các giá trị theo subject hiện được báo là candidate (*ứng viên cần xem xét*) trong cửa sổ cố định, không xác nhận mọi cực đại đều là P300.

- Target Pz: median **10,34 uV**, latency (*thời gian từ kích thích đến đỉnh*) **484 ms** [448, 562].
- Distractor Pz: median **7,91 uV**, latency **504 ms** [440, 540].
- Có **5 target** và **1 distractor** candidate Pz cần review do có cờ.
- Hình F2 đã tạo, hiện còn chờ nhóm review trực quan.
- R3 handoff nêu ảnh PSD (*mật độ phổ công suất, biểu diễn năng lượng tín hiệu theo tần số*) raw/trước-sau chưa có trong checkout (*bản mã nguồn đang được xem xét*); nhóm cần xác nhận evidence (*tài liệu xác nhận*) với R2 trước khi đưa vào nội dung QC.

![ERP grand average tại Pz](figures/F2_erp_grand_average.png)

![Difference wave target-standard](figures/F2_difference_wave.png)

![Topomap ERP](figures/F2_erp_topomap.png)

![Các P300 candidates cần review](figures/F2_p300_candidate_review.png)

---

## Slide 6. R4/R5: mô hình và kết quả đang có

**Lời trình bày**

Ở phần phân loại, R4 đã chạy `lda_tw` (*LDA, bộ phân loại tuyến tính, dùng trung bình tín hiệu theo cửa sổ 50 ms làm đặc trưng*) và `xdawn_rg` (*xDAWN tăng cường đáp ứng EEG, sau đó dùng covariance, tức quan hệ biến động giữa kênh, và tangent space, tức biểu diễn covariance thành đặc trưng số, rồi hồi quy logistic*). R5 đã chạy EEGNet (*mạng tích chập nhỏ gọn cho EEG*) và ShallowConvNet (*mạng tích chập EEG dùng phép biến đổi tín hiệu để học đặc trưng*) cho task target-standard. F3 được tổng hợp từ 16 file metric (*chỉ số đánh giá mô hình*) task chính, gồm 560 subject-score rows (*mỗi dòng chứa điểm của một subject*) và 48 summary rows (*dòng tổng hợp nhiều subject*). Bảng này thể hiện các median hiện cao nhất theo setting (*cách chia đánh giá*) và cửa sổ thời gian. Nhóm chưa xem các con số này là kết luận cuối trước khi hoàn tất review bảng, hình và trạng thái dữ liệu.

**Balanced accuracy (*điểm trung bình độ nhận diện đúng của từng lớp*) hiện tại, median [Q1, Q3]**

| Setting | Window | Kết quả hiện cao nhất trong các mô hình đã chạy |
|---|---|---|
| Within | Full | `xdawn_rg` **0,949** [0,893, 0,966]; EEGNet 0,941 [0,898, 0,965] |
| Within | Early | EEGNet **0,875** [0,777, 0,923]; `xdawn_rg` 0,873 [0,809, 0,927] |
| Cross | Full | EEGNet **0,924** [0,866, 0,948]; ShallowConvNet 0,905 [0,871, 0,942] |
| Cross | Early | EEGNet **0,830** [0,780, 0,876]; `xdawn_rg` 0,813 [0,749, 0,868] |

![Balanced accuracy theo mô hình, setting và cửa sổ](figures/F3_balanced_accuracy.png)

---

## Slide 7. RQ2: thống kê so sánh đã chạy

**Lời trình bày**

Với RQ2, nhóm đang so sánh classical-best (*mô hình classical có median balanced accuracy cao nhất*) `xdawn_rg` với DL-best (*mô hình deep learning có median balanced accuracy cao nhất*) EEGNet bằng Wilcoxon ghép cặp theo subject (*kiểm định sự khác nhau của hai điểm tương ứng trên từng người*) và hiệu chỉnh Holm (*điều chỉnh p-value, chỉ số thống kê của kiểm định, khi có nhiều phép so sánh*). Trong within/full, balanced accuracy median hiện là 0,949 và 0,941, p Holm bằng 0,740. Trong cross/full, EEGNet đạt 0,924 và `xdawn_rg` đạt 0,872; chênh lệch median của hiệu số ghép cặp là +0,020, p Holm bằng 0,000166. Đây là kết quả thống kê đã sinh; nhóm còn cần review cách diễn giải trước khi chốt báo cáo.

- Cross/full, balanced accuracy: rank-biserial (*kích thước hiệu ứng ghép cặp, dấu cho biết chiều khác biệt*) **+0,746**.
- Within/full, ROC-AUC (*khả năng xếp hạng mẫu dương cao hơn mẫu âm qua nhiều ngưỡng; 0,5 là mức đoán ngẫu nhiên*): `xdawn_rg` **0,995**, EEGNet **0,981**, p Holm **1,03e-5**.
- Cross/full, ROC-AUC: EEGNet **0,979**, `xdawn_rg` **0,961**, p Holm **2,35e-5**.
- Đơn vị thống kê là subject, **N = 35**.

![Paired plot so sánh classical và EEGNet](figures/F4_paired_classical_vs_dl.png)

Nguồn số liệu: [results/rq2_wilcoxon_holm.csv](results/rq2_wilcoxon_holm.csv), [results/rq2_wilcoxon_holm_auc.csv](results/rq2_wilcoxon_holm_auc.csv).

---

## Slide 8. R1: explainability và task đối chứng

**Lời trình bày**

Ở nhánh explainability, nhóm đã tạo EEGNet spatial patterns (*bản đồ không gian cho biết các kênh EEG nào liên quan đến đặc trưng mô hình học*), Integrated Gradients (*IG, phương pháp ước lượng đóng góp của từng phần tín hiệu vào dự đoán*) và LDA activation patterns (*bản đồ tín hiệu liên quan đến đầu ra của bộ phân loại LDA*). EEGNet cũng được chạy trên hai task đối chứng (*bài toán phụ*): `dis_std` là distractor so với standard, còn `tgt_dis` là target so với distractor. Các mô hình này dùng cùng folds (*các lượt chia train/test*) và hyperparameters (*các thiết lập của mô hình được chọn trước khi huấn luyện*) như task chính. Các phân tích hiện có mô tả mối liên hệ giữa pattern EEG, thời gian attribution (*mức đóng góp ước lượng vào dự đoán*) và vùng điện cực. Xin lưu ý, kiểm định vùng ở đây là mô tả và chưa hiệu chỉnh cho mọi phép so sánh.

- Filter (*bộ lọc không gian mà mô hình học*) quan trọng nhất trong cross/full có tương quan tuyệt đối (*mức độ giống nhau giữa hai bản đồ*) với bản đồ ERP target-standard từ **0,61 đến 0,91**, median **0,83**.
- Integrated Gradients đạt đỉnh khoảng **495 ms cross-subject** và **511 ms within-subject**.
- Cross/full, sau 450 ms, enrichment (*tỷ lệ attribution của vùng so với mức trung bình mỗi kênh; 1 là mức trung bình*) vùng P300 là **1,20**; vùng vận động trái là **1,05**; Wilcoxon mô tả **p = 0,002**.
- LDA pattern ở 450-600 ms có tương quan **r = 0,99** (*hệ số tương quan*) với bản đồ P300; giá trị tại Pz là **0,55 uV**, tại C3 là **0,14 uV**.
- Trong `tgt_dis`, enrichment vùng vận động trái đạt **1,71 tại 456 ms**; RT (*thời gian phản ứng từ kích thích đến lúc bấm nút*) target median là **536 ms**.

![EEGNet spatial patterns](figures/F5a_eegnet_spatial_patterns.png)

![Integrated Gradients của EEGNet](figures/F5b_eegnet_saliency_cross.png)

![LDA activation patterns](figures/F5c_lda_patterns.png)

---

## Slide 9. Các điểm chưa chốt

**Lời trình bày**

Trước khi chốt report, nhóm còn một số việc cần quyết định. Thứ nhất là có tiếp tục dùng release v2 hay xem xét candidate riêng cho sub-10 và sub-13. Hai candidate này chưa thay thế dữ liệu chính thức. Nếu có thay đổi, nhóm cần lưu provenance (*nguồn gốc và lịch sử xử lý dữ liệu*) và chạy lại các đầu ra liên quan. Thứ hai là cần review các hình F1 đến F5. Riêng tình trạng ảnh PSD trước/sau cần được R2 và R3 xác nhận vì handoff hiện ghi nhận thông tin chưa thống nhất. Ngoài ra, report cần bổ sung thông tin thành viên và tỷ lệ đóng góp do cả nhóm thống nhất.

- Candidate sub-10/OI1h và sub-13/AFF1h đang tách riêng khỏi v2.
- Nếu đổi release, cần xác định provenance và chạy lại các kết quả bị ảnh hưởng.
- `bp_svm` và ShallowConvNet cho task đối chứng chưa chạy; hiện không tính là đầu ra hoàn thành.
- Các candidate Pz dưới đây vẫn giữ cờ review, không diễn giải như xác nhận P300.

![P300 candidates cần được xem xét](figures/F2_p300_candidate_review.png)

Nguồn theo dõi: [reports/r2_qc_and_handoff.md](reports/r2_qc_and_handoff.md), [reports/r3_review_and_handoff.md](reports/r3_review_and_handoff.md), [reports/contribution_log.md](reports/contribution_log.md).

---

## Slide 10. Việc tiếp theo

**Lời trình bày**

Các bước tiếp theo của nhóm là thống nhất phiên bản dữ liệu, hoàn tất review hình và xác nhận evidence (*tài liệu/bằng chứng kiểm tra*) QC. Sau đó nhóm sẽ cập nhật report với thông tin thành viên và tỷ lệ đóng góp đã thống nhất. Khi có quyết định thay đổi dữ liệu, các kết quả liên quan sẽ được chạy lại trên cùng một phiên bản. Ở thời điểm này, nhóm em xin dừng ở báo cáo tiến độ và chưa đưa ra kết luận cuối cho RQ1 đến RQ3.

| Việc cần làm | Điều kiện hoàn tất |
|---|---|
| Chốt dùng v2 hay đề xuất release mới | Nhóm quyết định; không trộn candidate với kết quả v2 |
| Review F1-F5 | Nhóm xác nhận hình, chú thích và số liệu khớp |
| Kiểm tra evidence PSD | R2/R3 xác nhận file nguồn và hình được phép dùng |
| Hoàn tất report | Bổ sung thông tin thành viên và tỷ lệ đóng góp đã thống nhất |
| Cập nhật status | Ghi ngày, kết quả mới, người phụ trách và việc còn mở |

![Tổng quan pipeline để kết thúc phần cập nhật](figures/F1_pipeline.png)

---

## Phụ lục. Giải thích thuật ngữ

### Dữ liệu và tín hiệu EEG

| Thuật ngữ | Định nghĩa dễ hiểu |
|---|---|
| EEG | Điện não đồ: tín hiệu điện ghi từ các điện cực đặt trên da đầu. |
| Visual oddball 3 stimulus | Thí nghiệm cho xem ba loại hình/kích thích: standard xuất hiện thường xuyên, target cần phản hồi, distractor ít gặp nhưng không cần phản hồi. |
| Single-trial | Một lượt kích thích riêng lẻ cùng đoạn EEG ghi quanh lượt đó; không lấy trung bình nhiều lượt trước khi phân loại. |
| Subject | Một người tham gia nghiên cứu. |
| Cohort | Nhóm subject được đưa vào một phân tích; ở đây cohort release v2 có 35 người. |
| Release v2 | Phiên bản dữ liệu đã xử lý và phát hành chính thức đang dùng trong phân tích. |
| Trial đúng hành vi | Lượt target có phản hồi đúng thời gian quy định, hoặc lượt standard/distractor không có phản hồi trong cửa sổ đó. |
| Epoch | Đoạn EEG được cắt quanh một sự kiện; ở dự án này từ 200 ms trước đến 800 ms sau kích thích. |
| Artifact | Nhiễu không mong muốn trong EEG, ví dụ chớp mắt, cử động hoặc kênh điện cực kém tiếp xúc. |
| QC | *Quality Control*, kiểm tra dữ liệu có đúng định dạng và đủ chất lượng để phân tích hay không. |
| ERP | *Event-Related Potential*, đáp ứng EEG gắn với một sự kiện; thường được trung bình qua nhiều lượt để làm rõ tín hiệu. |
| P300 | Thành phần ERP thường xuất hiện khoảng vài trăm mili giây sau kích thích; trong nghiên cứu này được khảo sát như một đáp ứng liên quan đến target. |
| Grand-average | Trung bình ERP qua các subject sau khi tính trung bình các lượt trong từng subject. |
| Difference wave | Sóng sai khác giữa hai ERP; ở đây là target trừ standard. |
| Topomap | Bản đồ màu biểu diễn phân bố điện thế trên vị trí các điện cực ở da đầu. Đây không phải ảnh trực tiếp của hoạt động bên trong não. |
| Pz | Vị trí điện cực đường giữa phía sau-đỉnh đầu trong hệ thống đặt tên điện cực EEG. |
| Latency | Thời gian từ lúc kích thích xuất hiện đến lúc một đỉnh hoặc đáp ứng xảy ra. |
| Baseline | Khoảng thời gian tham chiếu trước kích thích được dùng để hiệu chỉnh điện thế epoch. |
| Average reference | Cách tham chiếu lại EEG bằng điện thế trung bình của các kênh EEG. |
| Sampling rate | Số mẫu tín hiệu ghi trong mỗi giây; 250 Hz nghĩa là 250 mẫu mỗi giây. |
| Peak-to-peak | Chênh lệch giữa giá trị lớn nhất và nhỏ nhất của tín hiệu trong epoch/kênh; dùng để nhận diện biên độ bất thường. |
| ICA | *Independent Component Analysis*, phương pháp tách tín hiệu thành các thành phần độc lập để hỗ trợ nhận diện nhiễu. |
| ICLabel | Công cụ gán nhãn xác suất cho thành phần ICA, ví dụ thành phần liên quan đến mắt hoặc cơ. |
| BAD | Nhãn đánh dấu đoạn dữ liệu được xác định là lỗi hoặc không nên dùng. |
| SEM | *Standard Error of the Mean*, sai số chuẩn của trung bình; biểu thị độ không chắc chắn của ước lượng trung bình, không phải độ phân tán giữa từng người. |

### Mô hình và đánh giá

| Thuật ngữ | Định nghĩa dễ hiểu |
|---|---|
| Classical ML | Các phương pháp machine learning truyền thống, ở đây gồm `lda_tw` và `xdawn_rg`. |
| Deep learning (DL) | Mô hình nhiều lớp học đặc trưng từ dữ liệu; ở đây gồm EEGNet và ShallowConvNet. |
| EEGNet | Mạng tích chập nhỏ gọn được thiết kế cho dữ liệu EEG. |
| ShallowConvNet | Mạng tích chập EEG dùng các phép biến đổi tín hiệu để học đặc trưng, là mô hình DL thứ hai trong dự án. |
| LDA | *Linear Discriminant Analysis*, bộ phân loại tuyến tính tìm cách phân biệt hai lớp. |
| xDAWN | Phương pháp tăng cường đáp ứng gợi lên trong EEG trước khi tạo đặc trưng phân loại. |
| `lda_tw` | Mô hình LDA dùng trung bình tín hiệu theo các cửa sổ thời gian 50 ms làm đặc trưng. |
| `xdawn_rg` | Mô hình kết hợp xDAWN, đặc trưng covariance/tangent space và hồi quy logistic. |
| Within-subject | Huấn luyện và kiểm tra trên các đoạn khác nhau của cùng một người, không xáo trộn thứ tự thời gian. |
| Cross-subject | Huấn luyện trên một nhóm người và kiểm tra trên những người không có trong tập huấn luyện. |
| Fold | Một lượt chia dữ liệu thành phần train và phần test trong quy trình cross-validation. |
| Train / test | Train là dữ liệu dùng để học mô hình; test là dữ liệu giữ riêng để đánh giá mô hình. |
| `full` / `early` | Hai cửa sổ EEG được phân tích: 0-800 ms và 0-450 ms sau kích thích. |
| Balanced accuracy | Trung bình tỷ lệ nhận diện đúng của mỗi lớp; hữu ích khi số mẫu giữa các lớp chênh lệch. Với bài toán hai lớp, mức chance là 0,5. |
| ROC-AUC | Chỉ số đánh giá khả năng xếp hạng mẫu dương cao hơn mẫu âm qua nhiều ngưỡng phân loại; 0,5 tương đương chance. |
| Median | Trung vị: giá trị ở giữa khi sắp xếp các subject theo điểm số. |
| Q1 / Q3 | Tứ phân vị thứ nhất / thứ ba; khoảng Q1 đến Q3 bao phủ 50% giá trị ở giữa. |
| SD | *Standard Deviation*, độ lệch chuẩn; mô tả mức độ phân tán của các giá trị quanh trung bình. |
| Wilcoxon signed-rank | Kiểm định hai tập điểm ghép cặp theo từng subject, không giả định dữ liệu có phân phối chuẩn. |
| Holm correction | Cách điều chỉnh p-value khi thực hiện nhiều kiểm định, nhằm hạn chế kết luận dương tính giả. |
| Rank-biserial | Kích thước hiệu ứng cho dữ liệu ghép cặp; dấu cho biết chiều khác biệt, độ lớn thể hiện mức độ nhất quán tương đối. |

### Giải thích mô hình và theo dõi tiến độ

| Thuật ngữ | Định nghĩa dễ hiểu |
|---|---|
| Spatial pattern | Bản đồ cho thấy các kênh EEG nào liên quan đến đặc trưng không gian mà mô hình học. Không nên xem bản đồ này như ảnh nguồn phát sinh chính xác trong não. |
| Integrated Gradients (IG) | Phương pháp ước lượng phần nào của đầu vào đóng góp vào dự đoán; trong dự án thể hiện mức đóng góp theo kênh và thời gian. Đây không phải bằng chứng nhân quả. |
| LDA activation pattern | Bản đồ tín hiệu liên quan đến đầu ra của LDA, chuyển từ trọng số phân loại sang dạng dễ diễn giải hơn. |
| Enrichment | Tỷ lệ attribution của một vùng so với tỷ lệ số kênh vùng đó; giá trị 1 nghĩa là bằng mức trung bình mỗi kênh. |
| RT | *Reaction time*, thời gian phản ứng từ lúc kích thích xuất hiện đến lúc người tham gia bấm nút. |
| Candidate | Một giá trị hoặc kết quả đang được xem xét; chưa đồng nghĩa với việc đã được xác nhận hay đưa vào release chính thức. |
| Provenance | Thông tin nguồn gốc và lịch sử tạo dữ liệu/kết quả, gồm phiên bản dữ liệu và các bước xử lý. |
| Pipeline | Chuỗi bước xử lý từ dữ liệu đầu vào đến kết quả phân tích. |
| R1-R5 | Các vai trong dự án: R1 explainability/quản lý, R2 tiền xử lý, R3 ERP và trực quan hóa, R4 classical ML, R5 deep learning. |
| F1-F5 | Mã các nhóm hình trong báo cáo: pipeline, ERP, balanced accuracy, so sánh mô hình và giải thích mô hình. |
