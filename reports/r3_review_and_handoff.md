# R3 - Bàn giao ERP & Visualization

Cập nhật **2026-12-04**, nhánh `nxb`. Commit tham chiếu của hai đợt kiểm chứng là `17ec3b4`, đã tích hợp EEG-Inception và cập nhật tiêu đề F2 từ `029ed62`. Dữ liệu thuộc release **`preproc_v2_20261118.zip`**. Giai đoạn B đồng bộ code vẽ và tài liệu R3 với các kết quả đã kiểm chứng.

**F2 đã qua kiểm tra kỹ thuật và trực quan, còn chờ PM phê duyệt hình cuối.** PM đã duyệt quy tắc đo ứng viên P300 ngày **22/11/2026** theo [protocol mục 9](../docs/03_analysis_protocol.md#9-giải-thích-mô-hình-rq3). F3 đã được kiểm chứng trên cả năm mô hình.

## ERP và F2

Đợt 04/12 chạy notebook 02–06 trên 35 FIF thật bằng Conda `eeg-oddball` trong thư mục thực thi riêng. Cả **26/26 ô code** đạt. Workspace chính thiếu `data/`, nên sử dụng bản lưu tại `EEG_26_27_backup/data/derivatives/preproc/`. Đã kiểm tra cohort, metadata v2 và số epoch theo người với `results/preproc_log.csv`. SHA-256 của 35 FIF, log release và `config.json` khớp bản sao thực thi trước và sau khi chạy. ZIP release gốc vắng mặt, nên chưa đối chiếu được hash FIF với ZIP gốc.

Cohort ERP gồm **35/42 người**. Sub-02, 14 và 17 bị loại từ trước. Sub-08, 23, 35 và 41 bị loại theo ngưỡng giữ target. Có **20.600 epoch** từ 22.751 trial đúng hành vi, tương ứng 90,5% giữ lại. Phân bố là **15.744 standard, 2.477 target và 2.379 distractor**. Lượt này dùng FIF v2 của sub-10 và sub-13. Hai candidate của R2 vẫn chờ quyết định release.

ERP lấy trung bình trial theo điều kiện trong từng người, rồi lấy trung bình qua 35 người với trọng số bằng nhau. SEM bằng SD mẫu giữa người (`ddof=1`) chia cho `√35`. Với Difference Wave, tính target trừ standard trong từng người trước khi lấy mean và SEM của các hiệu ghép cặp. Epoch từ −200 đến 800 ms, baseline từ −200 đến 0 ms, lấy mẫu ở 250 Hz. Biên độ xuất theo µV.

| Kênh | Đỉnh target trong 300–600 ms | SEM tại đỉnh | Target − standard tại 500 ms, mean +/- SEM |
|---|---:|---:|---:|
| Pz | 9,46 µV tại 484 ms | 0,50 µV | 8,61 +/- 0,48 µV |
| CPz | 8,72 µV tại 488 ms | 0,50 µV | 7,86 +/- 0,46 µV |
| Cz | 5,00 µV tại 484 ms | 0,51 µV | 4,44 +/- 0,45 µV |

Tại Pz, ERP nhóm distractor đạt đỉnh ở 504 ms. Bản đồ da đầu ghép **127 điện cực** theo tên. Sub-13 và sub-42 có thứ tự kênh khác. Bản đồ nhóm dùng vị trí điện cực trung bình trong hệ tọa độ đầu, biểu diễn điện thế trên da đầu. Khoảng 250–600 ms có **88 mẫu thực từ 252 đến 600 ms**. Các snapshot dùng đúng mẫu 300, 400, 500 và 600 ms. Mỗi hình dùng chung thang màu đối xứng theo µV. Bảng ERP có 3.012 dòng, bản đồ trung bình có 508 dòng, snapshot có 2.032 dòng và bảng tọa độ có 4.445 dòng.

Đã xem PNG và bản render PDF của cả bảy hình. PNG đạt 300 DPI. F2 chính dùng bố cục chèn ở `0.9\linewidth`, với nhãn nhỏ nhất khoảng 10,37 pt ở chiều rộng 14,4 cm. Chú giải nằm ngoài vùng đường ERP. Các hình phụ nhiều ô cần khổ rộng hơn. Các bản xuất hiện hành đã bỏ nhãn QC cũ. Trường `pending` của 35 người trong log release và các bảng dẫn xuất phản ánh metadata bản lưu. Log bàn giao hiện ghi 33 người đã qua summary QC và hai người đã qua summary QC kèm candidate.

## P300

Theo quy tắc PM duyệt ngày 22/11/2026, chọn mẫu điện thế lớn nhất có dấu trong **300–600 ms** theo từng người, điều kiện và kênh. Khi đồng cực đại, lấy mẫu đầu tiên. Phép đo dùng mẫu đã ghi ở độ phân giải 4 ms. Cờ đánh dấu cực đại không dương, cực đại tại hoặc cách biên tối đa 20 ms, trường hợp không đạt kiểm tra cực đại cục bộ hoặc có mẫu đồng cực đại. Các giá trị mô tả ứng viên đỉnh, với Pz là kênh báo cáo chính và CPz/Cz là kênh bổ sung.

Có **210 ứng viên** (35 người x 2 điều kiện x 3 kênh) và **26 trường hợp có cờ** trên ba kênh. Tất cả ứng viên có cờ được giữ trong các thống kê.

| Điều kiện tại Pz | Biên độ, median [Q1, Q3] (µV) | Latency, median [Q1, Q3] (ms) | Có cờ |
|---|---:|---:|---:|
| Target | 10,34 [9,03; 12,60] | 484 [448; 562] | 5/35 |
| Distractor | 7,91 [7,02; 9,27] | 504 [440; 540] | 1/35 |

Tại Pz, target có cờ ở sub-01, 10, 13, 19 và 38. Sub-38 đạt cực đại tại biên 600 ms. Distractor có cờ ở sub-09. Hai dòng Pz trong Results EN/VI khớp số làm tròn từ CSV. Manifest P300 hiện hành trỏ về bàn giao này. Manifest trong ZIP tháng 11 giữ đường dẫn ghi chú của lần cũ để truy xuất lịch sử.

## Hành vi

Nhóm hành vi **39 người** gồm các trường hợp còn lại sau khi loại trước sub-02, 14 và 17, bao gồm toàn bộ nhóm ERP **35 người**. Hit rate là target đúng chia tổng target. False alarm là phần không ức chế phản hồi, tính riêng cho standard và distractor từ số đếm trước loại epoch. Bảng báo mean +/- SD mẫu qua người. RT dùng trung bình RT từng người trong log; SD giữa người được tính từ các giá trị trung bình đó.

| Chỉ số | Hành vi, N = 39 | ERP, N = 35 | Nghiên cứu gốc, N = 39 |
|---|---:|---:|---:|
| RT target, ms | 542,13 +/- 65,50 | 543,79 +/- 61,33 | 542,13 +/- 65,50 |
| Hit rate, % | 94,37 +/- 8,46 | 94,39 +/- 8,75 | 94,40 +/- 8,33 |
| Bỏ sót target, % | 5,63 +/- 8,46 | 5,61 +/- 8,75 | 5,60 +/- 8,33 |
| False alarm distractor, % | 9,54 +/- 9,05 | 9,13 +/- 9,37 | 9,52 +/- 8,90 |
| False alarm standard, % | 0,24 +/- 0,47 | 0,25 +/- 0,49 | 0,24 +/- 0,46 |

Đối chiếu mang tính mô tả. Hit rate tham chiếu lấy từ 100% trừ tỷ lệ bỏ sót target. Với nhóm 39 người, chênh lệch lớn nhất giữa các trung bình tỷ lệ là **0,0273 điểm phần trăm**. Chênh lệch RT trung bình là **0,003 ms**. SD false alarm distractor là 9,05% so với 8,90% trong bài báo. [Dzianok và cộng sự, Bảng 5](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac015/6543635)

## F3

| Task trong đợt audit | CSV | Dòng metric |
|---|---:|---:|
| `tgt_std` | 20 | 2.100 |
| `dis_std` | 12 | 1.260 |
| `tgt_dis` | 12 | 1.260 |
| **Tổng** | **44** | **4.620** |

F3 yêu cầu đầy đủ **20 tổ hợp chính** của năm mô hình x hai setting x hai cửa sổ. CSV đối chứng được audit khi có. Bộ dữ liệu đợt này có 44 CSV, đúng schema 13 cột, tên file khớp model/family/setting/window/task, cùng 35 người và seed 42. Within có năm fold và 175 dòng mỗi file. Cross có một điểm test mỗi người và 35 dòng mỗi file. Kiểm chứng độc lập đối chiếu `n_train` và `n_test` của cả 4.620 dòng với log và cách chia fold.

**Manifest CV lịch sử `results/cv_cross_subject_folds.csv` chưa có.** Cả 22 điều kiện cross, gồm 770 dòng, đồng nhất về ánh xạ người–fold và khớp GroupKFold hiện tại với năm fold, mỗi fold 7 người test và 28 người train. `F3_manifest.json` ghi `metrics_consensus`, SHA-256 nguồn, hash code splitter và kết quả kiểm tra hiện tại. Bằng chứng về fold giới hạn ở CSV và splitter hiện tại.

Within lấy trung bình số học năm fold trong từng người. Cross giữ một điểm test từng người. F3 dùng task `tgt_std`, có **700 dòng subject scores** và **60 dòng summary** với balanced accuracy, AUC và F1 target. SD mẫu dùng `ddof=1`, quartile nội suy tuyến tính. Hình có **20 hộp x 35 người** và giữ các điểm ngoại lai. PNG **1920 x 1920 px** ở 300 DPI. Hộp xanh là classical, hộp nâu là deep learning.

**Balanced accuracy, median [Q1, Q3] qua 35 người**

| Mô hình | Within / full | Within / early | Cross / full | Cross / early |
|---|---:|---:|---:|---:|
| `lda_tw` | 0,939 [0,887; 0,964] | 0,849 [0,808; 0,930] | 0,855 [0,817; 0,913] | 0,796 [0,750; 0,848] |
| `xdawn_rg` | **0,949** [0,893; 0,966] | 0,873 [0,809; 0,927] | 0,872 [0,848; 0,931] | 0,813 [0,749; 0,868] |
| EEGNet | 0,941 [0,898; 0,965] | 0,875 [0,777; 0,923] | 0,924 [0,866; 0,948] | 0,830 [0,780; 0,876] |
| ShallowConvNet | 0,901 [0,824; 0,933] | 0,773 [0,587; 0,875] | 0,905 [0,871; 0,942] | 0,792 [0,715; 0,865] |
| EEG-Inception (bổ sung) | 0,948 [0,908; 0,970] | **0,877** [0,820; 0,937] | **0,929** [0,873; 0,961] | **0,845** [0,797; 0,902] |

Hai bảng RQ1 EN/VI khớp 160/160 giá trị mỗi bảng ở ba chữ số thập phân. RQ1 và F3 trình bày đủ năm mô hình. RQ2 chính chọn trong bốn mô hình đăng ký trước, dùng `xdawn_rg` và EEGNet. EEG-Inception thuộc phân tích độ nhạy RQ2. RQ3 giải thích EEGNet.

## Đầu ra và bằng chứng kiểm chứng

| Đường dẫn | Nội dung |
|---|---|
| `figures/` | PNG/PDF cho `F2_erp_grand_average`, `F2_difference_wave`, `F2_erp_topomap`, `F2_topomap_timecourse`, `F2_p300_candidate_distribution`, `F2_p300_candidate_review`, `R3_behaviour_comparison`, `F3_balanced_accuracy` |
| `results/erp/` | 15 CSV về ERP, epoch counts, tọa độ điện cực, topomap, P300 và hành vi. Ba manifest về topomap, P300 và hành vi |
| `results/aggregation/` | `F3_subject_scores.csv`, `F3_summary.csv`, `F3_manifest.json` |
| `outputs/r3_erp_review_20261204/` | `input_validation.json`, `source_postflight.json`, `notebook_execution.json`, `independent_verification.json`, `figure_checks.json`, `delivery_inventory.json` và `backup_inventory.json`. Bản sao 32 đầu ra cũ trong `backup/` |
| `outputs/r3_f3_review_20261204/` | `input_audit.json`, `verification.json`, `plot_verification.json`, `paired_checks.json`, `source_sha256_before.json`, `source_sha256_after.json`. Bản sao năm đầu ra F3 cũ trong `backup/` |
| `outputs/r3_phase_b_20261204/` | `tests_r3.log`, `plot_reproduction.json`, `figure_checks.json`, `hash_baseline.json` và `hash_postflight.json`. Hình tái tạo trong `figures/` và bản render kiểm tra trong `visual_checks/` |

- **ERP** có sai số tuyệt đối lớn nhất **7,11 x 10⁻¹⁵ µV** cho mean/SEM và **1,78 x 10⁻¹⁵ µV** cho các bảng topomap khi tính trực tiếp từ FIF. Biên độ và latency của 210 cực đại P300 khớp phép tính độc lập. So với bản lưu trước, 14/15 CSV khớp từng byte. Bảng Pz dẫn xuất chênh tối đa **1,78 x 10⁻¹⁵ µV**.
- **Hành vi** có sai số tuyệt đối lớn nhất **1,14 x 10⁻¹³ ms** khi đối chiếu thống kê nhóm từ giá trị theo người.
- **F3** có sai số tuyệt đối lớn nhất **2,22 x 10⁻¹⁶** khi tính lại 2.100 giá trị theo người, 60 dòng summary, 700 điểm và thống kê 20 hộp từ CSV nguồn. Điểm của bốn mô hình cũ khớp bản sao lưu. SHA-256 của 44 CSV metric và `results/preproc_log.csv` khớp trước/sau. Cả 46 nguồn trong manifest, gồm `configs/config.yaml`, khớp hash trên đĩa.

Giai đoạn B đạt **21/21 unit test R3**. Test mới kiểm tra đúng năm mô hình và đủ 20 tổ hợp chính, đồng thời xác nhận CLI báo thiếu CSV khi bỏ một tổ hợp EEG-Inception. Bốn bảng ERP/topomap/P300 tái tạo khớp chính xác, gồm đủ 26 cờ P300. Sáu PNG tái tạo khớp từng pixel với bản đã xác minh. Sáu PDF khớp sau khi bỏ qua thời điểm tạo. SHA-256 của 120 mục nguồn/config và 37 đầu ra chính thức khớp trước/sau giai đoạn B.

### Tái lập

Khởi động notebook 02 đến 06 theo thứ tự với kernel Python của `eeg-oddball`. Dùng đúng FIF và log của release v2. Sau khi có CSV mô hình, chạy CLI F3 từ gốc repo. Các đầu ra sinh ra nằm trong thư mục Git bỏ qua.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:PYTHONDONTWRITEBYTECODE = '1'
conda run -n eeg-oddball --no-capture-output python scripts/08_aggregate_results.py
conda run -n eeg-oddball --no-capture-output python -m unittest discover -s tests -p 'test_r3*.py' -v
```

### Lịch sử gói bàn giao

Gói review ngày 04/12 (`r3_outputs_v2_20261204_17ec3b4_review_v2.zip`, SHA-256 `86ac03053b09830d52424b1cd1c9ec2d9872899d90f993ea9c708db042494180`) đã được PM tiếp nhận ngày 06/12/2026. Mã `17ec3b4` là HEAD tham chiếu. Nội dung đã giải nén vào `figures/`, `results/erp/`, `results/aggregation/`, `outputs/r3_*_20261204/` và `reports/`, checksum `SHA256SUMS` khớp. `README.md`, `MANIFEST.json`, `FILES.csv`, `SHA256SUMS` và file `.zip.sha256` của gói nằm tại `outputs/r3_handoff/r3_20261204_review_v2/`. ZIP gốc đã xoá sau khi giải nén. Gói chỉ chứa bằng chứng được chọn: các tệp `backup/`, `visual_checks/`, `tests_r3.log`, `hash_baseline.json`, `source_sha256_before.json`, `backup_inventory.json` liệt kê ở bảng trên không có trong repo.

Bản ZIP local `outputs/r3_handoff/r3_outputs_v2_20261123_review_v1.zip` thuộc đợt 23/11, khi F3 có bốn mô hình và 32 CSV metric. HEAD tham chiếu lúc đóng gói là `b873a91ae11011aca481519f1e431a6badcbae83`. ZIP có 11.395.205 byte, SHA-256 `6712db564201bcba03c2e0a8157209342594fbd00bd877c56fd4f1bec1eee7cf`, gồm 44 payload và ba tệp metadata. Danh mục gói nằm tại `outputs/r3_handoff/package/FILES.csv`. Bằng chứng lần trước nằm tại `outputs/r3_review/` và `outputs/r3_f3_validation/`.

## Đề xuất sửa tài liệu chung cho PM

| Vị trí | Nội dung đề xuất |
|---|---|
| [Checklist R3](../docs/04_roles_and_tasks.md#r3-erp--visualization) | Thay “audit 32 CSV” bằng “audit 44 CSV, 4.620 dòng. F3 dùng 20 CSV chính và xuất 700 subject scores, 60 summary rows”. Ghi F2 đã kiểm tra kỹ thuật và trực quan, còn chờ duyệt cuối. Trỏ tới bộ đầu ra 04/12 và ghi ZIP 23/11 là lịch sử. Cập nhật mục PM đang chờ duyệt quy tắc đo P300 theo quyết định ngày 22/11. |
| [Protocol mục 4](../docs/03_analysis_protocol.md#4-thiết-lập-đánh-giá) | Ghi chia within bằng `equal_segments`, gồm năm đoạn thời gian liên tiếp gần bằng nhau, giữ thứ tự trial và block `S 10` trong metadata. Ghi cross dùng GroupKFold cố định theo người, kèm bước đối chiếu metrics và splitter hiện tại khi thiếu manifest lịch sử. |
| [Protocol mục 9](../docs/03_analysis_protocol.md#9-giải-thích-mô-hình-rq3) | Dùng “median [Q1, Q3]” khi báo biên độ và latency. Ghi trạng thái đã duyệt của quy tắc mô tả P300 và giữ các trường hợp có cờ. Dùng “IQR = Q3 − Q1” cho độ rộng khoảng tứ phân vị. |
| [Slide 5–7](../slide.md#slide-5-r3-erp-và-p300-candidates) | Slide 5 ghi hành vi 39 người và ERP 35 người. Slide 6 ghi năm mô hình, 20 CSV chính, 700 subject scores, 60 summary rows. Cập nhật median cao nhất theo thứ tự within/full, within/early, cross/full, cross/early thành `xdawn_rg` 0,949 và EEG-Inception 0,877 / 0,929 / 0,845. Slide 7 ghi rõ RQ2 chính chọn trong bốn mô hình đăng ký trước và EEG-Inception nằm trong phân tích độ nhạy. |
| Methods EN/VI, mục ERP | Thêm “Tính hiệu target − standard trong từng người trước khi tính trung bình nhóm. SEM bằng SD mẫu giữa người chia cho căn số người, tính trên các hiệu ghép cặp đối với Difference Wave.” |
| Results EN/VI, bảng RQ1 và F3 | Đổi “median [IQR]” thành “median [Q1, Q3]” trong caption bảng RQ1. Ghi `[0,587; 0,875]` là hai mốc Q1 và Q3 của shallow within/early. Dùng IQR cho độ rộng của hộp khi mô tả râu 1,5 IQR. Caption F3 ghi đủ năm mô hình và đánh dấu EEG-Inception là mô hình bổ sung. |
| Data EN/VI, đoạn hành vi | Ghi “Trong nhóm 39 người, chênh lệch trung bình của các tỷ lệ so với Bảng 5 tối đa 0,03 điểm phần trăm. Chênh lệch RT trung bình khoảng 0,003 ms.” |

## Phụ thuộc và giới hạn

- PM cần duyệt hình F2 cuối. Việc chèn và phân trang toàn bộ LaTeX EN/VI còn chờ môi trường biên dịch.
- Hình PSD trước/sau và hình ví dụ ICA đang chờ R2 cung cấp. [Bàn giao R2](r2_qc_and_handoff.md) ghi nguồn bằng chứng.
- ZIP release v2 gốc và manifest CV lịch sử vẫn thiếu. Hai giới hạn provenance này cần được ghi trong tài liệu và gói bàn giao tiếp theo.
