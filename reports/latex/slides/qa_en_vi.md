# Câu hỏi có thể gặp. Nguồn số liệu: report EN, reports/qa_backup.md, reports/r4_evaluation_review.md.
# Định dạng: "## " mở đầu câu hỏi, sau đó một đoạn "EN:" và một đoạn "VI:". make_script_docx.py đọc file này.

## Why balanced accuracy and AUC, not plain accuracy? / Vì sao dùng balanced accuracy và AUC thay vì accuracy?
EN: There are about six standards per target. A model that always says "standard" already gets 86% accuracy while finding no targets. Balanced accuracy averages the hit rate of both classes, and AUC measures how well the model ranks trials. For both, chance is 0.5.
VI: Cứ một target có khoảng sáu standard. Mô hình luôn đoán "standard" đã đạt 86% accuracy mà không tìm được target nào. Balanced accuracy lấy trung bình tỉ lệ đúng của hai lớp, còn AUC đo khả năng xếp hạng trial. Với cả hai, mức ngẫu nhiên là 0,5.

## Why does the early window end at 450 ms? / Vì sao cửa sổ early kết thúc ở 450 ms?
EN: The original paper reports a mean reaction time of 542 ms (SD 66). One and a half SD below the mean is about 443 ms, so we rounded to 450 ms. In our data 25% of reaction times are below 461 ms and 10% below 412 ms, so the window ends before most presses but not all: 21.6% of targets were pressed by 450 ms. Cutting earlier, at 250 ms, also removes the P300 and LDA drops to 0.61.
VI: Bài báo gốc báo RT trung bình 542 ms (SD 66). Trừ 1,5 SD được khoảng 443 ms, nhóm làm tròn lên 450 ms. Trong dữ liệu của nhóm, 25% RT dưới 461 ms và 10% dưới 412 ms, nên cửa sổ kết thúc trước phần lớn lần bấm nhưng không phải tất cả: 21,6% target đã được bấm trước 450 ms. Cắt sớm hơn, ở 250 ms, thì mất luôn P300 và LDA chỉ còn 0,61.

## Why split within a person by time blocks and not at random? / Vì sao chia trong một người theo khối thời gian mà không chia ngẫu nhiên?
EN: Trials that are close in time share slow drifts and noise. A random split would put neighbours in both training and test and make the score too optimistic. Five blocks in time order avoid this, and leaving a 20 s gap at each block edge changed the result by only 0.003.
VI: Các trial gần nhau về thời gian có chung độ trôi chậm và nhiễu. Chia ngẫu nhiên sẽ đưa các trial cạnh nhau vào cả tập huấn luyện và tập kiểm tra, làm điểm cao hơn thực tế. Chia năm khối theo thời gian tránh được điều này, và chừa 20 giây ở mỗi ranh giới khối chỉ làm kết quả đổi 0,003.

## Why does xDAWN have a higher AUC than EEGNet within a person, but the same balanced accuracy? / Vì sao trong một người xDAWN có AUC cao hơn EEGNet nhưng balanced accuracy bằng nhau?
EN: AUC measures ranking and does not depend on a threshold. Balanced accuracy depends on the 0.5 threshold. xDAWN ranks trials slightly better, but after the threshold both models make about the same number of mistakes.
VI: AUC đo khả năng xếp hạng, không phụ thuộc ngưỡng. Balanced accuracy phụ thuộc ngưỡng 0,5. xDAWN xếp hạng tốt hơn một chút, nhưng sau khi cắt ngưỡng thì hai mô hình sai gần như nhau.

## Why is EEGNet better on new people? / Vì sao EEGNet tốt hơn với người mới?
EN: Across people it trains on about 14,500 trials from 28 people, which is enough to learn features that are stable between people. The xDAWN tangent space is centred on the training people and does not adapt to a new person, whose P300 can come earlier or later: mean reaction times range from 418 to 686 ms between people. Re-centring xDAWN on each new person's own data closed part of the gap (0.872 to 0.908) in a later check.
VI: Khi đánh giá giữa người, EEGNet học từ khoảng 14.500 trial của 28 người, đủ để học được đặc trưng ổn định giữa các người. Không gian tiếp tuyến của xDAWN đặt tâm theo những người trong tập huấn luyện và không thích nghi với người mới, trong khi P300 của mỗi người có thể đến sớm hay muộn: RT trung bình giữa các người từ 418 đến 686 ms. Ở một kiểm tra thêm sau, căn tâm lại xDAWN theo dữ liệu của chính người mới thu hẹp được một phần khoảng cách (0,872 lên 0,908).

## Why is ShallowConvNet weaker? / Vì sao ShallowConvNet kém hơn?
EN: It was designed for band power: it squares the signal and takes a log, which throws away the sign of slow waves like the P300. It also has 204,402 weights, about 60 times more than EEGNet, so it needs more data. It catches up only when data from many people are pooled.
VI: Mạng này được thiết kế cho công suất dải tần: nó bình phương tín hiệu rồi lấy log, nên mất dấu dương âm của các sóng chậm như P300. Nó còn có 204.402 trọng số, gấp khoảng 60 lần EEGNet, nên cần nhiều dữ liệu hơn. Chỉ khi gộp dữ liệu nhiều người nó mới bắt kịp.

## Why did you not tune hyperparameters? / Vì sao không tinh chỉnh siêu tham số?
EN: To keep the comparison fair, every model used the settings from its original paper. Tuning one model more than another would decide the RQ2 answer for us. A later check showed that stronger regularisation helps xDAWN in the early window (0.873 to 0.897), but we report it separately because we chose it after seeing the results.
VI: Để so sánh công bằng, mọi mô hình dùng thiết lập theo bài báo gốc của nó. Tinh chỉnh mô hình này nhiều hơn mô hình kia sẽ tự quyết định luôn câu trả lời cho RQ2. Một kiểm tra thêm sau cho thấy điều chuẩn mạnh hơn giúp xDAWN ở cửa sổ early (0,873 lên 0,897), nhưng nhóm báo riêng vì thiết lập đó được chọn sau khi đã thấy kết quả.

## Why use activation patterns instead of model weights? / Vì sao dùng activation pattern thay cho trọng số?
EN: A weight can be large on a channel that is only used to cancel noise, so weights cannot be read as a brain map. The activation pattern (Haufe et al., 2014) shows where the class difference actually is in the signal.
VI: Trọng số có thể lớn ở một kênh chỉ dùng để khử nhiễu, nên không đọc trọng số như bản đồ não được. Activation pattern (Haufe và cộng sự, 2014) cho biết khác biệt giữa hai lớp thực sự nằm ở đâu trong tín hiệu.

## How do you know the explanations match the models you reported? / Làm sao biết phần giải thích đúng với mô hình đã báo cáo?
EN: We explained the exact saved models, each person with the models that had that person in the test set. Before explaining, we recomputed the test decisions and compared them with the saved predictions: the largest difference in the logit was 0.00011. For Integrated Gradients, the attributions add up to the change in output with an error under 0.1%.
VI: Nhóm giải thích đúng các mô hình đã lưu, mỗi người được giải thích bằng mô hình có người đó trong tập kiểm tra. Trước khi giải thích, nhóm tính lại quyết định trên tập kiểm tra và so với dự đoán đã lưu: chênh lệch logit lớn nhất là 0,00011. Với Integrated Gradients, tổng attribution khớp với thay đổi đầu ra, sai số dưới 0,1%.

## Why is the motor area important so early, around 200 ms? / Vì sao vùng vận động quan trọng sớm như vậy, khoảng 200 ms?
EN: That bump comes mainly from C1 and FCC3h, and it is too early to be the key press. It could be an early central ERP difference, or a visual difference, since targets were slightly larger on screen (1.22 against 1.07 degrees). The rise from about 300 ms is the part that fits motor preparation.
VI: Đỉnh đó chủ yếu đến từ C1 và FCC3h, và quá sớm để là việc bấm phím. Nó có thể là khác biệt ERP vùng trung tâm sớm, hoặc khác biệt thị giác, vì target trên màn hình lớn hơn một chút (1,22 so với 1,07 độ góc nhìn). Phần tăng từ khoảng 300 ms mới là phần hợp với chuẩn bị vận động.

## Why add EEG-Inception after the main results? / Vì sao thêm EEG-Inception sau khi có kết quả chính?
EN: It was designed for ERPs, so it was a natural extra check. Because it came later, we kept it out of the RQ2 model choice and report it as a sensitivity analysis. It was only slightly better than EEGNet (median +0.007 to +0.011, not significant, smallest p = 0.076), and it shows the same pattern: no gain within a person, a gain across people.
VI: Mạng này được thiết kế cho ERP nên là một kiểm tra thêm hợp lý. Vì thêm sau, nhóm không đưa nó vào bước chọn mô hình cho RQ2 mà báo như phân tích độ nhạy. Nó chỉ tốt hơn EEGNet một chút (trung vị +0,007 đến +0,011, không có ý nghĩa, p nhỏ nhất 0,076), và cho cùng xu hướng: không hơn trong một người, hơn khi đánh giá giữa người.

## Why is the participant the unit of statistics? / Vì sao đơn vị thống kê là người tham gia?
EN: Folds from the same person are not independent, so testing on folds would overstate the evidence. Each person gives one score (the mean over folds within a person), and we compare models with a paired Wilcoxon test, with Holm correction over the four setting and window combinations.
VI: Các fold của cùng một người không độc lập, nên kiểm định trên fold sẽ phóng đại bằng chứng. Mỗi người cho một điểm (trung bình qua các fold khi đánh giá trong một người), và nhóm so sánh mô hình bằng kiểm định Wilcoxon ghép cặp, hiệu chỉnh Holm qua bốn tổ hợp thiết lập và cửa sổ.
