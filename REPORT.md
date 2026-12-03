# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng chung cho baseline và mọi vòng. Cấu hình train giữ nguyên: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, 100 box: `car` 80, `truck` 9, `pedestrian` 11 (theo `gt` trong `metrics.json`). `truck` và `pedestrian` có rất ít box nên AP50 của hai lớp này dao động mạnh.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 18` và giữ nguyên danh sách công cụ sinh ra (không sửa tay). Danh sách `selections/round0.txt` trải đều 7 đoạn ghi (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh). Lý do: tập train đầu cần nhiều tình huống (ánh sáng, mật độ xe, người đi bộ) thay vì dồn vào một đoạn, và các ảnh cùng đoạn cách nhau ≥ 3 giây nên không gần như trùng nhau.
- **Quy ước tôi tự thêm khi gán nhãn:** N/A (không đặt quy ước riêng, làm theo `docs/GUIDELINE.md`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

…

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 2 / 1 / 9 / 4 | `d19_143` (độ bất định 0,958, 5 box), `d19_217` (0,892, 9 box), `d19_153` (0,858, 8 box). Giả thuyết: đây là ảnh có nhiều xe nhỏ, đỗ sát hoặc chồng nhau, nên điểm tin cậy của nhiều box rơi gần 0,5. Cả 15 ảnh đến từ các đoạn R01, R03, R07, R08, R09, R10. |
| round2 | … | … | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (AP50 theo lớp). *Mới có vòng 0; cập nhật khi xong vòng 1 và 2.*

  | | mAP50 | car | truck | pedestrian | Precision | Recall |
  |---|---:|---:|---:|---:|---:|---:|
  | Baseline COCO | 0,666 | 0,905 | 0,299 | 0,794 | 0,816 | 0,800 |
  | Vòng 0 (20 ảnh) | 0,832 | 0,947 | 0,779 | 0,768 | 0,910 | 0,810 |
  | Vòng 1 (35 ảnh) | 0,793 | 0,944 | 0,652 | 0,783 | – | – |

  Sau vòng 0, mAP50 tăng +0,166. Theo số đếm (TP/FP/FN): `car` 68/7/12 → 71/3/9; `truck` 5/10/4 → 5/4/4; `pedestrian` 7/1/4 → 5/1/6.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? *(vòng 0)* `truck` tăng nhiều nhất (AP50 0,299 → 0,779). TP giữ nguyên 5, nhưng nhận nhầm giảm từ 10 xuống 4: model COCO hay gán `truck` cho xe khác, còn nhãn của bạn dạy đúng định nghĩa `truck` của bộ này. `pedestrian` là lớp duy nhất giảm (0,794 → 0,768, bỏ sót tăng từ 4 lên 6). Giả thuyết: 20 ảnh train chứa ít người đi bộ, và `freeze=23` chỉ train đầu phát hiện nên model mất bớt độ nhạy COCO với vật nhỏ. Với chỉ 11 box test, chênh lệch 2 box đã đủ gây thay đổi này nên chưa thể kết luận. *[Kiểm tra lại số người đi bộ trong `labels/round0.xml` trước khi giữ giả thuyết này.]*
- **Vòng 1 so với vòng 0:** mAP50 giảm 0,832 → 0,793 dù thêm 15 ảnh. `car` gần như giữ nguyên (0,947 → 0,944) nhưng nhận nhầm tăng 3 → 9. `truck` giảm 0,779 → 0,652 (TP 5 → 4, chỉ lệch 1 box trên 9 box test). `pedestrian` tăng nhẹ 0,768 → 0,783 (TP 5 → 7). Vì bộ test nhỏ, phần giảm chủ yếu đến từ 1 box `truck` và vài box `car` nhận nhầm, nên chưa đủ chứng cứ nói thêm nhãn làm model tệ đi. *[Cập nhật sau vòng 2.]*
- **Lỗi theo ID ảnh** (vòng 1, `results/round1/test_predictions.csv`, ngưỡng conf 0,25; ghép thủ công theo IoU ≥ 0,5 nên có thể lệch vài box so với `metrics.json`):
  - **Bỏ sót:** `d19_272.jpg` có hai `truck` lớn (cao 48 px và 36 px, ở mép trái ảnh) mà model không phát hiện. Giả thuyết: xe tải bị cắt ở mép ảnh và quá ít `truck` trong tập train (6 box ở vòng 1), nên model chưa học dạng xe tải nằm sát biên. Ví dụ khác: `d19_214.jpg` bỏ sót người đi bộ cao 17 px, sát ngưỡng 16 px.
  - **Nhận nhầm:** `d19_266.jpg` có `car` dự đoán với độ tin cậy 0,58 nhưng không khớp nhãn test nào. Giả thuyết: vật bị che hoặc ở xa, hình dạng giống xe nhưng nhãn test không gán (dưới 16 px hoặc hòa vào khối xe đỗ). Ví dụ nhầm lớp: `d19_070.jpg`, nhãn `truck` bị dự đoán thành `car` (0,66), có thể do xe tải nhỏ trông giống xe con khi chụp từ xa.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
