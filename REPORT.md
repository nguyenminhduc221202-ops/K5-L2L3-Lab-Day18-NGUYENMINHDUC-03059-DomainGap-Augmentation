# Báo cáo Day 18

Mã số: 03059
Link fork GitHub: https://github.com/nguyenminhduc221202-ops/K5-L2L3-Lab-Day18-NGUYENMINHDUC-03059-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce RTX 3070 Ti (CUDA)

## 1. Dữ liệu và rà nhãn

Kết quả xuất nhãn từ lệnh `labels` ghi nhận:
- Tập `test` (24 ảnh thật): 112 `car`, 33 `person` (so với gán sẵn: giữ nguyên 143, chỉnh 0, thêm 2, xóa 0).
- Tập `train` (30 ảnh thật): 141 `car`, 11 `person` (so với gán sẵn: giữ nguyên 151, chỉnh 0, thêm 1, xóa 26).

Khi rà nhãn, lỗi phổ biến nhất của YOLO26x là gán nhầm phần nắp capo của xe chính (xe gắn camera) thành `car` và bỏ sót một số đối tượng nhỏ ở xa. Ví dụ ở ảnh `r011.jpg` (tập `test`), model gán sẵn bỏ sót 1 `person` nên mình đã vẽ bổ sung box; còn ở ảnh `r047.jpg` (tập `train`), model gán thừa box vào phần nắp capo xe chính nên mình đã xóa bỏ. Trường hợp khó quyết định nhất là các xe hoặc người ở rất xa có kích thước xấp xỉ ngưỡng 12×12 pixel hoặc bị che khuất phần lớn: phải phóng to ảnh để ước lượng kích thước phần nhìn thấy, chỉ giữ những đối tượng đủ rõ và đúng quy tắc.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 48.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.2 | 60.0 | 38.5 | 77.3 |
| synth_only | 51.5 | 50.3 | 52.7 | 100.0 |

Mô hình `synth_only` đạt 100.0 AP50 trên ảnh mô phỏng nhưng giảm mạnh xuống 51.5 AP50 trên ảnh thật (chênh 48.5 điểm), với Recall chỉ đạt 34.5%. Quan sát `results/synth_only_misses.jpg` cho thấy ở ảnh `r028.jpg`, mô hình nhận được xe lớn ở gần nhưng bỏ sót nhiều xe và người ở xa bên trái và phía sau; ở `r020.jpg`, mô hình bỏ sót xe van trắng bên trái. Khác biệt chính giữa ảnh thật và ảnh mô phỏng CARLA nằm ở ánh sáng tự nhiên, độ tương phản, bóng đổ, kết cấu mặt đường và sự đa dạng của các loại xe ngoài đời thực (như xe van, xe tải hộp).

## 3. Quá trình thử nghiệm

- **Lượt `thu1` (`real: 1`, `synth.count: 200`, không augment):** Giả thuyết rằng trộn 200 ảnh mô phỏng sẽ bù đắp tình trạng thiếu mẫu `person` trong 30 ảnh thật (chỉ có 11 `person`). Kết quả AP50 thật tăng từ 49.2 (`real_only`) lên **66.5** (`car`: 67.5, `person`: 65.5). Quyết định giữ mức trộn này làm mốc để thử giảm số lượng synth ở lượt sau.
- **Lượt `thu2` (`real: 1`, `synth.count: 100`, không augment):** Giả thuyết giảm còn 100 ảnh synth sẽ giảm nhiễu domain gap. Kết quả AP50 thật chỉ đạt **60.1** (`car`: 68.1, `person`: 52.1), thấp hơn `thu1` do ít mẫu `person` hơn. Quyết định quay lại dùng 200 ảnh synth như `thu1`.
- **Lượt `thu3` (`thu1` + `augment.fliplr: 0.5` — augmentation đơn giản):** Giả thuyết lật ngang giúp tăng đa dạng góc nhìn. Kết quả AP50 thật đạt **61.0** (`car`: 67.1, `person`: 55.0), giảm so với `thu1`. Quyết định thử sang augmentation nâng cao để thu hẹp domain gap màu sắc và kích thước vật thể.
- **Lượt `thu4` (`thu1` + `offline`: `copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_car: 2`, `paste_person: 2` — augmentation nâng cao):** Giả thuyết đổi phong cách FDA và dán vật thể nhỏ sẽ giúp ảnh synth giống ảnh thật hơn. Kết quả AP50 thật đạt **60.8** (`car`: 67.0, `person`: 54.5). Khi kiểm tra `results/thu4_augmented.jpg` và `results/thu4_batch.jpg`, thấy FDA tạo vệt lóa sáng mạnh trên ảnh đêm, một số vật thể dán đặt sát bánh xe buýt hoặc trên lan can, đồng thời thêm 200 bản sao synth làm loãng tỉ lệ 30 ảnh thật trong 400 bước. Quyết định không dùng bản sao offline mà chuyển sang lọc điều kiện ảnh synth.
- **Lượt `thu5` (`thu1` + lọc `synth.night: 0, fog: 0`):** Chọn lọc 200 ảnh trong số 224 ảnh mô phỏng ban ngày không sương mù với giả thuyết ảnh ban ngày sẽ gần với `test_real` hơn. Kết quả AP50 thật đạt **59.8** (`car`: 66.8, `person`: 52.9), giảm so với `thu1` do mất sự đa dạng ánh sáng/tương phản và thay đổi nhóm 200 ảnh được lấy mẫu. Kiểm tra `results/thu1_batch.jpg` cho thấy ảnh và box ở `thu1` giữ nguyên tự nhiên, rõ nét.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_only | 0+448+0 | 400 | 480 | 10 | 51.5 | 50.3 | 52.7 | 34.5 | 98.0 | 100.0 |
| real_only | 30+0+0 | 400 | 480 | 10 | 49.2 | 60.0 | 38.5 | 49.7 | 76.6 | 77.3 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 66.5 | 67.5 | 65.5 | 53.8 | 81.2 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 61.0 | 67.1 | 55.0 | 53.1 | 75.5 | 100.0 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 60.8 | 67.0 | 54.5 | 54.5 | 74.5 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.1 | 68.1 | 52.1 | 55.2 | 80.0 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 59.8 | 66.8 | 52.9 | 51.7 | 80.6 | 99.7 |

Cấu hình được chọn là **`thu1`** (`30+200+0`), đạt **66.5 AP50** trên 24 ảnh thật, cải thiện **+17.3 điểm AP50** so với baseline `real_only` (49.2). Giới hạn của kết quả này là toàn bộ các thử nghiệm đều được so sánh và chọn lọc trên cùng một tập **24 ảnh thật** (`test_real`), nên cấu hình thắng có thể phần nào khớp ngẫu nhiên với tập kiểm thử nhỏ này và cần được kiểm chứng thêm trên tập chấm riêng độc lập.
