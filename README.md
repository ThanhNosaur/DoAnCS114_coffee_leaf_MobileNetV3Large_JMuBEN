# Phân loại Bệnh Lá Cà Phê Ngoài Thực Địa bằng HSV Color Features và SVM (RoCoLe)

Đồ án môn Máy học (CS114.R11 — UIT, GVHD: Huỳnh Tấn Bối, SV: Đặng Tuấn Thanh — 24521617).

## 1. Tổng quan phương pháp
- **Bộ dữ liệu:** RoCoLe (*Robusta Coffee Leaf Images Dataset*), **1,560 ảnh** chụp điện thoại trực tiếp ngoài vườn trên **390 cây cà phê**, gồm 3 lớp: healthy (791), 
ust (602), 
ed_spider_mite (167).
- **Chia tập:** GroupShuffleSplit theo mã cây vật lý C<x>P<y> (Train 70% = 1,092 / Val 15% = 232 / Test 15% = 236), đảm bảo 0 trùng mã cây giữa các tập.
- **Trích xuất đặc trưng (42 chiều):** Resize 224×224 → cắt **70% vùng trung tâm (Center ROI)** để giảm nhiễu nền → chuyển sang hệ màu **HSV** → **Color Histogram** (16 bin H + 10 bin S + 10 bin V = 36) + **Mean/Std** của 3 kênh (6).
- **Mô hình:** Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', class_weight='balanced'))]), tinh chỉnh siêu tham số C trên tập Validation (Best C = 5.0, Val Macro-F1 = 53.94%).
- **Thời gian chạy:** ~21 giây trên CPU (không cần GPU).

## 2. Kết quả trên tập Test độc lập ( = 236$)
| Lớp | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| healthy | 76.15% | 69.75% | **72.81%** | 119 |
| 
ust | 57.00% | 64.04% | **60.32%** | 89 |
| 
ed_spider_mite | 25.93% | 25.00% | 25.45% | 28 |
| **Accuracy** | | | **62.29%** | 236 |
| **Macro avg** | 53.02% | 52.93% | **52.86%** | 236 |
| **Weighted avg** | 62.97% | 62.29% | 62.48% | 236 |

## 3. Phân tích nguyên nhân & Hướng phát triển
- **Nhiễu nền & ánh sáng ngoài trời:** Đất nâu, bóng nắng và lá chồng chéo vẫn lọt vào vùng 70% trung tâm, làm lệch phân bố màu HSV.
- **Mất cân bằng lớp (4.7:1):** 
ed_spider_mite chỉ có 113 ảnh train nên ranh giới phân loại yếu.
- **Giới hạn của Color Histogram:** Chỉ đếm tỷ lệ màu, mất thông tin hình dạng và vị trí đốm bệnh.
- **Hướng phát triển:** Tách nền lá (Leaf Segmentation), bổ sung đặc trưng kết cấu (HOG/LBP) hoặc chuyển sang CNN (MobileNet) để học đặc trưng không gian.
