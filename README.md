# Phân loại bệnh lá cà phê ngoài trời (RoCoLe) — Frozen MobileNetV3-Large + Logistic Regression

**Đồ án môn học:** Machine Learning (CS114.R11 — UIT, ĐHQG-HCM)  
**Sinh viên thực hiện:** Đặng Tuấn Thanh (24521617)  
**Giảng viên hướng dẫn:** Huỳnh Tấn Bối  

## 1. Tổng quan bài toán
Xây dựng pipeline phân loại 3 trạng thái lá cà phê Robusta chụp trực tiếp ngoài trời bằng điện thoại (**RoCoLe**, 1.560 ảnh, 390 cây):
- healthy (791 ảnh)
- 
ust (602 ảnh)
- 
ed_spider_mite (167 ảnh — lớp thiểu số, tỷ lệ mất cân bằng 4,7:1)

## 2. Phương pháp
1. **Chia tập theo từng cây (plant_id):** Dùng GroupShuffleSplit theo mã cây C<x>P<y> (70% Train / 15% Val / 15% Test, 0 cây trùng lặp giữa các tập).
2. **Trích xuất đặc trưng đóng băng (Frozen Feature Extraction):** Dùng MobileNetV3-Large (IMAGENET1K_V2, đóng băng trọng số, không cần huấn luyện mạng CNN) để biến mỗi ảnh thành vector 960 chiều.
3. **Chuẩn hóa & Phân loại tuyến tính:** Normalizer(norm='l2') + LogisticRegression(C=2.0, class_weight='balanced') — chỉ tinh chỉnh đúng 1 siêu tham số C trên tập Validation.

![Pipeline](results/pipeline_logreg.png)

## 3. Kết quả trên tập Test (n = 236 ảnh, cây hoàn toàn mới)

| Mô hình (cùng tập chia theo cây) | Test Accuracy | Test Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| Baseline: 42-dim HSV + SVM (RBF) | 62.29% | 52.86% | — |
| **Frozen MobileNetV3-Large + L2 Norm + Logistic Regression (C=2.0)** | **77.97%** | **69.18%** | **78.57%** |

### Kết quả chi tiết theo từng lớp
| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| healthy | 89.92% | 89.92% | **89.92%** | 119 |
| 
ust | 78.75% | 70.79% | **74.56%** | 89 |
| 
ed_spider_mite | 37.84% | 50.00% | **43.08%** | 28 |

## 4. Phân tích lỗi & Hạn chế
- Phần lớn nhầm lẫn tập trung giữa 
ed_spider_mite và 
ust (12/28 ảnh 
ed_spider_mite bị dự đoán nhầm thành 
ust, 16/89 ảnh 
ust bị nhầm thành 
ed_spider_mite).
- Nguyên nhân khách quan: lớp 
ed_spider_mite chỉ có 167 mẫu toàn tập (chỉ 28 mẫu ở Test), tổn thương dạng đốm vàng nâu trên ảnh chụp ngoài trời có nền đất/ánh sáng phức tạp rất gần với giai đoạn đầu của 
ust, và feature extractor đóng băng chưa được tinh chỉnh riêng cho triệu chứng bệnh lá.

## 5. Cấu trúc repository
- 
ocole_logreg.ipynb: Notebook chạy toàn bộ pipeline (từ chia tập, trích xuất đặc trưng, tune C, đến xuất biểu đồ và đánh giá Test).
- 
esults/: Toàn bộ biểu đồ (pipeline_logreg.png, al_tuning_C.png, confusion_matrix.png, misclassified.png, 
aw_samples.png, class_distribution.png) và bảng kết quả (metrics.json, classification_report.csv, al_tuning.csv, split_manifest.csv, 	est_predictions.csv).
