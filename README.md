# Phân loại bệnh lá cà phê ngoài trời (RoCoLe) — Frozen MobileNetV3-Large + SVM (RBF)

**Đồ án môn học:** Machine Learning (CS114.R11 — UIT, ĐHQG-HCM)  
**Sinh viên thực hiện:** Đặng Tuấn Thanh (24521617)  
**Giảng viên hướng dẫn:** Huỳnh Tấn Bối  

## 1. Tổng quan bài toán
Phân loại 3 trạng thái lá cà phê Robusta chụp trực tiếp ngoài trời bằng điện thoại (**RoCoLe**, 1.560 ảnh, 390 cây):
- healthy (791 ảnh)
- 
ust (602 ảnh)
- 
ed_spider_mite (167 ảnh — lớp thiểu số, tỷ lệ mất cân bằng 4,7:1)

## 2. Phương pháp (Transfer Learning Option 1)
1. **Chia tập theo mã cây (plant_id):** GroupShuffleSplit tỷ lệ 70% Train / 15% Val / 15% Test (1.092 / 232 / 236 ảnh, **0 cây trùng lặp**).
2. **Trích xuất đặc trưng đóng băng:** Dùng MobileNetV3-Large (IMAGENET1K_V2, đóng băng trọng số) biến mỗi ảnh thành vector 960 chiều — phù hợp với tập Train nhỏ để tránh overfitting.
3. **Chuẩn hóa & Phân loại:** Normalizer(norm='l2') + SVC(C=1.0, kernel='rbf', class_weight='balanced') (chọn C = 1.0 trên tập Validation).

![Pipeline](results/pipeline_svm.png)

## 3. Kết quả trên tập Test (n = 236 ảnh, 59 cây hoàn toàn mới)
- **Validation (C = 1.0):** Accuracy = **81.90%**, Macro-F1 = **72.56%**
- **Test (
 = 236):** **Accuracy = 75.85%**, **Macro-F1 = 67.89%**, **Weighted-F1 = 76.61%**

| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| healthy | 88.89% | 87.39% | **88.14%** | 119 |
| 
ust | 75.95% | 67.42% | **71.43%** | 89 |
| 
ed_spider_mite | 37.50% | 53.57% | **44.12%** | 28 |

## 4. Phân tích lỗi & Hạn chế
- Phần lớn nhầm lẫn tập trung giữa 
ed_spider_mite và 
ust (11/28 ảnh 
ed_spider_mite bị dự đoán nhầm thành 
ust; 18/89 ảnh 
ust bị nhầm thành 
ed_spider_mite).
- Nguyên nhân khách quan: mất cân bằng dữ liệu 4.7:1 (chỉ 28 ảnh 
ed_spider_mite ở Test), triệu chứng đốm vàng nâu do nhện đỏ dưới nắng ngoài trời rất gần với bệnh gỉ sắt giai đoạn sớm, và đặc trưng ImageNet đóng băng chưa được tinh chỉnh riêng cho lá cà phê.

## 5. Cấu trúc repository
- 
ocole_mnv3_svm.ipynb: Notebook chạy toàn bộ pipeline.
- 
esults/: Toàn bộ biểu đồ (pipeline_svm.png, al_tuning_C.png, confusion_matrix.png, misclassified.png, 
aw_samples.png, class_distribution.png) và bảng kết quả (metrics.json, classification_report.csv, al_tuning.csv, split_manifest.csv, 	est_predictions.csv).
