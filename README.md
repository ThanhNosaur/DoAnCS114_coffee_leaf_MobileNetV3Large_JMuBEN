# Phân loại bệnh lá cà phê ngoài trời (RoCoLe) — Frozen MobileNetV3-Large + SVM (RBF)

**Đồ án môn học:** Machine Learning (CS114.R11 — UIT, ĐHQG-HCM)  
**Sinh viên thực hiện:** Đặng Tuấn Thanh (24521617)  
**Giảng viên hướng dẫn:** Huỳnh Tấn Bối  

## 1. Tổng quan bài toán
Phân loại 3 trạng thái lá cà phê Robusta chụp trực tiếp ngoài trời bằng điện thoại (**RoCoLe**, 1.560 ảnh từ 390 cây):
- healthy (791 ảnh — 50,7%)
- 
ust (602 ảnh — 38,6%)
- 
ed_spider_mite (167 ảnh — 10,7%, tỷ lệ mất cân bằng 4,7:1)

## 2. Phương pháp
1. **Chia tập theo từng cây:** GroupShuffleSplit tỷ lệ 70% Train / 15% Validation / 15% Test (1.092 / 232 / 236 ảnh, **0 cây trùng lặp**).
2. **Trích xuất đặc trưng đóng băng:** MobileNetV3-Large (IMAGENET1K_V2, đóng băng trọng số) chuyển mỗi ảnh thành vector 960 chiều.
3. **Phân loại:** SVC(C=1.0, kernel='rbf', class_weight='balanced') (chọn C = 1.0 trên tập Validation theo Macro-F1).

![Pipeline](results/pipeline_svm.png)

## 3. Kết quả trên tập Test (n = 236 ảnh, 59 cây độc lập)
- **Validation (C = 1.0):** Accuracy = **83.19%**, Macro-F1 = **74.36%**
- **Test (
 = 236):** **Accuracy = 77.54%**, **Macro-F1 = 68.98%**, **Weighted-F1 = 78.06%**

| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| healthy | 89.08% | 89.08% | **89.08%** | 119 |
| 
ust | 77.78% | 70.79% | **74.12%** | 89 |
| 
ed_spider_mite | 38.89% | 50.00% | **43.75%** | 28 |

## 4. Phân tích lỗi & Hạn chế
- Phần lớn nhầm lẫn tập trung giữa 
ed_spider_mite và 
ust (12/28 ảnh 
ed_spider_mite bị dự đoán nhầm thành 
ust; 15/89 ảnh 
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
