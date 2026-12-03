# Phân loại bệnh lá cà phê ngoài trời (RoCoLe) — Transfer Learning (Option 1): SVM vs Random Forest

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
2. **Trích xuất đặc trưng đóng băng (Frozen Feature Extraction):** Dùng MobileNetV3-Large (IMAGENET1K_V2, đóng băng trọng số) biến mỗi ảnh thành vector 960 chiều — phù hợp với tập Train nhỏ để tránh overfitting.
3. **So sánh 2 bộ phân loại:**
   - **SVM (RBF Kernel) + L2 Normalization:** Normalizer(norm='l2') + SVC(C=1.0, kernel='rbf', class_weight='balanced') (chọn C=1.0 trên Validation).
   - **Random Forest:** RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced') (chọn max_depth=12 trên Validation).

![Pipeline](results/pipeline_option1.png)

## 3. Kết quả trên tập Test (n = 236 ảnh, 59 cây hoàn toàn mới)

| Chỉ số | SVM (RBF, C=1.0) + L2 Norm | Random Forest (300 cây, depth=12) |
| :--- | :---: | :---: |
| Validation Accuracy / Macro-F1 | 81.90% / **72.56%** | 82.76% / 70.42% |
| **Test Accuracy** | **75.85%** | 75.00% |
| **Test Macro-F1** | **67.89%** | 59.56% |
| Test Weighted-F1 | **76.61%** | 72.93% |
| healthy F1 (=119$) | **88.14%** | 86.42% |
| 
ust F1 (=89$) | **71.43%** | 71.20% |
| 
ed_spider_mite F1 (=28$) | **44.12%** (Recall 53.57%) | 21.05% (Recall 14.29%) |

![Model Comparison](results/model_comparison.png)

## 4. Nhận xét & Phân tích lỗi
- **SVM vượt Random Forest +8.33% Macro-F1** dù Accuracy gần tương đương: Random Forest chỉ nhận đúng 4/28 ảnh 
ed_spider_mite (nhầm 22 ảnh sang 
ust), trong khi SVM nhận đúng 15/28 ảnh (F1 tăng hơn 2 lần).
- **Lý do lỗi còn lại:** Mất cân bằng lớp 4.7:1 (chỉ 28 ảnh 
ed_spider_mite ở Test), triệu chứng đốm vàng nâu do nhện đỏ dưới nắng ngoài trời rất gần với bệnh gỉ sắt giai đoạn sớm, và đặc trưng ImageNet đóng băng chưa được fine-tune riêng cho lá cà phê.

## 5. Cấu trúc repository
- 
ocole_svm_rf.ipynb: Notebook chạy toàn bộ pipeline.
- 
esults/: Toàn bộ biểu đồ (pipeline_option1.png, al_tuning_svm_rf.png, model_comparison.png, confusion_matrix_compare.png, misclassified_svm.png, 
aw_samples.png, class_distribution.png) và bảng kết quả (metrics.json, classification_report_svm.csv, classification_report_rf.csv, al_tuning_svm.csv, al_tuning_rf.csv, split_manifest.csv, 	est_predictions.csv).
