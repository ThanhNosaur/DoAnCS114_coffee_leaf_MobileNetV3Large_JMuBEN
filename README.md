# Phân loại bệnh lá cà phê ngoài trời

**Đồ án cuối kỳ môn học:** Machine Learning (`CS114.R11` — Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM)  
**Sinh viên thực hiện:** Đặng Tuấn Thanh (`24521617`)  
**Giảng viên hướng dẫn:** Huỳnh Tấn Bối  

---

## 1. Giới thiệu bài toán (Introduction)
Xây dựng mô hình phân loại tự động 3 trạng thái lá cà phê Robusta từ ảnh chụp điện thoại ngoài trời:
- **Input:** Ảnh màu RGB chụp lá cà phê ngoài trời (chuẩn hóa về kích thước `224 x 224 x 3`).
- **Output:** Nhãn dự đoán thuộc 1 trong 3 lớp: `healthy`, `rust`, `red_spider_mite`.

## 2. Bộ dữ liệu (Dataset — RoCoLe)
Sử dụng bộ ảnh thực địa **RoCoLe** (*Robusta Coffee Leaf*), gồm **1.560 ảnh** thu thập từ **390 cây cà phê Robusta**:

| Lớp | Số ảnh | Tỷ lệ |
| :--- | :---: | :---: |
| `healthy` | 791 | 50,7% |
| `rust` | 602 | 38,6% |
| `red_spider_mite` | 167 | 10,7% |
| **Tổng cộng** | **1.560** | **100%** |

- **Class Imbalance:** Tỷ lệ giữa `healthy` và `red_spider_mite` là **4,7:1**, nên chọn **Macro-F1** làm Evaluation Metric chính bên cạnh Accuracy.
- **Chia tập theo từng cây (`GroupShuffleSplit`):** Tỷ lệ **70% Train / 15% Validation / 15% Test** (`1.092 / 232 / 236` ảnh tương ứng `273 / 58 / 59` cây), đảm bảo **0 cây trùng lặp** giữa các tập.

## 3. Phương pháp (Methodology)
1. **Image Preprocessing:** `Resize(232)` -> `CenterCrop(224)` -> `ToTensor()` -> `Normalize` theo mean/std của ImageNet.
2. **Feature Extraction (Frozen MobileNetV3-Large):** Sử dụng Pretrained Backbone `MobileNetV3-Large` (`IMAGENET1K_V2`), bỏ lớp phân loại cuối và đóng băng toàn bộ trọng số để thu Feature Vector **960 chiều**.
3. **Classification (Support Vector Machine — SVM):** Huấn luyện `SVC(C=1.0, kernel='rbf', class_weight='balanced')` với nhân **Radial Basis Function (RBF)**, chiến lược đa lớp **One-vs-One (OvO)** và tinh chỉnh siêu tham số `C` trên tập Validation theo Macro-F1.

![Pipeline](results/pipeline_svm.png)

## 4. Kết quả thực nghiệm (Evaluation)
- **Validation (`C = 1.0`):** Accuracy = **83,19%**, Macro-F1 = **74,36%**
- **Test (`n = 236` ảnh, 59 cây độc lập):**
  - **Accuracy:** **77,54%** (`183 / 236` ảnh đúng)
  - **Macro-F1:** **68,98%**
  - **Weighted-F1:** **78,06%**

| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `healthy` | 89,08% | 89,08% | **89,08%** | 119 |
| `rust` | 77,78% | 70,79% | **74,12%** | 89 |
| `red_spider_mite` | 38,89% | 50,00% | **43,75%** | 28 |

<p align="center">
  <img src="results/val_tuning_C.png" width="54%" />
  <img src="results/confusion_matrix.png" width="42%" />
</p>

## 5. Phân tích lỗi và hướng phát triển
- **Lỗi chính:** Phần lớn nhầm lẫn tập trung giữa `red_spider_mite` và `rust` (12/28 ảnh `red_spider_mite` bị dự đoán nhầm thành `rust`; 15/89 ảnh `rust` bị nhầm thành `red_spider_mite`).
- **Nguyên nhân:** Class Imbalance `4,7:1` (lớp `red_spider_mite` chỉ có 28 ảnh ở Test), triệu chứng đốm vàng nâu do nhện đỏ ngoài nắng rất gần với gỉ sắt giai đoạn sớm, và đặc trưng ImageNet đóng băng chưa được tinh chỉnh riêng cho vết bệnh lá.
- **Future Work:** Thu thập thêm ảnh cho lớp thiểu số `red_spider_mite`, fine-tuning toàn bộ backbone kết hợp Data Augmentation & Early Stopping khi dữ liệu lớn hơn, và tách nền lá / phát hiện vùng tổn thương trước khi phân loại.

## 6. Cấu trúc repository
- `rocole_mnv3_svm.ipynb`: Notebook chạy toàn bộ quy trình chia tập, trích xuất đặc trưng, tinh chỉnh `C` và đánh giá Test (đã lưu sẵn output của lần chạy).
- `results/`:
  - Biểu đồ: `pipeline_svm.png`, `raw_samples.png`, `class_distribution.png`, `val_tuning_C.png`, `confusion_matrix.png`, `misclassified.png`.
  - Kết quả số liệu: `metrics.json`, `classification_report.csv`, `val_tuning.csv`, `split_manifest.csv`, `test_predictions.csv`.

## 7. Cách chạy lại (Reproduce)
1. **Tải dữ liệu:** [RoCoLe trên Kaggle](https://www.kaggle.com/datasets/nirmalsankalana/rocole-a-robusta-coffee-leaf-images-dataset) (bản gốc: Parraga-Alava et al., Mendeley Data, [doi:10.17632/c5yvn32dzg.2](https://doi.org/10.17632/c5yvn32dzg.2)).
2. **Đặt dữ liệu** vào thư mục `data_rocole/` cạnh notebook, giữ nguyên 3 thư mục lớp:
   ```
   data_rocole/
   ├── coffee___healthy/          (791 ảnh)
   ├── coffee___red_spider_mite/  (167 ảnh)
   └── coffee___rust/             (602 ảnh)
   ```
   Mã cây được lấy từ tên file (ví dụ `C12P14E1.jpg` → cây `C12P14`) để chia tập theo từng cây.
3. **Cài thư viện:**
   ```bash
   pip install torch torchvision scikit-learn pandas numpy pillow jupyter
   ```
4. **Chạy** `rocole_mnv3_svm.ipynb` từ đầu đến cuối (chạy được cả trên CPU). Với `SEED = 42`, kết quả tái lập đúng: Test Accuracy **77,54%**, Macro-F1 **68,98%**, `C = 1.0`.
