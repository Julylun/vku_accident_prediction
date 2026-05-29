# Kế hoạch Đào tạo Mô hình Dự đoán Tai nạn Giao thông (trainAI.plan.md)

## 1. Mục tiêu (Objective)
Dự đoán khả năng xảy ra tai nạn giao thông (Biến mục tiêu: `Accident` - Nhị phân: 0.0 hoặc 1.0) dựa trên thông tin về thời tiết, loại đường, mật độ giao thông, đặc điểm tài xế, v.v. Kế thừa và điều chỉnh style code của `File_5__Project_Source_Code.ipynb` (từ bài toán Regression sang Classification) để xây dựng pipeline tự động hóa quá trình thử nghiệm, đánh giá nhiều bộ chuyển đổi (Scalers) và mô hình (Classifiers) khác nhau.

## 2. Phân tích & Hướng xử lý Dữ liệu (Dataset Handling Strategy)
Dựa vào dữ liệu từ `dataset_traffic_accident_prediction1.csv`:
- **Biến mục tiêu (Target Variable):** `Accident` (0: Không tai nạn, 1: Có tai nạn) -> **Bài toán Binary Classification**.
- **Biến số học (Numerical Features):** `Traffic_Density`, `Speed_Limit`, `Number_of_Vehicles`, `Driver_Alcohol`, `Driver_Age`, `Driver_Experience`.
- **Biến phân loại (Categorical Features):** `Weather`, `Road_Type`, `Time_of_Day`, `Accident_Severity`, `Road_Condition`, `Vehicle_Type`, `Road_Light_Condition`.

### Các bước tiền xử lý (Preprocessing):
- **Xử lý dữ liệu bị thiếu (Missing Values):** Dữ liệu có chứa khoảng trống/khuyết thiếu (ví dụ: `Traffic_Density`, `Accident_Severity`, `Road_Condition`). 
  - *Numerical:* Điền khuyết bằng `median` hoặc `mean`.
  - *Categorical:* Điền khuyết bằng `mode` hoặc nhóm `'Unknown'`.
- **Đóng gói Pipeline (Feature Engineering Pipeline):** 
  - Tạo class `DataFrameSelector` để tách riêng biệt các luồng dữ liệu phân loại và số học.
  - Sử dụng `FeatureUnion` để ghép 2 luồng.
  - *Luồng Numerical:* Áp dụng các Scaler khác nhau như `StandardScaler`, `MinMaxScaler`, `RobustScaler`.
  - *Luồng Categorical:* Dùng `OrdinalEncoder` hoặc `OneHotEncoder` để số hóa biến chữ.
- **Lựa chọn đặc trưng (Feature Selection):** Sử dụng `SelectKBest` (với hàm `f_classif` thay vì `f_regression` ở File 5) để chọn ra k đặc trưng quan trọng nhất ảnh hưởng tới khả năng gây ra tai nạn.

## 3. Trực quan hóa Khám phá Dữ liệu (EDA & Visualization)
- **Kiểm tra Phân phối Target:** Biểu đồ tần suất (Countplot) xem bộ dữ liệu có bị mất cân bằng (Imbalanced) giữa lớp 0 và 1 không.
- **Biến số học:** Dùng Boxplot hoặc Histograms để xem phân phối của độ tuổi, kinh nghiệm lái xe đối với việc xảy ra tai nạn.
- **Biến phân loại:** Biểu đồ Barplot thể hiện tỉ lệ tai nạn xảy ra dựa trên thời tiết, loại đường, độ sáng...
- **Phân tích đa biến (Multi-variable Analysis - Nêu quan điểm):** Khám phá mối liên hệ sâu hơn giữa các biến số, kế thừa cách làm từ File 5, để đưa ra nhận định:
  - Variable `Driver_Age`, `Speed_Limit` with `Accident`
  - Variable `Time_of_Day` with `Accident`
  - Variable `Road_Type` with `Accident`
  - Variable `Traffic_Density` with `Accident`
- **Tương quan (Correlation):** Heatmap biểu diễn ma trận tương quan giữa các biến số với biến mục tiêu.

## 4. Xây dựng và Huấn luyện Mô hình (Model Training & Selection)
Theo style của File 5 (chạy lồng ghép vòng lặp giữa Scalers và Models), chúng ta sẽ setup:

### Các Scalers để thử nghiệm:
1. `StandardScaler`
2. `MinMaxScaler`
3. `RobustScaler`
4. `Normalizer`

### Các Models (đã chuyển đổi sang dạng Classifier):
1. `LogisticRegression` (Thay thế cho LinearRegression/Ridge)
2. `KNeighborsClassifier`
3. `DecisionTreeClassifier`
4. `RandomForestClassifier`
5. `GradientBoostingClassifier` hoặc `SVC`

### Các bước thực hiện lặp:
1. Chia dữ liệu thành tập Train / Test (`train_test_split`).
2. Chạy vòng lặp duyệt qua tất cả các cặp của `[Scalers]` x `[Classifiers]`.
3. Đánh giá mô hình trên tập Test sử dụng các Metric phân loại: **Accuracy, F1-Score, và ROC-AUC** (thay cho RMSE và R2).
4. Khai thác hệ số Feature Importance (`feature_importances_` đối với Tree-based models hoặc `coef_` đối với Logistic) tương tự File 5.

## 5. Kết xuất (Output)
- **Bảng Performance:** Dataframe chứa độ đo (Accuracy, F1, ROC-AUC) của từng cấu hình (Scaler + Model).
- **Bảng Feature Importances:** Dataframe (giống `df_if_values` trong File 5) cho thấy mỗi mô hình lựa chọn, sử dụng hoặc từ chối các feature nào và mức độ quan trọng là bao nhiêu.
- Hiển thị trực quan so sánh kết quả cuối cùng qua biểu đồ cột.

## 6. Checklist Thực thi (Implementation Checklist)
- [ ] **Khởi tạo & Đọc dữ liệu**
  - [ ] Import các thư viện cơ bản (Pandas, Numpy, Seaborn, Matplotlib) và tắt cảnh báo.
  - [ ] Load file `dataset_traffic_accident_prediction1.csv`.
  - [ ] Khám phá dữ liệu sơ bộ (`.head()`, `.info()`, `.describe()`).
- [ ] **Phân tích Khám phá (EDA)**
  - [ ] Kiểm tra mức độ mất cân bằng của biến mục tiêu `Accident` (Countplot).
  - [ ] Trực quan hóa phân phối biến số học (Histogram / Boxplot).
  - [ ] Trực quan hóa biến phân loại so với tỉ lệ xảy ra tai nạn (Barplot / Countplot).
  - [ ] Thực hiện phân tích đa biến và nêu quan điểm:
    - [ ] Variable `Driver_Age`, `Speed_Limit` with `Accident`
    - [ ] Variable `Time_of_Day` with `Accident`
    - [ ] Variable `Road_Type` with `Accident`
    - [ ] Variable `Traffic_Density` with `Accident`
  - [ ] Vẽ biểu đồ Heatmap xem ma trận tương quan.
- [ ] **Tiền xử lý dữ liệu & Thiết lập Pipeline**
  - [ ] Tách `X`, `y` và chia cột `numeric_features`, `categorical_features`.
  - [ ] Xử lý Missing values (SimpleImputer cho cả 2 loại biến).
  - [ ] Khởi tạo class `DataFrameSelector` và bước Encode.
  - [ ] Định nghĩa `FeatureUnion` để ghép luồng xử lý số và chữ.
  - [ ] Áp dụng `SelectKBest` (với `f_classif`).
  - [ ] Chia dữ liệu Train/Test (`train_test_split`).
- [ ] **Xây dựng Vòng lặp Huấn luyện**
  - [ ] Khởi tạo mảng Scalers (`Standard`, `MinMax`, `Normalizer`, `Robust`).
  - [ ] Khởi tạo mảng Models (`LogisticRegression`, `KNeighbors`, `DecisionTree`, `RandomForest`, `GradientBoosting`/`SVC`).
  - [ ] Xây dựng vòng lặp lồng nhau (2 vòng for) và fit Pipeline.
- [ ] **Đánh giá & Trích xuất Đặc trưng**
  - [ ] Dự đoán và tính toán: **Accuracy, F1-Score, ROC-AUC**.
  - [ ] Truy xuất `feature_importances_` hoặc `coef_`.
  - [ ] Lưu lại trạng thái của các feature vào mảng `importance_feature_values`.
- [ ] **Tổng hợp Báo cáo**
  - [ ] Tạo và trực quan hóa DataFrame `df_performance`.
  - [ ] Tạo DataFrame `df_if_values` (Bảng Feature Importances) theo phong cách File_5.
