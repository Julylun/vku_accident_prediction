import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# 1. Imports
cells.append(nbf.v4.new_markdown_cell("## 1. Khởi tạo & Đọc dữ liệu"))
cells.append(
    nbf.v4.new_code_cell("""import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import random

import seaborn as sns
import matplotlib.pyplot as plt
%matplotlib inline
plt.style.use('ggplot')

onefig_size = (10,4)
multifigs_size = (12,4)""")
)

# Load dataset
cells.append(
    nbf.v4.new_code_cell("""# Update to Colab path as requested
dataset_path = '/content/drive/MyDrive/02 HK2_2526/Final_MachineLearning/dataset_traffic_accident_prediction1.csv'
# For local testing, we fallback to local path if colab path doesn't exist
import os
if not os.path.exists(dataset_path):
    dataset_path = 'dataset_traffic_accident_prediction1.csv'

df = pd.read_csv(dataset_path)
df.head()""")
)

cells.append(nbf.v4.new_code_cell("""df.info()"""))
cells.append(nbf.v4.new_code_cell("""df.describe()"""))

# 2. EDA
cells.append(nbf.v4.new_markdown_cell("## 2. Phân tích Khám phá (EDA)"))
cells.append(nbf.v4.new_markdown_cell("### Phân phối Target Variable (`Accident`)"))
cells.append(
    nbf.v4.new_code_cell("""plt.figure(figsize=onefig_size)
sns.countplot(x='Accident', data=df)
plt.title('Distribution of Accident (Target Variable)')
plt.show()""")
)

cells.append(nbf.v4.new_markdown_cell("### Biến số học (Numerical Features)"))
cells.append(
    nbf.v4.new_code_cell("""numeric_features = ['Traffic_Density', 'Speed_Limit', 'Number_of_Vehicles', 'Driver_Alcohol', 'Driver_Age', 'Driver_Experience']

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, col in enumerate(numeric_features):
    sns.histplot(df[col].dropna(), kde=True, ax=axes[i//3, i%3])
    axes[i//3, i%3].set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()""")
)

cells.append(nbf.v4.new_markdown_cell("### Biến phân loại (Categorical Features)"))
cells.append(
    nbf.v4.new_code_cell("""categorical_features = ['Weather', 'Road_Type', 'Time_of_Day', 'Accident_Severity', 'Road_Condition', 'Vehicle_Type', 'Road_Light_Condition']

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
for i, col in enumerate(categorical_features):
    sns.countplot(x=col, hue='Accident', data=df, ax=axes[i//3, i%3])
    axes[i//3, i%3].set_title(f'{col} vs Accident')
    axes[i//3, i%3].tick_params(axis='x', rotation=45)

# Hide empty subplots
axes[2, 1].axis('off')
axes[2, 2].axis('off')
plt.tight_layout()
plt.show()""")
)

cells.append(
    nbf.v4.new_markdown_cell("""### Phân tích đa biến (Multi-variable Analysis)

*   **Variable `Driver_Age`, `Speed_Limit` with `Accident`**: Đánh giá xem sự kết hợp giữa độ tuổi tài xế và giới hạn tốc độ có tạo ra xu hướng tai nạn rõ rệt hơn không.
*   **Variable `Time_of_Day` with `Accident`**: Xem xét thời điểm nào trong ngày có rủi ro tai nạn cao.
*   **Variable `Road_Type` with `Accident`**: Phân tích loại đường phố kết hợp với tai nạn.
*   **Variable `Traffic_Density` with `Accident`**: Xem mật độ giao thông ảnh hưởng thế nào đến xác suất tai nạn.""")
)

cells.append(
    nbf.v4.new_code_cell("""# Variable Driver_Age, Speed_Limit with Accident
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Driver_Age', y='Speed_Limit', hue='Accident', data=df, alpha=0.6)
plt.title('Driver_Age & Speed_Limit vs Accident')
plt.show()""")
)

cells.append(
    nbf.v4.new_code_cell("""# Variable Time_of_Day with Accident
plt.figure(figsize=onefig_size)
sns.countplot(x='Time_of_Day', hue='Accident', data=df)
plt.title('Time_of_Day vs Accident')
plt.show()""")
)

cells.append(
    nbf.v4.new_code_cell("""# Variable Road_Type with Accident
plt.figure(figsize=onefig_size)
sns.countplot(x='Road_Type', hue='Accident', data=df)
plt.title('Road_Type vs Accident')
plt.show()""")
)

cells.append(
    nbf.v4.new_code_cell("""# Variable Traffic_Density with Accident
plt.figure(figsize=onefig_size)
sns.boxplot(x='Accident', y='Traffic_Density', data=df)
plt.title('Traffic_Density vs Accident')
plt.show()""")
)

cells.append(nbf.v4.new_markdown_cell("### Tương quan (Correlation Heatmap)"))
cells.append(
    nbf.v4.new_code_cell("""plt.figure(figsize=(10, 8))
corr = df[numeric_features + ['Accident']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()""")
)

# 3. Preprocessing
cells.append(nbf.v4.new_markdown_cell("## 3. Tiền xử lý dữ liệu & Thiết lập Pipeline"))
cells.append(
    nbf.v4.new_code_cell("""# Drop rows where target is missing
df = df.dropna(subset=['Accident']).reset_index(drop=True)

X = df.drop('Accident', axis=1)
y = df['Accident']""")
)

cells.append(
    nbf.v4.new_code_cell("""from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)""")
)

cells.append(
    nbf.v4.new_code_cell("""from sklearn.base import BaseEstimator, TransformerMixin

class DataFrameSelector(BaseEstimator, TransformerMixin):
    def __init__(self, attribute_names):
        self.attribute_names = attribute_names
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.attribute_names]""")
)

cells.append(
    nbf.v4.new_code_cell("""from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, RobustScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif

# Base pipeline for numeric features
num_pipeline_base = Pipeline([
    ('selector', DataFrameSelector(numeric_features)),
    ('imputer', SimpleImputer(strategy='median'))
])

# Base pipeline for categorical features
cat_pipeline_base = Pipeline([
    ('selector', DataFrameSelector(categorical_features)),
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])""")
)

# 4. Training
cells.append(nbf.v4.new_markdown_cell("## 4. Xây dựng Vòng lặp Huấn luyện"))
cells.append(
    nbf.v4.new_code_cell("""from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

sc_names = ["StandardScaler", "MinMaxScaler", "Normalizer", "RobustScaler"]
scs = [StandardScaler(), MinMaxScaler(), Normalizer(), RobustScaler()]

clf_names = ["LogisticRegression", "KNeighborsClassifier", "DecisionTreeClassifier", "RandomForestClassifier", "GradientBoostingClassifier"]
clfs = [
    LogisticRegression(max_iter=1000, random_state=42),
    KNeighborsClassifier(),
    DecisionTreeClassifier(random_state=42),
    RandomForestClassifier(random_state=42),
    GradientBoostingClassifier(random_state=42)
]""")
)

cells.append(
    nbf.v4.new_code_cell("""from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import time

results = []
importance_features = []
importance_feature_values = []
# Total features count (after encoding, still the same since we use OrdinalEncoder)
all_feature_names = numeric_features + categorical_features

for clf_name, clf in zip(clf_names, clfs):
    for sc_name, sc in zip(sc_names, scs):

        # Extend base pipelines with scalers
        num_pipeline = Pipeline([
            ('base', num_pipeline_base),
            ('scaler', sc)
        ])

        # We don't strictly need to scale categorical if they are ordinal, but we can merge them
        full_pipeline = FeatureUnion(transformer_list=[
            ("num_pipeline", num_pipeline),
            ("cat_pipeline", cat_pipeline_base),
        ])

        # Final pipeline structure
        pipe = Pipeline([
            ('features', full_pipeline),
            ('kbest', SelectKBest(score_func=f_classif, k=10)), # Select top 10 features
            ('classifier', clf)
        ])

        # Train
        start_time = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - start_time

        # Predict
        y_pred = pipe.predict(X_test)
        if hasattr(pipe.named_steps['classifier'], "predict_proba"):
            y_pred_proba = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
        else:
            auc = np.nan

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({
            "Classifier": clf_name,
            "Scaler": sc_name,
            "Accuracy": acc,
            "F1_Score": f1,
            "ROC_AUC": auc,
            "Train_Time": train_time
        })

        # Extract Feature Importances
        kbest_support = pipe.named_steps['kbest'].get_support()
        importance_features.append([clf_name, sc_name] + list(map(bool, kbest_support)))

        temp_if_values = None
        clf_model = pipe.named_steps['classifier']

        try:
            # For tree-based models
            temp_if_values = list(map(lambda x: f"{x:.4f}", clf_model.feature_importances_))
        except AttributeError:
            try:
                # For Logistic Regression
                temp_if_values = list(map(lambda x: f"{x:.4f}", clf_model.coef_[0]))
            except AttributeError:
                temp_if_values = ['N/A'] * sum(kbest_support)

        # Map values back to original feature length
        temp_series = pd.Series(kbest_support)
        # Convert to object type to mix strings and booleans safely
        temp_series = temp_series.astype(object)
        temp_series[temp_series == True] = temp_if_values
        temp_series[temp_series == False] = 'Omitted'

        importance_feature_values.append([clf_name, sc_name] + temp_series.to_list())""")
)

# 5. Output
cells.append(nbf.v4.new_markdown_cell("## 5. Tổng hợp Báo cáo (Output Reporting)"))
cells.append(
    nbf.v4.new_code_cell("""df_performance = pd.DataFrame(results)
df_performance = df_performance.sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
df_performance""")
)

cells.append(
    nbf.v4.new_code_cell("""# Trực quan hóa kết quả Performance
plt.figure(figsize=(14, 6))
sns.barplot(x="Classifier", y="ROC_AUC", hue="Scaler", data=df_performance)
plt.title("Model Comparison based on ROC_AUC")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()""")
)

cells.append(nbf.v4.new_markdown_cell("### Bảng Feature Importances"))
cells.append(
    nbf.v4.new_code_cell("""if_headers = ["Classifier", "Scaler"] + all_feature_names
df_if_values = pd.DataFrame(data=importance_feature_values, columns=if_headers)
df_if_values""")
)

nb.cells = cells
with open("Traffic_Accident_Modeling.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Notebook created successfully!")
