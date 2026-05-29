import io
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Cau hinh trang
st.set_page_config(page_title="Dự đoán Tai nạn Giao thông")

plt.style.use("ggplot")
onefig_size = (10, 4)
multifigs_size = (12, 4)


@st.cache_data
def load_data():
    return pd.read_csv("dataset/dataset_traffic_accident_prediction1.csv")


@st.cache_data
def get_clean_data(df):
    df_clean = df.copy()
    for col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    dup_ind = df_clean.duplicated()
    df_clean = df_clean[dup_ind == False]

    df_clean["Number_of_Vehicles"] = df_clean["Number_of_Vehicles"].astype("int")
    df_clean["Driver_Age"] = df_clean["Driver_Age"].astype("int")
    df_clean["Driver_Experience"] = df_clean["Driver_Experience"].astype("int")
    df_clean["Accident"] = df_clean["Accident"].astype("int")
    df_clean["Driver_Alcohol"] = df_clean["Driver_Alcohol"].astype("int")
    df_clean["Speed_Limit"] = df_clean["Speed_Limit"].astype("int")
    df_clean["Traffic_Density"] = df_clean["Traffic_Density"].astype("int")
    return df_clean


try:
    data = load_data()
except Exception as e:
    st.error(
        "Khong the tai du lieu. Vui long kiem tra lai duong dan dataset/dataset_traffic_accident_prediction1.csv"
    )
    st.stop()

# Thanh dieu huong
menu = [
    "Tổng quan dữ liệu",
    "Làm sạch dữ liệu",
    "Phân tích khám phá",
    "Huấn luyện mô hình",
    "Dự đoán",
]
choice = st.sidebar.radio("Danh mục", menu)

if choice == "Tổng quan dữ liệu":
    st.title("Tổng quan dữ liệu")
    st.write("Dữ liệu gốc được tải từ hệ thống cục bộ:")
    st.dataframe(data.head())

    st.write("Thông tin các biến:")
    buffer = io.StringIO()
    data.info(buf=buffer)
    st.text(buffer.getvalue())

    st.write("Thống kê mô tả các biến số:")
    st.dataframe(data.describe())

elif choice == "Làm sạch dữ liệu":
    st.title("Làm sạch dữ liệu")

    st.subheader("Dữ liệu thiếu (Missing Data)")
    missing_pct = data.isnull().sum() * 100 / data.shape[0]
    st.write("Tỷ lệ phần trăm dữ liệu thiếu:")
    st.dataframe(missing_pct[missing_pct > 0])

    st.write("Thực hiện điền dữ liệu thiếu bằng giá trị xuất hiện nhiều nhất (mode).")

    st.subheader("Dữ liệu trùng lặp (Duplicated Data)")
    dup_ind = data.duplicated()
    st.write(f"So luong du lieu trung lap: {dup_ind.sum()}")
    st.write("Thực hiện xóa các dữ liệu trùng lặp.")

    st.subheader("Định dạng kiểu dữ liệu")
    st.write("Chuyển các biến số từ dạng số thực (float) sang số nguyên (int).")

    df_clean = get_clean_data(data)

    st.write("Dữ liệu sau khi làm sạch:")
    st.dataframe(df_clean.head())

    buffer = io.StringIO()
    df_clean.info(buf=buffer)
    st.text(buffer.getvalue())

elif choice == "Phân tích khám phá":
    st.title("Phân tích khám phá dữ liệu (EDA)")
    df_clean = get_clean_data(data)

    st.subheader("Biến mục tiêu (Prediction Variable)")
    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.countplot(x="Accident", data=df_clean, ax=axs[0])
    axs[0].set_title("Tai nạn xảy ra")
    df_clean["Accident"].value_counts().plot.pie(autopct="%1.1f%%", ax=axs[1])
    axs[1].set_title("Tỷ lệ phần trăm tai nạn xảy ra")
    st.pyplot(fig)

    st.subheader("Các biến dạng số (Numerical Variables)")
    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.histplot(x="Driver_Age", data=df_clean, ax=axs[0], bins=20)
    axs[0].set_title("Phân bố tuổi của tài xế")
    sns.histplot(x="Driver_Experience", data=df_clean, ax=axs[1], bins=20)
    axs[1].set_title("Phân bố kinh nghiệm lái xe")
    st.pyplot(fig)

    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.histplot(x="Speed_Limit", data=df_clean, ax=axs[0], bins=15)
    axs[0].set_title("Phân bố giới hạn tốc độ")
    sns.countplot(x="Number_of_Vehicles", data=df_clean, ax=axs[1])
    axs[1].set_title("Số lượng phương tiện")
    st.pyplot(fig)

    st.subheader("Các biến phân loại (Categorical Variables)")
    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.countplot(x="Road_Type", data=df_clean, ax=axs[0])
    axs[0].set_title("Phân bố loại đường")
    df_clean["Road_Condition"].value_counts().plot.pie(autopct="%1.1f%%", ax=axs[1])
    axs[1].set_title("Tình trạng đường")
    st.pyplot(fig)

    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.countplot(x="Weather", data=df_clean, ax=axs[0])
    axs[0].set_title("Phân bố thời tiết")
    df_clean["Time_of_Day"].value_counts().plot.pie(autopct="%1.1f%%", ax=axs[1])
    axs[1].set_title("Thời gian trong ngày")
    st.pyplot(fig)

    fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)
    sns.countplot(x="Driver_Alcohol", data=df_clean, ax=axs[0])
    axs[0].set_title("Tiêu thụ rượu bia (0 = Không, 1 = Có)")
    df_clean["Vehicle_Type"].value_counts().plot.pie(autopct="%1.1f%%", ax=axs[1])
    axs[1].set_title("Loại phương tiện")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=onefig_size)
    sns.countplot(x="Accident_Severity", data=df_clean, ax=ax)
    ax.set_title("Mức độ nghiêm trọng của tai nạn")
    st.pyplot(fig)

elif choice == "Huấn luyện mô hình":
    st.title("Huấn luyện mô hình")
    df_clean = get_clean_data(data)

    st.write("Tiến hành mã hóa các biến phân loại và chia tập dữ liệu...")
    df_fe = df_clean.copy()
    columns = [
        "Weather",
        "Road_Type",
        "Time_of_Day",
        "Road_Condition",
        "Vehicle_Type",
        "Road_Light_Condition",
        "Accident_Severity",
    ]

    encoders = {}
    for i in columns:
        encoders[i] = LabelEncoder()
        df_fe[i] = encoders[i].fit_transform(df_fe[i])

    X = df_fe.drop(columns=["Accident"])
    y = df_fe["Accident"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    if st.button("Bắt đầu huấn luyện và lưu mô hình"):
        os.makedirs("models", exist_ok=True)
        joblib.dump(encoders, "models/label_encoders.joblib")
        st.write("Đã lưu các bộ mã hóa (Label Encoders).")

        clfs = [
            ("LogisticRegression", LogisticRegression(random_state=42, max_iter=1000)),
            ("KNeighborsClassifier", KNeighborsClassifier()),
            ("DecisionTreeClassifier", DecisionTreeClassifier(random_state=42)),
            ("RandomForestClassifier", RandomForestClassifier(random_state=42)),
            ("GradientBoostingClassifier", GradientBoostingClassifier(random_state=42)),
        ]

        scalers = [
            ("StandardScaler", StandardScaler()),
            ("MinMaxScaler", MinMaxScaler()),
        ]

        results = []
        best_model_name = None
        best_accuracy = 0
        best_pipeline = None
        best_y_pred = None

        progress_bar = st.progress(0)
        total_steps = len(clfs) * len(scalers)
        step = 0

        for clf_name, clf in clfs:
            for scaler_name, scaler in scalers:
                pipeline = Pipeline([("scaler", scaler), ("classifier", clf)])

                pipeline.fit(X_train, y_train)

                model_filename = f"models/{clf_name}_{scaler_name}.joblib"
                joblib.dump(pipeline, model_filename)

                train_acc = accuracy_score(y_train, pipeline.predict(X_train))
                y_pred = pipeline.predict(X_test)
                test_acc = accuracy_score(y_test, y_pred)

                results.append(
                    {
                        "Classifier": clf_name,
                        "Scaler": scaler_name,
                        "Train Accuracy": train_acc,
                        "Test Accuracy": test_acc,
                    }
                )

                if test_acc > best_accuracy:
                    best_accuracy = test_acc
                    best_model_name = f"{clf_name} voi {scaler_name}"
                    best_pipeline = pipeline
                    best_y_pred = y_pred

                step += 1
                progress_bar.progress(step / total_steps)

        st.success("Hoàn thành huấn luyện!")
        df_result = pd.DataFrame(results).sort_values(
            by="Test Accuracy", ascending=False
        )
        st.dataframe(df_result)

        st.write(f"Mo hinh tot nhat: **{best_model_name}**")
        st.text("Báo cáo phân loại (Classification Report):")
        st.text(classification_report(y_test, best_y_pred))

elif choice == "Dự đoán":
    st.title("Dự đoán Tai nạn Giao thông")

    if not os.path.exists("models") or not os.path.exists(
        "models/label_encoders.joblib"
    ):
        st.warning(
            "Bạn cần huấn luyện mô hình và lưu lại trước khi sử dụng tính năng dự đoán."
        )
    else:
        model_files = [
            f
            for f in os.listdir("models")
            if f.endswith(".joblib") and f != "label_encoders.joblib"
        ]
        if not model_files:
            st.warning("Không tìm thấy mô hình nào trong thư mục models.")
        else:
            selected_model_file = st.selectbox("Chọn mô hình để dự đoán:", model_files)

            encoders = joblib.load("models/label_encoders.joblib")
            pipeline = joblib.load(f"models/{selected_model_file}")

            df_clean = get_clean_data(data)

            st.subheader("Hoặc chọn mẫu dữ liệu có sẵn từ Dataset để thử nghiệm")
            if "sample_df" not in st.session_state:
                st.session_state.sample_df = df_clean.sample(
                    5, random_state=np.random.randint(0, 10000)
                ).reset_index(drop=True)

            if st.button("🔄 Tạo mẫu dữ liệu mới"):
                st.session_state.sample_df = df_clean.sample(
                    5, random_state=np.random.randint(0, 10000)
                ).reset_index(drop=True)

            st.write(
                "*(Click vào ô vuông ở cột đầu tiên của bảng dưới đây để chọn một dòng dữ liệu làm mẫu)*"
            )
            event = st.dataframe(
                st.session_state.sample_df,
                on_select="rerun",
                selection_mode="single-row",
                use_container_width=True,
            )

            selected_row = None
            if event.selection.rows:
                selected_idx = event.selection.rows[0]
                selected_row = st.session_state.sample_df.iloc[selected_idx]

            st.markdown("---")
            st.subheader("Nhập thông tin dự đoán")
            col1, col2 = st.columns(2)

            with col1:
                weather_opts = df_clean["Weather"].unique().tolist()
                idx_weather = (
                    weather_opts.index(selected_row["Weather"])
                    if selected_row is not None
                    else 0
                )
                Weather = st.selectbox(
                    "Thời tiết (Weather)", weather_opts, index=idx_weather
                )

                road_opts = df_clean["Road_Type"].unique().tolist()
                idx_road = (
                    road_opts.index(selected_row["Road_Type"])
                    if selected_row is not None
                    else 0
                )
                Road_Type = st.selectbox(
                    "Loại đường (Road_Type)", road_opts, index=idx_road
                )

                time_opts = df_clean["Time_of_Day"].unique().tolist()
                idx_time = (
                    time_opts.index(selected_row["Time_of_Day"])
                    if selected_row is not None
                    else 0
                )
                Time_of_Day = st.selectbox(
                    "Thời gian trong ngày (Time_of_Day)", time_opts, index=idx_time
                )

                cond_opts = df_clean["Road_Condition"].unique().tolist()
                idx_cond = (
                    cond_opts.index(selected_row["Road_Condition"])
                    if selected_row is not None
                    else 0
                )
                Road_Condition = st.selectbox(
                    "Tình trạng đường (Road_Condition)", cond_opts, index=idx_cond
                )

                veh_opts = df_clean["Vehicle_Type"].unique().tolist()
                idx_veh = (
                    veh_opts.index(selected_row["Vehicle_Type"])
                    if selected_row is not None
                    else 0
                )
                Vehicle_Type = st.selectbox(
                    "Loại phương tiện (Vehicle_Type)", veh_opts, index=idx_veh
                )

                light_opts = df_clean["Road_Light_Condition"].unique().tolist()
                idx_light = (
                    light_opts.index(selected_row["Road_Light_Condition"])
                    if selected_row is not None
                    else 0
                )
                Road_Light_Condition = st.selectbox(
                    "Tình trạng ánh sáng (Road_Light_Condition)",
                    light_opts,
                    index=idx_light,
                )

                sev_opts = df_clean["Accident_Severity"].unique().tolist()
                idx_sev = (
                    sev_opts.index(selected_row["Accident_Severity"])
                    if selected_row is not None
                    else 0
                )
                Accident_Severity = st.selectbox(
                    "Mức độ nghiêm trọng (Accident_Severity)", sev_opts, index=idx_sev
                )

            with col2:
                val_traffic = (
                    int(selected_row["Traffic_Density"])
                    if selected_row is not None
                    else int(df_clean["Traffic_Density"].mode()[0])
                )
                Traffic_Density = st.number_input(
                    "Mật độ giao thông (Traffic_Density)", value=val_traffic
                )

                val_speed = (
                    int(selected_row["Speed_Limit"])
                    if selected_row is not None
                    else int(df_clean["Speed_Limit"].mode()[0])
                )
                Speed_Limit = st.number_input(
                    "Giới hạn tốc độ (Speed_Limit)", value=val_speed
                )

                val_veh_num = (
                    int(selected_row["Number_of_Vehicles"])
                    if selected_row is not None
                    else int(df_clean["Number_of_Vehicles"].mode()[0])
                )
                Number_of_Vehicles = st.number_input(
                    "Số lượng phương tiện (Number_of_Vehicles)", value=val_veh_num
                )

                val_alcohol = (
                    int(selected_row["Driver_Alcohol"])
                    if selected_row is not None
                    else 0
                )
                Driver_Alcohol = st.selectbox(
                    "Tiêu thụ rượu bia (Driver_Alcohol) (0: Không, 1: Có)",
                    [0, 1],
                    index=[0, 1].index(val_alcohol),
                )

                val_age = (
                    int(selected_row["Driver_Age"])
                    if selected_row is not None
                    else int(df_clean["Driver_Age"].median())
                )
                Driver_Age = st.number_input("Tuổi tài xế (Driver_Age)", value=val_age)

                val_exp = (
                    int(selected_row["Driver_Experience"])
                    if selected_row is not None
                    else int(df_clean["Driver_Experience"].median())
                )
                Driver_Experience = st.number_input(
                    "Kinh nghiệm lái xe (Driver_Experience)", value=val_exp
                )

            if st.button("Dự đoán"):
                # Prepare data
                input_data = {
                    "Weather": Weather,
                    "Road_Type": Road_Type,
                    "Time_of_Day": Time_of_Day,
                    "Traffic_Density": Traffic_Density,
                    "Speed_Limit": Speed_Limit,
                    "Number_of_Vehicles": Number_of_Vehicles,
                    "Driver_Alcohol": Driver_Alcohol,
                    "Accident_Severity": Accident_Severity,
                    "Road_Condition": Road_Condition,
                    "Vehicle_Type": Vehicle_Type,
                    "Driver_Age": Driver_Age,
                    "Driver_Experience": Driver_Experience,
                    "Road_Light_Condition": Road_Light_Condition,
                }

                input_df = pd.DataFrame([input_data])

                # Apply encoders
                try:
                    for col, enc in encoders.items():
                        input_df[col] = enc.transform(input_df[col])

                    # Reorder columns to match training exactly
                    X_columns = df_clean.drop(columns=["Accident"]).columns
                    input_df = input_df[X_columns]

                    prediction = pipeline.predict(input_df)[0]

                    try:
                        proba = pipeline.predict_proba(input_df)[0]
                        has_proba = True
                    except:
                        has_proba = False

                    st.markdown("---")
                    st.subheader("Kết quả dự đoán:")

                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        if prediction == 1:
                            st.error("⚠️ Nguy co xay ra tai nan CAO (Accident = 1)")
                        else:
                            st.success("✅ Nguy co xay ra tai nan THAP (Accident = 0)")

                    with res_col2:
                        if has_proba:
                            st.write("**Xac suat du doan:**")
                            st.write(f"- Thap (0): {proba[0] * 100:.2f}%")
                            st.write(f"- Cao (1): {proba[1] * 100:.2f}%")

                            import plotly.graph_objects as go

                            fig = go.Figure(
                                go.Indicator(
                                    mode="gauge+number",
                                    value=proba[1] * 100,
                                    title={"text": "Khả năng Tai nạn (%)"},
                                    gauge={
                                        "axis": {"range": [None, 100]},
                                        "bar": {
                                            "color": "red"
                                            if prediction == 1
                                            else "green"
                                        },
                                    },
                                )
                            )
                            fig.update_layout(
                                height=200, margin=dict(l=10, r=10, t=30, b=10)
                            )
                            st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    st.error(f"Co loi xay ra trong qua trinh du doan: {e}")
