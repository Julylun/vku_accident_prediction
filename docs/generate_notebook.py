import json


def create_markdown(source):
    if isinstance(source, str):
        source = [source]
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            s + ("\n" if i < len(source) - 1 and not s.endswith("\n") else "")
            for i, s in enumerate(source)
        ],
    }


def create_code(source):
    if isinstance(source, str):
        source = [source]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            s + ("\n" if i < len(source) - 1 and not s.endswith("\n") else "")
            for i, s in enumerate(source)
        ],
    }


cells = []

# Headers and imports
cells.append(
    create_code(
        [
            "import warnings",
            "warnings.filterwarnings('ignore')",
            "",
            "import numpy as np",
            "import pandas as pd",
            "import random",
            "",
            "import seaborn as sns",
            "import matplotlib.pyplot as plt",
            "%matplotlib inline",
            "plt.style.use('ggplot')",
            "",
            "onefig_size = (10,4)",
            "multifigs_size = (12,4)",
        ]
    )
)

cells.append(create_markdown("## Dataset Overview"))
cells.append(
    create_code(["from google.colab import drive", "drive.mount('/content/drive')"])
)

cells.append(
    create_code(
        [
            "data = pd.read_csv('/content/drive/MyDrive/02 HK2_2526/Final_MachineLearning/dataset_traffic_accident_prediction1.csv')",
            "data.head()",
        ]
    )
)

cells.append(create_markdown("Information of traffic accident dataset:"))
cells.append(create_code(["data.info()"]))

cells.append(
    create_markdown(
        "Next, let's find out more information about the numerical variables in the below table:"
    )
)
cells.append(create_code(["data.describe()"]))

cells.append(create_markdown("## Data Integration"))
cells.append(
    create_markdown(
        "Because the dataset is ingested from only one source, so that we'll skip this step."
    )
)

cells.append(create_markdown("## Data Cleaning\n"))
cells.append(
    create_markdown("Clone a copy of the original dataset to keep it saparated.")
)
cells.append(create_code(["df = data.copy()"]))

cells.append(create_markdown("### Missing Data"))
cells.append(create_markdown("Let's check the percent of missing data:"))
cells.append(create_code(["df.isnull().sum()*100/df.shape[0]"]))

cells.append(
    create_markdown(
        "Fill missing data using the mode (most frequent value) for each column:"
    )
)
cells.append(
    create_code(
        ["for col in df.columns:", "    df[col] = df[col].fillna(df[col].mode()[0])"]
    )
)

cells.append(create_markdown("### Data Duplication"))
cells.append(create_markdown("Find whether the dataset has any duplication:"))
cells.append(create_code(["dup_ind = df.duplicated()", "df[dup_ind]"]))

cells.append(create_markdown("Drop the duplicates:"))
cells.append(create_code(["df = df[dup_ind==False]", "df.info()"]))

cells.append(create_markdown("### Formatting Data Types"))
cells.append(
    create_code(
        [
            "df['Number_of_Vehicles'] = df['Number_of_Vehicles'].astype('int')",
            "df['Driver_Age'] = df['Driver_Age'].astype('int')",
            "df['Driver_Experience'] = df['Driver_Experience'].astype('int')",
            "df['Accident'] = df['Accident'].astype('int')",
            "df['Driver_Alcohol'] = df['Driver_Alcohol'].astype('int')",
            "df['Speed_Limit'] = df['Speed_Limit'].astype('int')",
            "df['Traffic_Density'] = df['Traffic_Density'].astype('int')",
        ]
    )
)

cells.append(create_markdown("## Exploratory Data Analysis"))

cells.append(create_markdown("### Prediction Variable"))
cells.append(create_markdown("We'll plot distribution of `Accident`:"))
cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.countplot(x='Accident', data=df, ax=axs[0])",
            "axs[0].set_title('Accident occurrence')",
            "df['Accident'].value_counts().plot.pie(autopct='%1.1f%%', ax=axs[1])",
            "axs[1].set_title('Accident occurrence percentage')",
        ]
    )
)

cells.append(create_markdown("### Numerical Variables"))
cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.histplot(x='Driver_Age', data=df, ax=axs[0], bins=20)",
            "axs[0].set_title('Distribution of driver age')",
            "sns.histplot(x='Driver_Experience', data=df, ax=axs[1], bins=20)",
            "axs[1].set_title('Distribution of driver experience')",
        ]
    )
)

cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.histplot(x='Speed_Limit', data=df, ax=axs[0], bins=15)",
            "axs[0].set_title('Distribution of speed limit')",
            "sns.countplot(x='Number_of_Vehicles', data=df, ax=axs[1])",
            "axs[1].set_title('Number of Vehicles')",
        ]
    )
)

cells.append(create_markdown("### Categorical Variables"))
cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.countplot(x='Road_Type', data=df, ax=axs[0])",
            "axs[0].set_title('Distribution of road type')",
            "df['Road_Condition'].value_counts().plot.pie(autopct='%1.1f%%', ax=axs[1])",
            "axs[1].set_title('Road Condition')",
        ]
    )
)

cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.countplot(x='Weather', data=df, ax=axs[0])",
            "axs[0].set_title('Distribution of weather')",
            "df['Time_of_Day'].value_counts().plot.pie(autopct='%1.1f%%', ax=axs[1])",
            "axs[1].set_title('Time of The Day')",
        ]
    )
)

cells.append(
    create_code(
        [
            "fig, axs = plt.subplots(ncols=2, figsize=multifigs_size)",
            "sns.countplot(x='Driver_Alcohol', data=df, ax=axs[0])",
            "axs[0].set_title('Alcohol Consumption ? (0 = No, 1 = Yes)')",
            "df['Vehicle_Type'].value_counts().plot.pie(autopct='%1.1f%%', ax=axs[1])",
            "axs[1].set_title('Vehicle Type')",
        ]
    )
)

cells.append(
    create_code(
        [
            "fig, ax = plt.subplots(figsize=onefig_size)",
            "sns.countplot(x='Accident_Severity', data=df, ax=ax)",
            "ax.set_title('Accident Severity')",
        ]
    )
)


cells.append(create_markdown("## Feature Engineering"))
cells.append(create_markdown("Encode categorical variables."))
cells.append(
    create_code(
        [
            "from sklearn.preprocessing import LabelEncoder",
            "",
            "df_fe = df.copy()",
            "encoder = LabelEncoder()",
            "",
            "columns = ['Weather','Road_Type','Time_of_Day','Road_Condition','Vehicle_Type','Road_Light_Condition','Accident_Severity']",
            "for i in columns :",
            "  df_fe[i] = encoder.fit_transform(df_fe[i])",
        ]
    )
)


cells.append(create_markdown("## Experiment\n"))
cells.append(create_markdown("### Prepare Train Test Dataset"))
cells.append(create_markdown("Split train/test with ratio $7:3$"))
cells.append(
    create_code(
        [
            "from sklearn.model_selection import train_test_split",
            "",
            "X = df_fe.drop(columns=['Accident'], axis=1)",
            "y = df_fe['Accident']",
            "",
            "X_train , X_test , y_train , y_test = train_test_split(X, y, test_size=0.3, random_state=42)",
        ]
    )
)

cells.append(create_markdown("### Choose Models and Scalers"))
cells.append(
    create_markdown(
        "The classification models are chosen:\n- `LogisticRegression`\n- `KNeighborsClassifier`\n- `DecisionTreeClassifier`\n- `RandomForestClassifier`\n- `GradientBoostingClassifier`"
    )
)
cells.append(
    create_code(
        [
            "from sklearn.linear_model import LogisticRegression",
            "from sklearn.neighbors import KNeighborsClassifier",
            "from sklearn.tree import DecisionTreeClassifier",
            "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier",
            "",
            "clfs = [",
            "    ('LogisticRegression', LogisticRegression(random_state=42, max_iter=1000)),",
            "    ('KNeighborsClassifier', KNeighborsClassifier()),",
            "    ('DecisionTreeClassifier', DecisionTreeClassifier(random_state=42)),",
            "    ('RandomForestClassifier', RandomForestClassifier(random_state=42)),",
            "    ('GradientBoostingClassifier', GradientBoostingClassifier(random_state=42))",
            "]",
        ]
    )
)

cells.append(
    create_markdown("The scalers are chosen:\n- `StandardScaler`\n- `MinMaxScaler`")
)
cells.append(
    create_code(
        [
            "from sklearn.preprocessing import StandardScaler, MinMaxScaler",
            "",
            "scalers = [",
            "    ('StandardScaler', StandardScaler()),",
            "    ('MinMaxScaler', MinMaxScaler())",
            "]",
        ]
    )
)

cells.append(create_markdown("### Setup Pipeline"))
cells.append(
    create_code(
        [
            "from sklearn.pipeline import Pipeline",
            "from sklearn.metrics import accuracy_score, classification_report",
            "",
            "def compute_accuracy(model, X, y):",
            "    y_pred = model.predict(X)",
            "    return accuracy_score(y, y_pred)",
        ]
    )
)


cells.append(create_markdown("### Apply Pipeline and Save Models"))
cells.append(
    create_code(
        [
            "import joblib",
            "result = []",
            "best_model = None",
            "best_accuracy = 0",
            "best_pipeline = None",
            "",
            "for clf_name, clf in clfs:",
            "    for scaler_name, scaler in scalers:",
            "        pipeline = Pipeline([",
            "            ('scaler', scaler),",
            "            ('classifier', clf)",
            "        ])",
            "        ",
            "        # Train model",
            "        pipeline.fit(X_train, y_train)",
            "        ",
            "        # Save model to disk",
            "        model_filename = f'{clf_name}_{scaler_name}.joblib'",
            "        joblib.dump(pipeline, model_filename)",
            "        ",
            "        # Evaluate model",
            "        train_acc = compute_accuracy(pipeline, X_train, y_train)",
            "        test_acc = compute_accuracy(pipeline, X_test, y_test)",
            "        ",
            "        result.append([clf_name, scaler_name, train_acc, test_acc])",
            "        ",
            "        if test_acc > best_accuracy:",
            "            best_accuracy = test_acc",
            "            best_model = clf_name",
            "            best_pipeline = pipeline",
        ]
    )
)

cells.append(create_markdown("## Results"))
cells.append(
    create_code(
        [
            "df_result = pd.DataFrame(data=result, columns=['Classifier', 'Scaler', 'Train Accuracy', 'Test Accuracy'])",
            "df_result.sort_values(by='Test Accuracy', ascending=False)",
        ]
    )
)

cells.append(
    create_markdown(
        "As shown above, the best model has the highest accuracy. Let's print out the classification report for the best model."
    )
)
cells.append(
    create_code(
        [
            "print(f\"Best model: {best_model} with {best_pipeline.named_steps['scaler'].__class__.__name__}\")",
            "y_pred = best_pipeline.predict(X_test)",
            "print(classification_report(y_test, y_pred))",
        ]
    )
)

cells.append(create_markdown("## Download Models"))
cells.append(
    create_markdown(
        "Run the cell below to download all the trained model files to your local machine for practical comparison/deployment."
    )
)
cells.append(
    create_code(
        [
            "from google.colab import files",
            "import os",
            "import time",
            "",
            "print('Preparing to download models...')",
            "for clf_name, clf in clfs:",
            "    for scaler_name, scaler in scalers:",
            "        model_filename = f'{clf_name}_{scaler_name}.joblib'",
            "        if os.path.exists(model_filename):",
            "            files.download(model_filename)",
            "            time.sleep(1) # Added sleep to avoid browser rate limits on multiple downloads",
        ]
    )
)

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.13",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

with open("traffic-accident-prediction_styled.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)
