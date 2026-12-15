"""
FASHION RETAIL CUSTOMER PURCHASE PREDICTION
Decision Tree Classification Project

Purpose
-------
This project explores a synthetic fashion-retail customer dataset and builds
a Decision Tree classifier to predict whether a customer makes a purchase.

Dataset
-------
Expected file: fashion_retail_dataset.csv
Expected target: Purchase (Yes / No)

Important
---------
The dataset is synthetic. Model results demonstrate a workflow and should not
be interpreted as evidence about real customers or a real fashion business.

Run
---
Install dependencies:
    pip install pandas numpy matplotlib seaborn scikit-learn

Then run:
    python train_model.py

The script creates a reports folder containing tables, charts, and a text
summary. It also saves the trained model for later predictions.
"""

# =============================================================================
# 01. IMPORTS
# =============================================================================

from pathlib import Path
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
    learning_curve,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")

# =============================================================================
# 02. PROJECT CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "fashion_retail_dataset.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
MODEL_DIR = PROJECT_ROOT / "saved_models"

TARGET_COLUMN = "Purchase"
ID_COLUMNS = ["Customer_ID", "index"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MAX_TREE_DEPTH = 5

REPORT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# =============================================================================
# 03. REUSABLE OUTPUT HELPERS
# =============================================================================

def print_section(title):
    """Print a clearly separated section title in the terminal."""
    line = "=" * 78
    print("\n" + line)
    print(title.upper())
    print(line)


def save_dataframe(dataframe, filename):
    """Save a DataFrame in the project tables directory."""
    output_path = TABLE_DIR / filename
    dataframe.to_csv(output_path, index=False)
    print(f"Saved table: {output_path}")
    return output_path


def save_figure(filename):
    """Save the current Matplotlib figure and close it."""
    output_path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")
    return output_path


def write_report_line(report_path, text):
    """Append one readable line to the project report."""
    with report_path.open("a", encoding="utf-8") as report:
        report.write(str(text) + "\n")


# =============================================================================
# 04. DATA LOADING
# =============================================================================

def load_dataset(path=DATA_FILE):
    """Load the CSV and validate that the expected target exists."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place fashion_retail_dataset.csv beside train_model.py."
        )

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError("The dataset is empty.")

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Required target column '{TARGET_COLUMN}' is missing."
        )

    return data


# =============================================================================
# 05. INITIAL DATA INSPECTION
# =============================================================================

def inspect_dataset(data):
    """Display and save basic information about the raw dataset."""
    print_section("Dataset overview")
    print("Rows:", data.shape[0])
    print("Columns:", data.shape[1])
    print("\nColumn names:")
    print(list(data.columns))
    print("\nFirst five rows:")
    print(data.head())
    print("\nData types:")
    print(data.dtypes)
    print("\nMissing values:")
    print(data.isna().sum())
    print("\nDuplicate rows:", data.duplicated().sum())

    overview = pd.DataFrame({
        "column": data.columns,
        "data_type": [str(dtype) for dtype in data.dtypes],
        "missing_values": data.isna().sum().values,
        "unique_values": data.nunique(dropna=True).values,
    })
    save_dataframe(overview, "dataset_overview.csv")

    return overview


def create_numeric_summary(data):
    """Create descriptive statistics for numeric variables."""
    numeric_data = data.select_dtypes(include=np.number)

    if numeric_data.empty:
        return pd.DataFrame()

    summary = numeric_data.describe().T.reset_index()
    summary = summary.rename(columns={"index": "variable"})
    save_dataframe(summary, "numeric_descriptive_statistics.csv")
    return summary


def create_categorical_summary(data):
    """Summarize category frequencies and proportions."""
    categorical_columns = data.select_dtypes(
        include=["object", "category"]
    ).columns

    rows = []
    for column in categorical_columns:
        counts = data[column].value_counts(dropna=False)
        proportions = data[column].value_counts(
            normalize=True, dropna=False
        )
        for category, count in counts.items():
            rows.append({
                "variable": column,
                "category": str(category),
                "count": int(count),
                "proportion": float(proportions.loc[category]),
            })

    summary = pd.DataFrame(rows)
    save_dataframe(summary, "categorical_frequency_summary.csv")
    return summary


# =============================================================================
# 06. DATA QUALITY CHECKS
# =============================================================================

def standardize_text_values(data):
    """Trim whitespace in text columns without changing category meaning."""
    cleaned = data.copy()
    text_columns = cleaned.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in text_columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    return cleaned


def remove_exact_duplicates(data):
    """Remove fully duplicated rows and report how many were removed."""
    before = len(data)
    cleaned = data.drop_duplicates().copy()
    removed = before - len(cleaned)
    print(f"Exact duplicate rows removed: {removed}")
    return cleaned


def normalize_target(data):
    """Normalize target labels to Yes and No."""
    cleaned = data.copy()
    cleaned[TARGET_COLUMN] = (
        cleaned[TARGET_COLUMN].astype(str).str.strip().str.title()
    )

    valid_labels = {"Yes", "No"}
    observed_labels = set(cleaned[TARGET_COLUMN].dropna().unique())
    unexpected = observed_labels - valid_labels

    if unexpected:
        raise ValueError(
            f"Unexpected target labels: {sorted(unexpected)}. "
            "Expected only Yes and No."
        )

    return cleaned


def clean_dataset(data):
    """Run non-destructive cleaning steps used before modeling."""
    cleaned = standardize_text_values(data)
    cleaned = remove_exact_duplicates(cleaned)
    cleaned = normalize_target(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
    return cleaned


# =============================================================================
# 07. EXPLORATORY DATA ANALYSIS
# =============================================================================

def plot_target_distribution(data):
    """Plot the number of Yes and No outcomes."""
    plt.figure(figsize=(7, 5))
    order = data[TARGET_COLUMN].value_counts().index
    sns.countplot(data=data, x=TARGET_COLUMN, order=order)
    plt.title("Purchase Outcome Distribution")
    plt.xlabel("Purchase")
    plt.ylabel("Number of records")
    save_figure("01_purchase_distribution.png")


def plot_numeric_distributions(data):
    """Create histograms for numeric columns."""
    numeric_columns = [
        column for column in data.select_dtypes(include=np.number).columns
        if column not in ID_COLUMNS
    ]

    for column in numeric_columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(data[column].dropna(), kde=True, bins=20)
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        save_figure(f"distribution_{column.lower()}.png")


def plot_categorical_distributions(data):
    """Create frequency charts for categorical columns."""
    categorical_columns = [
        column
        for column in data.select_dtypes(include=["object", "category"])
        if column not in ID_COLUMNS + [TARGET_COLUMN]
    ]

    for column in categorical_columns:
        counts = data[column].value_counts().reset_index()
        counts.columns = [column, "count"]

        plt.figure(figsize=(8, 4))
        sns.barplot(data=counts, x=column, y="count")
        plt.title(f"Frequency of {column}")
        plt.xlabel(column)
        plt.ylabel("Number of records")
        plt.xticks(rotation=25, ha="right")
        save_figure(f"category_{column.lower()}.png")


def plot_purchase_rate_by_category(data, column):
    """Compare purchase rates across the values of one category."""
    if column not in data.columns:
        return

    rate_table = (
        data.groupby(column, dropna=False)[TARGET_COLUMN]
        .apply(lambda values: (values == "Yes").mean())
        .reset_index(name="purchase_rate")
    )

    rate_table["purchase_rate_percent"] = (
        rate_table["purchase_rate"] * 100
    )
    save_dataframe(
        rate_table,
        f"purchase_rate_by_{column.lower()}.csv"
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=rate_table,
        x=column,
        y="purchase_rate_percent"
    )
    plt.title(f"Purchase Rate by {column}")
    plt.xlabel(column)
    plt.ylabel("Purchase rate (%)")
    plt.xticks(rotation=25, ha="right")
    save_figure(f"purchase_rate_by_{column.lower()}.png")


def plot_price_and_discount(data):
    """Explore price and discount distributions by purchase outcome."""
    if "Product_Price_EUR" in data.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(
            data=data,
            x=TARGET_COLUMN,
            y="Product_Price_EUR"
        )
        plt.title("Product Price by Purchase Outcome")
        plt.xlabel("Purchase")
        plt.ylabel("Product price (€)")
        save_figure("price_by_purchase.png")

    if "Discount_Percent" in data.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(
            data=data,
            x=TARGET_COLUMN,
            y="Discount_Percent"
        )
        plt.title("Discount by Purchase Outcome")
        plt.xlabel("Purchase")
        plt.ylabel("Discount (%)")
        save_figure("discount_by_purchase.png")


def plot_correlation_matrix(data):
    """Plot correlations among numeric columns."""
    numeric_data = data.select_dtypes(include=np.number)
    if numeric_data.shape[1] < 2:
        return

    correlation = numeric_data.corr(numeric_only=True)
    save_dataframe(
        correlation.reset_index().rename(columns={"index": "variable"}),
        "numeric_correlation_matrix.csv"
    )

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f"
    )
    plt.title("Correlation Matrix of Numeric Variables")
    save_figure("numeric_correlation_matrix.png")


def run_exploratory_analysis(data):
    """Run all exploratory charts and supporting summaries."""
    print_section("Exploratory data analysis")
    plot_target_distribution(data)
    plot_numeric_distributions(data)
    plot_categorical_distributions(data)

    for column in [
        "Product_Category",
        "Season",
        "Shopping_Channel",
        "Loyalty_Member",
        "Gender",
    ]:
        plot_purchase_rate_by_category(data, column)

    plot_price_and_discount(data)
    plot_correlation_matrix(data)


# =============================================================================
# 08. PREPARE FEATURES AND TARGET
# =============================================================================

def build_features_and_target(data):
    """Remove identifiers and separate predictors from the target."""
    columns_to_drop = [
        column for column in ID_COLUMNS if column in data.columns
    ]

    model_data = data.drop(columns=columns_to_drop).copy()
    X = model_data.drop(columns=[TARGET_COLUMN])
    y = model_data[TARGET_COLUMN]

    if y.nunique() != 2:
        raise ValueError(
            "This project expects a binary Purchase target with Yes and No."
        )

    return X, y


def identify_feature_types(X):
    """Return lists of categorical and numerical feature names."""
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    return categorical_features, numerical_features


def build_preprocessor(categorical_features, numerical_features):
    """Create imputers and one-hot encoding for mixed feature types."""
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    transformers = []

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if numerical_features:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_features)
        )

    return ColumnTransformer(transformers=transformers)


# =============================================================================
# 09. TRAIN / TEST SPLIT
# =============================================================================

def split_data(X, y):
    """Create a stratified 80/20 split for fair class representation."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def save_split_summary(y_train, y_test):
    """Save target counts in the training and testing partitions."""
    rows = []

    for split_name, labels in [
        ("Training", y_train),
        ("Testing", y_test),
    ]:
        counts = labels.value_counts()
        for label, count in counts.items():
            rows.append({
                "split": split_name,
                "purchase": label,
                "count": int(count),
                "percentage": float(count / len(labels) * 100),
            })

    summary = pd.DataFrame(rows)
    save_dataframe(summary, "train_test_target_distribution.csv")
    return summary


# =============================================================================
# 10. BASELINE MODEL
# =============================================================================

def evaluate_baseline(X_train, X_test, y_train, y_test):
    """Compare the Decision Tree with a simple majority-class baseline."""
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    result = {
        "model": "Majority-class baseline",
        "accuracy": accuracy_score(y_test, baseline_predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, baseline_predictions
        ),
        "precision_yes": precision_score(
            y_test, baseline_predictions, pos_label="Yes", zero_division=0
        ),
        "recall_yes": recall_score(
            y_test, baseline_predictions, pos_label="Yes", zero_division=0
        ),
        "f1_yes": f1_score(
            y_test, baseline_predictions, pos_label="Yes", zero_division=0
        ),
    }

    return baseline, result


# =============================================================================
# 11. DECISION TREE PIPELINE
# =============================================================================

def create_decision_tree_pipeline(preprocessor):
    """Create the preprocessing and Decision Tree pipeline."""
    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=MAX_TREE_DEPTH,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def train_decision_tree(model, X_train, y_train):
    """Fit the complete pipeline on the training partition only."""
    model.fit(X_train, y_train)
    return model


# =============================================================================
# 12. MODEL EVALUATION
# =============================================================================

def calculate_metrics(y_true, predictions):
    """Calculate commonly used classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision_yes": precision_score(
            y_true, predictions, pos_label="Yes", zero_division=0
        ),
        "recall_yes": recall_score(
            y_true, predictions, pos_label="Yes", zero_division=0
        ),
        "f1_yes": f1_score(
            y_true, predictions, pos_label="Yes", zero_division=0
        ),
        "precision_no": precision_score(
            y_true, predictions, pos_label="No", zero_division=0
        ),
        "recall_no": recall_score(
            y_true, predictions, pos_label="No", zero_division=0
        ),
        "f1_no": f1_score(
            y_true, predictions, pos_label="No", zero_division=0
        ),
    }


def calculate_auc(model, X_test, y_test):
    """Calculate ROC AUC when the fitted model supports probabilities."""
    if not hasattr(model, "predict_proba"):
        return np.nan

    probabilities = model.predict_proba(X_test)
    classes = list(model.classes_)

    if "Yes" not in classes:
        return np.nan

    positive_index = classes.index("Yes")
    positive_probabilities = probabilities[:, positive_index]
    binary_target = (y_test == "Yes").astype(int)

    return roc_auc_score(binary_target, positive_probabilities)


def create_confusion_matrix_plot(y_test, predictions):
    """Save a labeled confusion matrix."""
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["No", "Yes"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No", "Yes"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Decision Tree Confusion Matrix")
    save_figure("decision_tree_confusion_matrix.png")

    matrix_table = pd.DataFrame(
        matrix,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )
    save_dataframe(
        matrix_table.reset_index().rename(columns={"index": "actual"}),
        "confusion_matrix.csv"
    )


def create_roc_plot(model, X_test, y_test):
    """Save the ROC curve for the positive Yes class."""
    if not hasattr(model, "predict_proba"):
        return

    binary_target = (y_test == "Yes").astype(int)
    probabilities = model.predict_proba(X_test)
    positive_index = list(model.classes_).index("Yes")
    positive_probabilities = probabilities[:, positive_index]

    RocCurveDisplay.from_predictions(
        binary_target,
        positive_probabilities
    )
    plt.title("ROC Curve - Purchase Prediction")
    save_figure("roc_curve.png")


def create_precision_recall_plot(model, X_test, y_test):
    """Save the precision-recall curve for the positive Yes class."""
    if not hasattr(model, "predict_proba"):
        return

    binary_target = (y_test == "Yes").astype(int)
    probabilities = model.predict_proba(X_test)
    positive_index = list(model.classes_).index("Yes")
    positive_probabilities = probabilities[:, positive_index]

    PrecisionRecallDisplay.from_predictions(
        binary_target,
        positive_probabilities
    )
    plt.title("Precision-Recall Curve - Purchase Prediction")
    save_figure("precision_recall_curve.png")


def save_classification_report(y_test, predictions):
    """Save the detailed per-class precision, recall and F1 report."""
    report = classification_report(
        y_test,
        predictions,
        labels=["No", "Yes"],
        output_dict=True,
        zero_division=0
    )

    report_frame = pd.DataFrame(report).T.reset_index()
    report_frame = report_frame.rename(columns={"index": "class_or_metric"})
    save_dataframe(report_frame, "classification_report.csv")
    return report


def evaluate_model(model, X_test, y_test):
    """Produce predictions, metrics, and evaluation charts."""
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)
    metrics["roc_auc"] = calculate_auc(model, X_test, y_test)

    create_confusion_matrix_plot(y_test, predictions)
    create_roc_plot(model, X_test, y_test)
    create_precision_recall_plot(model, X_test, y_test)
    save_classification_report(y_test, predictions)

    return predictions, metrics


# =============================================================================
# 13. CROSS-VALIDATION
# =============================================================================

def run_cross_validation(model, X_train, y_train):
    """Estimate training stability using stratified cross-validation."""
    folds = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
    }

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=folds,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    rows = []
    for metric_name in scoring:
        values = results[f"test_{metric_name}"]
        rows.append({
            "metric": metric_name,
            "mean": float(np.mean(values)),
            "standard_deviation": float(np.std(values)),
            "fold_1": float(values[0]),
            "fold_2": float(values[1]),
            "fold_3": float(values[2]),
            "fold_4": float(values[3]),
            "fold_5": float(values[4]),
        })

    summary = pd.DataFrame(rows)
    save_dataframe(summary, "cross_validation_results.csv")
    return summary


# =============================================================================
# 14. HYPERPARAMETER TUNING
# =============================================================================

def tune_decision_tree(preprocessor, X_train, y_train):
    """Search a small, interpretable grid of Decision Tree settings."""
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])

    parameter_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, None],
        "classifier__min_samples_split": [5, 10, 20],
        "classifier__min_samples_leaf": [2, 5, 10],
    }

    folds = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=folds,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_train, y_train)

    results = pd.DataFrame(search.cv_results_)
    selected_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "param_classifier__criterion",
        "param_classifier__max_depth",
        "param_classifier__min_samples_split",
        "param_classifier__min_samples_leaf",
    ]

    save_dataframe(
        results[selected_columns].sort_values("rank_test_score"),
        "hyperparameter_search_results.csv"
    )

    return search.best_estimator_, search.best_params_, search.best_score_


# =============================================================================
# 15. FEATURE IMPORTANCE
# =============================================================================

def get_transformed_feature_names(model):
    """Retrieve feature names after one-hot encoding."""
    preprocessor = model.named_steps["preprocessor"]

    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return np.array([
            f"feature_{index}"
            for index in range(
                model.named_steps["classifier"].n_features_in_
            )
        ])


def save_tree_feature_importance(model):
    """Save impurity-based feature importance from the fitted tree."""
    classifier = model.named_steps["classifier"]
    feature_names = get_transformed_feature_names(model)

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": classifier.feature_importances_,
    }).sort_values("importance", ascending=False)

    save_dataframe(importance, "decision_tree_feature_importance.csv")

    top_features = importance.head(15).sort_values("importance")
    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=top_features,
        x="importance",
        y="feature"
    )
    plt.title("Top Decision Tree Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_figure("feature_importance.png")

    return importance


def save_permutation_importance(model, X_test, y_test):
    """Estimate feature importance by shuffling test-set columns."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "feature": X_test.columns,
        "mean_importance": result.importances_mean,
        "standard_deviation": result.importances_std,
    }).sort_values("mean_importance", ascending=False)

    save_dataframe(importance, "permutation_importance.csv")

    top_features = importance.head(12).sort_values("mean_importance")
    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=top_features,
        x="mean_importance",
        y="feature"
    )
    plt.title("Permutation Importance on Test Data")
    plt.xlabel("Mean decrease in F1 after shuffling")
    plt.ylabel("Original feature")
    save_figure("permutation_importance.png")

    return importance


# =============================================================================
# 16. TREE VISUALIZATION AND RULES
# =============================================================================

def save_tree_visualization(model):
    """Draw the fitted Decision Tree in a readable figure."""
    classifier = model.named_steps["classifier"]
    feature_names = get_transformed_feature_names(model)

    plt.figure(figsize=(24, 14))
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=[str(label) for label in classifier.classes_],
        filled=True,
        rounded=True,
        fontsize=7,
    )
    plt.title("Fashion Retail Decision Tree")
    save_figure("decision_tree_visualization.png")


def save_tree_rules(model):
    """Export human-readable split rules from the fitted tree."""
    classifier = model.named_steps["classifier"]
    feature_names = get_transformed_feature_names(model)

    rules = export_text(
        classifier,
        feature_names=list(feature_names),
        max_depth=MAX_TREE_DEPTH,
    )

    rules_path = REPORT_DIR / "decision_tree_rules.txt"
    rules_path.write_text(rules, encoding="utf-8")
    print(f"Saved tree rules: {rules_path}")
    return rules


# =============================================================================
# 17. LEARNING CURVE
# =============================================================================

def plot_learning_curve(model, X_train, y_train):
    """Show how training size relates to cross-validated F1."""
    sizes, train_scores, validation_scores = learning_curve(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    validation_mean = validation_scores.mean(axis=1)

    curve_table = pd.DataFrame({
        "training_examples": sizes,
        "training_f1": train_mean,
        "validation_f1": validation_mean,
    })
    save_dataframe(curve_table, "learning_curve_values.csv")

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train_mean, marker="o", label="Training F1")
    plt.plot(sizes, validation_mean, marker="o", label="Validation F1")
    plt.title("Decision Tree Learning Curve")
    plt.xlabel("Number of training examples")
    plt.ylabel("F1 score")
    plt.legend()
    save_figure("learning_curve.png")

    return curve_table


# =============================================================================
# 18. CUSTOMER SCENARIO TESTING
# =============================================================================

def make_example_customer(X):
    """Build a sample customer using valid values from the dataset."""
    example = {}

    for column in X.columns:
        if pd.api.types.is_numeric_dtype(X[column]):
            example[column] = float(X[column].median())
        else:
            mode_values = X[column].mode(dropna=True)
            example[column] = (
                mode_values.iloc[0] if not mode_values.empty else "Unknown"
            )

    if "Age" in example:
        example["Age"] = 25
    if "Product_Category" in example:
        example["Product_Category"] = "Dresses"
    if "Product_Price_EUR" in example:
        example["Product_Price_EUR"] = 49.99
    if "Discount_Percent" in example:
        example["Discount_Percent"] = 20
    if "Season" in example:
        example["Season"] = "Summer"
    if "Website_or_Store_Visits" in example:
        example["Website_or_Store_Visits"] = 6
    if "Previous_Purchases" in example:
        example["Previous_Purchases"] = 3
    if "Loyalty_Member" in example:
        example["Loyalty_Member"] = "Yes"
    if "Shopping_Channel" in example:
        example["Shopping_Channel"] = "Online"

    return pd.DataFrame([example], columns=X.columns)


def predict_customer(model, customer):
    """Return predicted class and class probabilities for one customer."""
    predicted_class = model.predict(customer)[0]
    probabilities = model.predict_proba(customer)[0]
    probability_by_class = dict(
        zip(model.classes_, probabilities.astype(float))
    )

    return predicted_class, probability_by_class


def run_example_customer_test(model, X):
    """Run a transparent example prediction and save its result."""
    customer = make_example_customer(X)
    predicted_class, probabilities = predict_customer(model, customer)

    print_section("Example new-customer prediction")
    print(customer.to_string(index=False))
    print("Predicted purchase:", predicted_class)
    print("Class probabilities:", probabilities)

    result = customer.copy()
    result["Predicted_Purchase"] = predicted_class
    for label, probability in probabilities.items():
        result[f"Probability_{label}"] = probability

    save_dataframe(result, "example_customer_prediction.csv")
    return result


# =============================================================================
# 19. INTERACTIVE CUSTOMER INPUT
# =============================================================================

def ask_for_customer_value(column, series):
    """Ask the user for one feature value with basic type handling."""
    if pd.api.types.is_numeric_dtype(series):
        while True:
            raw_value = input(f"Enter {column} (number): ").strip()
            try:
                return float(raw_value)
            except ValueError:
                print("Please enter a valid number.")

    choices = sorted(series.dropna().astype(str).unique().tolist())
    prompt = f"Enter {column}"
    if choices:
        prompt += f" {choices}"
    prompt += ": "

    value = input(prompt).strip()
    return value


def collect_customer_input(X):
    """Collect all model input fields for a new customer."""
    customer = {}

    print_section("Enter a new customer")
    print("Use the categories shown in square brackets where applicable.")

    for column in X.columns:
        customer[column] = ask_for_customer_value(column, X[column])

    return pd.DataFrame([customer], columns=X.columns)


def interactive_prediction(model, X):
    """Offer an optional command-line prediction for a new customer."""
    answer = input(
        "\nWould you like to enter a new customer? (yes/no): "
    ).strip().lower()

    if answer not in {"yes", "y"}:
        print("Interactive prediction skipped.")
        return None

    customer = collect_customer_input(X)
    predicted_class, probabilities = predict_customer(model, customer)

    print_section("New customer prediction")
    print("Predicted outcome:", predicted_class)
    print("Probabilities:", probabilities)

    return customer, predicted_class, probabilities


# =============================================================================
# 20. MODEL AND METADATA SAVING
# =============================================================================

def save_model(model):
    """Persist the complete preprocessing and classification pipeline."""
    model_path = MODEL_DIR / "fashion_retail_decision_tree.joblib"
    joblib.dump(model, model_path)
    print(f"Saved trained model: {model_path}")
    return model_path


def save_model_metadata(best_parameters, metrics, row_count):
    """Save key project settings and evaluation values as JSON."""
    metadata = {
        "project": "Fashion Retail Purchase Prediction",
        "algorithm": "Decision Tree Classifier",
        "dataset_rows_after_cleaning": int(row_count),
        "target": TARGET_COLUMN,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "best_parameters": best_parameters,
        "test_metrics": {
            key: (
                float(value) if pd.notna(value) else None
            )
            for key, value in metrics.items()
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_note": "Synthetic dataset; results are illustrative.",
    }

    metadata_path = REPORT_DIR / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )
    print(f"Saved model metadata: {metadata_path}")
    return metadata_path


# =============================================================================
# 21. TEXT REPORT
# =============================================================================

def create_text_report(
    row_count,
    X_train,
    X_test,
    baseline_metrics,
    model_metrics,
    best_parameters,
    best_cv_score,
):
    """Write a concise human-readable summary of the experiment."""
    report_path = REPORT_DIR / "project_summary.txt"

    lines = [
        "FASHION RETAIL PURCHASE PREDICTION",
        "=" * 45,
        "",
        "Project objective:",
        "Predict whether a fashion-retail customer makes a purchase.",
        "",
        "Dataset:",
        f"Rows after cleaning: {row_count}",
        f"Training rows: {len(X_train)}",
        f"Testing rows: {len(X_test)}",
        "Dataset type: Synthetic demonstration data",
        "",
        "Algorithm:",
        "Decision Tree Classifier",
        "",
        "Baseline metrics:",
    ]

    for key, value in baseline_metrics.items():
        lines.append(f"{key}: {value:.4f}")

    lines.extend(["", "Decision Tree test metrics:"])
    for key, value in model_metrics.items():
        if pd.notna(value):
            lines.append(f"{key}: {value:.4f}")

    lines.extend([
        "",
        "Best hyperparameters:",
        json.dumps(best_parameters, indent=2, default=str),
        "",
        f"Best cross-validation F1: {best_cv_score:.4f}",
        "",
        "Interpretation note:",
        "The metrics describe this synthetic dataset only. They do not",
        "establish real-world performance on actual retail customers.",
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved project summary: {report_path}")
    return report_path


# =============================================================================
# 22. MAIN PROJECT WORKFLOW
# =============================================================================

def main():
    """Execute the full dataset, analysis, training and evaluation workflow."""
    print_section("Fashion Retail Decision Tree Project")
    print("Started at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # Load and inspect the raw dataset.
    raw_data = load_dataset()
    inspect_dataset(raw_data)
    create_numeric_summary(raw_data)
    create_categorical_summary(raw_data)

    # Clean the dataset and inspect the cleaned target distribution.
    data = clean_dataset(raw_data)
    print("\nRows before cleaning:", len(raw_data))
    print("Rows after cleaning:", len(data))
    print("Purchase counts:")
    print(data[TARGET_COLUMN].value_counts())

    # Explore the cleaned dataset before fitting a model.
    run_exploratory_analysis(data)

    # Prepare the predictors and target.
    X, y = build_features_and_target(data)
    categorical_features, numerical_features = identify_feature_types(X)

    print("\nCategorical features:", categorical_features)
    print("Numerical features:", numerical_features)

    # Split once, before model fitting, to preserve a final test partition.
    X_train, X_test, y_train, y_test = split_data(X, y)
    save_split_summary(y_train, y_test)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Build preprocessing using training data within the pipeline.
    preprocessor = build_preprocessor(
        categorical_features,
        numerical_features
    )

    # Establish a simple baseline for comparison.
    _, baseline_metrics = evaluate_baseline(
        X_train, X_test, y_train, y_test
    )
    print("\nBaseline metrics:", baseline_metrics)

    # Train the initial Decision Tree.
    initial_model = create_decision_tree_pipeline(preprocessor)
    initial_model = train_decision_tree(
        initial_model, X_train, y_train
    )

    # Evaluate the initial model on the held-out test data.
    initial_predictions, initial_metrics = evaluate_model(
        initial_model, X_test, y_test
    )
    print("\nInitial Decision Tree metrics:", initial_metrics)

    # Assess performance stability using cross-validation.
    cross_validation_summary = run_cross_validation(
        initial_model, X_train, y_train
    )
    print("\nCross-validation summary:")
    print(cross_validation_summary)

    # Tune model complexity using training data only.
    best_model, best_parameters, best_cv_score = tune_decision_tree(
        preprocessor, X_train, y_train
    )
    print("\nBest parameters:", best_parameters)
    print("Best cross-validation F1:", best_cv_score)

    # Evaluate the selected model once on the held-out test partition.
    best_predictions, best_metrics = evaluate_model(
        best_model, X_test, y_test
    )
    print("\nFinal test metrics:", best_metrics)

    # Save interpretable information about the final tree.
    feature_importance = save_tree_feature_importance(best_model)
    permutation_results = save_permutation_importance(
        best_model, X_test, y_test
    )
    save_tree_visualization(best_model)
    save_tree_rules(best_model)

    # Examine whether more training examples may improve performance.
    learning_curve_table = plot_learning_curve(
        initial_model, X_train, y_train
    )

    # Demonstrate a prediction for a sample new customer.
    run_example_customer_test(best_model, X)

    # Save the trained pipeline and experiment metadata.
    save_model(best_model)
    save_model_metadata(
        best_parameters,
        best_metrics,
        len(data)
    )

    # Create the final written report.
    create_text_report(
        len(data),
        X_train,
        X_test,
        baseline_metrics,
        best_metrics,
        best_parameters,
        best_cv_score,
    )

    # Offer optional interactive input after all automated outputs exist.
    interactive_prediction(best_model, X)

    print_section("Project completed")
    print("Reports folder:", REPORT_DIR)
    print("Figures folder:", FIGURE_DIR)
    print("Tables folder:", TABLE_DIR)
    print("Saved models folder:", MODEL_DIR)
    print("Finished at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


# =============================================================================
# 23. SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
