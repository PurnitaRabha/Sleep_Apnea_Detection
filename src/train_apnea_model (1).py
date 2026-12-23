
"""
Binary Sleep Apnea Event Classification using HRV + RSA features.

Install:
    pip install pandas numpy scikit-learn joblib

Run:
    python train_apnea_model.py --csv "E:\\sleep_apnea_data\\All_Patients_Combined_Events.csv"

Optional:
    python train_apnea_model.py --csv "path/to/file.csv" --output "path/to/model_output"
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


# ==========================================
# FEATURES AND TARGET
# ==========================================

FEATURES = [
    "Mean_RR",
    "SDNN",
    "RMSSD",
    "pNN50",
    "SD1",
    "SD2",
    "RSA_P2T_Mean_ms",
    "RSA_Porges_Bohrer_ln_ms2",
]

TARGET_COLUMN = "Target"


def create_model():
    """Create the preprocessing and Random Forest pipeline."""

    return Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1
        )),
    ])


def main():

    # ==========================================
    # ARGUMENTS AND OUTPUT FOLDER
    # ==========================================

    parser = argparse.ArgumentParser(
        description="Train a binary Normal vs Apnea_Event classifier."
    )

    parser.add_argument(
        "--csv",
        default=r"E:\sleep_apnea_data\All_Patients_Combined_Events.csv",
        help="Path to the combined patient CSV file."
    )

    parser.add_argument(
        "--output",
        default="sleep_apnea_model_output",
        help="Folder where model and evaluation files will be saved."
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_dir = Path(args.output)

    output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # STEP 1: LOAD DATASET
    # ==========================================

    print("\nSTEP 1: Loading dataset...")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}\n"
            "Check the --csv path and try again."
        )

    df = pd.read_csv(csv_path)

    print("Dataset shape:", df.shape)

    # ==========================================
    # STEP 2: CHECK REQUIRED COLUMNS
    # ==========================================

    print("\nSTEP 2: Checking required columns...")

    required = FEATURES + [
        TARGET_COLUMN,
        "Batch",
        "Patient"
    ]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ==========================================
    # STEP 3: PREPARE FEATURES AND TARGET
    # ==========================================

    print("\nSTEP 3: Preparing features and target...")

    X = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    valid_target = y.isin([0, 1])

    X = X.loc[valid_target].copy()
    y = y.loc[valid_target].astype(int).copy()
    df_valid = df.loc[valid_target].copy()

    if y.nunique() != 2:
        raise ValueError(
            "Target must contain both classes 0 and 1."
        )

    # Create patient groups using Batch and Patient.
    groups = (
        df_valid["Batch"].astype(str)
        + "__"
        + df_valid["Patient"].astype(str)
    )

    print("Records used:", len(X))
    print("Patient groups:", groups.nunique())

    print("\nClass distribution:")
    print(
        y.value_counts()
        .sort_index()
        .rename(index={
            0: "Normal",
            1: "Apnea_Event"
        })
    )

    print("\nMissing values in input features:")
    print(X.isna().sum())

    # Check that no feature is completely missing.
    completely_missing = X.columns[X.isna().all()].tolist()

    if completely_missing:
        raise ValueError(
            "These features contain only missing values: "
            f"{completely_missing}"
        )

    # ==========================================
    # STEP 4: PATIENT-WISE TRAIN/TEST SPLIT
    # ==========================================

    print("\nSTEP 4: Creating patient-wise train/test split...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training patient groups:", len(train_groups))
    print("Testing patient groups:", len(test_groups))

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "The patient-wise split must contain both classes "
            "in training and testing data. Try another random_state."
        )

    # ==========================================
    # STEP 5: BUILD RANDOM FOREST MODEL
    # ==========================================

    print("\nSTEP 5: Building Random Forest model...")

    model = create_model()

    # ==========================================
    # STEP 6: TRAIN MODEL
    # ==========================================

    print("\nSTEP 6: Training model...")

    model.fit(X_train, y_train)

    print("Training completed successfully!")

    # ==========================================
    # STEP 7: EVALUATE MODEL
    # ==========================================

    print("\nSTEP 7: Evaluating on unseen patient groups...")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Apnea_Event"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nMODEL EVALUATION")
    print("------------------------------")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"ROC-AUC:           {auc:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Apnea_Event"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(matrix)

    # Save test predictions.
    prediction_output = pd.DataFrame({
        "Actual_Target": y_test.to_numpy(),
        "Predicted_Target": predictions,
        "Apnea_Event_Probability": probabilities,
        "Batch": df_valid.iloc[test_idx]["Batch"].to_numpy(),
        "Patient": df_valid.iloc[test_idx]["Patient"].to_numpy()
    })

    prediction_output.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    # Save evaluation metrics.
    metrics = {
        "records_total": int(len(X)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "train_patient_groups": int(len(train_groups)),
        "test_patient_groups": int(len(test_groups)),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "roc_auc": float(auc),
        "confusion_matrix_labels": [
            "Normal",
            "Apnea_Event"
        ],
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "features": FEATURES
    }

    with open(
        output_dir / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    print("\nEvaluation files saved.")

    # ==========================================
    # STEP 8: TRAIN FINAL MODEL ON ALL RECORDS
    # ==========================================

    print("\nSTEP 8: Training final model on all records...")

    final_model = create_model()

    # Train using all available valid records.
    final_model.fit(X, y)

    print("Final model training completed!")

    # ==========================================
    # STEP 9: SAVE TRAINED MODEL
    # ==========================================

    print("\nSTEP 9: Saving trained model...")

    model_path = output_dir / "sleep_apnea_rf_model.joblib"

    joblib.dump(
        final_model,
        model_path
    )

    print("Final model saved successfully!")

    # ==========================================
    # STEP 10: FEATURE IMPORTANCE
    # ==========================================

    print("\nSTEP 10: Calculating feature importance...")

    importances = (
        final_model.named_steps["classifier"]
        .feature_importances_
    )

    feature_names = (
        final_model.named_steps["imputer"]
        .get_feature_names_out(FEATURES)
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        output_dir / "feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE:")
    print(importance_df.to_string(index=False))

    # ==========================================
    # STEP 11: COMPLETION
    # ==========================================

    print("\n===================================")
    print("       MODEL TRAINING COMPLETED")
    print("===================================")

    print("\nFiles saved in:", output_dir.resolve())

    print("\nGenerated files:")
    print("1. sleep_apnea_rf_model.joblib")
    print("2. evaluation_metrics.json")
    print("3. test_predictions.csv")
    print("4. feature_importance.csv")

    print("\nDONE!")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
