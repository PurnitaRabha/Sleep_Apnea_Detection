# It'combined form'

import os
import glob
import re
import pandas as pd

# ==========================================
# 1. PATH SETTINGS
# ==========================================

ROOT_FOLDER = r"E:\sleep_apnea_data"

OUTPUT_FILE = os.path.join(
    ROOT_FOLDER,
    "All_Patients_Combined_Events.csv"
)


# ==========================================
# 2. CONDITION MAPPING
# ==========================================

CONDITION_MAPPING = {
    "normal": "Normal",
    "hypopnea": "Apnea_Event",
    "obstructive_apnea": "Apnea_Event",
    "desaturation": "Apnea_Event"
}

TARGET_MAPPING = {
    "Normal": 0,
    "Apnea_Event": 1
}


# ==========================================
# 3. EXTRACT NUMBERS FOR SORTING
# ==========================================

def extract_number(folder_name):

    match = re.search(r'_(\d+)$', folder_name)

    if match:
        return int(match.group(1))

    return float("inf")


# ==========================================
# 4. NORMALIZE CONDITION NAMES
# ==========================================

def normalize_condition(value):

    if pd.isna(value):
        return None

    value = str(value).strip().lower()
    value = re.sub(r'[\s-]+', '_', value)

    return value


# ==========================================
# 5. FIND BATCH FOLDERS
# ==========================================

batch_folders = [
    folder for folder in glob.glob(
        os.path.join(ROOT_FOLDER, "Batch_*")
    )
    if os.path.isdir(folder)
]

batch_folders.sort(
    key=lambda x: extract_number(os.path.basename(x))
)

print("Total Batch Folders:", len(batch_folders))


# ==========================================
# 6. PROCESS ALL PATIENTS
# ==========================================

all_patients_data = []

total_patients = 0
total_files = 0
skipped_files = 0
unknown_conditions = set()

for batch_order, batch_folder in enumerate(batch_folders, start=1):

    batch_name = os.path.basename(batch_folder)

    patient_folders = [
        folder for folder in glob.glob(
            os.path.join(batch_folder, "Patient_*")
        )
        if os.path.isdir(folder)
    ]

    patient_folders.sort(
        key=lambda x: extract_number(os.path.basename(x))
    )

    print(f"\nProcessing {batch_name}")

    for patient_order, patient_folder in enumerate(
        patient_folders, start=1
    ):

        patient_name = os.path.basename(patient_folder)

        hrv_files = glob.glob(
            os.path.join(patient_folder, "*_HRV_features.csv")
        )

        if not hrv_files:
            print(f"No HRV files found: {patient_name}")
            continue

        patient_data = []

        for file_path in sorted(hrv_files):

            try:
                df = pd.read_csv(file_path)

                if df.empty:
                    print("Empty file skipped:", file_path)
                    skipped_files += 1
                    continue

                if "Condition" not in df.columns:
                    print("Condition column missing:", file_path)
                    skipped_files += 1
                    continue

                # Normalize and map condition names
                normalized = df["Condition"].apply(
                    normalize_condition
                )

                mapped = normalized.map(CONDITION_MAPPING)

                # Report unexpected condition names
                unknown = set(
                    normalized[mapped.isna()].dropna().unique()
                )

                unknown_conditions.update(unknown)

                # Keep only recognized conditions
                df = df.loc[mapped.notna()].copy()
                df["Condition"] = mapped.loc[df.index]

                if df.empty:
                    skipped_files += 1
                    continue

                # Add folder-derived identifiers only if missing
                if "Batch" not in df.columns:
                    df["Batch"] = batch_name

                if "Patient" not in df.columns:
                    df["Patient"] = patient_name

                if "Batch_ID" not in df.columns:
                    df["Batch_ID"] = extract_number(batch_name)

                if "Patient_ID" not in df.columns:
                    df["Patient_ID"] = extract_number(patient_name)

                # Add target labels
                df["Target"] = df["Condition"].map(
                    TARGET_MAPPING
                )

                # Temporary sorting columns
                df["_Batch_Order"] = batch_order
                df["_Patient_Order"] = patient_order

                # Sort events within each file by Start_sec
                if "Start_sec" in df.columns:
                    df["Start_sec"] = pd.to_numeric(
                        df["Start_sec"],
                        errors="coerce"
                    )

                    df = df.sort_values(
                        by="Start_sec",
                        kind="stable",
                        na_position="last"
                    )

                patient_data.append(df)

                total_files += 1

            except Exception as e:

                print("Error reading:", file_path)
                print("Reason:", e)

                skipped_files += 1

        # Combine all condition files for this patient
        if patient_data:

            combined_patient = pd.concat(
                patient_data,
                ignore_index=True,
                sort=False
            )

            # Sort all of this patient's events together
            if "Start_sec" in combined_patient.columns:
                combined_patient = combined_patient.sort_values(
                    by="Start_sec",
                    kind="stable",
                    na_position="last"
                )

            all_patients_data.append(combined_patient)

            total_patients += 1

            print(
                f"Completed {batch_name} - {patient_name}: "
                f"{len(combined_patient)} rows"
            )


# ==========================================
# 7. COMBINE ALL PATIENTS
# ==========================================

if not all_patients_data:

    print("\nNo data found. Please check the folder path and filenames.")

else:

    final_df = pd.concat(
        all_patients_data,
        ignore_index=True,
        sort=False
    )

    # Final patient-wise sorting
    sort_columns = [
        "_Batch_Order",
        "_Patient_Order"
    ]

    if "Start_sec" in final_df.columns:
        sort_columns.append("Start_sec")

    final_df = final_df.sort_values(
        by=sort_columns,
        kind="stable",
        na_position="last"
    ).reset_index(drop=True)

    # Remove temporary sorting columns
    final_df.drop(
        columns=["_Batch_Order", "_Patient_Order"],
        inplace=True
    )

    # ==========================================
    # 8. SAVE FINAL CSV
    # ==========================================

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ==========================================
    # 9. DISPLAY SUMMARY
    # ==========================================

    print("\n===================================")
    print("       DATASET COMBINATION DONE")
    print("===================================")

    print("Total batches:", len(batch_folders))
    print("Patients processed:", total_patients)
    print("Files processed:", total_files)
    print("Files skipped:", skipped_files)
    print("Total records:", len(final_df))

    print("\nCondition Distribution:")
    print(final_df["Condition"].value_counts())

    print("\nTarget Distribution:")
    print(final_df["Target"].value_counts())

    print("\nAvailable Columns:")
    print(final_df.columns.tolist())

    print("\nPatient-wise Sequence:")

    # Use folder-derived IDs where available
    display_columns = []

    for column in ["Batch", "Patient", "Batch_ID", "Patient_ID"]:
        if column in final_df.columns:
            display_columns.append(column)

    if display_columns:
        print(
            final_df[display_columns]
            .drop_duplicates()
            .to_string(index=False)
        )

    if unknown_conditions:
        print("\nWARNING: Unrecognized condition names found:")
        print(sorted(unknown_conditions))

    print("\nFinal CSV saved successfully:")
    print(OUTPUT_FILE)
