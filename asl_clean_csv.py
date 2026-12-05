# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 6: clean the raw landmark CSV before normalisation and training
from pathlib import Path
import csv
import math

# Helper function so we can save each of the three sets of rows in the same format
# The x mode stops an existing file from being overwritten
def save_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    # Use the directory of this script so the paths do not depend on where we run it from
    root = Path(__file__).resolve().parent
    output = root / "ASL_csv_cleaned"
    if output.exists():
        raise SystemExit("ASL_csv_cleaned already exists. Rename the folder and try again.")

    # Read each CSV row as a dictionary, using the column names as keys
    with (root / "asl_landmarks_raw.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames
        rows = list(reader)

    # The first four columns describe the sample, not the hand itself
    # We only use the remaining 63 coordinate columns for cleaning the features
    feature_columns = header[4:]
    if len(feature_columns) != 63:
        raise SystemExit("Expected 63 coordinates after the first 4 columns.")

    # Keep valid rows, excluded rows and rows needing manual review separately
    # The set stores feature/label combinations we have already seen
    cleaned = []
    excluded = []
    review = []
    seen = set()

    # Go through each sample and record a reason if it needs to be excluded
    for row in rows:
        reason = ""
        values = []

        # Failed detections and unreadable images are not useful training samples
        if row["status"] != "detected":
            reason = row["status"]
        else:
            try:
                # CSV values start as strings, so convert to floats before checking them
                for column in feature_columns:
                    values.append(float(row[column]))
                # NaN and infinity would cause problems when calculating distances or training
                for value in values:
                    if not math.isfinite(value):
                        reason = "Non finite coordinate"
                if values == [0.0] * 63:
                    reason = "All coordinates are zero"
            except (ValueError, TypeError):
                reason = "Non numeric coordinate"

        if reason == "":
            # I use the label and all 63 coordinates as the key, so only exact
            # duplicates of the same letter are removed. A tuple can be stored in a set
            key = (row["label"], tuple(values))
            if key in seen:
                reason = "Exact duplicate features and label"
            else:
                seen.add(key)

        # Keep a record of why a sample was removed, then move on to the next row
        if reason != "":
            row["reason"] = reason
            excluded.append(row)
            continue

        cleaned.append(row)

        # Check x and y against the image boundaries (0 to 1)
        # We do not apply this check to z as it represents depth and can be negative
        # These rows are flagged for review, not removed automatically
        for index in range(0, 63, 3):
            x = values[index]
            y = values[index + 1]
            if x < 0 or x > 1 or y < 0 or y > 1:
                review.append(row)
                break

    # Save the valid data for the normalisation step and the other files for checking our decisions
    output.mkdir()
    save_csv(output / "asl_landmarks_clean.csv", header, cleaned)
    save_csv(output / "excluded_rows.csv", header + ["reason"], excluded)
    save_csv(output / "review_rows.csv", header, review)

    print("Rows before cleaning:", len(rows))
    print("Rows kept:", len(cleaned))
    print("Rows removed:", len(excluded))
    print("Rows to check (kept in dataset):", len(review))
    print("Done, files saved in:", output)
