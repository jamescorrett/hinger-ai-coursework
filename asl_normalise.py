# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 6: reduce the effect of hand position and scale before training.
from pathlib import Path
import csv
import math


def normalise_hand(row):
    """Centre one hand on its wrist and divide by a reference hand distance."""

    # Step 1 - use the wrist (landmark 0) as the origin for every hand
    # The values from the CSV are strings, so convert them to floats first
    wrist_x = float(row["x0"])
    wrist_y = float(row["y0"])
    wrist_z = float(row["z0"])

    # Subtract the wrist coordinates from all 21 landmarks
    # This means moving the hand in the image should have less effect on the resulting features
    points = []
    for number in range(21):
        x = float(row[f"x{number}"]) - wrist_x
        y = float(row[f"y{number}"]) - wrist_y
        z = float(row[f"z{number}"]) - wrist_z
        if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(z):
            raise ValueError("Invalid coordinate")
        points.append([x, y, z])

    # Step 2 - calculate the Euclidean distance from the wrist to landmark 9
    # Landmark 9 is the joint at the base of the middle finger and acts as our reference length
    # The wrist is now at (0, 0, 0), so the length is just the magnitude of point 9
    knuckle = points[9]
    distance = math.sqrt(knuckle[0]**2 + knuckle[1]**2 + knuckle[2]**2)
    # Avoid dividing by zero or a very small/invalid length, which would give unreliable features
    if not math.isfinite(distance) or distance <= 0.00000001:
        raise ValueError("Reference hand distance is zero, too small or invalid")

    # Step 3 - divide every translated coordinate by that same reference length
    # This reduces the effect of hand size and distance from the camera
    # Copy the row so the original values and metadata are not changed
    result = row.copy()
    for number in range(21):
        result[f"x{number}"] = points[number][0] / distance
        result[f"y{number}"] = points[number][1] / distance
        result[f"z{number}"] = points[number][2] / distance
    return result


# Only run the CSV processing when this file is executed directly
# The normalise_hand function can be imported later for ASL gameplay
if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    folder = root / "ASL_csv_cleaned"
    source = folder / "asl_landmarks_clean.csv"
    output = folder / "asl_landmarks_normalised.csv"
    excluded = folder / "normalisation_excluded.csv"

    # Check that the cleaning step has run and avoid overwriting previous outputs
    if not source.is_file():
        raise SystemExit("Could not find asl_landmarks_clean.csv in ASL_csv_cleaned.")
    if output.exists() or excluded.exists():
        raise SystemExit("Normalised files already exist. Rename them and try again.")

    with source.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames
        rows = list(reader)

    # Count how many rows we successfully normalise and how many we have to exclude
    saved = 0
    skipped = 0
    # Keep a separate file for any rows that cannot be normalised, including the reason
    with output.open("x", newline="", encoding="utf-8") as good_file:
        with excluded.open("x", newline="", encoding="utf-8") as bad_file:
            good_writer = csv.DictWriter(good_file, fieldnames=header)
            bad_writer = csv.DictWriter(bad_file, fieldnames=header + ["reason"])
            good_writer.writeheader()
            bad_writer.writeheader()

            # Apply exactly the same normalisation to each sample
            for row in rows:
                try:
                    result = normalise_hand(row)
                except (ValueError, KeyError, TypeError) as error:
                    row["reason"] = str(error)
                    bad_writer.writerow(row)
                    skipped += 1
                    continue
                good_writer.writerow(result)
                saved += 1

    # Report the number of samples remaining for feature engineering and training
    print("Rows before normalising:", len(rows))
    print("Rows normalised:", saved)
    print("Rows skipped:", skipped)
    print("Done, saved to:", output)
