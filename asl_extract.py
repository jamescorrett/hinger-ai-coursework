# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 5: turn each prepared ASL image into 21 hand landmarks, or 63 coordinates.
from pathlib import Path
import csv
import mediapipe as mp


# This function can also be reused during gameplay when a player supplies a new image.
def extract_features(photo, detector):
    """Return the coordinates and a status explaining what happened."""
    # If an image cannot be opened, return zeros and a status so the cleaning script can remove it.
    try:
        image = mp.Image.create_from_file(str(photo))
    except (RuntimeError, ValueError, OSError) as error:
        print("Could not open:", photo.name, error)
        return [0.0] * 63, "read_error"

    # MediaPipe detects the hand and estimates its landmark positions
    result = detector.detect(image)

    # The brief asks us to store 63 zeros if no hand is detected
    if not result.hand_landmarks:
        return [0.0] * 63, "no_hand"

    # Each of the 21 landmarks has an x, y and z value. Keep them in landmark order
    features = []
    for point in result.hand_landmarks[0]:
        features.extend([point.x, point.y, point.z])

    return features, "detected"


if __name__ == "__main__":
    # Find the prepared JPG images inside the A-Z folders, using paths relative to this file
    root = Path(__file__).resolve().parent
    photos = sorted((root / "ASL_photos").glob("*/*.jpg"))
    model = root / "hand_landmarker.task"
    output = root / "asl_landmarks_raw.csv"

    # Check the inputs exist before starting and protect any previous extraction results
    if not photos:
        raise SystemExit("No photos found. Check the ASL_photos folder.")
    if not model.is_file():
        raise SystemExit("Missing hand_landmarker.task. Put it in the same folder as this script.")
    if output.exists():
        raise SystemExit("asl_landmarks_raw.csv already exists. Rename it and try again.")
    
    # We are processing individual still images, so use IMAGE mode and detect at most one hand
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1
    )

    # Store the filename and student ID so we can trace each sample and split by person later
    # The label is the target letter only the x, y and z columns are input features
    header = ["filename", "student_id", "label", "status"]
    for number in range(21):
        header.extend([f"x{number}", f"y{number}", f"z{number}"])

    # Count successful detections and the two types of failure separately
    counts = {"detected": 0, "no_hand": 0, "read_error": 0}

    # Create the detector once and reuse it for every image instead of loading it repeatedly
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        # Use x mode so that we do not accidentally overwrite the original landmark CSV
        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)

            # The folder name gives us the letter and the first part of the filename gives the student ID
            for index, photo in enumerate(photos, start=1):
                label = photo.parent.name
                student_id = photo.stem.split("_")[0]
                features, status = extract_features(photo, detector)

                # Each row contains the sample information followed by its 63 landmark values
                writer.writerow([photo.name, student_id, label, status] + features)
                counts[status] += 1
                if index % 100 == 0:
                    print(index, "of", len(photos), "processed", flush=True)

    # Print a short summary to see how well detection worked across the dataset
    print("Total images:", len(photos))
    print("Hands found:", counts["detected"])
    print("No hand found:", counts["no_hand"])
    print("Images that could not be opened:", counts["read_error"])
    print("Done, saved to:", output)
