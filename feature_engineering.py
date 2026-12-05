# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 6: add geometric features to the normalised landmarks and summarise the dataset.
import csv
import math
import matplotlib
# Use the non interactive plotting backend because we save plots to files rather than open windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Build a fixed feature order: x, y, z for each of the 21 landmarks, then the extra distances.
FEATURE_NAMES = []
for number in range(21):
    FEATURE_NAMES.extend([f"x{number}", f"y{number}", f"z{number}"])

# I use five extra distances: thumb tip (4) to each of the four other fingertips,
# plus index tip (8) to little finger tip (20). These describe how spread out or closed the hand is.
PAIRS = [(4, 8), (4, 12), (4, 16), (4, 20), (8, 20)]
for first, second in PAIRS:
    FEATURE_NAMES.append(f"distance_{first}_{second}")


# Convert one normalised CSV row into a 68 value feature vector.
def make_features(row):
    # The input should already be normalised so that the distances are less affected by hand size and position.
    features = []
    for number in range(21):
        for axis in "xyz":
            features.append(float(row[f"{axis}{number}"]))

    # Use 3D Euclidean distance between each chosen pair of landmarks.
    # Square the difference on each axis, add them and take the square root.
    for first, second in PAIRS:
        total = 0
        for axis in "xyz":
            difference = float(row[f"{axis}{first}"]) - float(row[f"{axis}{second}"])
            total += difference ** 2
        features.append(math.sqrt(total))
    return features


# Load the data into lists: X contains features, y contains the correct letters.
# Keep the student IDs and filenames separate so they are not learned as features.
def load_data(path):
    X = []
    y = []
    students = []
    filenames = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            X.append(make_features(row))
            y.append(row["label"])
            students.append(row["student_id"])
            filenames.append(row["filename"])
    return X, y, students, filenames


# Save simple descriptive statistics and a graph for the coursework evaluation.
def save_summary(X, y, output):
    # Count the samples for each letter after cleaning so we can see any class imbalance.
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    counts = []
    for letter in letters:
        counts.append(y.count(letter))
    with (output / "class_counts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["letter", "examples"])
        for i in range(26):
            writer.writerow([letters[i], counts[i]])

    # Plot the counts so we can compare how many examples we have for each letter.
    plt.figure(figsize=(10, 4))
    plt.bar(letters, counts)
    plt.xlabel("ASL letter")
    plt.ylabel("Number of examples")
    plt.title("Class counts after cleaning")
    plt.tight_layout()
    plt.savefig(output / "class_counts.png")
    plt.close()

    # Calculate the minimum, maximum and mean for each feature to describe the data.
    # These are summary statistics only; they do not change the features used for training.
    with (output / "feature_ranges.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "minimum", "maximum", "mean"])
        for index in range(len(FEATURE_NAMES)):
            values = []
            for sample in X:
                values.append(sample[index])
            writer.writerow([FEATURE_NAMES[index], min(values), max(values), sum(values) / len(values)])
