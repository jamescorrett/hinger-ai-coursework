# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 7: compare kNN, decision tree and random forest, tune them and save the trained models.
from pathlib import Path
import csv
import pickle
import matplotlib
# Use Agg to save graphs without opening a window during training
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from knn import KNN
from feature_engineering import load_data, save_summary, FEATURE_NAMES

# Keep a fixed A-Z label order for F1 scores and confusion matrices
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# Baseline settings for comparison before tuning. knn uses our own default settings
DEFAULTS = {
    "knn": {"k": 3, "metric": "euclidean"},
    "decision_tree": {"max_depth": None, "min_samples_leaf": 1},
    "random_forest": {"max_depth": None, "min_samples_leaf": 1}
}


# Create a fresh model with the requested settings so training runs do not share fitted state
def create_model(name, settings):
    if name == "knn":
        return KNN(k=settings["k"], metric=settings["metric"])
    # The tree settings control how deep the tree can grow and the minimum samples in a leaf
    # A fixed random_state helps make the results reproducible.
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=settings["max_depth"],
                                      min_samples_leaf=settings["min_samples_leaf"], random_state=9)
    # The forest combines 100 trees. Tune the same two tree settings for comparison
    return RandomForestClassifier(max_depth=settings["max_depth"],
                                  min_samples_leaf=settings["min_samples_leaf"],
                                  n_estimators=100, random_state=9, n_jobs=1)


# Build a list of combinations for the two hyperparameters of each classifier
def parameter_choices(name):
    choices = []
    # For kNN, test different neighbour counts and both distance metrics
    if name == "knn":
        for k in [1, 3, 5, 7, 9]:
            for metric in ["euclidean", "manhattan"]:
                choices.append({"k": k, "metric": metric})
    # For the tree, None means no explicit maximum depth. Larger leaves can reduce overfitting
    elif name == "decision_tree":
        for depth in [None, 4, 8, 12, 20]:
            for leaf in [1, 2, 4, 8]:
                choices.append({"max_depth": depth, "min_samples_leaf": leaf})
    else:
        # Use a smaller grid for random forest as fitting many trees takes longer
        for depth in [None, 8, 16]:
            for leaf in [1, 2, 4]:
                choices.append({"max_depth": depth, "min_samples_leaf": leaf})
    return choices


# The cross validator returns row indices to use them to select matching features and labels
def choose_rows(X, y, indices):
    chosen_X = []
    chosen_y = []
    for i in indices:
        chosen_X.append(X[i])
        chosen_y.append(y[i])
    return chosen_X, chosen_y


# Train and validate one configuration five times, returning the mean accuracy and macro F1
def validation_scores(name, settings, X, y):
    # Use stratified 5 fold cross validation so the letter proportions stay roughly similar in each fold
    # The fixed random seed means every setting is compared using the same splits
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=9)
    accuracies = []
    f1_scores = []
    # Each fold uses four parts for training and one for validation every part gets a turn
    for training, validation in folds.split(X, y):
        train_X, train_y = choose_rows(X, y, training)
        valid_X, valid_y = choose_rows(X, y, validation)
        # Create and fit a new model on this fold, then predict its validation data only
        model = create_model(name, settings)
        model.fit(train_X, train_y)
        predictions = model.predict(valid_X)
        # Accuracy is the fraction of correct predictions. Macro F1 averages the per letter F1 scores
        # with equal weight for each letter, using both precision and recall
        accuracies.append(accuracy_score(valid_y, predictions))
        f1_scores.append(f1_score(valid_y, predictions, labels=LETTERS, average="macro", zero_division=0))
    return sum(accuracies) / 5, sum(f1_scores) / 5


# Main training pipeline load, split, tune, retrain, evaluate and save
def main():
    root = Path(__file__).resolve().parent
    source = root / "ASL_csv_cleaned/asl_landmarks_normalised.csv"
    output = root / "ASL_results"
    # Make sure preprocessing is complete and preserve any existing training results
    if not source.is_file():
        raise SystemExit("Run the cleaning and normalisation scripts first.")
    if output.exists():
        raise SystemExit("ASL_results already exists. Rename the folder and try again.")

    # X contains the 68 features per sample and y contains the known letters
    X, y, students, filenames = load_data(source)
    train_X, train_y, test_X, test_y = [], [], [], []
    split_rows = []
    for i in range(len(X)):
        # I keep my own photos (student 100534304) separate from training to test the models
        # on a person they have not trained on. The other three members provide the training data
        if students[i] == "100534304":
            test_X.append(X[i])
            test_y.append(y[i])
            split = "test"
        else:
            train_X.append(X[i])
            train_y.append(y[i])
            split = "train"
        # Record which samples belong to each set so we can check the split afterwards
        split_rows.append([filenames[i], students[i], y[i], split])
    # The test set must not be empty each training class needs at least five samples for 5 folds
    if not test_X:
        raise ValueError("No test samples found")
    for letter in LETTERS:
        if train_y.count(letter) < 5:
            raise ValueError("Need at least 5 training samples for " + letter)

    # Save dataset summaries and the train/test split for inspection and reproducibility
    output.mkdir()
    save_summary(X, y, output)
    with (output / "split.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "student_id", "letter", "split"])
        writer.writerows(split_rows)
    print("Training samples:", len(train_X), "Test samples:", len(test_X), flush=True)

    # Set up storage for each model's best settings, all CV results and the overall winner
    names = ["knn", "decision_tree", "random_forest"]
    selected = {}
    cv_rows = []
    winner = None
    winning_f1 = -1
    winning_accuracy = -1

    # Choose both the hyperparameters and the overall classifier using validation scores only
    # The held out test data must not influence these decisions
    for name in names:
        # Evaluate the baseline first then compare every candidate to it using the same folds
        default_accuracy, default_f1 = validation_scores(name, DEFAULTS[name], train_X, train_y)
        best_accuracy, best_f1 = -1, -1
        best_settings = None
        # Reuse the baseline scores if the grid includes the default settings
        for settings in parameter_choices(name):
            if settings == DEFAULTS[name]:
                accuracy, macro_f1 = default_accuracy, default_f1
            else:
                accuracy, macro_f1 = validation_scores(name, settings, train_X, train_y)
            cv_rows.append([name, str(settings), accuracy, macro_f1])
            print(name, settings, "CV accuracy:", round(accuracy, 3), flush=True)
            # Prefer higher macro F1, using accuracy as a tie breaker
            # This gives equal importance to each letter even when class sizes differ
            if macro_f1 > best_f1 or (macro_f1 == best_f1 and accuracy > best_accuracy):
                best_settings, best_accuracy, best_f1 = settings, accuracy, macro_f1
        # Keep both baseline and tuned validation results for the final comparison table
        selected[name] = [best_settings, default_accuracy, default_f1, best_accuracy, best_f1]
        # Use the same selection rule to choose the best of the three classifiers
        if best_f1 > winning_f1 or (best_f1 == winning_f1 and best_accuracy > winning_accuracy):
            winner, winning_f1, winning_accuracy = name, best_f1, best_accuracy

    # Save the full tuning results, not just the winning settings
    with (output / "cv_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "settings", "cv_accuracy", "cv_macro_f1"])
        writer.writerows(cv_rows)
    print("Best model from cross-validation:", winner, flush=True)

    # Now that model selection is finished, train each classifier using all the training data
    comparison = []
    reports = []
    for name in names:
        settings, default_accuracy, default_f1, cv_accuracy, cv_f1 = selected[name]
        model = create_model(name, settings)
        model.fit(train_X, train_y)
        # Compare predictions on the training set and the unseen test set
        # The gap between these scores can help us discuss overfitting
        train_predictions = model.predict(train_X)
        test_predictions = model.predict(test_X)
        train_accuracy = accuracy_score(train_y, train_predictions)
        train_f1 = f1_score(train_y, train_predictions, labels=LETTERS, average="macro", zero_division=0)
        test_accuracy = accuracy_score(test_y, test_predictions)
        test_f1 = f1_score(test_y, test_predictions, labels=LETTERS, average="macro", zero_division=0)
        # Collect the results for a single table and a more detailed report for each letter
        comparison.append([name, str(settings), default_accuracy, default_f1, cv_accuracy, cv_f1,
                           train_accuracy, train_f1, test_accuracy, test_f1])
        reports.append(name + "\n" + classification_report(test_y, test_predictions, labels=LETTERS, zero_division=0))

        # A confusion matrix shows actual letters on the rows and predicted letters on the columns
        # Correct predictions are on the diagonal other cells show which letters get confused
        figure, axis = plt.subplots(figsize=(10, 10))
        ConfusionMatrixDisplay.from_predictions(test_y, test_predictions, labels=LETTERS,
                                                ax=axis, colorbar=False, cmap="Blues")
        axis.set_title(name + ": held-out participant")
        figure.tight_layout()
        figure.savefig(output / (name + "_confusion.png"))
        plt.close(figure)

        # Save each fitted model with its settings and feature order. This helps the game use
        # the same inputs that were used during training
        bundle = {"model": model, "name": name, "settings": settings, "features": FEATURE_NAMES}
        with (output / (name + "_model.pkl")).open("wb") as file:
            pickle.dump(bundle, file)
        # Save a separate copy of the validation winner so the game can load it directly
        if name == winner:
            with (output / "best_model.pkl").open("wb") as file:
                pickle.dump(bundle, file)
        print(name, "Test accuracy:", round(test_accuracy, 3), flush=True)

    # Write a final table comparing baseline CV, tuned CV, training and test performance
    with (output / "model_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "settings", "default_cv_accuracy", "default_cv_macro_f1",
                         "tuned_cv_accuracy", "tuned_cv_macro_f1", "train_accuracy", "train_macro_f1",
                         "test_accuracy", "test_macro_f1"])
        writer.writerows(comparison)
    # Save the per-class reports and a short explanation of why the winning model was selected
    (output / "classification_reports.txt").write_text("\n\n".join(reports), encoding="utf-8")
    (output / "chosen_model.txt").write_text(winner + "\n" + str(selected[winner][0]) +
        "\nChosen using validation macro F1 accuracy breaks ties.\n"
        "All saved models were fitted only on the training samples; James was held out.\n", encoding="utf-8")
    print("Done, results and models saved in:", output)


# Do not start training automatically if another module imports this file
if __name__ == "__main__":
    main()
