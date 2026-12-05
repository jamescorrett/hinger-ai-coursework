# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 8: use the trained ASL classifier to play Hinger.
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import mediapipe as mp

try:
    import readline
except ImportError:
    pass

from a1_state import State
from a3_game import play
from a2_agent import Agent
from asl_extract import extract_features
from asl_prepare import save_image
from asl_normalise import normalise_hand
from feature_engineering import FEATURE_NAMES, make_features


class ASLPlayer:
    def __init__(self, model, detector):
        self.name = "Human (ASL)"
        self.model = model
        self.detector = detector

    def get_move(self, state):
        print(state)
        print("Legal cells:", " ".join(state.legal_moves()))

        while True:
            filename = input("Enter an ASL image path: ").strip()
            photo = Path(filename).expanduser()
            if not photo.is_file():
                print("Image not found. Try again.")
                continue

            # Prepare the image in the same way as the training photos.
            try:
                with TemporaryDirectory() as folder:
                    prepared = Path(folder) / "hand.jpg"
                    save_image(photo, prepared)
                    coordinates, status = extract_features(prepared, self.detector)
            except (OSError, ValueError) as error:
                print("Could not prepare image:", error)
                continue
            if status != "detected":
                print("Could not detect a hand. Try another image.")
                continue

            # Use the same landmark order and preprocessing as in training.
            row = {}
            for number in range(21):
                for index, axis in enumerate("xyz"):
                    row[f"{axis}{number}"] = coordinates[3 * number + index]

            try:
                features = make_features(normalise_hand(row))
            except ValueError as error:
                print("Invalid hand landmarks:", error)
                continue

            letter = str(self.model.predict([features])[0])
            print("Recognised letter:", letter)
            if letter == "Z":
                if input("Confirm forfeit? (y/n): ").strip().lower() != "y":
                    continue
            return letter

    # The original game calls next_move on each agent.
    def next_move(self, state):
        return self.get_move(state)


def main():
    root = Path(__file__).resolve().parent
    model_path = root / "ASL_results" / "best_model.pkl"
    detector_path = root / "hand_landmarker.task"

    if not model_path.is_file():
        raise SystemExit("Run cleaning, normalisation and training first.")
    if not detector_path.is_file():
        raise SystemExit("Missing hand_landmarker.task.")

    # Load the saved classifier once before the game starts.
    with model_path.open("rb") as file:
        bundle = pickle.load(file)
    if bundle["features"] != FEATURE_NAMES:
        raise SystemExit("Saved model feature order does not match the current code.")
    print("Classifier:", bundle["name"])

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1
    )

    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ]
    state = State(grid)
    opponent = Agent("Alpha-beta", 3)

    print("Board letters:")
    for start in range(0, 25, 5):
        print(" ".join("ABCDEFGHIJKLMNOPQRSTUVWXY"[start:start + 5]))

    # Keep the detector and classifier in memory throughout gameplay.
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        player = ASLPlayer(bundle["model"], detector)
        play(state, player, opponent)


if __name__ == "__main__":
    main()
