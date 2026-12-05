# hinger-ai-coursework
Group AI coursework: Hinger game, Minimax and ASL recognition

## Run the integrated game

Use a Python environment with MediaPipe, scikit-learn, matplotlib and Pillow installed.

```bash
python3 -m pip install mediapipe scikit-learn matplotlib Pillow
```

The prepared photographs belong in `ASL_photos/`, organised into A–Z folders. `asl_prepare.py` creates this folder from the original photographs and `asl_extract.py` reads it to produce `asl_landmarks_raw.csv`. These steps are only needed if preparing the photos or regenerating the raw landmark CSV.

On a fresh checkout, generate the cleaned dataset and trained models using the supplied raw landmark CSV:

```bash
python3 asl_clean_csv.py
python3 asl_normalise.py
python3 training_and_optimisation.py
```

These scripts protect existing output folders/files from being overwritten. If you have already generated the results with the current dataset, do not run them again unless you first move the old outputs elsewhere.

Run the state, gameplay and agent tests:

```bash
python3 a1_state.py
python3 a3_game.py
python3 a2_agent.py
```

Play using ASL images:

```bash
python3 a3_advGame.py
```

Enter the path to an unseen hand-pose image when prompted (without surrounding quotes). Images are prepared using the training image preparation function, then passed through MediaPipe, wrist normalisation, feature engineering and the saved best classifier. The predicted A-Y letter selects a cell; a Z prediction asks for confirmation before forfeiting. Enter y to forfeit, or any other response to select another image. An invalid predicted move is handled by the original game rules. No webcam is required. The classifier and hand detector are loaded once per game.

The integrated opponent uses `Agent` from `a2_agent.py`, with alpha-beta pruning as the default strategy. Minimax remains available via `next_move(state, mode="minimax")`.

The raw landmark CSV and MediaPipe task file are included. Original and prepared photos are not included in this branch; supply your own unseen test images. Only load model pickle files that you trust, preferably generated locally by the training script.

## Contributions

- Ammar: ASL photograph collection, Hinger state and game management (`a1_state.py`, `a3_game.py`).
- Jacob: ASL photograph collection, game-playing agent (`a2_agent.py`, `a4_minimax.py`).
- James: ASL photograph collection, ASL preparation, landmark extraction, cleaning, normalisation, feature engineering, classifiers and integration (`asl_prepare.py`, `asl_extract.py`, `asl_clean_csv.py`, `asl_normalise.py`, `feature_engineering.py`, `knn.py`, `training_and_optimisation.py`, `a3_advGame.py`).
- Maher: ASL photograph collection.

These describe primary responsibilities, not exclusive authorship. `a4_minimax.py` is an earlier standalone implementation, not used by the integrated game.

## AI use declaration

ChatGPT -

- assisted James with debugging (`training_and_optimisation.py`)
- assisted James with debugging the (`asl_clean_csv.py` & `asl_normalise.py`) files.
- assisted James with developing the readMe.
- assisted James with bugfixing after branch merge returned syntax/Null errors.
- assisted developing the ASL gameplay integration (`a3_advGame.py`), documenting setup and the remaining opponent integration tweaks.
- assisted with reviewing Jacob's existing agent, corrected syntax, and updated the ASL game to use the new agent without changing its search algorithms.

- drafted the ASL gameplay integration adapter, added the Z-forfeit confirmation and optional readline support, and assisted with renaming the preprocessing files and folder references and updating the headers and documentation.

Claude -

- assisted Ammar with understanding the Hinger rules and implementing the requirement for exactly one counter and a strict increase in the number of regions (`a1_state.py`).
- assisted Ammar with debugging incorrect scores and understanding why the cost and bonus must be calculated before calling `state.move()` (`a3_game.py`).
