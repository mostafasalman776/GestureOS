from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "landmarks.csv"
MODEL = ROOT / "models" / "pose_model.joblib"
RESULTS = ROOT / "models" / "results.joblib"  # every model from the last training, to switch later
MODEL_NAME = ROOT / "models" / "pose_model.txt"
HAND_TASK = ROOT / "models" / "hand_landmarker.task"
SETUP_DONE = ROOT / "data" / "setup_done"  # written when the first-run wizard finishes
SETTINGS = ROOT / "settings.json"
