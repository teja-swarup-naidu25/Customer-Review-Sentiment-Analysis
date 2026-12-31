from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
TRAIN_CSV = RAW_DATA_DIR / "train.csv"
TEST_CSV = RAW_DATA_DIR / "test.csv"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
VALIDATION_RESULTS_PATH = REPORTS_DIR / "validation_comparison.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "test_classification_report.txt"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
RANDOM_STATE = 42
