from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SOURCE_DIR = RAW_DATA_DIR / "source"
TRAIN_DIR = RAW_DATA_DIR / "train"
TEST_DIR = RAW_DATA_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"

IMAGE_SIZE = (96, 96)
FEATURE_VERSION = "v2_spatial_clahe"

GABOR_KERNEL_SIZE = 21
GABOR_SIGMAS = (2.0, 4.0, 6.0)
GABOR_THETAS = (0.0, 0.78539816339, 1.57079632679, 2.35619449019)
GABOR_LAMBDAS = (8.0, 12.0)
GABOR_GAMMA = 0.5
GABOR_PSI = 0

MODEL_PATH = MODELS_DIR / "gabor_svm_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
DATASET_SUMMARY_PATH = OUTPUTS_DIR / "dataset_summary.json"
DATASET_DISTRIBUTION_PATH = OUTPUTS_DIR / "dataset_distribution.png"
TUNING_RESULTS_PATH = OUTPUTS_DIR / "tuning_results.json"
