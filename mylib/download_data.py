from pathlib import Path
import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ID = "fedesoriano/stroke-prediction-dataset"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PREPROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "preprocessed"
FILENAME = "healthcare-dataset-stroke-data.csv"
RAW_DATA_PATH = RAW_DATA_DIR / FILENAME
PREPROCESSED_DATA_PATH = PREPROCESSED_DATA_DIR / FILENAME


def download_dataset() -> Path:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if any(RAW_DATA_DIR.iterdir()):
        print(f"Dataset already present in {RAW_DATA_DIR}, skipping.")
        return RAW_DATA_DIR

    print("Downloading dataset (20s)...")
    kagglehub.dataset_download(
        DATASET_ID,
        output_dir=str(RAW_DATA_DIR),
    )

    print(f"Dataset saved to: {RAW_DATA_DIR}")
    return RAW_DATA_DIR


def preprocess_dataset():
    PREPROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if any(PREPROCESSED_DATA_DIR.iterdir()):
        print(f"Dataset already present in {PREPROCESSED_DATA_DIR}, skipping.")
        return PREPROCESSED_DATA_DIR

    print(f"Dataset preprocessed to: {PREPROCESSED_DATA_DIR}")
    return PREPROCESSED_DATA_DIR


if __name__ == "__main__":
    download_dataset()
