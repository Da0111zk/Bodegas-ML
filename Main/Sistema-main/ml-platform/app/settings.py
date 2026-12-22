import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", BASE_DIR / "artifacts"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
M5_ARCHIVE = Path(os.getenv("M5_ARCHIVE", RAW_DIR / "m5-forecasting-accuracy.zip"))
DATASET_PATH = DATA_DIR / "daily_demand.csv"
CALENDAR_PATH = DATA_DIR / "calendar_features.csv"
INVENTORY_PATH = DATA_DIR / "inventory_snapshot.csv"
DATA_MODE = os.getenv("DATA_MODE", "m5_sales_synthetic_inventory")
M5_STORES = [x.strip() for x in os.getenv("M5_STORES", "CA_1,CA_2,CA_3").split(",") if x.strip()]
M5_TOP_ITEMS = int(os.getenv("M5_TOP_ITEMS", "10"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "7202"))

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
