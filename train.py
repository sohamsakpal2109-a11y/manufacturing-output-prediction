
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from backend.model_pipeline import train_model

if __name__ == "__main__":
    artifact = train_model()
    print("Model trained successfully!")
    print(f"Training rows: {artifact['metrics']['split']['train_rows']}")
    print(f"Testing rows:  {artifact['metrics']['split']['test_rows']}")
    print("\nTest metrics:")
    for key, value in artifact["metrics"]["testing"].items():
        print(f"  {key}: {value:.6f}")
    print("\nUnderperformance metrics:")
    for key, value in artifact["metrics"]["underperformance"].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
