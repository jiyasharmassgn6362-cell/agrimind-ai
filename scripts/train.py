"""Train both models and print a metrics report:  python scripts/train.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agrimind.models import train  # noqa: E402

if __name__ == "__main__":
    m = train()
    print(json.dumps({k: m[k] for k in ("n_samples", "n_train", "n_test", "irrigation", "disease")}, indent=2))
    print("Saved models + metrics to models/")
