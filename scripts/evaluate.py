"""Compare irrigation policies on unseen simulated seasons:  python scripts/evaluate.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agrimind.evaluation import compare  # noqa: E402

if __name__ == "__main__":
    res = compare()
    Path(__file__).resolve().parent.parent.joinpath("models", "evaluation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
