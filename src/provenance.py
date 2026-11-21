"""Record the data, code and software used to produce a model run."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import config as C


def read_model_metadata():
    """Reject legacy or incomplete artefacts before prediction/reporting."""
    if (C.MODELS / "training_in_progress.json").exists():
        raise ValueError("Training is incomplete. Finish src/train.py before using saved models.")
    path = C.MODELS / "meta.json"
    if not path.exists():
        raise ValueError("No trained models found. Run src/train.py after building the dataset.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 2:
        raise ValueError("Saved models predate causal cleaning. Rebuild the dataset and run src/train.py.")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_provenance(strategy):
    packages = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "pyarrow",
                "matplotlib", "streamlit", "pytest", "kagglehub", "requests"]
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "dataset_sha256": sha256(C.PROCESSED / f"model_table_{strategy}.parquet"),
        "source_sha256": {p.name: sha256(p) for p in sorted((C.ROOT / "src").glob("*.py"))},
        "protocol": "Validation-only parameter/threshold selection; refit train+validation. "
                    "The historical test period was inspected in the original project and review; "
                    "these revised results are not an independent new holdout experiment.",
    }
