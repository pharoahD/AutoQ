from pathlib import Path


def _find_repo_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in (current, *current.parents):
        if (parent / "autoq").exists():
            return parent
    return Path(__file__).resolve().parents[3]


REPO_ROOT = _find_repo_root()
AUTOQ_ARTIFACTS = REPO_ROOT / "autoq-artifacts"
SFT_DATA_PATH = AUTOQ_ARTIFACTS / "sft"
