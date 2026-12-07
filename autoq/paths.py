from pathlib import Path


def _find_repo_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in (current, *current.parents):
        if (parent / "autoq").exists() and (parent / "simulate-conversations").exists():
            return parent
    return Path(__file__).resolve().parents[1]


REPO_ROOT = _find_repo_root()
DATASETS_DIR = REPO_ROOT / "datasets"
GSM8K_DATA_DIR = DATASETS_DIR / "grade-school-math-master" / "grade_school_math" / "data"
MATH_DATA_DIR = DATASETS_DIR / "math"
COLLEGE_MATH_DATA_PATH = DATASETS_DIR / "college_math" / "test.jsonl"
MINERVA_MATH_DATA_PATH = DATASETS_DIR / "minerva_math" / "test.jsonl"
MMLU_STEM_DATA_PATH = DATASETS_DIR / "mmlu_stem_math" / "test.jsonl"
OLYMPIADBENCH_DATA_PATH = DATASETS_DIR / "olympiadbench" / "test.jsonl"
CMATH_DATA_PATH = DATASETS_DIR / "cmath" / "test.jsonl"
CN_MIDDLE_SCHOOL_DATA_PATH = DATASETS_DIR / "cn_middle_school" / "test.jsonl"
DEEPSCALER_DATA_PATH = DATASETS_DIR / "DeepScaleR-Preview-Dataset" / "deepscaler.json"
AIMO_AMC_DATA_PATH = DATASETS_DIR / "aimo-validation-amc" / "data" / "train-00000-of-00001.parquet"
AIMO_AIME_DATA_PATH = DATASETS_DIR / "aimo-validation-aime" / "data" / "train-00000-of-00001.parquet"
AIME_2025_DATA_PATH = DATASETS_DIR / "aime_2025" / "data" / "train-00000-of-00001.parquet"
AIME_CSV_DATA_PATH = DATASETS_DIR / "AIME_Dataset_1983_2024.csv"
OMNI_MATH_DATA_PATH = DATASETS_DIR / "Omni-MATH" / "test.jsonl"
ARTIFACTS_DIR = REPO_ROOT / "autoq-artifacts"
SIMULATION_DIR = ARTIFACTS_DIR / "simulations"
VOTE_DIR = ARTIFACTS_DIR / "votes"
SFT_DIR = ARTIFACTS_DIR / "sft"
EVAL_DIR = ARTIFACTS_DIR / "evaluations"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
