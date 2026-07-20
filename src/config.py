from pathlib import Path


# Resolve project resources from this file, rather than from the process's
# current working directory. This makes the CLI work from the repository root
# as well as from src/.
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
RESULTS_DIR = PROJECT_ROOT / "results"


MODEL = "gpt-4o-mini"
TEMPERATURE = 0
MAX_STEPS = 7
STOP_SEQUENCES = ["\nObservation"]
N_QUESTIONS = 150
SEED = 42
CACHE_DB_PATH = DATA_DIR / "cache.sqlite"
