"""
config.py — single source of truth for project paths and hyperparameters.
All other modules import from here instead of hardcoding values.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, 'spam.csv.xls')
MODEL_PATH  = os.path.join(BASE_DIR, 'best_hybrid_model.pkl')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# ── Feature extraction ────────────────────────────────────────────────────────
MAX_FEATURES_BOW   = 5000
MAX_FEATURES_TFIDF = 5000
NGRAM_RANGE        = (1, 2)
MIN_DF             = 2

# ── Training ──────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.2
CV_FOLDS     = 5

# ── Flask server ──────────────────────────────────────────────────────────────
HOST  = '127.0.0.1'
PORT  = 5500
DEBUG = False   # set True only for local dev; never in production
