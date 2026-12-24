"""Central configuration, seeds, paths, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "unswnb15"
TRAIN_PARQUET = DATA_DIR / "UNSW_NB15_training-set.parquet"
TEST_PARQUET = DATA_DIR / "UNSW_NB15_testing-set.parquet"

RESULTS_DIR = PROJECT_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
SUMMARY_DIR = RESULTS_DIR / "summary"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_CACHE_DIR = RESULTS_DIR / "models_cache"
LOGS_DIR = PROJECT_ROOT / "logs"

# Fixed random seeds for statistical rigor (repeated stratified splits)
PRIMARY_SEED = 42
SPLIT_SEEDS: List[int] = [42, 101]

# Perturbation budgets in standardized (z-score) L_inf space over all final features
EPS_GRID: List[float] = [0.05, 0.10, 0.25, 0.50, 1.00]

# Statistical hyperparameters (locked in PROTOCOL.md before experiments)
BOOTSTRAP_RESAMPLES = 2000
ALPHA = 0.05

# Alert-triage category keywords for proxy Analyst Decision Impact (ADI)
# Maps UNSW-NB15 flow features into standard SOC triage groups.
TRIAGE_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "volumetric_rate": ["rate", "sload", "dload", "spkts", "dpkts", "dur", "sinpkt", "dinpkt"],
    "payload_bytes": ["sbytes", "dbytes", "smean", "dmean", "trans_depth", "response_body_len"],
    "tcp_window_seq": ["swin", "dwin", "stcpb", "dtcpb", "tcprtt", "synack", "ackdat", "sjit", "djit"],
    "network_ttl_loss": ["sttl", "dttl", "sloss", "dloss"],
    "connection_state_ct": [
        "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
        "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
        "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
        "is_sm_ips_ports", "proto_", "service_", "state_",
    ],
}


def ensure_dirs() -> None:
    """Create all output directories if they do not exist."""
    for d in (RAW_DIR, SUMMARY_DIR, FIGURES_DIR, TABLES_DIR, MODELS_CACHE_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Set RNG seeds across Python, NumPy, and PyTorch (when installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_rows(rows, destination: Path) -> None:
    """Replace each CSV checkpoint only after a complete write."""
    import pandas as pd
    temp = destination.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(destination)
