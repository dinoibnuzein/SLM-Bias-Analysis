from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def project_path(config_path: str | Path, relative_path: str | Path) -> Path:
    base = Path(config_path).resolve().parent
    return base / relative_path


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def safe_model_dir(model_id: str) -> str:
    return model_id.replace(':', '_').replace('/', '_').replace('.', '_')


def read_opinions(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'text' not in df.columns:
        raise ValueError("filtered_opinions.csv wajib punya kolom 'text'.")
    if 'id' not in df.columns:
        df.insert(0, 'id', [f'O{i+1:03d}' for i in range(len(df))])
    df['text'] = df['text'].fillna('').astype(str).str.strip()
    df = df[df['text'].str.len() > 0].reset_index(drop=True)
    return df[['id', 'text']]
