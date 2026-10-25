"""Module partagé pour les protocoles expérimentaux et le chargement des données.

Garantit :
1. Une séparation stratifiée 80/20 stricte avec jeu de test réservé.
2. Les mêmes plis de validation croisée (StratifiedKFold, 5 plis, seed=42) pour tous les modèles.
3. Un prétraitement NLP sans fuite de données.
4. Des utilitaires de journalisation et de sérialisation JSON sécurisés.
"""

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from preprocessing import preprocess_nlp


def setup_experiment_logger(name: str, log_file: str) -> logging.Logger:
    """Configure un logger écrivant à la fois sur console (UTF-8) et dans un fichier log."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def make_json_serializable(obj: Any) -> Any:
    """Convertit récursivement les types non sérialisables en types Python standards."""
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return str(obj)
        return obj
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [make_json_serializable(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_serializable(x) for x in obj]
    return str(obj)


def load_dataset_and_split(
    data_path: str = "train.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    logger: logging.Logger = None,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str], StratifiedKFold, Dict[str, Any]]:
    """Charge les données, applique l'imputation stricte des NaN et génère les partitions et plis.

    Retourne:
        X_train_raw, X_test_raw, y_train, y_test,
        X_train_pre, X_test_pre,
        cv (StratifiedKFold à 5 plis),
        metadata_dict
    """
    file_path = Path(data_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier de données {file_path.resolve()} introuvable.")

    df = pd.read_csv(file_path)
    initial_rows, initial_cols = df.shape

    # 1. Gestion stricte des NaN en chaîne vide ""
    df["selected_text"] = df["selected_text"].fillna("").astype(str)
    if "text" in df.columns:
        df["text"] = df["text"].fillna("").astype(str)
        mask_empty = df["selected_text"].str.strip() == ""
        df.loc[mask_empty, "selected_text"] = df.loc[mask_empty, "text"]

    df = df[df["selected_text"].str.strip() != ""].copy()
    df = df.dropna(subset=["sentiment"]).copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    valid_classes = {"positive", "negative", "neutral"}
    invalid_mask = ~df["sentiment"].isin(valid_classes)
    n_invalid = int(invalid_mask.sum())
    if n_invalid > 0:
        if logger:
            logger.warning(f"Élimination de {n_invalid} lignes avec label de sentiment invalide.")
        df = df[~invalid_mask].copy()

    n_duplicates = int(df.duplicated(subset=["selected_text", "sentiment"]).sum())

    X_raw = df["selected_text"].tolist()
    y = df["sentiment"].tolist()

    # 2. Séparation stratifiée Train / Test (test réservé)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 3. Prétraitement et lemmatisation
    if logger:
        logger.info(f"Dataset initial : {initial_rows} lignes. Lignes exploitables : {len(df)}")
        logger.info(f"Partition stratifiée : Train={len(X_train_raw)}, Test={len(X_test_raw)}")
        logger.info("Prétraitement NLP et lemmatisation des données Train et Test...")

    t_pre = time.perf_counter()
    X_train_pre = [preprocess_nlp(t) for t in X_train_raw]
    X_test_pre = [preprocess_nlp(t) for t in X_test_raw]
    preprocessing_duration_sec = round(time.perf_counter() - t_pre, 2)
    if logger:
        logger.info(f"Prétraitement NLP terminé en {preprocessing_duration_sec} s.")

    # 4. Plis de validation croisée identiques pour tous les modèles
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    meta = {
        "dataset_path": str(file_path.resolve()),
        "initial_rows": initial_rows,
        "initial_cols": initial_cols,
        "clean_rows": len(df),
        "duplicate_samples": n_duplicates,
        "invalid_labels_removed": n_invalid,
        "train_samples": len(X_train_raw),
        "test_samples": len(X_test_raw),
        "classes": sorted(list(set(y))),
        "class_distribution_total": pd.Series(y).value_counts().to_dict(),
        "class_distribution_train": pd.Series(y_train).value_counts().to_dict(),
        "class_distribution_test": pd.Series(y_test).value_counts().to_dict(),
        "random_state": random_state,
        "test_size": test_size,
        "n_splits": 5,
    }

    return X_train_raw, X_test_raw, y_train, y_test, X_train_pre, X_test_pre, cv, meta
