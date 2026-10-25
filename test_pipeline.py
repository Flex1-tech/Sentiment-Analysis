"""Tests unitaires et d'intégration essentiels pour le pipeline NLP simplifié."""

import json
from pathlib import Path
import joblib
import numpy as np
import pytest

from preprocessing import (
    clean_text_pipeline,
    expand_contractions,
    lemmatize_token,
    preprocess_nlp,
)


def test_lemmatization_english():
    """Vérifie la lemmatisation sur des exemples représentatifs de l'anglais."""
    assert lemmatize_token("cats") == "cat"
    assert lemmatize_token("running") in ("run", "running")
    assert lemmatize_token("better") in ("good", "better")
    assert lemmatize_token("loved") in ("love", "loved")


def test_nan_and_empty_text_handling():
    """Vérifie que les NaN, None et textes vides deviennent '' et JAMAIS 'nan' ou 'None'."""
    assert preprocess_nlp("") == ""
    assert preprocess_nlp(None) == ""
    assert preprocess_nlp(np.nan) == ""
    assert preprocess_nlp("   ") == ""
    assert preprocess_nlp("nan") == ""
    assert preprocess_nlp("None") == ""
    assert clean_text_pipeline("") == ""
    assert clean_text_pipeline(None) == ""
    assert clean_text_pipeline(np.nan) == ""
    assert clean_text_pipeline("   ") == ""


def test_text_cleaning_and_contractions():
    """Vérifie la normalisation des backticks, des mots censurés et des contractions."""
    # Backticks
    cleaned = clean_text_pipeline("I`d have responded, if I were going")
    assert "`" not in cleaned
    assert "I'd" in cleaned

    # Censure
    assert "CENSORED" in clean_text_pipeline("Sons of ****,")
    assert "CENSORED" in clean_text_pipeline("f*****")

    # Contractions
    expanded = expand_contractions("I don't know and won't go")
    assert "do not" in expanded
    assert "will not" in expanded


def test_best_model_reload_and_prediction():
    """Vérifie que le modèle final exporté peut être rechargé et prédit directement."""
    model_path = Path("best_model.joblib")
    assert model_path.exists(), "best_model.joblib doit être généré avant le test"

    model = joblib.load(model_path)
    # Prédiction sur textes bruts
    preds = model.predict([
        "I am so glad and happy today!",
        "Very sad and disappointed with this awful service.",
        "The package arrived on Monday morning.",
    ])

    assert len(preds) == 3
    for p in preds:
        assert p in ("positive", "negative", "neutral")


def test_best_model_config_json():
    """Vérifie que best_model_config.json existe, est valide et correspond au modèle exporté."""
    config_path = Path("best_model_config.json")
    assert config_path.exists(), "best_model_config.json doit exister"

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 1. Vérification des sections obligatoires
    required_sections = [
        "best_model",
        "preprocessing",
        "selection",
        "metrics",
        "comparative_results",
        "data_and_reproducibility",
        "environment",
        "artifact",
    ]
    for sec in required_sections:
        assert sec in config, f"Section '{sec}' manquante dans {config_path}"

    # 2. Vérification de la correspondance avec best_model.joblib
    model_path = Path(config["artifact"])
    assert model_path.exists(), f"L'artefact référencé '{config['artifact']}' n'existe pas"

    pipeline = joblib.load(model_path)
    exported_clf = pipeline.named_steps["classifier"]
    assert type(exported_clf).__name__ == config["best_model"]["name"], (
        f"Incohérence : classifieur exporté={type(exported_clf).__name__} vs config={config['best_model']['name']}"
    )

    # 3. Vérification des hyperparamètres non vides et dynamiques
    hyperparams = config["best_model"]["hyperparameters"]
    assert isinstance(hyperparams, dict) and len(hyperparams) > 0

    # 4. Vérification des métriques du meilleur modèle
    for metric_name in ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]:
        assert metric_name in config["metrics"]
        val = config["metrics"][metric_name]
        assert isinstance(val, (int, float))
        assert 0.0 <= val <= 1.0

    # 5. Cohérence de la sélection et métrique principale
    assert config["selection"]["primary_metric"] == "f1_macro"
    assert config["selection"]["best_score"] == config["metrics"]["f1_macro"]

    # 6. Vérification du prétraitement
    assert config["preprocessing"]["vectorizer"] == "TfidfVectorizer"
    assert config["preprocessing"]["missing_text_value"] == ""
    assert config["preprocessing"]["lemmatization"] is True

    # 7. Présence des versions logicielles
    for env_key in ["python_version", "scikit_learn_version", "nltk_version"]:
        assert env_key in config["environment"]
        assert len(config["environment"][env_key]) > 0

