"""Tests unitaires et d'intégration pour le pipeline NLP et la campagne d'optimisation."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from preprocessing import (
    NLPPipelinePreprocessor,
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


def test_search_modules_syntax_and_imports():
    """Vérifie que les modules des 4 jobs s'importent et s'instancient correctement sans erreur de syntaxe."""
    import search_common
    import search_grid
    import search_optuna
    import search_random
    import compare_and_select

    assert callable(search_grid.run_grid_search)
    assert callable(search_random.run_random_search)
    assert callable(search_optuna.run_optuna_search)
    assert callable(compare_and_select.run_comparison_and_selection)
    assert callable(compare_and_select.instantiate_pipeline_from_params)


def test_fast_pipeline_fit_predict_micro():
    """Test unitaire rapide de bout en bout sur un micro-échantillon synthétique."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ("preprocessor", NLPPipelinePreprocessor()),
        ("tfidf", TfidfVectorizer(min_df=1)),
        ("clf", LogisticRegression(max_iter=100, random_state=42)),
    ])

    X_sample = [
        "I love this amazing product, very happy!",
        "Terrible and horrible service, worst day.",
        "The train schedule was updated for tomorrow.",
    ]
    y_sample = ["positive", "negative", "neutral"]

    pipe.fit(X_sample, y_sample)
    preds = pipe.predict(["I am so happy and delighted!", "Awful and terrible"])
    assert len(preds) == 2
    assert preds[0] in ("positive", "negative", "neutral")


def test_search_results_files_and_contents():
    """Vérifie les résultats des 3 méthodes (Grid, Random, Optuna) s'ils ont été produits."""
    files = ["results_grid_search.json", "results_random_search.json", "results_optuna_search.json"]
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        pytest.skip(f"Fichiers d'optimisation non présents ({missing}) : la recherche complète est réservée à GitHub Actions.")

    for filename in files:
        path = Path(filename)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert "method" in data
            assert data["status"] in ("completed", "partial_interrupted", "partial_timeout")
            assert "overall_best" in data
            best = data["overall_best"]
            assert 0.0 <= best["best_f1_macro"] <= 1.0
            assert len(best["best_params"]) > 0


def test_model_search_comparison_and_ranking():
    """Vérifie le classement comparatif et la sélection déterministe du gagnant."""
    csv_path = Path("model_search_comparison.csv")
    if not csv_path.exists():
        pytest.skip("model_search_comparison.csv non généré localement : sera produit par le Job 4 sur GitHub Actions.")

    df = pd.read_csv(csv_path)
    assert len(df) >= 3, "Le tableau comparatif doit contenir au moins 3 méthodes/modèles évalués."
    assert "Rang" in df.columns
    assert "CV_F1_Macro_Moyen" in df.columns
    assert "Methode" in df.columns
    assert "Modele" in df.columns

    # Vérification du tri décroissant
    scores = df["CV_F1_Macro_Moyen"].tolist()
    assert scores == sorted(scores, reverse=True), "Le classement doit être trié par F1-macro décroissant."

    cfg_path = Path("best_model_config.json")
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        eligible_df = df[df["Eligible_Production"] == True] if "Eligible_Production" in df.columns else df
        top_row = eligible_df.iloc[0] if not eligible_df.empty else df.iloc[0]
        assert cfg["winning_method"] == top_row["Methode"]
        assert cfg["best_model"]["name"] == top_row["Modele"]


def test_best_model_reload_and_prediction():
    """Vérifie que le modèle exporté se recharge et prédit correctement s'il est présent."""
    model_path = Path("best_model.joblib")
    if not model_path.exists():
        pytest.skip("best_model.joblib non généré localement : sera produit par le Job 4 sur GitHub Actions.")

    model = joblib.load(model_path)
    preds = model.predict([
        "I am so glad and happy today!",
        "Very sad and disappointed with this awful service.",
        "The train arrived on Monday morning.",
    ])

    assert len(preds) == 3
    for p in preds:
        assert p in ("positive", "negative", "neutral")


def test_best_model_config_structure():
    """Vérifie la structure et la validité des métadonnées dans best_model_config.json."""
    config_path = Path("best_model_config.json")
    if not config_path.exists():
        pytest.skip("best_model_config.json non généré localement : sera produit par le Job 4 sur GitHub Actions.")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if "winning_method" in config:
        required_keys = [
            "winning_method",
            "best_model",
            "preprocessing",
            "validation_scores",
            "test_scores",
            "search_campaign_summary",
            "data_and_reproducibility",
            "environment",
            "artifact",
        ]
        for k in required_keys:
            assert k in config, f"Clé '{k}' manquante dans {config_path}"

        test_scores = config["test_scores"]
        for m in ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "confusion_matrix"]:
            assert m in test_scores
    else:
        # Validation de la configuration existante
        for k in ["best_model", "preprocessing", "artifact", "environment"]:
            assert k in config, f"Clé '{k}' manquante dans {config_path}"

    expected_env = ["python_version", "scikit_learn_version"]
    if "winning_method" in config:
        expected_env.append("optuna_version")
    for env_key in expected_env:
        assert env_key in config["environment"]
        assert len(config["environment"][env_key]) > 0
