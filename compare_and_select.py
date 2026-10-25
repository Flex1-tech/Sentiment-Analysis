"""Job 4 — Comparaison finale, sélection du gagnant et export pour la production.

Ce script :
1. Charge et valide rigoureusement les résultats des 3 méthodes (GridSearchCV, RandomizedSearchCV, Optuna).
2. Vérifie qu'aucun fichier n'est manquant ou corrompu (interdiction d'utiliser des scores par défaut à 0).
3. Établit le classement comparatif et exporte 'model_search_comparison.csv' et 'model_search_results.json'.
4. Sélectionne le meilleur candidat sur la base du F1-macro de validation (avec départage par stabilité/écart-type).
5. Réentraîne la configuration gagnante sur l'ensemble du jeu d'entraînement.
6. Évalue le modèle gagnant une seule fois sur le jeu de test réservé (calcul complet des métriques, par classe et matrice de confusion).
7. Exporte 'best_model.joblib' et sa configuration complète dans 'best_model_config.json'.
8. Valide le rechargement du modèle exporté et réalise des prédictions de test sur texte brut.
"""

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocessing import NLPPipelinePreprocessor
from search_common import load_dataset_and_split, make_json_serializable, setup_experiment_logger

logger = setup_experiment_logger("compare_and_select", "compare_and_select.log")


def instantiate_pipeline_from_params(model_type: str, raw_params: Dict[str, Any]) -> Pipeline:
    """Reconstitue un Pipeline scikit-learn (NLPPipelinePreprocessor + TF-IDF + Classifier) depuis un dictionnaire de paramètres."""
    tfidf_kwargs = {}
    clf_kwargs = {}

    for k, v in raw_params.items():
        if k.startswith("tfidf__"):
            tfidf_kwargs[k.replace("tfidf__", "")] = v
        elif k.startswith("clf__"):
            clf_kwargs[k.replace("clf__", "")] = v
        # Paramètres nommés façon Optuna
        elif k.startswith("lr_"):
            clean_k = k.replace("lr_", "")
            if clean_k == "class_weight":
                clf_kwargs["class_weight"] = None if v == "none" else v
            elif clean_k == "penalty_liblinear":
                clf_kwargs["penalty"] = v
            else:
                clf_kwargs[clean_k] = v
        elif k.startswith("svc_"):
            clean_k = k.replace("svc_", "")
            if clean_k == "class_weight":
                clf_kwargs["class_weight"] = None if v == "none" else v
            else:
                clf_kwargs[clean_k] = v
        elif k == "ngram_range":
            if isinstance(v, str):
                tfidf_kwargs["ngram_range"] = (1, 1) if v == "(1, 1)" else (1, 2)
            else:
                tfidf_kwargs["ngram_range"] = tuple(v)
        elif k in ("min_df", "max_df", "sublinear_tf", "max_features"):
            if k == "max_features" and (v == "none" or v is None):
                tfidf_kwargs["max_features"] = None
            elif k == "max_features":
                tfidf_kwargs["max_features"] = int(v)
            else:
                tfidf_kwargs[k] = v

    # Conversion propre des types
    if "ngram_range" in tfidf_kwargs and isinstance(tfidf_kwargs["ngram_range"], list):
        tfidf_kwargs["ngram_range"] = tuple(tfidf_kwargs["ngram_range"])

    tfidf = TfidfVectorizer(**tfidf_kwargs)

    if model_type == "LogisticRegression":
        if "max_iter" not in clf_kwargs:
            clf_kwargs["max_iter"] = 1000
        if "random_state" not in clf_kwargs:
            clf_kwargs["random_state"] = 42
        clf = LogisticRegression(**clf_kwargs)
    elif model_type == "LinearSVC":
        if "max_iter" not in clf_kwargs:
            clf_kwargs["max_iter"] = 3000
        if "random_state" not in clf_kwargs:
            clf_kwargs["random_state"] = 42
        clf = LinearSVC(**clf_kwargs)
    else:
        raise ValueError(f"Modèle inconnu : {model_type}")

    pipeline = Pipeline([
        ("preprocessor", NLPPipelinePreprocessor()),
        ("tfidf", tfidf),
        ("classifier", clf),
    ])
    return pipeline


def run_comparison_and_selection():
    logger.info("=" * 70)
    logger.info("DÉMARRAGE DU JOB 4 : COMPARAISON GLOBALE ET SÉLECTION DU GAGNANT")
    logger.info("=" * 70)

    # 0. Suppression préventive des anciens artefacts pour garantir une exécution fraîche
    for old_art in [Path("best_model.joblib"), Path("best_model_config.json"), Path("model_search_comparison.csv"), Path("model_search_results.json")]:
        if old_art.exists():
            old_art.unlink()
            logger.info(f"Ancien artefact supprimé avant comparaison : {old_art}")

    # 1. Vérification stricte des fichiers de résultats
    files_to_check = {
        "GridSearchCV": Path("results_grid_search.json"),
        "RandomizedSearchCV": Path("results_random_search.json"),
        "Optuna": Path("results_optuna_search.json"),
    }

    loaded_results = {}
    for method_name, file_path in files_to_check.items():
        if not file_path.exists():
            logger.error(
                f"ERREUR FATALE : Le fichier de résultats '{file_path}' pour la méthode {method_name} est introuvable. "
                f"Le job ne peut pas comparer des résultats partiels ou absents."
            )
            return 1
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                loaded_results[method_name] = data
                logger.info(f"Résultats {method_name} chargés avec succès depuis '{file_path}'.")
        except Exception as e:
            logger.error(f"Fichier '{file_path}' corrompu ou illisible : {e}")
            return 1

    # 2. Construction du tableau comparatif complet
    candidates = []

    # A. GridSearchCV
    grid_data = loaded_results["GridSearchCV"]
    for m_type, m_info in grid_data.get("models", {}).items():
        candidates.append({
            "method": "GridSearchCV",
            "model_type": m_type,
            "cv_f1_macro_mean": m_info["best_f1_macro"],
            "cv_f1_macro_std": m_info["best_std_f1_macro"],
            "split_scores": m_info.get("best_split_scores", []),
            "best_params": m_info["best_params"],
            "configurations_evaluated": m_info["n_combinations"],
            "search_duration_sec": m_info["duration_sec"],
            "status": "completed",
        })

    # B. RandomizedSearchCV
    rnd_data = loaded_results["RandomizedSearchCV"]
    for m_type, m_info in rnd_data.get("models", {}).items():
        candidates.append({
            "method": "RandomizedSearchCV",
            "model_type": m_type,
            "cv_f1_macro_mean": m_info["best_f1_macro"],
            "cv_f1_macro_std": m_info["best_std_f1_macro"],
            "split_scores": m_info.get("best_split_scores", []),
            "best_params": m_info["best_params"],
            "configurations_evaluated": m_info["n_configurations_evaluated"],
            "search_duration_sec": m_info["duration_sec"],
            "status": "completed",
        })

    # C. Optuna
    opt_data = loaded_results["Optuna"]
    for m_type, m_info in opt_data.get("models_summary", {}).items():
        candidates.append({
            "method": "Optuna",
            "model_type": m_type,
            "cv_f1_macro_mean": m_info["best_f1_macro"],
            "cv_f1_macro_std": m_info["best_std_f1_macro"],
            "split_scores": m_info.get("best_split_scores", []),
            "best_params": m_info["best_params"],
            "configurations_evaluated": m_info["n_trials"],
            "search_duration_sec": opt_data.get("total_duration_sec", 0.0),
            "status": opt_data.get("status", "completed"),
        })

    if not candidates:
        logger.error("Aucun candidat valide n'a pu être extrait des fichiers de résultats.")
        return 1

    # Validation stricte de chaque candidat
    validated_candidates = []
    discarded_candidates = []
    incomplete_searches = []

    for c in candidates:
        is_valid = (
            isinstance(c["cv_f1_macro_mean"], (int, float))
            and 0.0 < c["cv_f1_macro_mean"] <= 1.0
            and isinstance(c["best_params"], dict)
            and len(c["best_params"]) > 0
            and len(c["split_scores"]) == 5
        )
        if not is_valid:
            discarded_candidates.append(c)
            logger.warning(f"Candidat rejeté (critères de validité non remplis) : {c['method']} / {c['model_type']}")
            continue

        validated_candidates.append(c)
        if c["status"] != "completed":
            incomplete_searches.append(c)

    if not validated_candidates:
        logger.error("Aucun candidat n'a passé les critères stricts de validation.")
        return 1

    # 3. Classement objectif selon le F1-macro de validation
    def ranking_key(c):
        return (round(c["cv_f1_macro_mean"], 4), -round(c["cv_f1_macro_std"], 4))

    validated_candidates.sort(key=ranking_key, reverse=True)

    # Export en CSV du classement global (inclut tous les candidats validés)
    df_comparison = pd.DataFrame([
        {
            "Rang": rank + 1,
            "Methode": c["method"],
            "Modele": c["model_type"],
            "CV_F1_Macro_Moyen": c["cv_f1_macro_mean"],
            "CV_F1_Macro_EcartType": c["cv_f1_macro_std"],
            "Configurations_Evaluees": c["configurations_evaluated"],
            "Duree_Recherche_Sec": c["search_duration_sec"],
            "Statut": c["status"],
            "Eligible_Production": c["status"] == "completed",
        }
        for rank, c in enumerate(validated_candidates)
    ])

    csv_comparison_path = Path("model_search_comparison.csv")
    df_comparison.to_csv(csv_comparison_path, index=False, encoding="utf-8")
    logger.info(f"Tableau comparatif exporté dans '{csv_comparison_path}'.")

    # Si des recherches partielles/incomplètes existent, les archiver dans un fichier dédié
    if incomplete_searches:
        incomplete_path = Path("incomplete_searches_report.json")
        with open(incomplete_path, "w", encoding="utf-8") as f:
            json.dump(make_json_serializable({
                "incomplete_count": len(incomplete_searches),
                "policy": "Les recherches incomplètes sont consignées pour traçabilité mais écartées de la sélection prioritaire.",
                "searches": incomplete_searches,
            }), f, indent=2, ensure_ascii=False)
        logger.warning(f"Rapport sur les recherches incomplètes exporté dans '{incomplete_path}'.")

    # Affichage du classement dans les logs
    logger.info("=" * 70)
    logger.info("CLASSEMENT DES MÉTHODES ET MODÈLES (Validation CV 5-folds)")
    logger.info("=" * 70)
    for row in df_comparison.itertuples():
        logger.info(
            f"Rang #{row.Rang} | {row.Methode:18s} | {row.Modele:18s} | "
            f"F1-macro: {row.CV_F1_Macro_Moyen:.4f} (+/- {row.CV_F1_Macro_EcartType:.4f}) | "
            f"Configs: {row.Configurations_Evaluees} | Statut: {row.Statut} | Eligible: {row.Eligible_Production}"
        )

    # 4. Politique de sélection du modèle gagnant
    # Règle stricte : Le modèle retenu pour la production DOIT provenir d'une recherche entièrement terminée ('completed')
    completed_candidates = [c for c in validated_candidates if c["status"] == "completed"]
    if not completed_candidates:
        logger.error(
            "ERREUR CRITIQUE : Aucun candidat issu d'une recherche complète ('completed') n'est disponible. "
            "Le pipeline refuse formellement de sélectionner un modèle issu d'une recherche incomplète ou interrompue pour la production."
        )
        return 1

    winner = completed_candidates[0]
    runner_up = completed_candidates[1] if len(completed_candidates) > 1 else None

    if runner_up and abs(winner["cv_f1_macro_mean"] - runner_up["cv_f1_macro_mean"]) < 1e-4:
        decision_reason = (
            f"Égalité quasi-parfaite sur le F1-macro de validation ({winner['cv_f1_macro_mean']:.4f}). "
            f"Le gagnant {winner['method']}/{winner['model_type']} est retenu pour sa plus grande stabilité "
            f"(écart-type de {winner['cv_f1_macro_std']:.4f} contre {runner_up['cv_f1_macro_std']:.4f})."
        )
    else:
        decision_reason = (
            f"Meilleur F1-macro moyen en validation croisée à 5 plis : {winner['cv_f1_macro_mean']:.4f} "
            f"obtenu par {winner['method']} ({winner['model_type']}) [Statut: {winner['status']}]."
        )

    logger.info("=" * 70)
    logger.info(f"GAGNANT RETENU POUR PRODUCTION : {winner['method']} / {winner['model_type']}")
    logger.info(f"Justification : {decision_reason}")
    logger.info(f"Hyperparamètres retenus : {winner['best_params']}")
    logger.info("=" * 70)

    # 5. Entraînement final et évaluation unique sur le jeu de test réservé
    logger.info("Chargement des données complètes pour réentraînement et test final réservé...")
    X_train_raw, X_test_raw, y_train, y_test, _, _, _, meta = load_dataset_and_split(logger=logger)

    prod_pipeline = instantiate_pipeline_from_params(winner["model_type"], winner["best_params"])

    t_train_start = time.time()
    logger.info(f"Réentraînement du pipeline final sur l'intégralité du Train ({len(X_train_raw)} exemples)...")
    prod_pipeline.fit(X_train_raw, y_train)
    train_duration = round(time.time() - t_train_start, 2)
    logger.info(f"Entraînement final terminé en {train_duration} s.")

    logger.info(f"Évaluation unique sur le jeu de test réservé ({len(X_test_raw)} exemples)...")
    y_test_pred = prod_pipeline.predict(X_test_raw)

    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_f1_macro = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_f1_weighted = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))
    test_prec_macro = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_rec_macro = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))

    cls_report = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)
    conf_mat = confusion_matrix(y_test, y_test_pred, labels=meta["classes"]).tolist()

    logger.info("-" * 65)
    logger.info("MÉTRIQUES FINALES SUR LE JEU DE TEST RÉSERVÉ :")
    logger.info(f"  Accuracy        : {test_acc:.4f}")
    logger.info(f"  F1-score Macro  : {test_f1_macro:.4f}")
    logger.info(f"  F1-score Pondéré: {test_f1_weighted:.4f}")
    logger.info(f"  Precision Macro : {test_prec_macro:.4f}")
    logger.info(f"  Recall Macro    : {test_rec_macro:.4f}")
    logger.info("-" * 65)

    # 6. Export du modèle gagnant
    model_export_path = Path("best_model.joblib")
    joblib.dump(prod_pipeline, model_export_path)
    file_size_mb = model_export_path.stat().st_size / (1024 * 1024)
    logger.info(f"Modèle gagnant exporté dans '{model_export_path}' ({file_size_mb:.2f} Mo).")

    # 7. Validation du rechargement et test d'inférence
    logger.info("Validation du rechargement de 'best_model.joblib' et tests d'inférence directe...")
    loaded_model = joblib.load(model_export_path)
    sample_texts = [
        "I absolutely love this, it makes me feel so happy and blessed!!",
        "This is the worst and most awful day ever, I hate it so much...",
        "The train leaves at 9:00 am tomorrow morning.",
    ]
    sample_preds = loaded_model.predict(sample_texts)
    for text, pred in zip(sample_texts, sample_preds):
        logger.info(f"  Inférence : '{text}' -> [{pred}]")

    # 8. Génération de best_model_config.json
    best_config = {
        "winning_method": winner["method"],
        "selection_criteria": decision_reason,
        "best_model": {
            "name": winner["model_type"],
            "type": f"{prod_pipeline.named_steps['classifier'].__module__}.{type(prod_pipeline.named_steps['classifier']).__name__}",
            "hyperparameters": make_json_serializable(prod_pipeline.named_steps["classifier"].get_params()),
        },
        "preprocessing": {
            "vectorizer": "TfidfVectorizer",
            "vectorizer_params": make_json_serializable(prod_pipeline.named_steps["tfidf"].get_params()),
            "lemmatization": True,
            "lemmatization_method": "WordNetLemmatizer (NLTK) with morphological fast cache",
            "missing_text_value": "",
        },
        "validation_scores": {
            "primary_metric": "f1_macro",
            "cv_f1_macro_mean": winner["cv_f1_macro_mean"],
            "cv_f1_macro_std": winner["cv_f1_macro_std"],
            "cv_split_scores": winner["split_scores"],
            "n_splits": 5,
        },
        "test_scores": {
            "accuracy": round(test_acc, 4),
            "f1_macro": round(test_f1_macro, 4),
            "f1_weighted": round(test_f1_weighted, 4),
            "precision_macro": round(test_prec_macro, 4),
            "recall_macro": round(test_rec_macro, 4),
            "per_class": {
                c: {
                    "precision": round(cls_report[c]["precision"], 4),
                    "recall": round(cls_report[c]["recall"], 4),
                    "f1": round(cls_report[c]["f1-score"], 4),
                    "support": cls_report[c]["support"],
                }
                for c in meta["classes"] if c in cls_report
            },
            "confusion_matrix": {
                "labels": meta["classes"],
                "matrix": conf_mat,
            },
        },
        "search_campaign_summary": {
            "total_candidates_compared": len(candidates),
            "methods_evaluated": ["GridSearchCV", "RandomizedSearchCV", "Optuna"],
            "ranking": [
                {
                    "rank": rank + 1,
                    "method": c["method"],
                    "model_type": c["model_type"],
                    "cv_f1_macro": c["cv_f1_macro_mean"],
                    "cv_f1_std": c["cv_f1_macro_std"],
                }
                for rank, c in enumerate(candidates)
            ],
        },
        "data_and_reproducibility": {
            "dataset": meta["dataset_path"],
            "target_column": "sentiment",
            "classes": meta["classes"],
            "train_samples": meta["train_samples"],
            "test_samples": meta["test_samples"],
            "random_state": 42,
            "stratified": True,
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": import_version("sklearn"),
            "optuna_version": import_version("optuna"),
            "nltk_version": import_version("nltk"),
            "pandas_version": import_version("pandas"),
            "joblib_version": import_version("joblib"),
        },
        "training_metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "final_fit_duration_sec": train_duration,
            "exported_artifact": str(model_export_path),
            "status": "validated_production_ready",
        },
        "artifact": str(model_export_path),
    }

    config_path = Path("best_model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(best_config, f, indent=2, ensure_ascii=False)
    logger.info(f"Configuration du modèle de production exportée dans '{config_path}'.")

    # 9. Export du rapport complet JSON
    results_json_path = Path("model_search_results.json")
    full_report = {
        "selection": best_config["validation_scores"],
        "winner": winner,
        "all_candidates": candidates,
        "test_evaluation": best_config["test_scores"],
    }
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(full_report), f, indent=2, ensure_ascii=False)
    logger.info(f"Rapport complet d'expérimentation exporté dans '{results_json_path}'.")

    logger.info("=" * 70)
    logger.info("COMPARAISON ET SÉLECTION TERMINÉES AVEC SUCCÈS.")
    logger.info("=" * 70)
    return 0


def import_version(pkg_name: str) -> str:
    try:
        mod = __import__(pkg_name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return "unknown"


if __name__ == "__main__":
    try:
        sys.exit(run_comparison_and_selection())
    except Exception as exc:
        logger.exception(f"Erreur critique dans compare_and_select.py : {exc}")
        sys.exit(1)
