"""Job 2 — RandomizedSearchCV : Recherche aléatoire sur distributions étendues et logarithmiques.

Protocole :
- Échantillonnage sur distributions continues (loguniform pour C) et discrètes (TF-IDF, solveurs, pénalités).
- Évaluation par validation croisée stratifiée à 5 plis (StratifiedKFold, seed=42).
- Métrique d'optimisation : F1-macro.
- Enregistrement complet de toutes les configurations évaluées dans 'results_random_search.json'.
- Journalisation détaillée dans 'random_search.log'.
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import loguniform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from search_common import load_dataset_and_split, make_json_serializable, setup_experiment_logger

logger = setup_experiment_logger("random_search", "random_search.log")


def run_random_search(n_iter_per_model: int = None):
    if n_iter_per_model is None:
        try:
            n_iter_per_model = int(os.environ.get("RANDOM_SEARCH_ITER", 50))
        except (ValueError, TypeError):
            n_iter_per_model = 50

    logger.info("=" * 70)
    logger.info(f"DÉMARRAGE DU JOB 2 : RECHERCHE ALÉATOIRE (RandomizedSearchCV - Budget: {n_iter_per_model} par modèle)")
    logger.info("=" * 70)

    # 1. Chargement et préparation des données
    _, _, y_train, _, X_train_pre, _, cv, meta = load_dataset_and_split(logger=logger)

    # 2. Espaces de recherche continus et discrets
    # Espace 1 : LogisticRegression (gestion compatible des pénalités l1 et l2)
    pipe_lr = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    param_distributions_lr = [
        # Combinaisons L2 (lbfgs ou liblinear)
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [1, 2, 3, 5],
            "tfidf__max_df": [0.85, 0.9, 0.95, 1.0],
            "tfidf__sublinear_tf": [True, False],
            "tfidf__max_features": [20000, 35000, 50000, None],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__penalty": ["l2"],
            "clf__C": loguniform(1e-3, 1e2),
            "clf__class_weight": [None, "balanced"],
        },
        # Combinaisons L1 (liblinear uniquement)
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [1, 2, 3, 5],
            "tfidf__max_df": [0.85, 0.9, 0.95, 1.0],
            "tfidf__sublinear_tf": [True, False],
            "tfidf__max_features": [20000, 35000, 50000, None],
            "clf__solver": ["liblinear"],
            "clf__penalty": ["l1"],
            "clf__C": loguniform(1e-3, 1e2),
            "clf__class_weight": [None, "balanced"],
        },
    ]

    # Espace 2 : LinearSVC
    pipe_svc = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LinearSVC(max_iter=3000, random_state=42)),
    ])
    param_distributions_svc = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2, 3, 5],
        "tfidf__max_df": [0.85, 0.9, 0.95, 1.0],
        "tfidf__sublinear_tf": [True, False],
        "tfidf__max_features": [20000, 35000, 50000, None],
        "clf__C": loguniform(1e-3, 1e2),
        "clf__class_weight": [None, "balanced"],
        "clf__tol": loguniform(1e-4, 1e-2),
    }

    n_iter_lr = n_iter_per_model
    n_iter_svc = n_iter_per_model
    total_configs = n_iter_lr + n_iter_svc
    total_fits = total_configs * cv.get_n_splits()

    logger.info(f"Budget alloué : {n_iter_lr} configurations LR + {n_iter_svc} configurations SVM = {total_configs} configurations.")
    logger.info(f"Total des entraînements : {total_configs} configurations x {cv.get_n_splits()} plis = {total_fits} fits.")

    results_data = {
        "method": "RandomizedSearchCV",
        "protocol": {
            "n_splits": 5,
            "scoring": "f1_macro",
            "random_state": 42,
            "train_samples": len(X_train_pre),
            "search_type": "continuous_and_discrete_randomized",
        },
        "total_configurations_sampled": total_configs,
        "total_fits": total_fits,
        "models": {},
        "overall_best": None,
    }

    experiments = [
        ("LogisticRegression", pipe_lr, param_distributions_lr, n_iter_lr),
        ("LinearSVC", pipe_svc, param_distributions_svc, n_iter_svc),
    ]

    all_best_candidates = []
    t_global_start = time.time()

    for model_name, pipeline, param_dists, n_iter in experiments:
        logger.info("-" * 65)
        logger.info(f"Lancement de RandomizedSearchCV pour {model_name.upper()} ({n_iter} tirages, {n_iter * 5} fits)...")
        rnd_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_dists,
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            return_train_score=True,
            verbose=1,
            refit=False,
        )

        t_start = time.time()
        rnd_search.fit(X_train_pre, y_train)
        duration = time.time() - t_start
        logger.info(f"RandomizedSearchCV {model_name} terminé en {duration:.2f} s.")
        logger.info(f"Meilleur score F1-macro CV ({model_name}) : {rnd_search.best_score_:.4f}")
        logger.info(f"Meilleurs hyperparamètres : {rnd_search.best_params_}")

        cv_res = rnd_search.cv_results_
        configurations = []
        for i in range(len(cv_res["params"])):
            split_scores = [float(cv_res[f"split{fold}_test_score"][i]) for fold in range(cv.get_n_splits())]
            cfg = {
                "iteration_id": i + 1,
                "params": make_json_serializable(cv_res["params"][i]),
                "mean_test_f1_macro": round(float(cv_res["mean_test_score"][i]), 4),
                "std_test_f1_macro": round(float(cv_res["std_test_score"][i]), 4),
                "split_test_scores": [round(s, 4) for s in split_scores],
                "mean_fit_time_sec": round(float(cv_res["mean_fit_time"][i]), 3),
                "rank": int(cv_res["rank_test_score"][i]),
            }
            configurations.append(cfg)

        configurations.sort(key=lambda x: x["rank"])
        best_cfg = configurations[0]

        results_data["models"][model_name] = {
            "model_type": model_name,
            "n_configurations_evaluated": n_iter,
            "n_fits": n_iter * 5,
            "duration_sec": round(duration, 2),
            "best_f1_macro": best_cfg["mean_test_f1_macro"],
            "best_std_f1_macro": best_cfg["std_test_f1_macro"],
            "best_params": best_cfg["params"],
            "best_split_scores": best_cfg["split_test_scores"],
            "all_configurations": configurations,
        }

        all_best_candidates.append({
            "model_type": model_name,
            "best_f1_macro": best_cfg["mean_test_f1_macro"],
            "best_std_f1_macro": best_cfg["std_test_f1_macro"],
            "best_params": best_cfg["params"],
            "duration_sec": round(duration, 2),
        })

    all_best_candidates.sort(key=lambda x: x["best_f1_macro"], reverse=True)
    winner = all_best_candidates[0]
    total_time = round(time.time() - t_global_start, 2)
    results_data["overall_best"] = winner
    results_data["total_duration_sec"] = total_time
    results_data["status"] = "completed"

    output_path = Path("results_random_search.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(results_data), f, indent=2, ensure_ascii=False)

    logger.info("=" * 70)
    logger.info(f"JOB 2 TERMINÉ AVEC SUCCÈS en {total_time} s.")
    logger.info(f"Gagnant RandomizedSearchCV : {winner['model_type']} avec F1-macro = {winner['best_f1_macro']:.4f}")
    logger.info(f"Résultats enregistrés dans '{output_path}'.")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(run_random_search())
    except Exception as exc:
        logger.exception(f"Erreur critique dans search_random.py : {exc}")
        sys.exit(1)
