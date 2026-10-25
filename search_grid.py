"""Job 1 — GridSearchCV : Recherche exhaustive sur grilles raisonnées pour LogisticRegression et LinearSVC.

Protocole :
- Évaluation par validation croisée stratifiée à 5 plis (StratifiedKFold, seed=42).
- Métrique d'optimisation : F1-macro.
- Enregistrement complet de toutes les configurations, scores par pli, écarts-types et temps.
- Sauvegarde des résultats dans 'results_grid_search.json' et des logs dans 'grid_search.log'.
"""

import json
import time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from search_common import load_dataset_and_split, make_json_serializable, setup_experiment_logger

logger = setup_experiment_logger("grid_search", "grid_search.log")


def run_grid_search():
    logger.info("=" * 70)
    logger.info("DÉMARRAGE DU JOB 1 : RECHERCHE PAR GRILLE (GridSearchCV)")
    logger.info("=" * 70)

    # 1. Chargement et préparation des données
    _, _, y_train, _, X_train_pre, _, cv, meta = load_dataset_and_split(logger=logger)

    # 2. Définition des espaces de recherche par grille
    # Grille 1 : LogisticRegression
    pipe_lr = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    param_grid_lr = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2, 3],
        "tfidf__sublinear_tf": [True, False],
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
        "clf__solver": ["lbfgs"],
        "clf__penalty": ["l2"],
    }

    # Grille 2 : LinearSVC
    pipe_svc = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LinearSVC(max_iter=3000, random_state=42)),
    ])
    param_grid_svc = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2, 3],
        "tfidf__sublinear_tf": [True, False],
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }

    n_combos_lr = int(np.prod([len(v) for v in param_grid_lr.values()]))
    n_fits_lr = n_combos_lr * cv.get_n_splits()
    n_combos_svc = int(np.prod([len(v) for v in param_grid_svc.values()]))
    n_fits_svc = n_combos_svc * cv.get_n_splits()
    total_combos = n_combos_lr + n_combos_svc
    total_fits = n_fits_lr + n_fits_svc

    logger.info(f"Modèle 1 (LogisticRegression) : {n_combos_lr} combinaisons x {cv.get_n_splits()} plis = {n_fits_lr} fits.")
    logger.info(f"Modèle 2 (LinearSVC)          : {n_combos_svc} combinaisons x {cv.get_n_splits()} plis = {n_fits_svc} fits.")
    logger.info(f"TOTAL RECHERCHE PAR GRILLE     : {total_combos} combinaisons x 5 plis = {total_fits} fits au total.")
    logger.info("Nature de la recherche : Exhaustive sur l'ensemble de la grille déclarée.")

    results_data = {
        "method": "GridSearchCV",
        "protocol": {
            "n_splits": 5,
            "scoring": "f1_macro",
            "random_state": 42,
            "train_samples": len(X_train_pre),
            "search_type": "exhaustive_defined_grid",
        },
        "total_combinations": total_combos,
        "total_fits": total_fits,
        "models": {},
        "overall_best": None,
    }

    experiments = [
        ("LogisticRegression", pipe_lr, param_grid_lr, n_combos_lr, n_fits_lr),
        ("LinearSVC", pipe_svc, param_grid_svc, n_combos_svc, n_fits_svc),
    ]

    all_best_candidates = []
    t_global_start = time.time()

    for model_name, pipeline, param_grid, n_combos, n_fits in experiments:
        logger.info("-" * 65)
        logger.info(f"Lancement de GridSearchCV pour {model_name.upper()} ({n_combos} combinaisons, {n_fits} fits)...")
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            return_train_score=True,
            verbose=1,
            refit=False,
        )

        t_start = time.time()
        grid_search.fit(X_train_pre, y_train)
        duration = time.time() - t_start
        logger.info(f"GridSearchCV {model_name} terminé en {duration:.2f} s.")
        logger.info(f"Meilleur score F1-macro CV ({model_name}) : {grid_search.best_score_:.4f}")
        logger.info(f"Meilleurs hyperparamètres : {grid_search.best_params_}")

        # Extraction détaillée de toutes les configurations évaluées
        cv_res = grid_search.cv_results_
        configurations = []
        for i in range(len(cv_res["params"])):
            split_scores = [float(cv_res[f"split{fold}_test_score"][i]) for fold in range(cv.get_n_splits())]
            cfg = {
                "combination_id": i + 1,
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
            "n_combinations": n_combos,
            "n_fits": n_fits,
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

    # Détermination du gagnant pour GridSearchCV
    all_best_candidates.sort(key=lambda x: x["best_f1_macro"], reverse=True)
    winner = all_best_candidates[0]
    total_time = round(time.time() - t_global_start, 2)
    results_data["overall_best"] = winner
    results_data["total_duration_sec"] = total_time
    results_data["status"] = "completed"

    output_path = Path("results_grid_search.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(results_data), f, indent=2, ensure_ascii=False)

    logger.info("=" * 70)
    logger.info(f"JOB 1 TERMINÉ AVEC SUCCÈS en {total_time} s.")
    logger.info(f"Gagnant GridSearchCV : {winner['model_type']} avec F1-macro = {winner['best_f1_macro']:.4f}")
    logger.info(f"Résultats enregistrés dans '{output_path}'.")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(run_grid_search())
    except Exception as exc:
        logger.exception(f"Erreur critique dans search_grid.py : {exc}")
        sys.exit(1)
