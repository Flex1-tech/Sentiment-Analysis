"""Job 3 — Optuna : Optimisation bayésienne avec TPESampler pour LogisticRegression et LinearSVC.

Protocole :
- Échantillonneur bayésien : TPESampler avec graine fixe (seed=42, multivariate=True).
- Évaluation rigoureuse par validation croisée stratifiée à 5 plis (StratifiedKFold, seed=42).
- Budgets équitables et documentés : 50 essais pour LogisticRegression ET 50 essais pour LinearSVC (100 essais au total).
- Objectif à maximiser : F1-macro moyen sur les plis de validation.
- Export complet de chaque essai dans 'results_optuna_search.json' et 'optuna_study.csv'.
- Journalisation détaillée dans 'optuna_search.log'.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import optuna
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from search_common import load_dataset_and_split, make_json_serializable, setup_experiment_logger

logger = setup_experiment_logger("optuna_search", "optuna_search.log")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def run_optuna_search(n_trials_per_model: int = None, timeout: int = None):
    if n_trials_per_model is None:
        try:
            total_env = os.environ.get("OPTUNA_TRIALS")
            if total_env:
                n_trials_per_model = max(10, int(total_env) // 2)
            else:
                n_trials_per_model = int(os.environ.get("OPTUNA_TRIALS_PER_MODEL", 50))
        except (ValueError, TypeError):
            n_trials_per_model = 50

    if timeout is None:
        try:
            timeout = int(os.environ.get("OPTUNA_TIMEOUT", 900))
        except (ValueError, TypeError):
            timeout = 900

    total_trials_target = n_trials_per_model * 2
    logger.info("=" * 70)
    logger.info("DÉMARRAGE DU JOB 3 : OPTIMISATION BAYÉSIENNE (Optuna - TPESampler)")
    logger.info(f"Budget alloué : {n_trials_per_model} essais LogisticRegression + {n_trials_per_model} essais LinearSVC = {total_trials_target} essais au total.")
    logger.info(f"Timeout global maximal : {timeout} secondes.")
    logger.info("=" * 70)

    # 1. Chargement et préparation des données
    _, _, y_train_list, _, X_train_pre, _, cv, meta = load_dataset_and_split(logger=logger)
    y_train = np.array(y_train_list)
    X_train_arr = np.array(X_train_pre)

    trials_history: List[Dict] = []
    t_global_start = time.time()
    is_interrupted = False

    def evaluate_cv(pipeline: Pipeline) -> tuple:
        fold_scores = []
        for train_idx, val_idx in cv.split(X_train_arr, y_train):
            X_tr, y_tr = X_train_arr[train_idx], y_train[train_idx]
            X_val, y_val = X_train_arr[val_idx], y_train[val_idx]

            pipeline.fit(X_tr, y_tr)
            y_pred = pipeline.predict(X_val)
            fold_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
            fold_scores.append(fold_f1)
        return float(np.mean(fold_scores)), float(np.std(fold_scores)), fold_scores

    # -------------------------------------------------------------------------
    # Étude 1 : LogisticRegression
    # -------------------------------------------------------------------------
    logger.info("-" * 65)
    logger.info(f"Lancement de l'étude Optuna pour LOGISTICREGRESSION ({n_trials_per_model} essais)...")

    def objective_lr(trial: optuna.Trial) -> float:
        t_trial_start = time.time()
        ngram_choice = trial.suggest_categorical("ngram_range", ["(1, 1)", "(1, 2)"])
        ngram_range = (1, 1) if ngram_choice == "(1, 1)" else (1, 2)
        min_df = trial.suggest_int("min_df", 1, 4)
        max_df = trial.suggest_float("max_df", 0.85, 1.0)
        sublinear_tf = trial.suggest_categorical("sublinear_tf", [True, False])
        max_feat_choice = trial.suggest_categorical("max_features", ["20000", "35000", "50000", "none"])
        max_features = None if max_feat_choice == "none" else int(max_feat_choice)

        c_val = trial.suggest_float("lr_C", 1e-3, 1e2, log=True)
        class_weight = trial.suggest_categorical("lr_class_weight", ["none", "balanced"])
        cw = None if class_weight == "none" else "balanced"
        solver = trial.suggest_categorical("lr_solver", ["lbfgs", "liblinear"])
        penalty = trial.suggest_categorical("lr_penalty_liblinear", ["l1", "l2"]) if solver == "liblinear" else "l2"

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=ngram_range,
                min_df=min_df,
                max_df=max_df,
                sublinear_tf=sublinear_tf,
                max_features=max_features,
            )),
            ("clf", LogisticRegression(
                C=c_val,
                class_weight=cw,
                solver=solver,
                penalty=penalty,
                max_iter=1000,
                random_state=42,
            )),
        ])

        mean_f1, std_f1, fold_scores = evaluate_cv(pipe)
        dur = round(time.time() - t_trial_start, 2)

        trials_history.append({
            "trial_id": len(trials_history) + 1,
            "model_type": "LogisticRegression",
            "params": make_json_serializable(trial.params),
            "mean_test_f1_macro": round(mean_f1, 4),
            "std_test_f1_macro": round(std_f1, 4),
            "split_test_scores": [round(s, 4) for s in fold_scores],
            "duration_sec": dur,
            "status": "COMPLETE",
        })

        logger.info(
            f"Essai #{len(trials_history):03d} (LR)  | F1-macro: {mean_f1:.4f} (+/- {std_f1:.4f}) | Durée: {dur:.2f}s"
        )
        return mean_f1

    study_lr = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
        study_name="nlp_optuna_logistic_regression",
    )

    try:
        study_lr.optimize(objective_lr, n_trials=n_trials_per_model, timeout=timeout // 2)
    except Exception as exc:
        logger.warning(f"Arrêt ou exception pendant l'étude LogisticRegression : {exc}")
        is_interrupted = True

    # -------------------------------------------------------------------------
    # Étude 2 : LinearSVC
    # -------------------------------------------------------------------------
    logger.info("-" * 65)
    logger.info(f"Lancement de l'étude Optuna pour LINEARSVC ({n_trials_per_model} essais)...")

    def objective_svc(trial: optuna.Trial) -> float:
        t_trial_start = time.time()
        ngram_choice = trial.suggest_categorical("ngram_range", ["(1, 1)", "(1, 2)"])
        ngram_range = (1, 1) if ngram_choice == "(1, 1)" else (1, 2)
        min_df = trial.suggest_int("min_df", 1, 4)
        max_df = trial.suggest_float("max_df", 0.85, 1.0)
        sublinear_tf = trial.suggest_categorical("sublinear_tf", [True, False])
        max_feat_choice = trial.suggest_categorical("max_features", ["20000", "35000", "50000", "none"])
        max_features = None if max_feat_choice == "none" else int(max_feat_choice)

        c_val = trial.suggest_float("svc_C", 1e-3, 1e2, log=True)
        class_weight = trial.suggest_categorical("svc_class_weight", ["none", "balanced"])
        cw = None if class_weight == "none" else "balanced"
        tol = trial.suggest_float("svc_tol", 1e-4, 1e-2, log=True)

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=ngram_range,
                min_df=min_df,
                max_df=max_df,
                sublinear_tf=sublinear_tf,
                max_features=max_features,
            )),
            ("clf", LinearSVC(
                C=c_val,
                class_weight=cw,
                tol=tol,
                max_iter=3000,
                random_state=42,
            )),
        ])

        mean_f1, std_f1, fold_scores = evaluate_cv(pipe)
        dur = round(time.time() - t_trial_start, 2)

        trials_history.append({
            "trial_id": len(trials_history) + 1,
            "model_type": "LinearSVC",
            "params": make_json_serializable(trial.params),
            "mean_test_f1_macro": round(mean_f1, 4),
            "std_test_f1_macro": round(std_f1, 4),
            "split_test_scores": [round(s, 4) for s in fold_scores],
            "duration_sec": dur,
            "status": "COMPLETE",
        })

        logger.info(
            f"Essai #{len(trials_history):03d} (SVC) | F1-macro: {mean_f1:.4f} (+/- {std_f1:.4f}) | Durée: {dur:.2f}s"
        )
        return mean_f1

    study_svc = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
        study_name="nlp_optuna_linearsvc",
    )

    try:
        study_svc.optimize(objective_svc, n_trials=n_trials_per_model, timeout=timeout // 2)
    except Exception as exc:
        logger.warning(f"Arrêt ou exception pendant l'étude LinearSVC : {exc}")
        is_interrupted = True

    total_time = round(time.time() - t_global_start, 2)

    # Export des DataFrames d'essais
    try:
        df_lr = study_lr.trials_dataframe()
        df_lr["study_model"] = "LogisticRegression"
        df_svc = study_svc.trials_dataframe()
        df_svc["study_model"] = "LinearSVC"
        df_combined = pd.concat([df_lr, df_svc], ignore_index=True)
        csv_path = Path("optuna_study.csv")
        df_combined.to_csv(csv_path, index=False)
        logger.info(f"Historique complet des {len(df_combined)} essais exporté dans '{csv_path}'.")
    except Exception as e:
        logger.warning(f"Erreur export optuna_study.csv : {e}")

    # Classement des essais terminés
    lr_trials = [t for t in trials_history if t["model_type"] == "LogisticRegression"]
    svc_trials = [t for t in trials_history if t["model_type"] == "LinearSVC"]

    models_summary = {}
    if lr_trials:
        best_lr = max(lr_trials, key=lambda x: x["mean_test_f1_macro"])
        models_summary["LogisticRegression"] = {
            "n_trials": len(lr_trials),
            "best_f1_macro": best_lr["mean_test_f1_macro"],
            "best_std_f1_macro": best_lr["std_test_f1_macro"],
            "best_params": best_lr["params"],
            "best_split_scores": best_lr["split_test_scores"],
        }
    if svc_trials:
        best_svc = max(svc_trials, key=lambda x: x["mean_test_f1_macro"])
        models_summary["LinearSVC"] = {
            "n_trials": len(svc_trials),
            "best_f1_macro": best_svc["mean_test_f1_macro"],
            "best_std_f1_macro": best_svc["std_test_f1_macro"],
            "best_params": best_svc["params"],
            "best_split_scores": best_svc["split_test_scores"],
        }

    best_overall = max(trials_history, key=lambda x: x["mean_test_f1_macro"]) if trials_history else None

    is_timeout = (len(lr_trials) < n_trials_per_model) or (len(svc_trials) < n_trials_per_model)
    if not trials_history:
        final_status = "failed_no_valid_trials"
    elif is_interrupted:
        final_status = "partial_interrupted"
    elif is_timeout:
        final_status = "partial_timeout"
    else:
        final_status = "completed"

    results_data = {
        "method": "Optuna",
        "sampler": "TPESampler",
        "protocol": {
            "n_splits": 5,
            "scoring": "f1_macro",
            "random_state": 42,
            "train_samples": len(X_train_pre),
            "allocation": "balanced_per_model",
            "trials_per_model_target": n_trials_per_model,
            "total_trials_target": n_trials_per_model * 2,
        },
        "n_trials_completed": len(trials_history),
        "total_duration_sec": total_time,
        "status": final_status,
        "is_complete": final_status == "completed",
        "models_summary": models_summary,
        "overall_best": {
            "model_type": best_overall["model_type"] if best_overall else None,
            "best_f1_macro": best_overall["mean_test_f1_macro"] if best_overall else 0.0,
            "best_std_f1_macro": best_overall["std_test_f1_macro"] if best_overall else 0.0,
            "best_params": best_overall["params"] if best_overall else {},
            "trial_id": best_overall["trial_id"] if best_overall else -1,
        },
        "all_trials": trials_history,
    }

    output_path = Path("results_optuna_search.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(results_data), f, indent=2, ensure_ascii=False)

    if final_status != "completed":
        partial_path = Path("results_optuna_partial.json")
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump(make_json_serializable(results_data), f, indent=2, ensure_ascii=False)
        logger.warning(
            f"RECHERCHE PARTIELLE : Statut = '{final_status}'. "
            f"Essais complétés : {len(trials_history)} / {n_trials_per_model * 2}. "
            f"Sauvegardé également dans '{partial_path}'."
        )

    logger.info("=" * 70)
    logger.info(f"JOB 3 TERMINÉ AVEC SUCCÈS en {total_time} s ({len(trials_history)} essais complétés).")
    if best_overall:
        logger.info(
            f"Gagnant Optuna : Essai #{best_overall['trial_id']} ({best_overall['model_type']}) "
            f"avec F1-macro = {best_overall['mean_test_f1_macro']:.4f} (+/- {best_overall['std_test_f1_macro']:.4f})"
        )
    logger.info(f"Résultats enregistrés dans '{output_path}'.")
    logger.info("=" * 70)
    if not trials_history:
        logger.error("ÉCHEC DU JOB 3 : Aucun essai n'a pu être complété.")
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_optuna_search())
    except Exception as exc:
        logger.exception(f"Erreur critique dans search_optuna.py : {exc}")
        sys.exit(1)
