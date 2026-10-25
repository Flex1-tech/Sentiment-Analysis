"""Orchestrateur local unifié pour la recherche d'hyperparamètres et la sélection du meilleur modèle NLP.

Ce script permet d'exécuter localement la suite complète des 4 jobs :
1. Job 1 — GridSearchCV (search_grid.py)
2. Job 2 — RandomizedSearchCV (search_random.py)
3. Job 3 — Optuna avec TPESampler (search_optuna.py)
4. Job 4 — Comparaison, sélection et déploiement du modèle gagnant (compare_and_select.py)
"""

import logging
import sys
import time

from compare_and_select import run_comparison_and_selection
from search_common import setup_experiment_logger
from search_grid import run_grid_search
from search_optuna import run_optuna_search
from search_random import run_random_search

logger = setup_experiment_logger("sentiment_analysis_orchestrator", "pipeline.log")


def run_full_pipeline():
    logger.info("=" * 80)
    logger.info("LANCEMENT COMPLET DE LA CAMPAGNE D'OPTIMISATION D'HYPERPARAMÈTRES NLP")
    logger.info("=" * 80)

    t0 = time.time()

    # 1. Job 1 - GridSearchCV
    logger.info(">>> ÉTAPE 1/4 : Exécution de GridSearchCV...")
    code_grid = run_grid_search()
    if code_grid != 0:
        logger.error("Échec de l'étape GridSearchCV. Arrêt du pipeline.")
        return 1

    # 2. Job 2 - RandomizedSearchCV
    logger.info(">>> ÉTAPE 2/4 : Exécution de RandomizedSearchCV...")
    code_random = run_random_search()
    if code_random != 0:
        logger.error("Échec de l'étape RandomizedSearchCV. Arrêt du pipeline.")
        return 1

    # 3. Job 3 - Optuna
    logger.info(">>> ÉTAPE 3/4 : Exécution de Optuna (TPESampler)...")
    code_optuna = run_optuna_search()
    if code_optuna != 0:
        logger.error("Échec de l'étape Optuna. Arrêt du pipeline.")
        return 1

    # 4. Job 4 - Comparaison et Sélection
    logger.info(">>> ÉTAPE 4/4 : Comparaison globale, sélection et entraînement final...")
    code_select = run_comparison_and_selection()
    if code_select != 0:
        logger.error("Échec de l'étape de comparaison et sélection. Arrêt du pipeline.")
        return 1

    total_duration = round(time.time() - t0, 2)
    logger.info("=" * 80)
    logger.info(f"CAMPAGNE D'OPTIMISATION TERMINÉE AVEC SUCCÈS EN {total_duration} s.")
    logger.info("Fichiers générés :")
    logger.info("  - results_grid_search.json")
    logger.info("  - results_random_search.json")
    logger.info("  - results_optuna_search.json & optuna_study.csv")
    logger.info("  - model_search_comparison.csv & model_search_results.json")
    logger.info("  - best_model.joblib & best_model_config.json")
    logger.info("=" * 80)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_full_pipeline())
    except Exception as exc:
        logger.exception(f"Erreur critique lors de l'exécution de l'orchestrateur : {exc}")
        sys.exit(1)
