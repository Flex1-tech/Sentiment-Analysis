"""Export et automatisation de sentiment_analysis (2).ipynb.

Ce script intègre :
1. Prétraitement NLP complet avec lemmatisation anglaise rapide.
2. Gestion stricte des NaN/None transformés en '' sans artefact 'nan'.
3. Entraînement et comparaison de SVM (LinearSVC) et Régression Logistique.
4. Évaluation complète : Accuracy, F1-macro, F1-pondéré, matrice de confusion.
5. Sélection automatique du gagnant selon le F1-macro.
6. Export de l'unique modèle gagnant dans 'best_model.joblib'.
7. Validation du rechargement et test d'inférence directe sur texte brut.
8. Journalisation détaillée dans la console et dans 'pipeline.log'.
"""

import json
import logging
import sys
import time
from pathlib import Path
import platform
from datetime import datetime, timezone
import joblib
import nltk
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocessing import (
    NLPPipelinePreprocessor,
    clean_text_pipeline,
    expand_contractions,
    lemmatize_token,
    preprocess_nlp,
)

# ---------------------------------------------------------------------------
# 1. Configuration du Logging (Console + pipeline.log)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("sentiment_analysis_pipeline")


def make_json_serializable(obj):
    """Convertit récursivement les types non sérialisables en types Python standards."""
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_serializable(item) for item in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# 2. Entraînement, Évaluation et Comparaison des Modèles
# ---------------------------------------------------------------------------
def run_model_training_and_comparison():
    logger.info("=" * 70)
    logger.info("DÉMARRAGE DU PIPELINE COMPLET NLP (sentiment_analysis_2.py)")
    logger.info("=" * 70)

    # 1. Chargement des données
    data_file = Path("train.csv")
    if not data_file.exists():
        logger.error(f"Fichier de données {data_file} introuvable.")
        sys.exit(1)

    df = pd.read_csv(data_file)
    logger.info(f"Dataset train.csv chargé : {len(df)} lignes.")

    # 2. Gestion stricte des NaN en ""
    df["selected_text"] = df["selected_text"].fillna("").astype(str)
    if "text" in df.columns:
        df["text"] = df["text"].fillna("").astype(str)
        mask_empty = df["selected_text"] == ""
        df.loc[mask_empty, "selected_text"] = df.loc[mask_empty, "text"]

    df = df[df["selected_text"] != ""].copy()
    df = df.dropna(subset=["sentiment"]).copy()
    logger.info(f"Lignes exploitables après traitement des NaN : {len(df)}")

    X_raw = df["selected_text"].tolist()
    y = df["sentiment"].tolist()

    # 3. Partition train / test stratifiée (80% train, 20% test)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Données partitionnées : Train={len(X_train_raw)}, Test={len(X_test_raw)}")

    # 4. Prétraitement et lemmatisation
    logger.info("Application du prétraitement et de la lemmatisation sur le jeu d'entraînement...")
    t0 = time.time()
    X_train_pre = [preprocess_nlp(t) for t in X_train_raw]
    logger.info(f"Prétraitement d'entraînement terminé en {time.time() - t0:.2f} s.")

    logger.info("Prétraitement et lemmatisation sur le jeu de test...")
    t1 = time.time()
    X_test_pre = [preprocess_nlp(t) for t in X_test_raw]
    logger.info(f"Prétraitement de test terminé en {time.time() - t1:.2f} s.")

    # 5. Vectorisation TF-IDF commune
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=50000,
    )
    X_train_vec = tfidf.fit_transform(X_train_pre)
    X_test_vec = tfidf.transform(X_test_pre)
    logger.info(f"TF-IDF ajusté. Dimension du vocabulaire : {X_train_vec.shape[1]} caractéristiques.")

    # 6. Entraînement et comparaison des deux modèles candidats
    models = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42),
        "svm": LinearSVC(C=1.0, max_iter=3000, random_state=42),
    }

    metrics_results = {}
    for name, clf in models.items():
        logger.info(f"Entraînement de {name.upper()}...")
        t_clf = time.time()
        clf.fit(X_train_vec, y_train)
        train_time = time.time() - t_clf

        y_pred = clf.predict(X_test_vec)
        acc = float(accuracy_score(y_test, y_pred))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        prec_m = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_m = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

        logger.info(
            f"Résultats {name.upper()} : Accuracy={acc:.4f} | F1-macro={f1_m:.4f} | "
            f"F1-pondéré={f1_w:.4f} | Temps={train_time:.2f}s"
        )
        metrics_results[name] = {
            "accuracy": acc,
            "f1_macro": f1_m,
            "f1_weighted": f1_w,
            "precision_macro": prec_m,
            "recall_macro": rec_m,
            "train_time_sec": train_time,
            "report": classification_report(y_test, y_pred, zero_division=0),
            "classifier": clf,
        }

    # 7. Sélection automatique du meilleur modèle selon le F1-score macro
    lr_f1 = metrics_results["logistic_regression"]["f1_macro"]
    svm_f1 = metrics_results["svm"]["f1_macro"]

    if abs(lr_f1 - svm_f1) > 1e-4:
        winner_name = "logistic_regression" if lr_f1 > svm_f1 else "svm"
        reason = f"{winner_name} l'emporte avec un F1-macro de {max(lr_f1, svm_f1):.4f} contre {min(lr_f1, svm_f1):.4f}"
    else:
        lr_acc = metrics_results["logistic_regression"]["accuracy"]
        svm_acc = metrics_results["svm"]["accuracy"]
        winner_name = "logistic_regression" if lr_acc >= svm_acc else "svm"
        reason = f"Égalité sur F1-macro. Départage par accuracy ({max(lr_acc, svm_acc):.4f})"

    winner_metrics = metrics_results[winner_name]
    logger.info("=" * 70)
    logger.info(f"MODÈLE RETENU : {winner_name.upper()}")
    logger.info(f"Justification : {reason}")
    logger.info("=" * 70)

    # 8. Export de l'UNIQUE modèle gagnant dans best_model.joblib
    export_pipeline = Pipeline([
        ("preprocessor", NLPPipelinePreprocessor()),
        ("tfidf", tfidf),
        ("classifier", winner_metrics["classifier"]),
    ])

    best_model_path = Path("best_model.joblib")
    joblib.dump(export_pipeline, best_model_path)
    file_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    logger.info(f"Modèle gagnant exporté dans '{best_model_path}' ({file_size_mb:.2f} Mo).")

    # 9. Validation du rechargement et test d'inférence
    logger.info("Validation du rechargement de best_model.joblib...")
    loaded_model = joblib.load(best_model_path)
    test_texts = [
        "I absolutely love this, it makes me feel so happy and blessed!!",
        "This is the worst and most awful day ever, I hate it so much...",
        "The train leaves at 9:00 am tomorrow morning.",
    ]
    preds = loaded_model.predict(test_texts)
    logger.info("Prédictions de test après rechargement :")
    for text, pred in zip(test_texts, preds):
        logger.info(f"  '{text}' -> [{pred}]")

    # 10. Sauvegarde de la configuration complète du meilleur modèle (best_model_config.json)
    winner_clf = winner_metrics["classifier"]
    best_config = {
        "best_model": {
            "name": type(winner_clf).__name__,
            "type": f"{winner_clf.__module__}.{type(winner_clf).__name__}",
            "hyperparameters": make_json_serializable(winner_clf.get_params()),
        },
        "preprocessing": {
            "vectorizer": "TfidfVectorizer",
            "vectorizer_params": make_json_serializable(tfidf.get_params()),
            "lemmatization": True,
            "lemmatization_method": "WordNetLemmatizer (NLTK) with morphological fast cache",
            "missing_text_value": "",
            "text_cleaning": [
                "normalize_backticks",
                "mask_censored_words",
                "expand_contractions",
                "remove_special_characters_and_numbers",
                "lemmatization",
            ],
        },
        "selection": {
            "primary_metric": "f1_macro",
            "best_score": round(winner_metrics["f1_macro"], 4),
            "justification": reason,
        },
        "metrics": {
            "accuracy": round(winner_metrics["accuracy"], 4),
            "precision_macro": round(winner_metrics["precision_macro"], 4),
            "recall_macro": round(winner_metrics["recall_macro"], 4),
            "f1_macro": round(winner_metrics["f1_macro"], 4),
            "f1_weighted": round(winner_metrics["f1_weighted"], 4),
        },
        "comparative_results": {
            name: {
                "model_class": type(v["classifier"]).__name__,
                "accuracy": round(v["accuracy"], 4),
                "precision_macro": round(v["precision_macro"], 4),
                "recall_macro": round(v["recall_macro"], 4),
                "f1_macro": round(v["f1_macro"], 4),
                "f1_weighted": round(v["f1_weighted"], 4),
                "train_time_sec": round(v["train_time_sec"], 2),
            }
            for name, v in metrics_results.items()
        },
        "data_and_reproducibility": {
            "dataset": str(data_file),
            "target_column": "sentiment",
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
            "train_samples": len(X_train_raw),
            "test_samples": len(X_test_raw),
            "vocabulary_size": int(X_train_vec.shape[1]),
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "nltk_version": nltk.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
        },
        "training_metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "exported_artifact": str(best_model_path),
        },
        "artifact": str(best_model_path),
    }

    config_path = Path("best_model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(best_config, f, indent=2, ensure_ascii=False)
    logger.info(f"Configuration complète du meilleur modèle sauvegardée dans '{config_path}'.")

    # 11. Sauvegarde du rapport d'évaluation comparatif (model_comparison_report.json)
    report_data = {
        "selected_model": winner_name,
        "justification": reason,
        "metrics": {
            k: {
                "accuracy": v["accuracy"],
                "f1_macro": v["f1_macro"],
                "f1_weighted": v["f1_weighted"],
                "train_time_sec": v["train_time_sec"],
            }
            for k, v in metrics_results.items()
        },
    }
    with open("model_comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info("Rapport d'évaluation sauvegardé dans 'model_comparison_report.json'.")
    logger.info("Pipeline exécuté avec succès.")
    return 0


if __name__ == "__main__":
    exit_code = run_model_training_and_comparison()
    sys.exit(exit_code)
