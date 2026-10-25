"""Export et automatisation de sentiment_analysis.ipynb.

Ce script effectue :
1. L'inspection et le chargement de 'train.csv'.
2. La gestion stricte des NaN remplacés par '' (sans artefact 'nan').
3. Le nettoyage textuel des tweets (mojibakes, censure, ponctuation).
4. L'expansion méthodique des contractions (contractions.fix).
5. L'export du jeu préparé dans 'df_reduced.csv'.
"""

import logging
import sys
from pathlib import Path
import pandas as pd

from preprocessing import clean_text_pipeline, expand_contractions

# Configuration de l'encodage UTF-8 pour la console sous Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Configuration du logging vers console et pipeline.log
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("sentiment_analysis")


def main():
    logger.info("Démarrage du script sentiment_analysis.py (issu de sentiment_analysis.ipynb)")

    csv_path = Path("train.csv")
    if not csv_path.exists():
        logger.error(f"Fichier introuvable : {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    logger.info(f"Dataset train.csv chargé : {len(df)} lignes.")

    # Gestion stricte des NaN en chaîne vide ""
    df["selected_text"] = df["selected_text"].fillna("").astype(str)
    nan_count = (df["selected_text"] == "").sum()
    logger.info(f"Textes vides / NaN détectés et remplacés par '': {nan_count}")

    df_reduced = df[["selected_text", "sentiment"]].copy()

    # Nettoyage
    logger.info("Application du nettoyage textuel...")
    df_reduced["selected_text_clean"] = df_reduced["selected_text"].apply(clean_text_pipeline)

    # Expansion des contractions
    logger.info("Application de l'expansion des contractions...")
    df_reduced["selected_text_expanded"] = df_reduced["selected_text_clean"].apply(expand_contractions)

    output_file = Path("df_reduced.csv")
    df_reduced.to_csv(output_file, index=False)
    logger.info(f"df_reduced.csv sauvegardé avec succès ({len(df_reduced)} lignes).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception(f"Erreur critique dans sentiment_analysis.py : {exc}")
        sys.exit(1)
