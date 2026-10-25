"""Prétraitement NLP unifié et lemmatisation optimisée pour l'anglais."""

import functools
import re
from typing import Any, List, Set, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_LEMMATIZER = None


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        try:
            from nltk.stem import WordNetLemmatizer
            lem = WordNetLemmatizer()
            _ = lem.lemmatize("cats")
            _LEMMATIZER = lem
        except Exception:
            _LEMMATIZER = "fallback"
    return _LEMMATIZER


_NEGATIONS: Set[str] = {"not", "no", "nor", "neither", "never", "cannot", "n't", "without"}


@functools.lru_cache(maxsize=1)
def get_stopwords() -> frozenset:
    # Mis en cache : l'appel était refait pour chaque document (≈ 5 ms par appel mesuré).
    try:
        from nltk.corpus import stopwords
        return frozenset(set(stopwords.words("english")) - _NEGATIONS)
    except Exception:
        return {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
            "to", "for", "with", "by", "about", "of", "and", "or", "it", "this",
            "that", "from", "up", "out", "over", "down", "under", "again"
        }


@functools.lru_cache(maxsize=100000)
def lemmatize_token(token: str) -> str:
    """Lemmatise un token anglais avec détection morphologique rapide."""
    if len(token) <= 2:
        return token
    lem = _get_lemmatizer()
    if lem != "fallback" and lem is not None:
        try:
            if token.endswith(("ing", "ed")):
                lv = lem.lemmatize(token, pos="v")
                if lv != token:
                    return lv
            if token.endswith("s") and not token.endswith("ss"):
                ln = lem.lemmatize(token, pos="n")
                if ln != token:
                    return ln
            if token.endswith(("er", "est")):
                la = lem.lemmatize(token, pos="a")
                if la != token:
                    return la
            return lem.lemmatize(token, pos="n")
        except Exception:
            pass
    # Règle fallback
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def clean_text_pipeline(text: Any, restore_tag_questions: bool = False) -> str:
    """Nettoyage des mojibakes, backticks, censures et ponctuation expressive."""
    if pd.isna(text) or text is None:
        return ""
    s = str(text).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return ""

    s = re.sub(r"([a-zA-Z])(?:ï¿½|\ufffd)([a-zA-Z])", r"\1'\2", s)
    s = s.replace("ï¿½", "").replace("\ufffd", "")
    s = re.sub(r"[`’‘´ʼʻ]", "'", s)
    s = re.sub(r"(?<!\w)\*+([a-zA-Z]+)\*+(?!\w)", r"\1", s)

    if restore_tag_questions:
        s = re.sub(
            r"\b(isn|wasn|won|doesn|haven|hasn|hadn|wouldn|couldn|shouldn|aren|don)'\*+(?=[.?!,\s]|$)",
            r"\1't it",
            s,
            flags=re.I,
        )
    else:
        s = re.sub(
            r"\b(isn|wasn|won|doesn|haven|hasn|hadn|wouldn|couldn|shouldn|aren|don)'\*+",
            r"\1't CENSORED",
            s,
            flags=re.I,
        )

    s = re.sub(r"\b([a-zA-Z]+)'\*+'s\b", r"\1 CENSORED's", s, flags=re.I)
    s = re.sub(r"([a-zA-Z0-9])([,\.;:!\?]+)(\*+)", r"\1 \2 \3", s)
    s = re.sub(r"(\*+)([,\.;:!\?]+)([a-zA-Z0-9])", r"\1 \2 \3", s)

    s = re.sub(r"(?<!\w)[fF]\*+[a-zA-Z]*(?!\w)", "CENSORED", s)
    s = re.sub(r"\b[sS]\*+[tT]\b", "CENSORED", s)
    s = re.sub(r"\b[sS][hH]\*+\b", "CENSORED", s)
    s = re.sub(r"\*{2,}", "CENSORED", s)
    s = re.sub(r"(?<!\S)\*+(?!\S)", "", s)
    s = re.sub(r"^\*+|\*+$", "", s)

    s = re.sub(r"!{3,}", "!!", s)
    s = re.sub(r"\?{3,}", "??", s)
    s = re.sub(r"\.{4,}", "...", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def expand_contractions(text: str) -> str:
    """Expansion rapide des contractions si une apostrophe est présente."""
    if not text or "'" not in text:
        return text if text else ""
    try:
        import contractions
        return contractions.fix(text)
    except Exception:
        return text


def preprocess_nlp(text: Any) -> str:
    """Pipeline de prétraitement ordonné : Nettoyage -> Contraction -> Stopwords -> Lemmatisation."""
    if pd.isna(text) or text is None:
        return ""
    cleaned = clean_text_pipeline(text)
    if not cleaned:
        return ""
    expanded = expand_contractions(cleaned).lower()
    tokens = re.findall(r"\b[a-zA-Z]+\b", expanded)
    if not tokens:
        return ""
    sw = get_stopwords()
    filtered = [t for t in tokens if t not in sw]
    lemmas = [lemmatize_token(t) for t in filtered]
    return " ".join(lemmas).strip()


class NLPPipelinePreprocessor(BaseEstimator, TransformerMixin):
    """Transformateur scikit-learn pour l'inférence de production."""

    def fit(self, X: Any, y: Any = None):
        return self

    def transform(self, X: Union[List[Any], pd.Series, np.ndarray]) -> List[str]:
        if isinstance(X, str):
            return [preprocess_nlp(X)]
        return [preprocess_nlp(item) for item in X]
