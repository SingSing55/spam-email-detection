"""
utils.py — shared preprocessing and prediction utilities.
Imported by both hybrid_spam_classifier.py and app.py so logic lives in one place.
"""
import re
import logging

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from scipy.sparse import hstack

logger = logging.getLogger(__name__)

# ── NLTK bootstrap ─────────────────────────────────────────────────────────────
for _resource in ('punkt', 'punkt_tab', 'stopwords'):
    nltk.download(_resource, quiet=True)

_stemmer    = PorterStemmer()
_stop_words = set(stopwords.words('english'))


# ── Text preprocessing ─────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """
    Lowercase → strip non-alpha → tokenise → remove stopwords → stem.
    Returns a single whitespace-joined string of stems.
    """
    text   = text.lower()
    text   = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [
        _stemmer.stem(w)
        for w in tokens
        if w not in _stop_words and len(w) > 2
    ]
    return ' '.join(tokens)


# ── Feature extraction ─────────────────────────────────────────────────────────

def build_features(texts, bow_vec, tfidf_vec, fit: bool = False):
    """
    Combine BOW and TF-IDF into a single sparse matrix.

    Parameters
    ----------
    texts     : iterable of preprocessed strings
    bow_vec   : CountVectorizer instance
    tfidf_vec : TfidfVectorizer instance
    fit       : if True, call fit_transform; otherwise transform only
    """
    if fit:
        bow   = bow_vec.fit_transform(texts)
        tfidf = tfidf_vec.fit_transform(texts)
    else:
        bow   = bow_vec.transform(texts)
        tfidf = tfidf_vec.transform(texts)
    return hstack([bow, tfidf])


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict_email(email_text: str, model_info: dict) -> dict:
    """
    Classify a single email as SPAM or HAM.

    Parameters
    ----------
    email_text : raw email string (not preprocessed)
    model_info : dict with keys: model, bow_vectorizer, tfidf_vectorizer

    Returns
    -------
    dict with keys: prediction, confidence, spam_probability, ham_probability
    """
    processed = preprocess_text(email_text)

    if not processed.strip():
        logger.warning("Email reduced to empty string after preprocessing — defaulting to HAM/50%%")
        return {
            'prediction':      'HAM',
            'confidence':       50.0,
            'spam_probability': 50.0,
            'ham_probability':  50.0,
        }

    features   = build_features(
        [processed],
        model_info['bow_vectorizer'],
        model_info['tfidf_vectorizer'],
    )
    prediction  = model_info['model'].predict(features)[0]
    probability = model_info['model'].predict_proba(features)[0]

    return {
        'prediction':      'SPAM' if prediction == 1 else 'HAM',
        'confidence':       float(max(probability) * 100),
        'spam_probability': float(probability[1] * 100),
        'ham_probability':  float(probability[0] * 100),
    }
