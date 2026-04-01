"""
hybrid_spam_classifier.py
=========================
End-to-end training pipeline for the Hybrid Spam Email Classifier.

Feature strategy : BOW (CountVectorizer) + TF-IDF → stacked sparse matrix
Models evaluated : 8 individual classifiers + 3 ensemble methods
Best model       : serialised to MODEL_PATH (see config.py)
Artifacts        : result charts saved to RESULTS_DIR
"""

import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import hstack
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import config
from utils import build_features, preprocess_text

import warnings
warnings.filterwarnings('ignore')

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# ── Results directory ──────────────────────────────────────────────────────────
os.makedirs(config.RESULTS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 1 — Loading data from %s", config.DATA_PATH)

df = pd.read_csv(config.DATA_PATH, encoding='latin-1')
df = df[['v1', 'v2']].rename(columns={'v1': 'Category', 'v2': 'Text'})

log.info("Dataset loaded: %d emails", len(df))
log.info("Class distribution:\n%s", df['Category'].value_counts().to_string())


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 2 — Preprocessing text")

df['Processed_Text'] = df['Text'].apply(preprocess_text)
df = df[df['Processed_Text'].str.len() > 0].copy()
df['Label'] = df['Category'].map({'ham': 0, 'spam': 1})

log.info("After preprocessing: %d emails  |  spam=%d  ham=%d",
         len(df), df['Label'].sum(), (df['Label'] == 0).sum())


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 3 — Extracting hybrid BOW + TF-IDF features")

bow_vectorizer   = CountVectorizer(
    max_features=config.MAX_FEATURES_BOW,
    ngram_range=config.NGRAM_RANGE,
)
tfidf_vectorizer = TfidfVectorizer(
    max_features=config.MAX_FEATURES_TFIDF,
    ngram_range=config.NGRAM_RANGE,
    min_df=config.MIN_DF,
)

hybrid_features = build_features(
    df['Processed_Text'], bow_vectorizer, tfidf_vectorizer, fit=True
)
log.info("Hybrid feature matrix shape: %s", hybrid_features.shape)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 4 — Splitting data  (test_size=%.0f%%)", config.TEST_SIZE * 100)

X_train, X_test, y_train, y_test = train_test_split(
    hybrid_features,
    df['Label'],
    test_size=config.TEST_SIZE,
    random_state=config.RANDOM_STATE,
    stratify=df['Label'],
)
log.info("Train: %d samples  |  Test: %d samples", X_train.shape[0], X_test.shape[0])


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — INDIVIDUAL CLASSIFIERS
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 5 — Training individual classifiers")

base_classifiers = {
    'Multinomial NB':    MultinomialNB(alpha=0.1),
    'Bernoulli NB':      BernoulliNB(alpha=0.1),
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0,
                                               random_state=config.RANDOM_STATE),
    'Random Forest':     RandomForestClassifier(n_estimators=100,
                                                random_state=config.RANDOM_STATE,
                                                n_jobs=-1),
    'SVM':               SVC(kernel='linear', C=1.0,
                             random_state=config.RANDOM_STATE,
                             probability=True),
    'MLP':               MLPClassifier(hidden_layer_sizes=(100, 50),
                                       max_iter=500,
                                       random_state=config.RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100,
                                                    random_state=config.RANDOM_STATE),
    'AdaBoost':          AdaBoostClassifier(n_estimators=100,
                                            random_state=config.RANDOM_STATE),
}

results = {}

for name, clf in base_classifiers.items():
    log.info("  Training %s …", name)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    results[name] = {
        'Accuracy':  accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall':    recall_score(y_test, y_pred),
        'F1':        f1_score(y_test, y_pred),
        'ROC-AUC':   roc_auc_score(y_test, y_prob),
        'Model':     clf,
        'y_prob':    y_prob,
    }
    log.info(
        "    Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f  AUC=%.4f",
        results[name]['Accuracy'], results[name]['Precision'],
        results[name]['Recall'],   results[name]['F1'],
        results[name]['ROC-AUC'],
    )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — ENSEMBLE MODELS
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 6 — Building ensemble models")

# Soft voting
log.info("  Soft Voting Ensemble …")
voting_soft = VotingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr',  LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
        ('rf',  RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)),
        ('svm', SVC(kernel='linear', probability=True, random_state=config.RANDOM_STATE)),
    ],
    voting='soft',
)
voting_soft.fit(X_train, y_train)
_p = voting_soft.predict(X_test)
_prob = voting_soft.predict_proba(X_test)[:, 1]
results['Voting (Soft)'] = {
    'Accuracy':  accuracy_score(y_test, _p),
    'Precision': precision_score(y_test, _p),
    'Recall':    recall_score(y_test, _p),
    'F1':        f1_score(y_test, _p),
    'ROC-AUC':   roc_auc_score(y_test, _prob),
    'Model':     voting_soft,
    'y_prob':    _prob,
}

# Hard voting
log.info("  Hard Voting Ensemble …")
voting_hard = VotingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr',  LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
        ('rf',  RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)),
    ],
    voting='hard',
)
voting_hard.fit(X_train, y_train)
_p = voting_hard.predict(X_test)
# Hard voting has no predict_proba — use individual model probas as proxy
_prob_lr = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE).fit(X_train, y_train).predict_proba(X_test)[:, 1]
results['Voting (Hard)'] = {
    'Accuracy':  accuracy_score(y_test, _p),
    'Precision': precision_score(y_test, _p),
    'Recall':    recall_score(y_test, _p),
    'F1':        f1_score(y_test, _p),
    'ROC-AUC':   roc_auc_score(y_test, _prob_lr),
    'Model':     voting_hard,
    'y_prob':    _prob_lr,
}

# Stacking
log.info("  Stacking Ensemble …")
stacking = StackingClassifier(
    estimators=[
        ('mnb', MultinomialNB(alpha=0.1)),
        ('lr',  LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
        ('rf',  RandomForestClassifier(n_estimators=50, random_state=config.RANDOM_STATE, n_jobs=-1)),
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
)
stacking.fit(X_train, y_train)
_p = stacking.predict(X_test)
_prob = stacking.predict_proba(X_test)[:, 1]
results['Stacking'] = {
    'Accuracy':  accuracy_score(y_test, _p),
    'Precision': precision_score(y_test, _p),
    'Recall':    recall_score(y_test, _p),
    'F1':        f1_score(y_test, _p),
    'ROC-AUC':   roc_auc_score(y_test, _prob),
    'Model':     stacking,
    'y_prob':    _prob,
}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — CROSS-VALIDATION (top 5 models by accuracy)
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 7 — %d-fold cross-validation on top models", config.CV_FOLDS)

results_df = pd.DataFrame([
    {'Model': k, **{m: v for m, v in r.items() if m not in ('Model', 'y_prob')}}
    for k, r in results.items()
]).sort_values('Accuracy', ascending=False).reset_index(drop=True)

top5_names = results_df.head(5)['Model'].tolist()
cv_scores  = {}

for name in top5_names:
    clf = results[name]['Model']
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    scores = cross_val_score(clf, hybrid_features, df['Label'],
                             cv=skf, scoring='f1', n_jobs=-1)
    cv_scores[name] = scores
    log.info("  %-25s CV-F1 = %.4f ± %.4f", name, scores.mean(), scores.std())


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 8 — Results summary")

print("\n" + "=" * 90)
print("MODEL PERFORMANCE COMPARISON (sorted by Accuracy)")
print("=" * 90)
display_cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
print(results_df[display_cols].to_string(index=False, float_format='%.4f'))

best_name  = results_df.iloc[0]['Model']
best_acc   = results_df.iloc[0]['Accuracy']
log.info("Best model: %s  |  Accuracy: %.4f", best_name, best_acc)

best_model = results[best_name]['Model']
y_pred_best = best_model.predict(X_test)
print("\nClassification Report —", best_name)
print(classification_report(y_test, y_pred_best, target_names=['Ham', 'Spam']))


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 9 — Generating visualisations")

sns.set_theme(style='whitegrid', palette='muted')
fig, axes = plt.subplots(2, 3, figsize=(20, 13))
fig.suptitle('Spam Email Classifier — Model Evaluation', fontsize=16, fontweight='bold', y=1.01)

# ── Plot 1: Accuracy bar chart ─────────────────────────────────────────────────
ax = axes[0, 0]
palette = sns.color_palette('viridis', len(results_df))
bars = ax.barh(results_df['Model'], results_df['Accuracy'], color=palette)
ax.set_xlim(0.88, 1.01)
ax.set_xlabel('Accuracy')
ax.set_title('Accuracy by Model')
for bar, val in zip(bars, results_df['Accuracy']):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=9)

# ── Plot 2: Metrics grouped bar ────────────────────────────────────────────────
ax = axes[0, 1]
x      = np.arange(len(results_df))
w      = 0.18
colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']
for i, (metric, color) in enumerate(zip(
        ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'], colors)):
    ax.bar(x + i * w, results_df[metric], w, label=metric, color=color, alpha=0.85)
ax.set_xticks(x + w * 2)
ax.set_xticklabels(results_df['Model'], rotation=40, ha='right', fontsize=8)
ax.set_ylim(0.82, 1.03)
ax.set_title('All Metrics Comparison')
ax.legend(fontsize=8, loc='lower right')

# ── Plot 3: ROC curves (top 5) ─────────────────────────────────────────────────
ax = axes[0, 2]
roc_colors = plt.cm.tab10(np.linspace(0, 1, 5))
for (name, color) in zip(top5_names, roc_colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
    auc = results[name]['ROC-AUC']
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — Top 5 Models')
ax.legend(fontsize=7, loc='lower right')

# ── Plot 4: Confusion matrix for best model ────────────────────────────────────
ax = axes[1, 0]
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
            linewidths=0.5, cbar=False)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix\n{best_name}')

# ── Plot 5: Cross-validation F1 scores (box) ───────────────────────────────────
ax = axes[1, 1]
cv_data  = [cv_scores[n] for n in top5_names]
bp = ax.boxplot(cv_data, patch_artist=True, vert=True,
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], roc_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_xticklabels([n.replace(' ', '\n') for n in top5_names], fontsize=8)
ax.set_ylabel(f'F1  ({config.CV_FOLDS}-fold CV)')
ax.set_title(f'{config.CV_FOLDS}-Fold CV F1 — Top 5 Models')

# ── Plot 6: Metrics heatmap ────────────────────────────────────────────────────
ax = axes[1, 2]
heatmap_data = results_df[['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']].values
sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlGnBu', ax=ax,
            xticklabels=['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'],
            yticklabels=results_df['Model'].tolist(),
            linewidths=0.3, cbar_kws={'shrink': 0.8})
ax.set_title('Metrics Heatmap — All Models')
ax.tick_params(axis='y', labelsize=8)

plt.tight_layout()
chart_path = os.path.join(config.RESULTS_DIR, 'model_evaluation.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.close()
log.info("Chart saved → %s", chart_path)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — SAVE BEST MODEL
# ══════════════════════════════════════════════════════════════════════════════
log.info("STEP 10 — Saving best model")

model_info = {
    'model':             best_model,
    'bow_vectorizer':    bow_vectorizer,
    'tfidf_vectorizer':  tfidf_vectorizer,
    'model_name':        best_name,
    'accuracy':          best_acc,
    'roc_auc':           results[best_name]['ROC-AUC'],
    'cv_f1_mean':        cv_scores.get(best_name, [np.nan]).mean()
                         if best_name in cv_scores else None,
}
joblib.dump(model_info, config.MODEL_PATH)
log.info("Model saved → %s", config.MODEL_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 — QUICK DEMO
# ══════════════════════════════════════════════════════════════════════════════
from utils import predict_email   # noqa: E402 — imported after model is ready

DEMO_EMAILS = [
    "Congratulations! You've won a FREE iPhone! Click here to claim your prize NOW!",
    "Hey, are we still meeting for lunch tomorrow at noon?",
    "URGENT: Your bank account has been compromised. Verify your password immediately.",
    "Thanks for your order. Your package will arrive in 2-3 business days.",
    "Win £1000 cash! Text WIN to 87121. Terms apply. 18+.",
]

print("\n" + "=" * 70)
print("DEMO PREDICTIONS")
print("=" * 70)
for email in DEMO_EMAILS:
    res = predict_email(email, model_info)
    tag = "SPAM" if res['prediction'] == 'SPAM' else " HAM"
    print(f"[{tag}] {res['confidence']:.1f}%  |  {email[:65]}")

print("\n" + "=" * 70)
print(f"Best model : {best_name}")
print(f"Accuracy   : {best_acc:.4f}")
print(f"ROC-AUC    : {results[best_name]['ROC-AUC']:.4f}")
if best_name in cv_scores:
    print(f"CV F1      : {cv_scores[best_name].mean():.4f} ± {cv_scores[best_name].std():.4f}")
print("=" * 70)
