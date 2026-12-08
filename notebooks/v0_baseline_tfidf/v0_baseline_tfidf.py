import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

# Resolve competition data path robustly
for cand in [
    "/kaggle/input/competitions/name-that-llm",
    "/kaggle/input/name-that-llm",
]:
    if os.path.exists(os.path.join(cand, "train.csv")):
        DATA_DIR = cand
        break
else:
    raise FileNotFoundError("Could not locate name-that-llm competition data")

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

classes = np.array(sorted(train["model"].unique()))
cls_to_idx = {c: i for i, c in enumerate(classes)}
y = train["model"].map(cls_to_idx).values
groups = train["prompt_id"].values

sgkf = StratifiedGroupKFold(n_splits=5)
oof_probs = np.zeros((len(train), len(classes)), dtype=np.float32)
test_probs = np.zeros((len(test), len(classes)), dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train, y, groups)):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)
    X_tr = vec.fit_transform(train["text"].iloc[tr_idx].fillna(""))
    X_va = vec.transform(train["text"].iloc[va_idx].fillna(""))
    X_te = vec.transform(test["text"].fillna(""))

    clf = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced")
    clf.fit(X_tr, y[tr_idx])

    oof_probs[va_idx] = clf.predict_proba(X_va)
    test_probs += clf.predict_proba(X_te) / 5.0

cv_score = balanced_accuracy_score(y, oof_probs.argmax(axis=1))
print(f"V0 Baseline 5-Fold StratifiedGroupKFold Balanced Accuracy: {cv_score:.5f}")

preds = classes[test_probs.argmax(axis=1)]
sub = pd.DataFrame({"id": test["id"].astype(str), "model": preds})
assert len(sub) == len(test)
assert sub["model"].isin(classes).all()
assert not sub.isna().any().any()
sub.to_parquet("submission.parquet", index=False)
print("Saved submission.parquet:", sub.shape)
print(sub.head())
