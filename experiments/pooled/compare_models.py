"""Compare XGBoost and a PyTorch MLP on Project B headlines. Run: python -m experiments.pooled.compare_models"""
import csv
import os
from pathlib import Path
import sys

# macOS wheels can load different OpenMP runtimes for PyTorch and XGBoost.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from xgboost import XGBClassifier

from .model import FUNCTION_WORDS, words_of
from preprocess import prepare_data


DATA = Path(__file__).resolve().parents[2] / "data"
SEED = 42


def read_urls(path):
    with path.open(encoding="utf-8", newline="") as file:
        return [row["url"] for row in csv.DictReader(file)]


def style(text):
    words = words_of(text)
    lengths = [len(word) for word in words]
    return [len(text), len(words), np.mean(lengths) if words else 0, max(lengths, default=0),
            lengths[0] if words else 0, lengths[-1] if words else 0,
            len(set(words)), sum(word in FUNCTION_WORDS for word in words),
            sum(length <= 3 for length in lengths), sum(length >= 8 for length in lengths)]


def features(train, evaluate):
    train_parts, eval_parts = [], []
    for vectorizer in (
        TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", max_features=5000,
                        min_df=2, dtype=np.float32, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3500,
                        min_df=3, dtype=np.float32, sublinear_tf=True),
    ):
        train_parts.append(vectorizer.fit_transform(train))
        eval_parts.append(vectorizer.transform(evaluate))
    scaler = StandardScaler()
    train_parts.append(csr_matrix(scaler.fit_transform([style(t) for t in train]), dtype=np.float32))
    eval_parts.append(csr_matrix(scaler.transform([style(t) for t in evaluate]), dtype=np.float32))
    return hstack(train_parts, format="csr"), hstack(eval_parts, format="csr")


def boosted(train, labels, test, depth, trees):
    model = XGBClassifier(max_depth=depth, n_estimators=trees, learning_rate=0.07,
                          tree_method="hist", subsample=0.85, colsample_bytree=0.65,
                          min_child_weight=3, n_jobs=1, random_state=SEED)
    model.fit(train, labels)
    return model.predict_proba(test)[:, 1]


def neural(train, labels, test, epochs):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(train.shape[1], 96), nn.LayerNorm(96), nn.GELU(),
                          nn.Dropout(0.35), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    target = torch.tensor(labels, dtype=torch.float32)
    results = {}
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for indices in torch.randperm(len(labels)).split(128):
            batch = torch.from_numpy(train[indices.numpy()].toarray())
            loss = nn.functional.binary_cross_entropy_with_logits(model(batch)[:, 0], target[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in epochs:
            model.eval()
            with torch.inference_mode():
                batches = (torch.from_numpy(test[i:i+256].toarray()) for i in range(0, test.shape[0], 256))
                results[epoch] = torch.cat([model(x)[:, 0].sigmoid() for x in batches]).numpy()
    return results


def main():
    torch.set_num_threads(1)
    train, y = prepare_data(str(DATA / "train.csv"))
    val, vy = prepare_data(str(DATA / "validation.csv"))
    val_keys = {" ".join(words_of(t)) for t in val}
    keys = np.array([" ".join(words_of(t)) for t in train])
    keep = ~np.isin(keys, list(val_keys))
    train = np.asarray(train)[keep]
    labels = (np.array(y)[keep] == "NBC").astype(int)
    vy = np.array(vy) == "NBC"
    original = set(read_urls(DATA / "provided_url.csv"))
    course = np.array([url in original for url in read_urls(DATA / "validation.csv")])

    # Select hyperparameters and thresholds only on a grouped split inside training.
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    fit_idx, dev_idx = next(splitter.split(train, labels, keys[keep]))
    x, dev = features(train[fit_idx], train[dev_idx])
    tree_scores = {}
    for depth in (3, 6):
        for trees in (200, 500):
            tree_scores[depth, trees] = boosted(x, labels[fit_idx], dev, depth, trees)
    nn_scores = neural(x, labels[fit_idx], dev, (2, 5, 10, 15))
    full, test = features(train, val)
    for name, scores in (("XGBoost", tree_scores), ("PyTorch MLP", nn_scores)):
        configs = [(key, t) for key in scores for t in (0.5, 0.45, 0.55)]
        key, t = max(configs, key=lambda choice: np.mean((scores[choice[0]] > choice[1]) == labels[dev_idx]))
        if name == "XGBoost":
            proba = boosted(full, labels, test, *key)
        else:
            proba = neural(full, labels, test, [key])[key]
        correct = (proba > t) == vy
        print(f"{name}: config={key}, threshold={t}, correct={correct.sum()}/{len(vy)}, "
              f"overall={correct.mean():.4f}, course={correct[course].mean():.4f}, "
              f"collected={correct[~course].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
