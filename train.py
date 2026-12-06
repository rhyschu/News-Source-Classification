"""Colab: python train.py --refit-all --output model.pt"""
import argparse
import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from model import CHAR_DIM, LABELS, WIDTH, WORD_DIM, Model, feature_row, words_of
from preprocess import prepare_data


@dataclass(frozen=True)
class Config:
    loss: str
    c: float
    nb_power: float
    smoothing: float
    char_weight: float
    style_weight: float


def read_data(path):
    texts, labels = prepare_data(str(path))
    if not texts or len(labels) != len(texts) or set(labels) != set(LABELS):
        raise ValueError(f"{path} needs full, labeled URLs for both FoxNews and NBC")
    return texts, np.array([LABELS.index(label) for label in labels])


def headline_key(text):
    return " ".join(words_of(text))


def encode(texts):
    ids, values, pointers = [], [], [0]
    for text in texts:
        row, weights = feature_row(text)
        ids.extend(row)
        values.extend(weights)
        pointers.append(len(ids))
    matrix = csr_matrix((np.asarray(values, dtype=np.float32),
                         np.asarray(ids, dtype=np.int32), np.asarray(pointers)),
                        shape=(len(texts), WIDTH))
    matrix.sort_indices()
    return matrix


def nb_ratio(matrix, labels, alpha):
    """Smoothed log ratio of class-conditional document frequencies (training rows only)."""
    positive = matrix[labels == 1]
    negative = matrix[labels == 0]
    p = (np.bincount(positive.indices, minlength=WIDTH) + alpha) / (positive.shape[0] + 2 * alpha)
    q = (np.bincount(negative.indices, minlength=WIDTH) + alpha) / (negative.shape[0] + 2 * alpha)
    return np.abs(np.log(p / q)).astype(np.float32)


def fit(matrix, labels, config, seed):
    scale = np.ones(WIDTH, dtype=np.float32)
    if config.nb_power:
        scale = (0.2 + nb_ratio(matrix, labels, config.smoothing)) ** config.nb_power
    scale[WORD_DIM:WORD_DIM + CHAR_DIM] *= config.char_weight
    scale[WORD_DIM + CHAR_DIM:] *= config.style_weight
    common = dict(C=config.c, dual=True, max_iter=2000, random_state=seed)
    if config.loss == "logistic":
        estimator = LogisticRegression(solver="liblinear", **common)
    else:
        estimator = LinearSVC(loss="squared_hinge", **common)
    scaled = matrix.multiply(scale).tocsr()
    scaled.eliminate_zeros()
    estimator.fit(scaled, labels)
    # Fold scaling into the classifier so inference needs a single dot product.
    weights = estimator.coef_.ravel().astype(np.float32) * scale
    return weights, float(estimator.intercept_[0])


def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as tmp:
        name = tmp.name
    try:
        torch.save(model.state_dict(), name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def urls(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["url"].strip() for row in csv.DictReader(stream)]


def fit_heads(matrix, labels, provided, rows, config, seed):
    sets = [(rows, provided), (rows[provided[rows]], labels),
            (rows[~provided[rows]], labels), (rows, labels)]
    heads = []
    for subset, target in sets:
        if len(np.unique(target[subset])) != 2:
            raise ValueError("Each training fold must contain both publishers in both collection groups.")
        heads.append(fit(matrix[subset], target[subset], config, seed))
    weights, biases = zip(*heads)
    return np.stack(weights), np.asarray(biases, dtype=np.float32)


def search(matrix, labels, provided, keys, folds, seed):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(cv.split(matrix, labels, keys))
    best_correct = -1
    for c in (1, 4, 16):
        for nb_power in (0, 0.75):
            config = Config("logistic", c, nb_power, 1, 0.75, 1)
            experts = np.empty(len(labels))
            pooled = np.empty(len(labels))
            for train_idx, test_idx in splits:
                weights, bias = fit_heads(matrix, labels, provided, train_idx, config, seed)
                gate, p, q, all_rows = expit(matrix[test_idx] @ weights.T + bias).T
                experts[test_idx] = gate * p + (1 - gate) * q
                pooled[test_idx] = all_rows
            for blend in (1, 0.75, 0.5):
                score = blend * experts + (1 - blend) * pooled
                for threshold in (0.45, 0.5, 0.55):
                    correct = int(np.count_nonzero((score > threshold) == labels))
                    if correct > best_correct:
                        best_correct = correct
                        best = (config, blend, threshold)
            print(f"C={c} NB={nb_power}  best CV accuracy so far {best_correct/len(labels):.4f}", flush=True)
    return best, best_correct / len(labels)


def refit(matrix, labels, provided, choice, seed):
    config, blend, threshold = choice
    weights, bias = fit_heads(matrix, labels, provided, np.arange(len(labels)), config, seed)
    model = Model()
    model.weights.copy_(torch.from_numpy(weights))
    model.bias.copy_(torch.from_numpy(bias))
    model.blend.fill_(blend)
    model.threshold.fill_(threshold)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    parser.add_argument("--refit-all", action="store_true")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, val = (args.data_dir / name for name in ("train.csv", "validation.csv"))
    original_urls = set(urls(args.data_dir / "provided_url.csv"))
    x, y = read_data(train)
    v, vy = read_data(val)
    origin = np.array([u in original_urls for u in urls(train)])
    valid_origin = np.array([u in original_urls for u in urls(val)])
    keys = np.array([headline_key(t) for t in x])
    keep = ~np.isin(keys, [headline_key(t) for t in v])
    matrix = encode([t for t,k in zip(x,keep) if k])
    choice, cv = search(matrix, y[keep], origin[keep], keys[keep], args.folds, args.seed)
    model = refit(matrix, y[keep], origin[keep], choice, args.seed)
    save_model(model, args.output)
    correct = np.array(model.predict(v)) == np.array(LABELS)[vy]
    report = {"cv_accuracy": cv, "validation_accuracy": float(correct.mean()),
              "selected": vars(choice[0]), "blend": choice[1], "threshold": choice[2],
              "validation_by_group": {}}
    for name, mask in [("provided",valid_origin), ("collected",~valid_origin),
                       ("FoxNews",vy==0), ("NBC",vy==1)]:
        if mask.any():
            report["validation_by_group"][name] = {"rows": int(mask.sum()), "accuracy": float(correct[mask].mean())}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.refit_all:
        full = refit(encode(x + v), np.concatenate([y, vy]), np.concatenate([origin, valid_origin]), choice, args.seed)
        save_model(full, args.output.with_stem(args.output.stem + "_all"))


if __name__ == "__main__":
    main()
