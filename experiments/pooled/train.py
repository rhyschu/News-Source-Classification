"""Train on CPU in Colab: python -m experiments.pooled.train --trials 24 --folds 3 --output model.pt

Search uses grouped, out-of-fold predictions on train.csv. The default model.pt
excludes validation.csv. --refit-all additionally writes model_all.pt after
evaluating the train-only checkpoint. Upload a checkpoint, model.py and preprocess.py.
"""
import argparse
import itertools
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from .model import CHAR_DIM, LABELS, WIDTH, WORD_DIM, Model, feature_row, words_of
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


def candidates(count, seed):
    initial = [
        Config("logistic", 4, 0, 1, 1, 1),
        Config("squared_hinge", 1, 0.75, 1, 1, 0.6),
        Config("logistic", 4, 0.5, 1, 0, 1),
    ]
    grid = [Config(*p) for p in itertools.product(
        ("logistic", "squared_hinge"), (0.25, 1, 4, 16), (0, 0.5, 0.75, 1),
        (0.5, 1, 3), (0, 0.5, 1, 1.5), (0.35, 0.6, 1, 1.5))
        if (p[2] or p[3] == 1)]
    rng = random.Random(seed)
    rng.shuffle(grid)
    options = list(dict.fromkeys(initial + grid))
    if not 1 <= count <= len(options):
        raise ValueError(f"--trials must be between 1 and {len(options)}")
    return options[:count]


def make_model(weights, bias, use_chars):
    model = Model()
    model.weights.copy_(torch.from_numpy(weights))
    model.bias.fill_(bias)
    model.use_chars.fill_(use_chars)
    return model.eval()


def benchmark(texts, use_chars):
    # All candidates with the same feature families have the same inference path.
    model = make_model(np.zeros(WIDTH, dtype=np.float32), 0, use_chars)
    model.predict(texts[:32])
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for i in range(0, len(texts), 32):
            model.predict(texts[i:i + 32])
        times.append(1000 * (time.perf_counter() - start) / len(texts))
    return float(np.median(times))


def search(matrix, texts, labels, keys, configs, folds, seed):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(matrix, labels, keys))
    sample = random.Random(seed).sample(texts, min(len(texts), 256))
    latency = {mode: benchmark(sample, mode) for mode in {bool(c.char_weight) for c in configs}}
    records = []
    normalized = []
    for n, config in enumerate(configs, 1):
        margins = np.empty(len(labels), dtype=np.float32)
        for train_idx, test_idx in splits:
            weights, bias = fit(matrix[train_idx], labels[train_idx], config, seed)
            margins[test_idx] = matrix[test_idx] @ weights + bias
        # Prefer a zero offset if several thresholds have identical accuracy.
        thresholds = (0, -0.05, 0.05, -0.15, 0.15)
        threshold = max(thresholds, key=lambda t: np.count_nonzero((margins > t) == labels))
        correct = int(np.count_nonzero((margins > threshold) == labels))
        ms = latency[bool(config.char_weight)]
        record = dict(config=asdict(config), threshold=threshold,
                      cv_accuracy=correct / len(labels), cpu_ms_per_headline=ms)
        records.append(record)
        scale = max(float(np.std(margins)), 1e-6)
        record["scale"] = scale
        normalized.append((margins - threshold) / scale)
        print(f"Trial {n}/{len(configs)}  CV accuracy {record['cv_accuracy']:.4f}  {config}", flush=True)

    # Average a shortlist of out-of-fold margins. A mixture of linear scores is
    # itself linear, so the deployed ensemble still has only one weight vector.
    ranked = sorted(range(len(records)), key=lambda i: (-records[i]["cv_accuracy"],
                                                        records[i]["cpu_ms_per_headline"]))
    choices = []
    for count in (1, 3, 5, 9):
        if count > len(ranked):
            continue
        chosen = ranked[:count]
        scores = np.mean([normalized[i] for i in chosen], axis=0)
        accuracy = float(np.mean((scores > 0) == labels))
        ms = latency[any(configs[i].char_weight for i in chosen)]
        choices.append(dict(members=chosen, cv_accuracy=accuracy, cpu_ms_per_headline=ms))
    best = max(choices, key=lambda row: (row["cv_accuracy"], -row["cpu_ms_per_headline"]))
    best["members"] = [records[i] for i in best["members"]]
    print(f"Selected {len(best['members'])} model(s), CV accuracy {best['cv_accuracy']:.4f}")
    return best, records


def refit(matrix, labels, best, seed):
    members = best["members"]
    weights = np.zeros(WIDTH, dtype=np.float32)
    bias = 0.0
    use_chars = False
    for member in members:
        config = Config(**member["config"])
        coef, intercept = fit(matrix, labels, config, seed)
        factor = 1 / (len(members) * member["scale"])
        weights += factor * coef
        bias += factor * (intercept - member["threshold"])
        use_chars |= bool(config.char_weight)
    return make_model(weights, bias, use_chars)


def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as tmp:
        name = tmp.name
    try:
        torch.save(model.state_dict(), name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=root / "data/train.csv")
    parser.add_argument("--val-csv", type=Path, default=root / "data/validation.csv")
    parser.add_argument("--trials", type=int, default=24, help="Number of unique configurations to compare")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    parser.add_argument("--refit-all", action="store_true", help="Also train a submission checkpoint on train + validation")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".pt", ".pth"}:
        parser.error("--output must end in .pt or .pth")
    torch.set_num_threads(1)
    configs = candidates(args.trials, args.seed)
    train_text, train_y = read_data(args.train_csv)
    valid_text, valid_y = read_data(args.val_csv)
    valid_keys = {headline_key(t) for t in valid_text}
    keys = [headline_key(t) for t in train_text]
    keep = [i for i, key in enumerate(keys) if key not in valid_keys]
    texts = [train_text[i] for i in keep]
    labels = train_y[keep]
    keys = [keys[i] for i in keep]
    min_groups = min(len({k for k, y in zip(keys, labels) if y == cls}) for cls in (0, 1))
    if not 2 <= args.folds <= min_groups:
        parser.error(f"--folds must be between 2 and {min_groups} for these data")
    overlap = len(train_text) - len(texts)
    print(f"Search on {len(texts)} rows, excluding {overlap} that match held-out headlines.", flush=True)
    matrix = encode(texts)
    best, records = search(matrix, texts, labels, keys, configs, args.folds, args.seed)
    model = refit(matrix, labels, best, args.seed)
    predictions = model.predict(valid_text)
    acc = float(np.mean(np.array(predictions) == np.array(LABELS)[valid_y]))
    save_model(model, args.output)
    print(f"Held-out accuracy {acc:.4f}  error {1 - acc:.4f}  checkpoint {args.output}", flush=True)
    report = dict(seed=args.seed, folds=args.folds, train_rows=len(texts), excluded_rows=overlap,
                  validation_rows=len(valid_y), validation_accuracy=acc, best=best, trials=records)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    if args.refit_all:
        all_model = refit(encode(train_text + valid_text), np.concatenate([train_y, valid_y]), best, args.seed)
        all_path = args.output.with_stem(args.output.stem + "_all")
        save_model(all_model, all_path)
        print(f"Refit on all {len(train_y) + len(valid_y)} labeled rows: {all_path}")


if __name__ == "__main__":
    main()
