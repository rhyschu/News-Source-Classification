"""Compare the final mixture with and without style features on the local split."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from model import LABELS, words_of
from train import Config, encode, headline_key, read_data, refit, urls


def evaluate(data_dir, model_report, seed):
    train_path = data_dir / "train.csv"
    val_path = data_dir / "validation.csv"
    provided_urls = set(urls(data_dir / "provided_url.csv"))
    train_text, train_labels = read_data(train_path)
    val_text, val_labels = read_data(val_path)
    train_provided = np.array([url in provided_urls for url in urls(train_path)])
    val_provided = np.array([url in provided_urls for url in urls(val_path)])

    val_keys = {headline_key(text) for text in val_text}
    keep = np.array([headline_key(text) not in val_keys for text in train_text])
    matrix = encode([text for text, include in zip(train_text, keep) if include])
    val_targets = np.asarray(LABELS)[val_labels]

    config = Config(**model_report["selected"])
    outcomes = {}
    for name, setting in (("full", config), ("without_style", replace(config, style_weight=0))):
        choice = (setting, model_report["blend"], model_report["threshold"])
        model = refit(matrix, train_labels[keep], train_provided[keep], choice, seed)
        outcomes[name] = np.asarray(model.predict(val_text)) == val_targets

    slug_width = np.array([len(" ".join(words_of(text))) for text in val_text])
    subsets = {
        "all": np.ones(len(val_text), dtype=bool),
        "course": val_provided,
        "sitemap": ~val_provided,
        "FoxNews": val_targets == "FoxNews",
        "NBC": val_targets == "NBC",
    }
    full, without = outcomes["full"], outcomes["without_style"]
    return {
        "training_rows": int(keep.sum()),
        "excluded_title_overlap_rows": int((~keep).sum()),
        "validation": {
            name: {
                "rows": int(mask.sum()),
                "full_correct": int(full[mask].sum()),
                "without_style_correct": int(without[mask].sum()),
                "full_only_correct": int((full & ~without & mask).sum()),
                "without_style_only_correct": int((without & ~full & mask).sum()),
            }
            for name, mask in subsets.items()
        },
        "slug_width_counts": {
            publisher: {
                "equal_to_70": int(((slug_width == 70) & (val_targets == publisher)).sum()),
                "over_70": int(((slug_width > 70) & (val_targets == publisher)).sum()),
            }
            for publisher in LABELS
        },
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--model-report", type=Path, default=root / "results" / "model.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model_report = json.loads(args.model_report.read_text(encoding="utf-8"))
    print(json.dumps(evaluate(args.data_dir, model_report, args.seed), indent=2))


if __name__ == "__main__":
    main()
