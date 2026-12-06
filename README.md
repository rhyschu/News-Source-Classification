# News Source Classification

The repository root contains the final collection-aware Mixture. Both model versions use the same `data/`, `preprocess.py`, and `eval_project_b.py`.

| Path | Purpose |
| --- | --- |
| `collect_and_build.ipynb` | Build the shared CSV split. |
| `model.py`, `train.py` | Final Mixture model and training. |
| `experiments/pooled/` | Pooled model and XGBoost/MLP comparisons. |
| `experiments/ablate_style.py` | Evaluate the effect of the Mixture's style features. |
| `results/` | Saved Mixture validation and ablation results. |
| `tested baseline/`, `templates/` | Original course materials. |
| `pdf/`, `video/` | Report and video materials. |

Run these commands from the repository root:

```sh
python train.py --output artifacts/model.pt --refit-all
python eval_project_b.py --model model.py --preprocess preprocess.py --weights artifacts/model.pt --csv data/validation.csv
python -m experiments.pooled.train --output artifacts/pooled.pt
python -m experiments.ablate_style
```

The local checkpoint is `artifacts/model.pt`. The leaderboard refit uses all labeled rows and is written to `artifacts/model_all.pt`. Upload that refit with the root `model.py` and `preprocess.py` for leaderboard inference.
