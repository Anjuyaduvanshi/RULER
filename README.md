# RULER: remaining useful life prediction of synthetic fibre ropes

RULER predicts the remaining useful life (RUL) of a synthetic fibre rope from a single inspection: nine images, the load and the number of cycles run. It combines frozen ViT-H/14 image features with a continuous load embedding and a cycles-run block. With leave-one-rope-out validation on eleven Dyneema ropes tested to failure in bend-over-sheave fatigue, it reaches a mean RUL accuracy of 92.1% (a post-selection estimate; 92.0% under nested selection).

## Results

![Architecture of RULER](figures/fig_architecture.png)

*Architecture of RULER: (a) frozen ViT-H/14 image encoding, (b) load-aware fusion and pooling over the nine images of an inspection, (c) cycles-run block, (d) output heads, (e) training-only load classifier and loss.*

Leave-one-rope-out RUL accuracy on the eleven ropes (100 minus the mean absolute error in percent of life):

| Method | RUL accuracy (%) | Within ±20% of life (%) |
|---|---|---|
| **RULER** | **92.1** | **89** |
| Image-free learned model (MLP on load and cycles run) | 90.5 | 88 |
| Load-life lookup (image-free) | 89.0 | 82 |
| Best comparison method (own wear-fraction baseline) | 77.5 | 51 |
| Best adapted published method (stage-aware target) | 74.8 | 44 |
| Power-law load-life curve | 66.9 | 35 |

RULER is clearly more accurate than the nine comparison methods but not significantly more accurate than the two image-free predictors; given exact load and cycle records, the images add no detectable accuracy. Without these records, the images alone estimate the fraction of life used with 86% accuracy (uninformed estimate: 75%). See the manuscript for intervals and tests.

![True and predicted RUL of each held-out rope](figures/fig_rul_curves.png)

*True (black) and predicted (blue) RUL of each held-out rope; grey band: ±20% of life.*

![Images of held-out ropes with predictions](figures/fig_test_images_web.jpg)

*Inspection images of four held-out ropes at 10–90% of life with predicted (blue) and true (black) outputs.*

![Retirement at 90% and 75% estimated life used](figures/fig_retirement.png)

*Retirement at 90% (left) and 75% (right) estimated life used: true fraction of life used at retirement for each rope.*

## Data

The rope images are described and published in the dataset paper: A. Rani et al., *Imagery Dataset for Remaining Useful Life Estimation of Synthetic Fibre Ropes*, arXiv:2605.04262. Download the dataset and either place (or link) it at `data/RopeDataset/` or set the environment variable `ROPE_DATASET` to its folder. `data/index.npz` lists every image used (rope, inspection, time, camera position) with its path relative to the dataset folder.

## Installation

Python 3.11 with the packages in `requirements.txt` (tested with PyTorch 2.7 and timm 1.0 on an NVIDIA RTX 4090):

```
pip install -r requirements.txt
```

## Reproducing the results

Stored predictions and scores are included, so `evaluate.py`, `comparison_statistics.py` and the scoring scripts in `experiments/` run without retraining. Training and the image figures of `inference.py` need the prepared image cache and tokens (`prepare.py`).

```
python prepare.py index                  # data/index.npz from the raw images (included)
python prepare.py images                 # 256x256 image cache          -> data/prepared/
python prepare.py tokens --gpu 0         # frozen ViT-H/14 tokens       -> data/prepared/
python train.py --rope K --gpu G         # one leave-one-rope-out fold (K = 0..10), 3 seeds
python evaluate.py                       # scores, Fig. 2
python inference.py                      # stage, total life, retirement, Figs. 3 and 4
python comparison_statistics.py          # image-free predictors and statistics of Table 3
./run_all.sh                             # all of the above, missing folds on both GPUs
```

## Repository layout

| Path | Content |
|---|---|
| `config.py` | Paths, ropes, loads and training settings |
| `prepare.py`, `data.py` | Image index, image cache, frozen ViT tokens; labels per image |
| `model.py`, `train.py` | The RULER model and its leave-one-rope-out training |
| `evaluate.py`, `inference.py`, `comparison_statistics.py` | Evaluation, derived outputs, statistics |
| `plots.py`, `fig14.py` | Plotting (Times New Roman, 14 pt) |
| `data/` | Image index; `RopeDataset/` and `prepared/` are created locally |
| `results/` | Per-rope predictions and all scores of RULER |
| `figures/` | Manuscript figures |
| `comparison/` | The nine comparison methods: code, settings and stored results |
| `experiments/` | Design study, image-contribution and robustness experiments |

## Citation

If you use this code, please cite the manuscript (citation to be added on publication) and the dataset paper (arXiv:2605.04262).

## License

The code is released under the MIT License (see `LICENSE`). The rope images are not part of this repository; see the dataset paper for their terms of use.
