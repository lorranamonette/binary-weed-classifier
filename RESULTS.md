# Results

What the kudzu classifier scores, how it compares with simpler models, and how fast it runs on a laptop CPU. All numbers are on **iNaturalist photos and kudzu-free street tiles**. None of them comes from field footage, and none measures how well the detector finds kudzu *in a street scene* (see [Limitations](#limitations)).

Run on 2026-12-01 and 2026-12-02 on an Apple M2 Pro (16 GB), training on the GPU via MPS. Commands are run from the repository root with the virtual environment active.

## Summary

| | Result |
|---|---|
| Kudzu vs. not, 5-fold cross-validation (fine-tuned EfficientNet-B0) | **F1 0.911 ± 0.013**, **average precision 0.969 ± 0.006**, **ROC-AUC 0.990 ± 0.002** (mean ± std over folds) |
| Kudzu-free street tiles wrongly flagged as kudzu | **14 of 3,498 (0.4%)** |
| Fine-tuning vs. the best frozen-feature model, same test split | F1 0.910 vs. 0.834, AP 0.967 vs. 0.923 |
| Full detector on a 1280×720 frame, ONNX Runtime on the M2 Pro CPU | **5.5 frames/s** (EfficientNet-B0), **9.1 frames/s** (MobileNetV3, speed only, untrained) |

## Data

| Source | Command | Images | Classes |
|---|---|---|---|
| iNaturalist | `python -m kudzu.data.fetch_inat --out data/inat` | 5,300 photos from 2,337 photographers | 2,000 kudzu, 1,700 look-alikes, 1,600 other plants |
| KartaView street tiles | `python -m kudzu.data.fetch_street --out data/street --photos 600` | 3,498 tiles from 301 drives | all "other" (photographed where kudzu does not grow) |

Both were downloaded fresh for this report. iNaturalist returns the newest observations first, so this is not the same set of photos as earlier team runs. The street download uses a fixed seed and gave the same tile and drive counts as the earlier run.

**Not included:** the street views facing kudzu (`data/street_kudzu`), because their hand-made `labels.json` is not in the repository. This means there are **no street-level kudzu examples** in training or testing.

## 1. Cross-validation (headline result)

```
python -m kudzu.classifier.crossval --out runs/cv_inat_street --folds 5 \
    --set "data.manifests=[data/inat/manifest.csv, data/street/manifest.csv]" train.num_workers=6
python -m kudzu.classifier.summarize cv runs/cv_inat_street
```

Defaults from `configs/default.yaml`: EfficientNet-B0 pretrained on ImageNet, 224 px, 15 epochs, AdamW (lr 3e-4, weight decay 0.05), backbone frozen for epoch 1, class-weighted loss, three classes (kudzu / look-alike / other) scored as kudzu vs. not. `num_workers=6` only speeds up image loading. Folds are split by group (iNaturalist photographer, KartaView drive), so no photographer or drive appears in both training and test. In each fold, the epoch and the decision threshold (max F1) are chosen on a validation split carved out of the training folds. The test fold is scored once. Five folds took about 2 h 50 min.

**Mean ± standard deviation over the 5 test folds** (8,798 images; each is tested exactly once):

| Test images | F1 | Average precision | ROC-AUC | Precision | Recall | Specificity |
|---|---|---|---|---|---|---|
| All | **0.911 ± 0.013** | **0.969 ± 0.006** | **0.990 ± 0.002** | 0.918 ± 0.011 | 0.904 ± 0.023 | 0.976 ± 0.004 |
| iNaturalist only | 0.914 ± 0.011 | 0.971 ± 0.005 | 0.980 ± 0.003 | 0.924 ± 0.006 | 0.904 ± 0.023 | 0.955 ± 0.005 |
| Street tiles only | n/a (no kudzu) | n/a | n/a | n/a | n/a | 0.996 ± 0.004 |

The threshold picked on validation was **0.62 ± 0.10** (0.60, 0.68, 0.71, 0.65, 0.45 for folds 0 to 4). ROC-AUC is higher on "all" than on iNaturalist alone because the easy street negatives are added.

| Fold | AP | ROC-AUC | F1 | Precision | Recall | Threshold | Street tiles flagged |
|---|---|---|---|---|---|---|---|
| 0 | 0.967 | 0.990 | 0.910 | 0.927 | 0.892 | 0.60 | 1 / 696 |
| 1 | 0.978 | 0.993 | 0.929 | 0.923 | 0.935 | 0.68 | 0 / 696 |
| 2 | 0.967 | 0.988 | 0.894 | 0.916 | 0.873 | 0.71 | 5 / 702 |
| 3 | 0.962 | 0.989 | 0.904 | 0.899 | 0.910 | 0.65 | 7 / 702 |
| 4 | 0.973 | 0.989 | 0.916 | 0.924 | 0.907 | 0.45 | 1 / 702 |

**Pooled over folds**, with a 95% interval from resampling whole groups (2,638 photographers and drives, 1,000 resamples): F1 0.911 [0.900, 0.921], AP 0.969 [0.962, 0.976]. Pooled AP ranks scores from five different models together, so the per-fold numbers above are the primary ones.

**Which plants fool it.** These are the share of each species' test photos scored as kudzu, all folds together:

| Species | Photos | Flagged as kudzu |
|---|---|---|
| Kudzu (*Pueraria montana*), i.e. recall | 2,000 | 90.3% |
| Bur cucumber (*Sicyos angulatus*) | 200 | 10.5% |
| English ivy (*Hedera helix*) | 200 | 8.0% |
| Wild grapes (*Vitis*) | 300 | 7.7% |
| Boxelder (*Acer negundo*) | 200 | 7.5% |
| Poison ivy (*Toxicodendron radicans*) | 300 | 6.3% |
| American hog-peanut (*Amphicarpaea bracteata*) | 300 | 5.7% |
| Japanese honeysuckle, blackberries, Virginia creeper | 600 | 2.5–4.5% |
| Clover, grasses, dandelion, ground ivy, multiflora rose | 1,200 | 0–2% |
| Street scenes | 3,498 | 0.4% |

The vines with broad lobed or three-part leaves cause most of the false alarms, as expected. They are the place to collect more training photos.

![Training loss and validation AP per epoch for each fold](docs/results/training_curves.png)

Validation AP sits near chance (about 0.28; 23% of validation images are kudzu) after epoch 1 in every fold. In that epoch only the new output layer trains on top of the frozen backbone, under a class-weighted loss. AP recovers to above 0.79 by epoch 2. The epoch with the best validation AP is kept, so this does not affect the test scores. It is left as is in this report.

![Fold 0 test precision-recall curve and score histogram](docs/results/fold0_pr_and_scores.png)

## 2. Model comparison on one split

All four models use **fold 0's split**: 6,036 train, 1,006 validation and 1,756 test images, 400 of them kudzu. The fine-tuned row is fold 0 of the cross-validation above, so it was not trained a second time. The other three train on fixed feature vectors with the NumPy network in `kudzu/mlp/`.

```
python -m kudzu.mlp.features --manifest runs/cv_inat_street/fold0/splits.csv --out runs/compare/features/effnet.npz
python -m kudzu.mlp.features --manifest runs/cv_inat_street/fold0/splits.csv --out runs/compare/features/pixels32.npz --pixels 32
python -m kudzu.mlp.numpy_mlp --features runs/compare/features/effnet.npz   --hidden 256 --out runs/compare/mlp_numpy
python -m kudzu.mlp.numpy_mlp --features runs/compare/features/effnet.npz   --hidden 0   --out runs/compare/softmax_numpy
python -m kudzu.mlp.torch_mlp --features runs/compare/features/effnet.npz   --hidden 256 --out runs/compare/mlp_torch
python -m kudzu.mlp.numpy_mlp --features runs/compare/features/pixels32.npz --hidden 256 --out runs/compare/mlp_pixels
python -m kudzu.classifier.summarize compare pixels-MLP=runs/compare/mlp_pixels softmax-regression=runs/compare/softmax_numpy \
    NumPy-MLP=runs/compare/mlp_numpy fine-tuned-EfficientNet=runs/cv_inat_street/fold0 --out runs/compare
python -m kudzu.mlp.plots runs/compare/mlp_numpy runs/compare/softmax_numpy runs/compare/mlp_pixels \
    --features runs/compare/features/effnet.npz --out runs/compare/plots
```

NumPy models use the script defaults: lr 0.01, L2 weight decay 0.1, 100 epochs, batch 64, the epoch with the lowest validation loss. They had no hyperparameter search and no class weighting. "Frozen features" are the 1,280 pooled outputs of the ImageNet-pretrained EfficientNet-B0, not of the fine-tuned one.

| Model | Accuracy | F1 | Average precision | ROC-AUC | Precision | Recall | Threshold |
|---|---|---|---|---|---|---|---|
| Raw pixels (32×32) + NumPy MLP | 0.708 | 0.542 | 0.506 | 0.800 | 0.422 | 0.760 | 0.25 |
| Softmax regression on frozen features (NumPy) | 0.919 | 0.834 | 0.920 | 0.973 | 0.780 | 0.895 | 0.34 |
| MLP (256 hidden) on frozen features (NumPy) | 0.914 | 0.829 | 0.923 | 0.974 | 0.757 | 0.918 | 0.32 |
| **Fine-tuned EfficientNet-B0** | **0.960** | **0.910** | **0.967** | **0.990** | **0.927** | **0.893** | 0.60 |

All columns are **kudzu vs. not**, at each model's own validation-chosen threshold, on the same 1,756 test images. The share of kudzu among them is 0.228, so a model that always says "kudzu" would score AP 0.228. The NumPy scripts also print a 3-class accuracy (kudzu / look-alike / other): 0.861 for the MLP, 0.867 for softmax regression and 0.658 for pixels. That is a different question from the binary accuracy in the table.

What this shows:
- **Pretrained features do most of the work.** Going from raw pixels to frozen ImageNet features raises AP from 0.51 to 0.92.
- **A hidden layer adds almost nothing on top of those features.** The MLP and softmax regression are within 0.005 of each other on every metric, so the features are already close to linearly separable for this task.
- **Fine-tuning the whole network adds the rest:** F1 0.83 → 0.91, and false alarms drop from 101 (softmax regression) to 28 of 1,356 non-kudzu images.

**NumPy vs. PyTorch.** `torch_mlp` uses the same initial weights, batch order and SGD as `numpy_mlp` but takes its gradients from autograd. Its test metrics are identical to the NumPy MLP's to at least 6 decimal places: accuracy, F1, AP, precision, recall and threshold all differ by 0, and the threshold by 6×10⁻¹⁷. The numerical gradient check gave a largest relative error of 1.3×10⁻⁷ (MLP), 5.7×10⁻⁹ (softmax regression) and 3.1×10⁻⁷ (pixel MLP).

![Precision-recall curves for the four models](docs/results/pr_curves.png)

![Binary confusion matrices for the four models](docs/results/confusion_binary.png)

| NumPy MLP on features | Softmax regression | NumPy MLP on pixels |
|---|---|---|
| ![](docs/results/curves_mlp_numpy.png) | ![](docs/results/curves_softmax_numpy.png) | ![](docs/results/curves_mlp_pixels.png) |

![First two principal components of the frozen EfficientNet features](docs/results/pca_effnet_features.png)

## 3. Speed on a laptop CPU (ONNX)

```
python -m kudzu.detection.export_onnx --weights runs/street/best.pt --out runs/onnx/effnet_b0.onnx \
    --frame data/panos/mapillary-320934142952791.jpg --threads 1 4 0
python -m kudzu.detection.export_onnx --backbone mobilenetv3_large_100 --out runs/onnx/mnv3.onnx \
    --frame data/panos/mapillary-320934142952791.jpg --threads 1 4 0
```

`export_onnx` exports the classifier to ONNX (opset 18, any batch size) and checks it against PyTorch on that frame's tiles plus random inputs. It then times it with ONNX Runtime on the CPU. The EfficientNet weights are the trained demo model from the `demo-files-v1` release. The MobileNetV3 model has ImageNet weights and an untrained output layer, so **its speed is real but its scores mean nothing**. The test frame is a 1280×720 camera view cut from one of the demo panoramas, which the default tile grid splits into 28 tiles.

- **tiles/s** is the classifier alone, on one frame's 28 preprocessed tiles.
- **frames/s** is the whole `TileDetector`: cut, resize, classify, threshold, merge.

| Model | ONNX file | 1 thread | 4 threads | All cores |
|---|---|---|---|---|
| EfficientNet-B0 | 16.5 MB | 42 tiles/s, 1.5 frames/s | 152 tiles/s, 4.7 frames/s | 184 tiles/s, **5.5 frames/s** |
| MobileNetV3-Large | 17.1 MB | 85 tiles/s, 2.8 frames/s | 296 tiles/s, 8.1 frames/s | 349 tiles/s, **9.1 frames/s** |

**ONNX matches PyTorch.** The largest kudzu-probability difference was 4.9×10⁻⁷ (EfficientNet) and 5.5×10⁻⁶ (MobileNet). Every tile got the same kudzu/not decision at the model's threshold. The test `tests/test_export_onnx.py` checks this for batch sizes 1, 5 and 33, and checks that the detector gives the same tile scores with either backend.

Measured on AC power; a run on battery gave numbers within 5%. Results are saved in `docs/results/*.bench.json`. PyTorch on the same CPU managed only about 6 tiles/s (EfficientNet) and 11 tiles/s (MobileNet) regardless of thread count. This PyTorch build has no oneDNN CPU backend on macOS, so **that is not a fair baseline**, and this report makes no "ONNX is N× faster" claim.

## Limitations

- **No field footage.** Kudzu had died back for the season before any could be recorded, so nothing here has been through a walking camera.
- **No street-level kudzu.** The street tiles in this report are all kudzu-free. They show that roadside scenes are rarely flagged (0.4%), but say nothing about whether the model *finds* kudzu seen from a road. The earlier team run that included hand-labeled street kudzu reports 226 of 320 street kudzu tiles found and 92 of 9,771 other street tiles flagged, about F1 0.71 on street tiles. That run's data is not in the repository and was not reproduced here. From the README: that score rests on 320 kudzu tiles from 21 places, two of which hold 175. Cells with under half kudzu were left out. The labels have had no independent check.
- **Photo classification, not detection.** The scores are per iNaturalist photo, mostly close-ups that a person framed on the plant. The detector scores tiles of wider scenes. How well these numbers carry over to tiles has not been measured.
- **Calibration** was checked only by an earlier run, on whole iNaturalist test photos (expected calibration error 0.035). The percentage on a box comes from a tile, where it has not been checked.
- **The comparison is one split.** The fine-tuned model's spread across folds is small (F1 ± 0.013), and the gaps between models are much larger than that. But the three NumPy models were not cross-validated or tuned.
- **One training run per fold**, one seed. The fold-to-fold spread includes the effect of random initialization only once per fold.
- **Different photos from earlier runs.** This iNaturalist download is not the earlier team's. Earlier commits report AP 0.966 ± 0.007 and F1 0.900 ± 0.007 for 5-fold cross-validation on iNaturalist alone. That is close to this report, but on different data.
- **Speed is on an M2 Pro**, not a Raspberry Pi or drone computer. A Pi's CPU is several times slower, and that has not been measured. MobileNetV3 was timed but not trained, so its accuracy on kudzu is unknown.
- **The demo model (`runs/street/best.pt`) is not one of the cross-validated models.** It was trained on everything, including street kudzu, so it has no test score of its own. It was used here only for the ONNX export and speed test.
- **The YOLO path** has still not been run.

## Files

New in this branch:
- `kudzu/classifier/summarize.py`: cross-validation summary (per source, pooled, group bootstrap, training curves) and the model comparison table and plots.
- `kudzu/detection/export_onnx.py`: ONNX export, PyTorch check and CPU benchmark.
- `tests/test_summarize.py`, `tests/test_export_onnx.py`.
- `docs/results/`: the plots and benchmark files in this report.
- `requirements.txt`: adds `onnx`, `onnxruntime` and `onnxscript`.

Not in git, because they are large or rebuildable: `data/`, `runs/` (models, splits, predictions and the full per-fold outputs), `*.onnx`.
