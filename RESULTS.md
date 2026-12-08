# Results

What the kudzu classifier scores, how it compares with simpler models, and how fast it runs on a laptop CPU. All numbers are on **iNaturalist photos and tiles of street imagery**. None of them comes from field footage (see [Limitations](#limitations)).

Sections 1 to 4 were run on 2026-12-01 and 2026-12-02 on an Apple M2 Pro (16 GB), training on the GPU via MPS. Section 5 was run on 2026-12-04 on a Windows desktop with an NVIDIA RTX 4070 Ti SUPER (16 GB, CUDA). Commands are run from the repository root with the virtual environment active.

## Summary

| | Result |
|---|---|
| Kudzu in iNaturalist photos, 5-fold cross-validation (fine-tuned EfficientNet-B0) | **F1 0.922 ± 0.010**, **average precision 0.978 ± 0.006** (mean ± std over folds) |
| **Kudzu in street views, same cross-validation** | **F1 0.69 ± 0.11**, **average precision 0.80 ± 0.13**. Pooled over folds: F1 0.70, 95% interval [0.51, 0.84] |
| Kudzu-free street tiles wrongly flagged as kudzu | 13 of 3,498 (0.4%) |
| Fine-tuning vs. the best frozen-feature model, same test split | Photos: F1 0.910 vs. 0.834. Street kudzu: AP 0.60 vs. 0.51 |
| Full detector on a 1280×720 frame, ONNX Runtime on the M2 Pro CPU | **5.5 frames/s** (EfficientNet-B0), **9.1 frames/s** (MobileNetV3, speed only, untrained) |
| Hyperparameter search: 3 learning rates and 3 weight decays, 5-fold cross-validation each, chosen by validation AP | The defaults win: **learning rate 3e-4, weight decay 0.05**. Learning rate 1e-3 drops street F1 to 0.56; weight decay barely matters |

![F1 of four models on plant photos and on street views near kudzu, same test images](docs/results/f1_by_source.png)

*Same test images for all four models: fold 0 of section 1, the hardest street fold. Averaged over all five folds, the fine-tuned model's street F1 is 0.69. Details in section 2b.*

The main finding: **the classifier recognizes kudzu in plant photos well, but finding it in a street view is much harder.** The street score is also far less certain, because it rests on 320 kudzu tiles from 21 places.

## Data

| Source | Images | Classes | Used in |
|---|---|---|---|
| iNaturalist (`fetch_inat`) | 5,300 photos | 2,000 kudzu, 1,700 look-alikes, 1,600 other plants | sections 1 and 2 |
| KartaView street tiles (`fetch_street`) | 3,498 tiles from 301 drives | all "other" (photographed where kudzu does not grow) | sections 1 and 2 |
| Street views near kudzu sightings (`fetch_street_views` + `street_tiles`) | 10,091 tiles cut from 822 hand-labeled photos, 157 places | 320 kudzu, 9,771 other | section 1 only |

There are two copies of the data:

- **Team data** (section 1): the copy the earlier team runs used, shared outside git by a teammate and placed in `data/team/`. It is the only copy with the street views near kudzu, whose hand-made `labels.json` is not in the repository. Its counts match those reported in the earlier commits: 822 photos, 320 kudzu and 9,771 other tiles in 157 groups, and 21 places with kudzu, two of which hold 175 of the 320.
- **Fresh download** (section 2, and section 1b): iNaturalist and KartaView downloaded again for this report with the commands in the README (`data/inat`, `data/street`). iNaturalist returns the newest observations first, so only 2,732 of the 5,300 photos are the same as in the team data. The KartaView download gave the same tile and drive counts, but not the same tiles.

## 1. Cross-validation with street kudzu (headline result)

```
python -m kudzu.classifier.crossval --out runs/cv_street --folds 5 \
    --set "data.manifests=[data/team/inat/manifest.csv, data/team/street/manifest.csv, data/team/street_kudzu/manifest.csv]" train.num_workers=6
python -m kudzu.classifier.summarize cv runs/cv_street
```

This is the README's section 6 cross-validation command, pointed at the team data. The training setup is the same as in 1b below. Street tiles are grouped by place, where sightings that share a drive count as one place, so no stretch of road appears in both training and test. Five folds took about 4 h 25 min.

**Mean ± standard deviation over the 5 test folds** (18,889 images; each is tested exactly once):

| Test images | Kudzu | F1 | Average precision | ROC-AUC | Precision | Recall | Specificity |
|---|---|---|---|---|---|---|---|
| All | 2,320 | 0.889 ± 0.020 | 0.957 ± 0.022 | 0.990 ± 0.007 | 0.884 ± 0.046 | 0.898 ± 0.053 | 0.983 ± 0.008 |
| iNaturalist | 2,000 | **0.922 ± 0.010** | **0.978 ± 0.006** | 0.985 ± 0.004 | 0.919 ± 0.031 | 0.926 ± 0.020 | 0.951 ± 0.020 |
| **Street views near kudzu** | 320 | **0.692 ± 0.109** | **0.803 ± 0.127** | 0.978 ± 0.023 | 0.699 ± 0.126 | 0.743 ± 0.211 | 0.989 ± 0.007 |
| Kudzu-free street tiles | 0 | n/a | n/a | n/a | n/a | n/a | 0.997 ± 0.003 |

The threshold picked on validation was 0.64 ± 0.15 (0.80, 0.77, 0.48, 0.66, 0.50 for folds 0 to 4).

**Street views near kudzu, by fold:**

| Fold | Kudzu tiles | F1 | AP | Precision | Recall | False alarms | Threshold |
|---|---|---|---|---|---|---|---|
| 0 | 92 | 0.537 | 0.598 | 0.857 | 0.391 | 6 of 2,138 | 0.80 |
| 1 | 45 | 0.655 | 0.830 | 0.554 | 0.800 | 29 of 1,994 | 0.77 |
| 2 | 55 | 0.687 | 0.812 | 0.592 | 0.818 | 31 of 1,928 | 0.48 |
| 3 | 40 | 0.759 | 0.825 | 0.769 | 0.750 | 9 of 1,940 | 0.66 |
| 4 | 88 | 0.824 | 0.950 | 0.724 | 0.955 | 32 of 1,771 | 0.50 |

**Pooled over folds**, with a 95% interval from resampling whole places (157 places, 1,000 resamples): F1 **0.702 [0.512, 0.835]**, AP 0.775 [0.588, 0.921]. That is 231 of 320 street kudzu tiles found and 107 of 9,771 other street tiles flagged. The earlier team run reports 226 found and 92 flagged on the same data, so this result reproduces it.

How to read this:
- **iNaturalist scores do not carry over to street views.** F1 drops from 0.92 to about 0.70. Street tiles show kudzu from tens of metres away, at low resolution, among trees, poles and road. iNaturalist photos are close-ups framed on the plant.
- **The street score depends heavily on which places land in the test fold.** Fold F1 ranges from 0.54 to 0.82. The interval is wide because 21 places hold all 320 kudzu tiles, and two of them hold 175. Fold 0 found only 39% of its street kudzu, and fold 4 found 96%.
- **The model ranks street tiles better than its F1 suggests.** ROC-AUC on street views is 0.978. One threshold is chosen per fold on a validation split whose kudzu are mostly iNaturalist photos, and it does not suit street tiles equally well in every fold. A separate street threshold made things worse, though (below).

**Tried and rejected: a separate threshold for street tiles.** Each fold's saved model scored its validation street tiles, and a threshold was picked on them alone (max F1) and applied to that fold's test street tiles. No retraining, and the test tiles were not used to choose it.

```
python -m kudzu.classifier.source_threshold runs/cv_street --source street-near
```

| Street views near kudzu | Original threshold | Street-only threshold |
|---|---|---|
| F1, mean ± std over folds | **0.692 ± 0.109** | 0.560 ± 0.148 |
| Pooled: found / false alarms / F1 | **231 / 107 / 0.702** | 238 / 270 / 0.575 |
| Threshold per fold | 0.80, 0.77, 0.48, 0.66, 0.50 | 0.94, 0.32, 0.05, 0.28, 0.26 |

It found 7 more kudzu tiles but raised 163 more false alarms. Each fold's validation street kudzu come from only one or two places (folds 1 to 4 share the same 88-tile place), so the street threshold fits that place rather than street views in general. Fixing the street score needs more labeled places, not a different threshold.

![Street views near kudzu: test precision-recall curve per fold](docs/results/street_near_pr_by_fold.png)

![Training loss and validation AP per epoch, cross-validation with street kudzu](docs/results/street_training_curves.png)

**Which plants and scenes are flagged as kudzu** (all folds together): kudzu itself 89.8%; English ivy and bur cucumber 9.0% each; blackberries 7.0%; Japanese honeysuckle and clover 6.5%; poison ivy 6.0%; wild grapes 5.7%; boxelder 5.5%; hog-peanut 4.7%; the rest 1–3.5%; street scenes 0.9% (120 of 13,269 tiles, both street sources together).

## 1b. Cross-validation on a fresh download, without street kudzu

Run before the team data was available, on the freshly downloaded iNaturalist photos and KartaView tiles. It has no street kudzu, so it measures only photos and roadside false alarms. Model comparison in section 2 uses its fold 0.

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

All four models use **fold 0's split**: 6,036 train, 1,006 validation and 1,756 test images, 400 of them kudzu. The fine-tuned row is fold 0 of the cross-validation in section 1b, so it was not trained a second time. This split has no street kudzu; section 2b repeats the comparison on a split that does. The other three train on fixed feature vectors with the NumPy network in `kudzu/mlp/`.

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

### 2b. The same comparison with street kudzu

The same four models on **fold 0 of the cross-validation in section 1**: 12,954 train, 2,157 validation and 3,778 test images. The test set has 464 kudzu, 92 of them street tiles. The fine-tuned row is that fold's model. The NumPy models use the same settings as above.

```
python -m kudzu.mlp.features --manifest runs/cv_street/fold0/splits.csv --out runs/compare_street/features/effnet.npz
python -m kudzu.mlp.features --manifest runs/cv_street/fold0/splits.csv --out runs/compare_street/features/pixels32.npz --pixels 32
python -m kudzu.mlp.numpy_mlp --features runs/compare_street/features/effnet.npz   --hidden 256 --out runs/compare_street/mlp_numpy
python -m kudzu.mlp.numpy_mlp --features runs/compare_street/features/effnet.npz   --hidden 0   --out runs/compare_street/softmax_numpy
python -m kudzu.mlp.torch_mlp --features runs/compare_street/features/effnet.npz   --hidden 256 --out runs/compare_street/mlp_torch
python -m kudzu.mlp.numpy_mlp --features runs/compare_street/features/pixels32.npz --hidden 256 --out runs/compare_street/mlp_pixels
python -m kudzu.classifier.summarize compare pixels-MLP=runs/compare_street/mlp_pixels softmax-regression=runs/compare_street/softmax_numpy \
    NumPy-MLP=runs/compare_street/mlp_numpy fine-tuned-EfficientNet=runs/cv_street/fold0 \
    --splits runs/cv_street/fold0/splits.csv --out runs/compare_street
```

`--splits` recovers which source each NumPy test prediction came from, so each model is also scored per source.

| Model | All: F1 | All: AP | iNaturalist: F1 | iNaturalist: AP | **Street kudzu: F1** | **Street kudzu: AP** | Street: precision / recall |
|---|---|---|---|---|---|---|---|
| Raw pixels + NumPy MLP | 0.502 | 0.435 | 0.570 | 0.510 | 0.110 | 0.103 | 0.15 / 0.09 |
| Softmax regression on frozen features | 0.767 | 0.859 | 0.826 | 0.922 | 0.441 | 0.512 | 0.60 / 0.35 |
| MLP on frozen features | 0.764 | 0.844 | 0.827 | 0.910 | 0.351 | 0.511 | 0.91 / 0.22 |
| **Fine-tuned EfficientNet-B0** | **0.863** | **0.921** | **0.922** | **0.973** | **0.537** | **0.598** | 0.86 / 0.39 |

"Street kudzu" is the street views near kudzu sightings: 2,230 test tiles, 92 of them kudzu, so always saying "kudzu" would score AP 0.041. Every model flagged at most 13 of the 516 kudzu-free street tiles.

- **The ranking is the same with street kudzu included.** Fine-tuning is ahead on every source, and the gap is about as large on street tiles (AP 0.60 vs. 0.51) as on photos (0.97 vs. 0.92).
- **Raw pixels fail on street tiles.** AP 0.10, against a chance level of 0.04.
- **Every model does much worse on street tiles than on photos.** The gap between photos and street views is not specific to the fine-tuned network.
- **This is fold 0, the hardest street fold** in section 1: fine-tuned street F1 0.54 here vs. 0.69 averaged over folds. The baselines were not run on the other folds.

NumPy vs. PyTorch on this split: all metrics agree to within 2×10⁻¹⁵. Gradient checks: largest relative error 7.5×10⁻⁷.

![Precision-recall on street views near kudzu, four models](docs/results/street_compare_pr_street_near.png)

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

## 4. The panorama demo, checked without a browser

```
python -m kudzu.demo.snapshots --weights runs/street/best.pt --panos data/panos --out runs/demo_snapshots
```

This runs the demo's detector, the `demo-files-v1` model, on the opening view of each of the six demo panoramas. Each view is 1280×720 with a 100° field of view, facing where the demo page starts. It is a sanity check that the demo works, **not a measurement**. Nobody has marked where the kudzu is in these scenes, so no box can be scored right or wrong. Also, `fetch_panos` keeps the panoramas where the detector boxes the most, so these scenes were picked in the detector's favor.

| Panorama | Boxes | Top score | Time |
|---|---|---|---|
| Martin Luther King Jr Blvd, Chapel Hill, NC | 1 | 1.00 | 659 ms (first call, warm-up) |
| Downtown, Raleigh, NC | 1 | 0.98 | 97 ms |
| Nantou, Taiwan | 1 | 1.00 | 89 ms |
| Tokyo International Airport, Japan | 1 | 0.94 | 87 ms |
| Main Street Center, Fairfax, VA | 0 | n/a | 84 ms |
| US-19 N, Roswell, GA | 0 | n/a | 89 ms |

Times are the full detector on the M2 Pro with PyTorch on the GPU (MPS), so they are not comparable to the CPU timings in section 3. The demo server gave the same box counts when it was sent the same views as JPEGs. The scores differed by a few points because of the JPEG compression.

| Chapel Hill: vines over a utility pole | Raleigh: a dense vine patch |
|---|---|
| ![Detector box over a vine-covered utility pole, Chapel Hill](docs/results/demo_chapel_hill.jpg) | ![Detector box over a dense vine patch, Raleigh](docs/results/demo_raleigh.jpg) |

Both look like the vine-draped growth kudzu forms, but neither has been checked on the ground.

![Detector box over ivy-like ground cover and dry grass, Tokyo airport](docs/results/demo_tokyo.jpg)

**A likely false alarm.** At Tokyo airport, the box covers a strip of ivy-like ground cover and dry grass, at 94%. Ivy is one of the plants the model most often mistakes for kudzu in section 1 (English ivy: 9% of its photos flagged). A single tile that is mostly glossy, lobed leaves is enough for a box.

The two panoramas without boxes may still show kudzu in a direction the opening view does not face.

Panorama credits, all from Mapillary under CC BY-SA 4.0. The three annotated views above are adapted from them and are shared under the same license:
- Chapel Hill: _jcaruso, 2019-09-01, https://www.mapillary.com/app/?pKey=320934142952791
- Raleigh: _jcaruso, 2019-07-04, https://www.mapillary.com/app/?pKey=1234550800333071
- Tokyo: mura, 2018-08-18, https://www.mapillary.com/app/?pKey=117299227072865

## 5. Hyperparameter search

Sections 1 to 4 train with the settings in `configs/default.yaml`, which were chosen once when the project was set up and never compared with anything. This section tests the two that matter most for fine-tuning: the **learning rate**, then the **weight decay** at the winning learning rate. Everything else stays at its default: EfficientNet-B0, 224 px, 15 epochs, batch 32, AdamW with a cosine schedule, the first epoch training only the new layer.

```
M="data.manifests=[data/team/inat/manifest.csv, data/team/street/manifest.csv, data/team/street_kudzu/manifest.csv]"
python -m kudzu.classifier.crossval --out runs/hp_cv/lr1e-4 --folds 5 --set "$M" train.lr=1.0e-4 train.num_workers=8
python -m kudzu.classifier.crossval --out runs/hp_cv/lr3e-4 --folds 5 --set "$M" train.lr=3.0e-4 train.num_workers=8
python -m kudzu.classifier.crossval --out runs/hp_cv/lr1e-3 --folds 5 --set "$M" train.lr=1.0e-3 train.num_workers=8
python -m kudzu.classifier.crossval --out runs/hp_cv/lr3e-4_wd0.01 --folds 5 --set "$M" train.lr=3.0e-4 train.weight_decay=0.01 train.num_workers=8
python -m kudzu.classifier.crossval --out runs/hp_cv/lr3e-4_wd0.1 --folds 5 --set "$M" train.lr=3.0e-4 train.weight_decay=0.1 train.num_workers=8
python -m kudzu.classifier.plot_search --root runs/hp_cv --out docs/results
```

Write the learning rates as `1.0e-4`, not `1e-4`. The `--set` values are read as YAML, which reads `1e-4` as text, and training then stops with a type error.

**How the winner is chosen.** Each setting gets the same 5-fold cross-validation on the team data as section 1, with the same folds. Within a fold, training keeps the epoch with the best validation AP, and that AP is the setting's score for the fold. The winner is the setting with the highest score averaged over the 5 folds. **The test folds play no part in the choice**: each is scored once, after training, and those scores are reported for information only.

25 training runs took about 15 minutes each, 6 h 15 min in all.

### Learning rate

| Learning rate | Validation AP | Test F1, iNaturalist | Test F1, street views near kudzu | Test AP, street views near kudzu |
|---|---|---|---|---|
| 1e-4 | 0.923 ± 0.031 | 0.911 ± 0.011 | 0.685 ± 0.141 | 0.786 ± 0.139 |
| **3e-4 (default, chosen)** | **0.934 ± 0.027** | **0.927 ± 0.015** | **0.687 ± 0.145** | **0.803 ± 0.097** |
| 1e-3 | 0.904 ± 0.060 | 0.904 ± 0.020 | 0.557 ± 0.190 | 0.695 ± 0.194 |

Mean ± standard deviation over the 5 folds.

![Learning-rate search: validation AP and test F1 per fold for three learning rates](docs/results/lr_search_folds.png)

![Validation AP per epoch, mean over folds, for three learning rates](docs/results/lr_search_curves.png)

- **1e-3 is too high.** It is last on every score and varies the most from fold to fold. Its street-view F1 falls by 0.13, the largest change anywhere in the search. Its mean validation AP also drops after epoch 12, while the other two level off.
- **1e-4 is slightly too low.** It trains a little more slowly and finishes behind 3e-4 on validation AP and on photos (F1 0.911 vs. 0.927). On street views the two are level.
- **The default learning rate stays.** 3e-4 has the best validation AP, and the best test scores too.

### Weight decay, at learning rate 3e-4

| Weight decay | Validation AP | Test F1, iNaturalist | Test F1, street views near kudzu | Test AP, street views near kudzu |
|---|---|---|---|---|
| 0.01 | 0.929 ± 0.031 | 0.923 ± 0.015 | 0.678 ± 0.119 | 0.832 ± 0.108 |
| **0.05 (default, chosen)** | **0.934 ± 0.027** | **0.927 ± 0.015** | **0.687 ± 0.145** | 0.803 ± 0.097 |
| 0.1 | 0.932 ± 0.025 | 0.921 ± 0.008 | 0.665 ± 0.134 | 0.810 ± 0.094 |

The 0.05 row is the 3e-4 run from the learning-rate table.

![Weight-decay search: validation AP and test F1 per fold for three weight decays](docs/results/wd_search_folds.png)

**Weight decay barely matters here.** The three validation APs are within 0.005 of each other, and every test score is within 0.03, far inside the fold-to-fold spread. 0.05 has the best validation AP, so it stays. 0.01 has the best street AP (0.832), but the search does not choose on test scores, and the difference is well inside the spread (± 0.10).

### Does the PC reproduce the Mac?

The 3e-4 cross-validation repeats section 1 on different hardware and a newer PyTorch (2.11 with CUDA, against MPS on the Mac):

| | Section 1 (Mac) | Section 5, 3e-4 (PC) |
|---|---|---|
| Test F1, iNaturalist | 0.922 ± 0.010 | 0.927 ± 0.015 |
| Test F1, street views near kudzu | 0.692 ± 0.109 | 0.687 ± 0.145 |
| Test AP, street views near kudzu | 0.803 ± 0.127 | 0.803 ± 0.097 |

The averages agree to within 0.005. Single folds differ more, because GPU training is not bit-for-bit repeatable: fold 0's street F1 is 0.54 on the Mac and 0.43 on the PC. That fold has only 92 street kudzu tiles, so a few tiles moving across the threshold change its F1 a lot. This is why every setting in the search was run on the same PC, rather than compared with section 1.

## Limitations

- **No field footage.** Kudzu had died back for the season before any could be recorded, so nothing here has been through a walking camera.
- **The street-kudzu score rests on little data.** 320 kudzu tiles from 21 places, two of which hold 175, so the fold-to-fold spread is large (F1 0.54 to 0.82) and the 95% interval is wide ([0.51, 0.84]). Cells where kudzu covered less than half were left out, so it is a score on clear-cut tiles. The labels have had two passes and no independent check. Street tiles are grouped by shared drive, not by distance; the README notes eight pairs of sightings under 300 m apart in different groups, none with kudzu on both sides.
- **The street-kudzu data is not in the repository.** The labels and the KartaView part of the photos can only come from the teammate's copy, so section 1 can be rerun only with that copy.
- **Tile classification, not detection.** The scores are per photo or per tile. How well the merged boxes in a full frame match where kudzu is has not been measured; section 4 only shows examples, including a likely false alarm. The street-view tiles in section 1 are the closest thing to what the detector sees.
- **Calibration** was checked only by an earlier run, on whole iNaturalist test photos (expected calibration error 0.035). The percentage on a box comes from a tile, where it has not been checked.
- **Each comparison is one split.** On photos, the gaps between models are much larger than the fine-tuned model's spread across folds (F1 ± 0.013). On street tiles, 2b uses the hardest fold and the spread across folds is large (± 0.11), so its street numbers show the ranking, not typical values. The three NumPy models were not cross-validated or tuned.
- **Only two hyperparameters were searched**, at three values each (section 5). Epochs, batch size, image size, augmentation and the backbone are still the defaults. Image size is the most promising next one for street views, where kudzu is small and far away, but a larger image makes the detector slower.
- **One training run per fold**, one seed. The fold-to-fold spread includes the effect of random initialization only once per fold.
- **Two copies of the data.** Sections 1b and 2 use a fresh download in which about half the iNaturalist photos differ from the team copy used in section 1. Earlier commits report AP 0.966 ± 0.007 and F1 0.900 ± 0.007 for 5-fold cross-validation on the team's iNaturalist photos alone, close to both runs here.
- **Speed is on an M2 Pro**, not a Raspberry Pi or drone computer. A Pi's CPU is several times slower, and that has not been measured. MobileNetV3 was timed but not trained, so its accuracy on kudzu is unknown.
- **The demo model (`runs/street/best.pt`) is not one of the cross-validated models.** It was trained by a teammate on all the team data, including street kudzu, so it has no test score of its own; section 1 is its best estimate. It was used here only for the ONNX export and speed test.
- **The YOLO path** has still not been run.

## Files

New in this branch:
- `kudzu/classifier/summarize.py`: cross-validation summary (per source, pooled, group bootstrap, training curves, per-fold PR curves) and the model comparison table and plots, overall and per source.
- `kudzu/detection/export_onnx.py`: ONNX export, PyTorch check and CPU benchmark.
- `kudzu/classifier/source_threshold.py`: re-pick the threshold for one source of a finished cross-validation, on its validation rows.
- `kudzu/demo/snapshots.py`: run the demo's detector on the opening view of every panorama and save the annotated views.
- `kudzu/classifier/plot_search.py`: charts and per-fold tables for the hyperparameter search in section 5.
- `tests/test_summarize.py`, `tests/test_export_onnx.py`, `tests/test_snapshots.py`, `tests/test_plot_search.py`.
- `docs/results/`: the plots and benchmark files in this report.
- `requirements.txt`: adds `onnx`, `onnxruntime` and `onnxscript`.

Not in git, because they are large or not ours to publish: `data/` (including the team copy in `data/team/`), `runs/` (models, splits, predictions and the full per-fold outputs), `*.onnx`.
