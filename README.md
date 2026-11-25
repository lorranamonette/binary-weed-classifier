# Kudzu detector

Point a camera at vegetation and get red boxes around kudzu, each with a confidence score. The model trains and runs on a laptop or GPU machine, on photos, video, or a webcam.

The original single-script classifier is in `legacy/`, and `legacy/NOTES.md` explains what changed and why.

## How it works

The current detector is a **tile classifier**. Each frame is cut into a grid of square tiles, and a fine-tuned CNN scores every tile as kudzu or not. Tiles that pass the threshold become red boxes, and touching tiles merge into one box. Kudzu grows as a blanket rather than as separate objects, so one box per patch is the honest output.

This design was chosen because it only needs **image-level labels** ("this photo shows kudzu"). Thousands of those already exist on iNaturalist. A true object detector (YOLO) gives tighter boxes but needs someone to draw boxes on hundreds of images first. The YOLO path is already wired in (`detect.method: yolo`), so you can switch once box labels exist without touching the rest of the code.

```
camera / video / photos ──> sources ──> detectors ──> red boxes (infer)
                                                   │
                              TileDetector (classifier from classifier/train.py)
                              YoloDetector (ultralytics, needs box labels)
```

## Layout

```
configs/default.yaml     every setting in one place; copy per experiment
kudzu/
  config.py              load the YAML config and command-line overrides
  data/
    fetch_inat.py        download kudzu + look-alike photos from iNaturalist
    build_manifest.py    build a manifest CSV from folders of your own photos
    manifests.py         read manifests, group-aware train/val/test split
    dataset.py           augmentations and the training dataset
    images.py            image loading
  classifier/
    model.py             timm backbone, checkpoint save/load
    train.py             training loop; picks the decision threshold on validation
    evaluate.py          metrics, per-image predictions CSV, PR curve
    calibration.py       reliability diagram and a comparison of threshold choices
    crossval.py          k-fold cross-validation over groups
  detection/
    detectors.py         TileDetector and YoloDetector
    sources.py           frames from images, folders, video, webcam
    infer.py             run the detector, draw boxes, save video/images, dump tiles
  mlp/
    features.py          save each photo as a feature vector (frozen backbone, or raw pixels)
    numpy_mlp.py         MLP / softmax regression in NumPy with hand-written backprop
    torch_mlp.py         the same network in PyTorch, to check the NumPy one against
    plots.py             loss curves, confusion matrices, run comparison, PCA of the features
tests/                   unit tests + an end-to-end smoke test on synthetic images
legacy/                  the original script and its output
```

Each folder depends only on the ones above it: `detection` uses `classifier`, which uses `data`. `mlp/numpy_mlp.py` imports nothing from the rest of the package and never imports PyTorch.

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

The tests take about half a minute on a CPU. They train a tiny model on generated images, so a pass means the pipeline runs end to end. It says nothing about accuracy on kudzu.

## 1. Get data

**iNaturalist** (the bulk of training data). Do a small run first:

```
python -m kudzu.data.fetch_inat --out data/inat --scale 0.05
python -m kudzu.data.fetch_inat --out data/inat
```

This downloads research-grade, openly licensed photos of kudzu, of the plants it is commonly confused with (poison ivy, hog-peanut, wild grape, bur cucumber, Virginia creeper, boxelder, blackberry), and of common yard plants. The species list is the `TAXA` table at the top of `fetch_inat.py`. The script only downloads photos taken May through October, because kudzu leaves die at the first frost. `attribution.csv` credits the photographers, so keep it with anything that shows these images.

**Your own photos and video** (the data that tells you whether the model works for this project). Lay them out like this:

```
data/field/
  kudzu/  walk_01/...jpg   walk_02/...jpg
  other/  walk_01/...jpg   walk_02/...jpg
```

```
python -m kudzu.data.build_manifest data/field --out data/field/manifest.csv --source field --verify
```

Each subfolder (one walk, one site, one video) becomes a group, and a group never gets split across train and test. Add `--split test` to reserve an entire location as a held-out test set.

## 2. Train

Add your manifests under `data.manifests` in the config, then run:

```
python -m kudzu.classifier.train --config configs/default.yaml
python -m kudzu.classifier.train --set train.epochs=5 model.backbone=mobilenetv3_large_100 train.out_dir=runs/mnv3
```

The run writes `runs/<name>/`, containing `best.pt` (weights plus the threshold chosen on validation), `splits.csv`, `history.csv`, and `test/` (metrics, per-image predictions, plots).

For a mean and spread instead of one split, run k-fold cross-validation. Each fold is a full training run that tests on a different set of groups, and `cv.csv` collects the per-fold test metrics. A fold that already has results is skipped, so an interrupted run can be resumed.

```
python -m kudzu.classifier.crossval --out runs/cv --folds 5
```

## 3. Evaluate on new data

```
python -m kudzu.classifier.evaluate --weights runs/baseline/best.pt --manifest data/field/manifest.csv --split all --out runs/baseline/field_eval
```

`predictions.csv` is sorted by score, so the most confident mistakes are at the top and in the bottom rows. Look at those images. `metrics.json` breaks results down by `source` (iNaturalist vs. your own footage) and by `taxon` (which look-alike the model flags as kudzu).

For a reliability diagram and a comparison of threshold choices, score the validation and test splits, then run the calibration script:

```
python -m kudzu.classifier.evaluate --weights runs/baseline/best.pt --manifest runs/baseline/splits.csv --split val --out runs/baseline/val
python -m kudzu.classifier.calibration runs/baseline
```

## 4. Run it

```
python -m kudzu.detection.infer --weights runs/baseline/best.pt --source backyard.mp4 --out out.mp4
python -m kudzu.detection.infer --weights runs/baseline/best.pt --source 0 --show
python -m kudzu.detection.infer --weights runs/baseline/best.pt --source photos/ --out annotated/
```

## 5. Improve it with your own footage

```
python -m kudzu.detection.infer --weights runs/baseline/best.pt --source walk_03.mp4 --every 15 --dump-tiles review/walk_03
```

This saves every tile scoring at least 0.3, with the score at the start of the filename. Sort the tiles by hand into `data/field/kudzu/walk_03/` and `data/field/other/walk_03/`, rebuild the manifest, and retrain. Tiles the model got confidently wrong are the most useful training data you can add.

## Hand-built classifier (NumPy)

A one-hidden-layer network written in NumPy, with hand-derived backprop and a numerical gradient check. It trains on fixed feature vectors, not pixels: the frozen pretrained backbone turns each photo into 1,280 numbers once, and the NumPy code does everything after that.

```
python -m kudzu.mlp.features --manifest runs/baseline/splits.csv --out data/features/effnet.npz
python -m kudzu.mlp.features --manifest runs/baseline/splits.csv --out data/features/pixels32.npz --pixels 32
python -m kudzu.mlp.numpy_mlp --features data/features/effnet.npz --hidden 256 --out runs/mlp_numpy
python -m kudzu.mlp.numpy_mlp --features data/features/effnet.npz --hidden 0 --out runs/softmax_numpy
python -m kudzu.mlp.torch_mlp --features data/features/effnet.npz --hidden 256 --out runs/mlp_torch
python -m kudzu.mlp.numpy_mlp --features data/features/pixels32.npz --hidden 256 --out runs/mlp_pixels
python -m kudzu.mlp.plots runs/mlp_numpy runs/softmax_numpy runs/mlp_pixels --features data/features/effnet.npz --out runs/plots
```

Using a run's `splits.csv` as the manifest gives the same train/val/test split as the fine-tuned model, so the numbers are comparable. `--hidden 0` is plain softmax regression. `torch_mlp` uses the same initial weights and batch order, so its numbers should match `numpy_mlp` to several decimals.

## Switching to YOLO later

1. Draw boxes in Label Studio, CVAT, or Roboflow and export in YOLO format.
2. `pip install ultralytics`, then `yolo detect train data=kudzu.yaml model=yolo26n.pt imgsz=640`
3. `python -m kudzu.detection.infer --weights runs/detect/train/weights/best.pt --set detect.method=yolo --source ...`

Ultralytics is AGPL-3.0, which is fine for a class project.

## Next steps

- Field photos and video once kudzu leafs out again in spring, to test the boxes on real walking-camera footage.
- A Raspberry Pi with a camera: export the model to ONNX and use a small backbone (`mobilenetv3_large_100`) so it runs on the Pi's CPU.
- YOLO for tighter boxes, once box labels exist (above).

## Not verified yet

- No field footage has been through the detector. All numbers are on iNaturalist photos; kudzu had died back for the season before data collection.
- The YOLO path hasn't been run (no ultralytics install and no box labels yet).
- Calibration was checked on whole iNaturalist test photos only (expected calibration error 0.035). The percentage on a box comes from a tile of a wider scene, where the score has not been checked.
