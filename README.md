# Kudzu detector

Point a camera at vegetation and get red boxes around kudzu, each with a confidence score. The model trains and runs on a laptop or GPU machine, on photos, video, or a webcam.

The original single-script classifier is in `legacy/`, and `legacy/NOTES.md` explains what changed and why.

## Quick start

To see the demo, with nothing to download by hand and no GPU needed:

```
git clone https://github.com/lorranamonette/binary-weed-classifier.git
cd binary-weed-classifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m kudzu.download
python -m kudzu.demo.server --weights runs/street/best.pt --panos data/panos
```

Then open `http://127.0.0.1:8000/`. `kudzu.download` fetches the trained model and six panoramas (29 MB) from this repository's releases.

To train or cross-validate, also run `python -m kudzu.download data`. It fetches the training data (1.4 GB): the iNaturalist photos, both sets of street tiles and the street labels. The commands in sections 2 and 6 then work as written, and section 1 can be skipped.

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
  download.py            fetch the trained model, the demo panoramas and the training data from the releases
  data/
    fetch_inat.py        download kudzu + look-alike photos from iNaturalist
    fetch_street.py      download street photos from places without kudzu, as "other" tiles
    fetch_street_views.py  cut views facing kudzu sightings out of Mapillary panoramas, for labeling
    street_tiles.py      cut labeled street photos into kudzu and "other" tiles
    panorama.py          cut an ordinary camera view out of a 360 panorama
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
  demo/
    server.py            local web page: look around a panorama, boxes appear on the view
    fetch_panos.py       download 360 panoramas taken near kudzu sightings
    static/              the page, and the Pannellum viewer it uses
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

## 6. Street scenes and the panorama demo

A model trained only on iNaturalist photos has never seen a road, a car or a tree from 20 m away, and it boxes most of every street scene. Two more data sources fix that. The street photos come from KartaView (no account needed) and Mapillary (free token in the `MAPILLARY_TOKEN` environment variable); both are licensed CC BY-SA 4.0.

```
python -m kudzu.data.fetch_street --out data/street --photos 600
python -m kudzu.data.fetch_street_views --out data/street_kudzu --panoramas 110
python -m kudzu.data.street_tiles data/street_kudzu
python -m kudzu.classifier.crossval --out runs/cv_street --set "data.manifests=[data/inat/manifest.csv, data/street/manifest.csv, data/street_kudzu/manifest.csv]"
python -m kudzu.classifier.train --set "data.manifests=[data/inat/manifest.csv, data/street/manifest.csv, data/street_kudzu/manifest.csv]" data.test_frac=0 train.out_dir=runs/street
```

- `fetch_street` downloads summer photos from regions with no kudzu and cuts them into tiles. Every tile is "other" by construction.
- `fetch_street_views` finds Mapillary panoramas within 40 m of kudzu sightings and saves three ordinary views of each to `data/street_kudzu/photos/`.
- `street_tiles` reads those photos and `labels.json`, which marks the cells of a 5x3 grid that are kudzu. Tiles are grouped by place so one stretch of road never lands in both train and test.
- `crossval` gives the score to report: every tile is scored by a model that never saw its place. The last line trains the model the demo uses, on everything (`data.test_frac=0`), so that run has no test score of its own.

The demo is a local web page. Pick a location, look around, and when the view stops moving the page sends it to the detector and draws the boxes, which stay attached to the scene as you pan. Each box is tagged with the kudzu probability of its most confident tile.

```
python -m kudzu.demo.fetch_panos --out data/panos --source mapillary --avoid data/street_kudzu
python -m kudzu.demo.fetch_panos --out data/panos --source mapillary --avoid data/street_kudzu --weights runs/street/best.pt
python -m kudzu.demo.server --weights runs/street/best.pt --panos data/panos
```

To skip the downloading and training, `python -m kudzu.download` puts the trained model at `runs/street/best.pt` and six panoramas with their `locations.json` in `data/panos/`; only the last command above is needed after that. With no NVIDIA GPU the detector runs on the CPU.

`fetch_panos` downloads a summer 360 panorama near each kudzu sighting, then (with `--weights`) keeps the ones where the detector boxes the most. `--avoid` leaves out any panorama on a drive the training photos came from or within 500 m of one of their sightings, so the demo shows only places the model has never seen. KartaView has almost no panoramas near kudzu; Mapillary has many more. `data/panos/locations.json` lists the scenes; an ordinary photo works too if its entry gives the angles it covers (`"haov": 80, "vaov": 45`).

## Hand-built classifier (NumPy baseline)

This is not the detector's model. It is the baseline the fine-tuned network is compared against in [RESULTS.md](RESULTS.md) (section 2): raw pixels, softmax regression and an MLP on frozen features, on the same split as a fine-tuned run.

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

- No field footage has been through the detector. All numbers are on iNaturalist photos and tiles of street imagery; kudzu had died back for the season before data collection.
- The YOLO path hasn't been run (no ultralytics install and no box labels yet).
- The street-level score rests on little data: 320 kudzu tiles from 21 places, and two places hold 175 of them. Cells where kudzu covered less than half were left out, so it is a score on clear-cut tiles.
- The street tile labels have had two passes and no independent check.
- Street tiles are grouped by shared drive, not by distance. Eight pairs of sightings less than 300 m apart are in different groups; none has kudzu on both sides.
- The KartaView photos in `data/street_kudzu/photos` were downloaded with a one-off script that is not in this repo. They are in the training data release, but only the Mapillary part of that folder can be downloaded again from the source.
- Calibration was checked on whole iNaturalist test photos only (expected calibration error 0.035). The percentage on a box comes from a tile of a wider scene, where the score has not been checked.
