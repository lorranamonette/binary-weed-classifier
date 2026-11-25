# Notes on the original script

`Simplified_Binary_Classifier.py` fine-tunes a ViT-B/16 to tell one weed species from 15 others in the MH-Weed16 dataset. It then predicts on that dataset's field photos and draws attention heatmaps. It's a reasonable first pass and the overall shape (load, fine-tune, evaluate, predict, visualize) carries over. The points below are why the new code is organized the way it is. Line numbers refer to the original file.

## What it actually does

- **The target is Bermuda grass, not kudzu.** `target_species` is `13.Harali_(Cynodon_dactylon)` (l. 50), and the data paths point at one machine's copy of MH-Weed16 (l. 42–43). Nothing kudzu-specific has been trained yet.
- **`binary_predictions.txt` can't be scored.** The script trains on single-species images (`Individual Weed_Species`) and predicts on mixed field photos (`Crop with Weeds`). It has no labels for the field photos, so the 68 of 345 images flagged as Harali can't be checked. The only real accuracy number comes from the held-out single-species images, and those look nothing like what a walking camera sees.

## Problems the new code fixes

| Original | Effect | Now |
|---|---|---|
| Whole-image yes/no classifier; the "detection" is attention rollout thresholded at half of its own max (l. 531–549) | Every image gets a highlighted region, even images predicted negative. Attention shows where a classifier looked, not where the weed is | `kudzu/detection/detectors.py`: tile classifier, or YOLO once box labels exist |
| Negatives are only the other 15 weed species (l. 95–99) | Grass, soil, crops, sky and buildings are never seen in training, but they fill most real frames | `fetch_inat.py` pulls look-alikes and common yard plants; field photos add real backgrounds |
| Balancing by randomly discarding images, with no seed (l. 102–105) | Data thrown away, and different data on every run | Class-weighted loss (`train.class_weighting`); seeds set |
| Random per-image split (l. 338–343) | Near-duplicate photos of the same plant land in both train and test, which inflates the test score | Group-aware split (`data.assign_splits`) |
| `Resize((224, 224))` at eval/predict (l. 355, 455) | Squashes every photo to a square, so leaf shapes distort differently per image. High-res field photos lose their leaf detail | Short-side resize + center crop for photos; square tiles for frames |
| Fixed 0.5 threshold (l. 435) | The cutoff is arbitrary | Threshold picked on validation and saved with the model |
| `glob('*.png')` / `glob('*.jpg')` for training (l. 92, 98) | Silently skips `.JPG` and `.jpeg` on Linux/macOS | Case-insensitive extension check |
| Errors become prediction 0, confidence 0 (l. 484–487) | Unreadable images are counted as "not the weed" | Broken images raise; `kudzu.data.build_manifest --verify` finds them up front |
| Dataset figure assumes balanced classes (l. 239–241) | The plotted counts aren't the real counts | `splits.csv` and a printed crosstab of actual counts |
| Accuracy/F1 at 0.5 only | Can't compare models independent of the threshold | Average precision, ROC-AUC, PR curve, per-source and per-taxon breakdowns |
| Retrains on every run; prediction uses the in-memory model | No way to reuse a trained model | `best.pt` + `kudzu.detection.infer` |
| ViT-B/16, about 86M parameters, lr 2e-4 | Heavy for a Raspberry Pi. The learning rate is also on the high side for AdamW fine-tuning of a ViT on a small dataset | Any timm backbone via config; default `efficientnet_b0` (about 5M parameters) |
