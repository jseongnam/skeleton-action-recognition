# Cycle-Aware Pose Classification of Repetitive Actions with Video-Level Probability Aggregation

Seokjun Jeong and Yoosoo Oh · **Under review**

A single exercise video supplies several observations of a repeated action. Cycle-TCN classifies each detected movement cycle and combines its class probabilities into one video prediction. The validation set determines how the cycles are pooled.

[![Pose extraction, cycle proposal, classification, and video-level aggregation](figures/framework.png)](figures/framework.pdf)

## Paper figures

- [Figure 1 · Pipeline (PDF)](figures/framework.pdf)
- [Figure 2 · Jumping-jack and pull-up examples (PDF)](figures/qualitative.pdf)

[![Examples of cycle boundaries and video-level predictions](figures/qualitative.png)](figures/qualitative.pdf)

## Run the core methods

Install the core dependencies with `python -m pip install -r requirements.txt`. For video extraction also install `ultralytics`. To extract one video:

```bash
python pose.py videos/example.mp4 poses/example.npy --weights yolo11n-pose.pt
```

Each pose file stores raw COCO-17 x, y, confidence with shape (frames,17,3). Create a CSV manifest with one row per video. Use the official RepCount-A splits and retain the raw strings from your annotation release. Supply one consistent canonical family per raw string. Relative paths resolve against the CSV directory. Example row:

```csv
video_id,split,raw_label,family,pose
example,train,pullups,pull up,poses/example.npy
```

Include all three splits named train, val, test. For the paper protocol, verify the mapping has 16 distinct raw strings, ten families and the same 152 held-out video IDs. The code accepts smaller vocabularies for smoke tests.

```bash
python pipeline.py manifest.csv --model cycle --target direct --seed 41 --device cuda --out runs/direct-cycle-41
python pipeline.py manifest.csv --model video --target direct --seed 41 --device cuda --out runs/direct-video-41
python pipeline.py manifest.csv --model cycle --target raw --seed 41 --device cuda --out runs/raw-cycle-41
```

Use separate output directories for each seed (41–50), model and label space. Outputs include checkpoint weights, class ordering, the validation-selected aggregation setting, video-level predictions and metrics. Raw training also reports post-hoc family scores by mapping each predicted raw class.

## Implementation and interpretation

This manuscript-based implementation covers the proposed Cycle-TCN and primary Video-TCN comparison. It normalizes poses about the hips, proposes cycles from arm, leg and combined PCA signals, and applies a three-block dilated TCN. It selects the checkpoint on fixed all-cycle soft-mean validation macro F1, then freezes the validation-selected pooling rule for testing. Static or short sequences with no cycle use a flagged whole-video fallback. Fully missing coordinates use zeros; interpolation extends endpoint observations. This implementation tests top-k values 1, 3 and 5, weights entropy by one minus normalized entropy, and breaks validation ties in search order.

The manuscript reports direct ten-class mean accuracy of 0.8349 and weighted F1 of 0.8372 for Cycle-TCN. Video-TCN leads fixed-label macro F1 at 0.7162. These are manuscript values. This release contains core source and figures; the original videos, annotations, trained weights, additional comparison models and paired uncertainty analyses are outside the package.
