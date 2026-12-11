# Rare Road Hazard Detection

This project evaluates how well four pretrained detection configurations locate
rare objects in driving scenes. **CODA2022** is the primary benchmark for novel
object localization and recovery of objects YOLO26n missed. **BDD100K** provides
a complementary evaluation of common driving classes under different weather and
lighting conditions. The repository contains the inference runners, evaluation
scripts, and CODA visualization tools used for the final experiments.


The result files for the test evaluation and pilot images can be found [here](https://drive.google.com/drive/folders/1AqEA4YWpVukpBoW1UFYgt0hHwzx1GwY5?usp=sharing)

## Final results

The saved CODA test evaluation covers **4,884 images** and **13,518 annotated
novel objects**. YOLO26n missed 5,407 of those objects. The BDD100K validation
evaluation covers **10,000 images** and **149,969 annotations** in eight shared
categories.

| Configuration | CODA novel recall | CODA YOLO misses recovered | BDD100K recall | BDD100K mAP50 | BDD100K mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO26n | 60.0% | — | 62.2% | 23.0% | 13.2% |
| Grounding DINO Tiny | 93.0% | 4,580 | 48.2% | 30.6% | 17.9% |
| Florence-2 Base FT Object Detection | 43.7% | 1,214 | 43.8% | — | — |
| Florence-2 Base FT Open Vocabulary | 61.7% | 2,101 | 42.9% | — | — |

CODA recall measures localization of novel annotations regardless of the
predicted class. BDD100K recall requires the correct class. Both Florence
configurations return unscored predictions, so ranked mAP is unavailable for
them. The saved runs are documented in the [CODA summary](results/coda_test_summary.json)
and the per-model `results/bdd_<model>_summary.json` files.

## Environment and data

Use Python 3.11 and a compatible PyTorch installation. The full-run scripts
use CUDA by default. Install PyTorch and TorchVision as a compatible pair using
the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pycocotools  # Optional for ranked BDD100K mAP
python -m unittest discover -s tests -v
```

Model weights are loaded from local files or downloaded on first use.
The tests use small fixtures and run without model weights or either dataset.

Place the [CODA2022](https://coda-dataset.github.io/download.html) and
[BDD100K](https://github.com/bdd100k/bdd100k) data under the project directory.
The paths are case-sensitive.

```text
data/
├── CODA/
│   ├── val/
│   │   ├── annotations.json
│   │   └── images/
│   └── test/
│       ├── annotations.json
│       └── images/
└── BDD100k/
    └── val/
        ├── annotations/     # One JSON file per image
        └── images/
```

## Run the evaluations

From the project directory, run either full evaluation with the environment
activated.

```bash
./run_coda_test.sh
./run_bdd_val.sh
```

Each script runs all four configurations sequentially and stops on an error.

| Script | Prediction files | Analysis output |
|---|---|---|
| `run_coda_test.sh` | `results/coda_<model>.json` | `results/coda_summary.json` |
| `run_bdd_val.sh` | `results/bdd_<model>.json` | `results/bdd_<model>_summary.json` |

Set `DEVICE` to select a device, `PYTHON` to select an interpreter, or
`RESULTS_DIR` to send a run to a different output directory. Use
`CODA_ROOT` for an alternate CODA dataset root or `BDD_ROOT` for an
alternate BDD100K validation directory containing `images/` and
`annotations/`.

For a smaller development run, invoke an individual runner with `--limit`.
Use the same limit and seed across models to select the same images. Freeze
the prompt lists and model settings before the final test evaluation.

```bash
python run_coda.py --coda-root data/CODA --split val \
  --model grounding_dino_tiny --limit 100

python run_bdd.py --images-dir data/BDD100k/val/images \
  --labels data/BDD100k/val/annotations \
  --model yolo26n --limit 100 --output results/bdd_yolo26n_dev.json
```

Use `analyze_coda.py` to compare saved predictions by passing
`--prediction MODEL=PATH` once per model and selecting the matching split.
All input prediction files must cover the same image IDs.
Use `analyze_bdd.py` to evaluate a single prediction file. The BDD runner and
analyzer both accept an annotation directory or a combined detection-labels
JSON through `--labels`. Use the same label source for both so image IDs and
filenames agree.

## Model settings and evaluation

| CLI model | Configuration |
|---|---|
| `yolo26n` | `yolo26n.pt` with inference size 640, confidence threshold 0.001, and NMS-free inference. |
| `grounding_dino_tiny` | `IDEA-Research/grounding-dino-tiny` with box threshold 0.05 and text threshold 0.25. All vocabulary terms are passed together for each image. |
| `florence2_base_ft` | `florence-community/Florence-2-base-ft` with the `<OD>` task and one generation per image. |
| `florence2_base_ft_open_vocab` | Same fine-tuned checkpoint with `<OPEN_VOCABULARY_DETECTION>`. Runs one generation per distinct vocabulary term and merges predictions in prompt order. |

Grounding DINO and Florence Open Vocabulary use `prompts.txt` for CODA and
`prompts_bdd.txt` for BDD100K. Override the vocabulary with `--prompts-file`
using one term per line. Both Florence configurations use three beams and up
to 1,024 new tokens per generation, with sampling disabled. They use FP16 on
CUDA and FP32 on CPU.

Each model receives the same RGB images for its benchmark. The model adapters
return boxes in original-image pixel coordinates in `[x1, y1, x2, y2]` format.
Florence polygons are converted to enclosing boxes. Each model retains up to
100 predictions per image by default. Scored predictions are ranked by
confidence with ties kept in model output order. Unscored predictions are
retained in generation order.

- **CODA.** Class-agnostic, one-to-one matching at IoU ≥ 0.50 uses annotated
  novel objects. The seven common categories are excluded before matching.
  Recovery counts are the novel annotations matched by another configuration
  that YOLO26n missed. CODA's novel annotations are incomplete, so this
  evaluation reports annotated-object recall and recovery.
- **BDD100K.** One-to-one matching at IoU ≥ 0.50 is performed independently
  for each of the eight shared classes after normalizing label aliases.
  These classes are person, car, truck, bus, train, bicycle, motorcycle, and
  traffic light. Summaries report overall recall and recall by weather and
  time of day. With `pycocotools`, scored predictions also receive mAP50 and
  mAP50–95 over those eight classes.

For recall, the matcher uses augmenting paths to maximize the number of
matched annotations. It processes ground truth in order of increasing number
of eligible predictions, breaking ties by annotation order. It visits
candidate predictions in descending IoU order, breaking exact ties by later
position in the retained prediction list.

Prediction JSONs store boxes, labels, scores where available, image IDs,
per-image latency, and run settings. Timing starts after five warm-up
iterations and includes preprocessing, inference, and postprocessing.
Image loading and decoding are outside the timed interval. The summary also
records peak PyTorch CUDA memory when available.

## Visualize CODA predictions

The visualizer reads saved predictions and creates a five-panel JPEG for each
selected image. The panels show ground truth and all four models. Blue boxes
are predictions, dashed green boxes mark matched annotations, and dashed red
boxes mark misses. The output includes an HTML gallery and a JSON manifest of
matched, missed, and recovered annotation IDs for the rendered images.

To visualize the CODA test split:

```bash
python visualize_coda.py --split test
```

The test visualizer reads `results/coda_<model>.json` files from the
full-run script. For a different directory or filename, use
`--prediction MODEL=PATH` for each file to override.

Open `results/visualizations_test/index.html`. The default is the first 20
qualifying images in image ID order. Use `--image-id ID` for specific images,
`--focus recoveries` for images where another model recovered a YOLO miss, or
`--limit 0` to render every qualifying image. `--gt-scope all` includes common
annotations in the gallery's matching.

The `pilot/` directory contains archived development experiments. The scripts
and configuration files at the project root define the final pipeline.
