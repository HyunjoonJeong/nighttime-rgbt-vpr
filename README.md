# RGB–thermal visual place recognition with joint patch aggregation

This repository contains the code used for a nighttime visual place recognition (VPR) term project. The reference database contains **morning RGB images**. A query uses either RGB, thermal, or a registered RGB–thermal pair. The proposed method extracts 256 patch tokens from each 224×224 image with separate DINOv2 ViT-B/14 encoders, concatenates the RGB and thermal tokens into 512 tokens, and aggregates them with **one shared SALAD optimal transport head**. The 8192-dimensional descriptor excludes the CLS token.

The optimal transport aggregator and pretrained DINOv2/SALAD components build on [SALAD](https://github.com/serizba/salad). The contribution studied here is **where RGB and thermal information are combined** for RGB database retrieval: after independent global descriptors or before a joint patch assignment. The upstream GPL-3.0 license is retained in [`LICENSE`](LICENSE).

## Methods and paper experiments

All four runs use the same KAIST training location and SNU, Valley, Residential, and Urban evaluation locations. The split option `nighttime` selects the **evening** drive for STheReO (KAIST, SNU, Valley) and the **nighttime** drive for MS² (Residential, Urban). Thermal-only queries are still searched against an RGB database.

Run these commands from the repository root, inside the configured Python environment. Set `GPU` to your CUDA device number. Separate `NAME` values keep experiment folders distinct.

| Paper method | Query descriptor | Training command |
| --- | --- | --- |
| RGB only | RGB branch; no thermal query input | `GPU=0 KIND=rgb NAME=kaist_rgb_night_base bash scripts/train_ms2_latefusion.sh` |
| Thermal only | Thermal branch; RGB branch encodes the database | `GPU=0 KIND=ir NAME=kaist_ir_night_base bash scripts/train_ms2_latefusion.sh` |
| Global descriptor fusion | Independent RGB/thermal SALAD descriptors, L2-normalized sum | `GPU=0 KIND=rgbt NAME=kaist_rgbt_night_latefusion bash scripts/train_ms2_latefusion.sh` |
| Joint patch aggregation (proposed) | RGB/thermal patches assigned in one OT operation | `GPU=0 KIND=rgbt IRAUX=0 CLUSTER_MASS=1.0 NAME=kaist_rgbt_night_joint bash scripts/run_kaist.sh` |

The archived joint model had `cluster_mass=2.5` hard-coded for RGB–thermal queries. This repository exposes it as `CLUSTER_MASS` so the **mass 1.0** main configuration can be run explicitly; RGB database encoding always uses mass 1.0. Check the saved `args.json` of any older run before comparing its numbers. The optional `IRAUX` branch is available in the code but is not part of the four-method table.

For reference, the term project's recorded R@1 (%) values were:

| Query method | SNU (evening) | Valley (evening) | Residential (nighttime) | Urban (nighttime) | Four-place mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB only | 66.9 | 63.8 | 55.9 | 57.0 | 60.88 |
| Thermal only | 74.3 | 88.4 | 58.4 | 58.6 | 69.94 |
| Global descriptor fusion | 66.7 | 63.0 | 56.1 | 55.4 | 60.30 |
| Joint patch aggregation | 85.6 | 93.9 | 61.6 | 64.8 | 76.44 |

These are **recorded results**, not results reproduced in this source-only release. The original training checkpoints, dataset, and split `.mat` files are not included. Minor differences between the means and the averages of displayed one-decimal values come from rounding.

## Setup and data

```bash
conda env create -f environment.yml
conda activate nighttime-rgbt-vpr
```

The project uses CUDA by default. `torch.hub` loads the DINOv2 ViT-B/14 architecture when a model is instantiated; allow the corresponding download or populate your Torch Hub cache beforehand. Obtain the official DINOv2 SALAD checkpoint from the [original SALAD project](https://github.com/serizba/salad), and save it as `weights/dino_salad.ckpt`. Dataset images and pretrained weights are intentionally omitted from Git.

The loader expects split metadata files with `dbStruct` and keys such as `db_rgb`, `db_pose`, `q_rgb_evening`, `q_t_evening`, and `q_pose_evening` for STheReO, plus the corresponding `nighttime` keys for MS². These `.mat` files **are required and are not generated here**. Their expected locations are:

```text
Datasets/save_mat/train/KAIST/sthereo_train.mat
Datasets/save_mat/test/SNU/sthereo_test.mat
Datasets/save_mat/test/Valley/sthereo_test.mat
Datasets/save_mat/test/Residential/ms2_test.mat
Datasets/save_mat/test/Urban/ms2_test.mat
```

Point the loader at the datasets using the variables below if they are not at the defaults. The STheReO images are mapped from `/sthereo/` paths in the split files; the MS² images are mapped from `/sync_data/` paths. Their directory layout must match the path suffixes in those files.

```bash
export STHEREO_ROOT=/path/to/sthereo
export MS2_ROOT=/path/to/MS2dataset/sync_data
export DATASETS_FOLDER=/path/to/split-metadata-root
export PRETRAINED=/path/to/dino_salad.ckpt
```

`STheReO` data and the specific `.mat` split files must be obtained separately. `tools/alignment_30m/alignment_params.json` contains the fixed C0–T0 30 m plane plus ECC alignment used by the loader. First check data access without loading the model:

```bash
python run_ms2.py --mode check --input_modality rgbt \
  --train_seq KAIST --test_seq SNU Valley Residential Urban \
  --train_img_time nighttime --img_time nighttime \
  --datasets_folder "$DATASETS_FOLDER" --ms2_root "$MS2_ROOT"
```

## Shared training and evaluation settings

Both scripts train with triplet loss, learning rate `3e-6`, 4 trainable DINOv2 blocks per active backbone, batch size 4, up to 5,000 queries per epoch, 10 mined negatives per query, at most 50 epochs, patience 5, 224×224 input, and fixed alignment. A positive is within 10 m; candidates within 25 m are excluded as negatives. RGB database descriptors are recomputed with the **current model** for mining and evaluation.

Evaluation counts every query, including those with no database image within 10 m, as a miss. It logs R@1, R@5, R@10, and R@100 by place and drive. The code selects `best_model.pth` by the sum of the **four-place mean R@1 and mean R@5**, calculated on the same SNU, Valley, Residential, and Urban evaluation sets at every epoch. These results are therefore used for checkpoint selection, not an untouched final test set. Run outputs appear under `logs/<NAME>/<timestamp>/` with `args.json`, `run.log`, `last_model.pth`, `best_model.pth`, and TensorBoard events.

To evaluate a trained checkpoint separately, supply its original modality and the matching mass if it is a joint RGB–thermal model:

```bash
CUDA_VISIBLE_DEVICES=0 python run_ms2.py --mode eval --input_modality rgbt \
  --cluster_mass 1.0 --resume /path/to/best_model.pth \
  --test_seq SNU Valley Residential Urban --img_time nighttime \
  --save_dir eval_joint

CUDA_VISIBLE_DEVICES=0 python run_ms2_latefusion.py --mode eval --input_modality ir \
  --resume /path/to/best_model.pth \
  --test_seq SNU Valley Residential Urban --img_time nighttime \
  --save_dir eval_ir
```

Include `--datasets_folder` and `--ms2_root` if not using the defaults. Set `STHEREO_ROOT` for the STheReO images. The old checkpoints may not contain a `cluster_mass` config; in that case, pass the value used when they were trained.

## Source file guide

| File | Purpose |
| --- | --- |
| `run_ms2.py`, `ms2_options.py` | Joint model entry point and command-line/config validation. |
| `ms2_model.py` | Independent RGB/thermal DINOv2 encoders, shared patch SALAD head, optional thermal auxiliary descriptor. |
| `ms2_train.py`, `ms2_eval.py` | Joint model mining, triplet training, database encoding, Recall evaluation, checkpointing. |
| `run_ms2_latefusion.py`, `ms2_late_options.py` | Independent-descriptor model entry point and options. |
| `ms2_late_model.py` | RGB and thermal SALAD branches with separate aggregation heads; `rgbt` sums their normalized descriptors. |
| `ms2_late_train.py`, `ms2_late_eval.py` | Training and evaluation for RGB-only, thermal-only, and global fusion modes. |
| `datasets_dual.py` | Reads split `.mat` files and images, generates aligned RGB–thermal pairs, geographic positives/negatives. |
| `image_alignment.py`, `tools/alignment_30m/` | Fixed calibration/ECC transform and its parameters; standalone alignment utility. |
| `models/backbones/dinov2.py` | DINOv2 backbone wrapper with the last transformer blocks trainable. |
| `models/aggregators/salad.py` | SALAD score/feature projections, dustbin, Sinkhorn matching. |
| `scripts/run_kaist.sh` | Configured joint aggregation training for KAIST. |
| `scripts/train_ms2_latefusion.sh` | Configured RGB/thermal/late-fusion training for KAIST. |
| `tests/test_ms2_latefusion.py` | Existing routing, checkpoint, and gradient tests for the independent-descriptor branches. |
| `environment.yml`, `LICENSE` | Environment specification and retained upstream license. |

## Attribution

This work adapts the [DINOv2 SALAD implementation](https://github.com/serizba/salad) by Sergio Izquierdo and Javier Civera. The optimal transport module also retains the source attribution to OpenGlue in `models/aggregators/salad.py`. Dataset ownership and licensing remain with their respective authors; no images are distributed here.
