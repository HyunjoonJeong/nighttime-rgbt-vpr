#!/usr/bin/env bash
# Independent SALAD descriptors; RGB+thermal mode sums normalized descriptors.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

K=${KIND:-${1:-rgbt}}
T=${TIME:-nighttime}
G=${GPU:-${GPU_ID:-0}}
NAME=${NAME:-kaist_latefusion_${K}_${T}}

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$G" \
python run_ms2_latefusion.py \
    --mode train \
    --input_modality "$K" \
    --pretrained "${PRETRAINED:-weights/dino_salad.ckpt}" \
    --datasets_folder "${DATASETS_FOLDER:-Datasets}" \
    --ms2_root "${MS2_ROOT:-Datasets/sync_data}" \
    --train_seq KAIST \
    --test_seq SNU Valley Residential Urban \
    --train_img_time "$T" \
    --img_time nighttime \
    --alignment 1 \
    --resize 224 224 \
    --num_trainable_blocks 4 \
    --loss triplet \
    --lr 3e-6 \
    --train_batch_size 4 \
    --infer_batch_size 16 \
    --queries_per_epoch 5000 \
    --epochs_num 50 \
    --patience 5 \
    --negs_num_per_query 10 \
    --save_dir "$NAME" \
    "${@:2}"
