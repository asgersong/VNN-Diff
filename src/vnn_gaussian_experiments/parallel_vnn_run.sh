#!/bin/bash
cd "$(dirname "$0")"

export WANDB_PROJECT_NAME="vnn_training"
export WANDB_ENTITY="asgersong-aarhus-university"
mkdir -p logs

# --- GPU 0: the two light 1D runs, one after the other ---
CUDA_VISIBLE_DEVICES=0 bash -c '
python train_vnn_toy.py \
    --dataset gaussian1d --modes 1 2 3 --size 20000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 --generations 1
python train_vnn_toy.py \
    --dataset gaussian1d --modes 1 2 4 5 --num_modes 4 --size 50000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 --generations 1
' > logs/gpu0_1d.log 2>&1 &

# --- GPU 1: gaussian25, no filtering ---
CUDA_VISIBLE_DEVICES=1 python train_vnn_toy.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 100_000 --batch-size 10000 --generations 5 \
    > logs/gpu1_g25_nofilter.log 2>&1 &

# --- GPU 2: gaussian25, variance filter ---
CUDA_VISIBLE_DEVICES=2 python train_vnn_toy_filter.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "variance" \
    > logs/gpu2_g25_variance.log 2>&1 &

# --- GPU 3: gaussian25, random filter ---
CUDA_VISIBLE_DEVICES=3 python train_vnn_toy_filter.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "random" \
    > logs/gpu3_g25_random.log 2>&1 &

wait
echo "All runs finished."