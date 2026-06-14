#!/bin/bash
cd "$(dirname "$0")"

export WANDB_PROJECT_NAME="Aithal_baseline"
export WANDB_ENTITY="asgersong-aarhus-university"
mkdir -p logs_baseline

# --- GPU 1: 1D 3-mode, then 2D no-filter ---
CUDA_VISIBLE_DEVICES=1 bash -c '
python train_toy.py \
    --dataset gaussian1d --modes 1 2 3 --size 20000 \
    --wandb_project_name $WANDB_PROJECT_NAME --wandb_entity $WANDB_ENTITY \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 --generations 1
python train_toy.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name $WANDB_PROJECT_NAME --wandb_entity $WANDB_ENTITY \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 100_000 --batch-size 10000 --generations 5
' > logs_baseline/gpu1.log 2>&1 &

# --- GPU 2: 1D 4-mode, then 2D random filter ---
CUDA_VISIBLE_DEVICES=2 bash -c '
python train_toy.py \
    --dataset gaussian1d --modes 1 2 4 5 --num_modes 4 --size 50000 \
    --wandb_project_name $WANDB_PROJECT_NAME --wandb_entity $WANDB_ENTITY \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 --generations 1
python train_toy_filter.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name $WANDB_PROJECT_NAME --wandb_entity $WANDB_ENTITY \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "random"
' > logs_baseline/gpu2.log 2>&1 &

# --- GPU 3: 2D variance filter ---
CUDA_VISIBLE_DEVICES=3 python train_toy_filter.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name $WANDB_PROJECT_NAME --wandb_entity $WANDB_ENTITY \
    --epochs 10000 --exp_str code_release --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "variance" \
    > logs_baseline/gpu3.log 2>&1 &

wait
echo "All baseline runs finished."