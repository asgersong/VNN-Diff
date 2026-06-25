#!/bin/bash
cd "$(dirname "$0")"

# =============================================================================
# VNN-DDPM with empirical (Monte-Carlo) variance objective.
# Mirrors parallel_vnn_run.sh but uses --loss-type vnn_mc (see
# vnn_ddpm_implementation_plan.md). Same epochs/timesteps/generations/etc. as the
# baseline VNN runs, so results are directly comparable.
#
# vnn_mc requires --model-mean-type mean (the network predicts x_{t-1} directly).
# --mc-logvar-coef defaults to 0.0 -> the log(var) calibration term is OMITTED.
# Sampling does --mc-samples (K) forward passes per reverse step, so generation
# is ~Kx slower than the baseline; budget accordingly.
# =============================================================================

export WANDB_PROJECT_NAME="vnn_mc_training"
export WANDB_ENTITY="asgersong-aarhus-university"
mkdir -p logs_vnn_mc

# Shared vnn_mc flags
MC_FLAGS="--loss-type vnn_mc --model-mean-type mean --mc-samples 8 --mc-sampling stochastic --mc-var-floor 1e-6"

# --- GPU 0: the two light 1D runs, one after the other ---
CUDA_VISIBLE_DEVICES=0 bash -c '
python train_vnn_toy.py \
    --dataset gaussian1d --modes 1 2 3 --size 20000 \
    --wandb_project_name "'"$WANDB_PROJECT_NAME"'" --wandb_entity "'"$WANDB_ENTITY"'" \
    --epochs 10000 --exp_str vnn_mc --eval-intv 5000 --log_results --timesteps 1000 --generations 1 \
    '"$MC_FLAGS"'
python train_vnn_toy.py \
    --dataset gaussian1d --modes 1 2 4 5 --num_modes 4 --size 50000 \
    --wandb_project_name "'"$WANDB_PROJECT_NAME"'" --wandb_entity "'"$WANDB_ENTITY"'" \
    --epochs 10000 --exp_str vnn_mc --eval-intv 5000 --log_results --timesteps 1000 --generations 1 \
    '"$MC_FLAGS"'
' > logs_vnn_mc/gpu0_1d.log 2>&1 &

# --- GPU 1: gaussian25, no filtering ---
CUDA_VISIBLE_DEVICES=1 python train_vnn_toy.py \
    --dataset gaussian25 --size 100_000 \
    --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
    --epochs 10000 --exp_str vnn_mc --eval-intv 5000 --log_results --timesteps 1000 \
    --num_sample_images 100_000 --batch-size 10000 --generations 5 \
    $MC_FLAGS \
    > logs_vnn_mc/gpu1_g25_nofilter.log 2>&1 &

# --- GPU 2/3: variance / random filter runs ---
# NOT ENABLED: train_vnn_toy_filter.py does not yet support --loss-type vnn_mc
# (its --loss-type choices are only kl|mse, it doesn't forward the mc_* kwargs,
# and its filtering uses the Aithal pred-x0 trajectory variance via the standard
# fixed-variance sampler rather than the VNN's MC variance). Enabling these is a
# pending design decision -- see vnn_ddpm_implementation_plan.md.
#
# CUDA_VISIBLE_DEVICES=2 python train_vnn_toy_filter.py \
#     --dataset gaussian25 --size 100_000 \
#     --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
#     --epochs 10000 --exp_str vnn_mc --eval-intv 5000 --log_results --timesteps 1000 \
#     --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "variance" \
#     $MC_FLAGS \
#     > logs_vnn_mc/gpu2_g25_variance.log 2>&1 &
#
# CUDA_VISIBLE_DEVICES=3 python train_vnn_toy_filter.py \
#     --dataset gaussian25 --size 100_000 \
#     --wandb_project_name "$WANDB_PROJECT_NAME" --wandb_entity "$WANDB_ENTITY" \
#     --epochs 10000 --exp_str vnn_mc --eval-intv 5000 --log_results --timesteps 1000 \
#     --num_sample_images 500_000 --batch-size 10000 --generations 5 --filter_type "random" \
#     $MC_FLAGS \
#     > logs_vnn_mc/gpu3_g25_random.log 2>&1 &

wait
echo "All vnn_mc runs finished."
