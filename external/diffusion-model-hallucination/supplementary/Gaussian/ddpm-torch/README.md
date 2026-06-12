# Gaussian Experiments

Example command to run mixture of 3 Gaussians

`python train_toy.py --dataset gaussian3_1d --device cuda:0 --epochs 10000 --exp_str test --eval-intv 5000 --log_results --timesteps 1000 --generations 2 --size 50000 --distance 2 --distance2 2 --batch-size 10000 --seed 123`
