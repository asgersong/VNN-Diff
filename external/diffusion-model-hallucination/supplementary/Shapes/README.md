# Shapes

To run 5 generations of recursive training.
`python -m torch.distributed.launch --nproc_per_node=4 --master_port 8378 main.py --arch UNet --dataset simple-shapes --data-dir simple-datasets/simple-shapes-new2 --epochs 100 --batch-size 128 --diffusion-steps 1000 --sampling-steps 250 --num-sampled-images 5000 --seed 1234 --exp_str test --log_results -G 5 --filter_type "random" --start_timestep 700 --end_timestep 850 --num_timesteps 15`

TO generate the dataset:

`python gen_simple_shapes_new.py`