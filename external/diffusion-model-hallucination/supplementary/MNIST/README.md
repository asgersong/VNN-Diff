# MNIST Experiment

Command to run the experiment. Arguments are self-explanatory.

torchrun --nproc_per_node=4 train_mnist_ddpm_ddp.py --epochs 50 --sample_batch_size 200 -b 512 --filter_type "variance_x0" --start_timestep 200 --end_timestep 250 --num_timesteps 10 --exp_str "test" 
