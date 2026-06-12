import os

path_fstr = "chkpts/gaussian2_1d_{}_g_2_e_10000_t1000_m128_nl3_blinear_seed{}_1.0_e10000_{}k_samples_12_10m"
n_samples = [25000]
seeds = [123, 42, 1234]

for n_sample in n_samples:
    for s in seeds:
        path = path_fstr.format(n_sample, s, n_sample // 1000)
        os.system(f"python sample_toy.py --dataset gaussian2_1d --chkpt-dir {path} --log_results --seed {s} --timesteps 1000")

# python sample_save.py --dataset gaussian3_1d --chkpt-dir chkpts/gaussian3_1d_50000_g_2_e_10000_t1000_m128_nl3_blinear_seed123_1.0_e10000_50k_samples_123_10m --seed 123 --timesteps 1000