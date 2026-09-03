import numpy as np
import os
import torch
from ddpm_torch.toy import *
from ddpm_torch.utils import seed_all, infer_range
from torch.optim import Adam, lr_scheduler
from matplotlib import pyplot as plt
from argparse import ArgumentParser
import wandb

def parse_arguments():

    parser = ArgumentParser()

    parser.add_argument("--dataset", choices=["gaussian1d", "gaussian8", "gaussian25", "swissroll", 
                                               "gaussian25_rotated"], default="gaussian25")
    parser.add_argument("--size", default=100000, type=int)
    parser.add_argument("--root", default="~/datasets", type=str, help="root directory of datasets")
    parser.add_argument("--epochs", default=300, type=int, help="total number of training epochs")
    parser.add_argument("--lr", default=0.001, type=float, help="learning rate")
    parser.add_argument("--beta1", default=0.9, type=float, help="beta_1 in Adam")
    parser.add_argument("--beta2", default=0.999, type=float, help="beta_2 in Adam")
    parser.add_argument("--lr-warmup", default=0, type=int, help="number of warming-up epochs")
    parser.add_argument("--batch-size", default=10000, type=int)
    parser.add_argument("--timesteps", default=1000, type=int, help="number of diffusion steps")

    parser.add_argument("--beta-schedule", choices=["quad", "linear", "warmup10", "warmup50", "jsd"], default="linear") 
    parser.add_argument("--beta-start", default=0.001, type=float)
    parser.add_argument("--beta-end", default=0.2, type=float)
    parser.add_argument("--model-mean-type", choices=["mean", "x_0", "eps"], default="eps", type=str)
    parser.add_argument("--model-var-type", choices=["learned", "fixed-small", "fixed-large"], default="fixed-large", type=str)  # noqa
    parser.add_argument("--loss-type", choices=["kl", "mse", "vnn_ddpm", "vnn_hybrid"], default="mse", type=str)
    parser.add_argument("--mc-samples", default=16, type=int, help="stochastic passes per vnn_ddpm loss evaluation")
    parser.add_argument("--mc-samples-eval", default=16, type=int, help="stochastic passes per reverse step at sampling time (vnn_ddpm)")
    parser.add_argument("--vlb-weight", default=None, type=float, help="weight on the per-t bits-per-dim VLB term in vnn_hybrid; default timesteps/1000 (= 1 at T=1000, the paper's lambda=0.001 on the full sum)")
    parser.add_argument("--vnn-floor", default=1e-6, type=float, help="constant variance floor for vnn_ddpm; must stay below min_t posterior variance")
    parser.add_argument("--vnn-sample-mode", choices=["det-mean", "k-mean", "single", "epistemic"], default="det-mean", help="vnn reverse step: noise-free-pass mean + learned noise (det-mean; what vnn_hybrid trains), K-pass mean + learned noise (k-mean; what vnn_ddpm trains), one pass + learned noise, or one pass with no added noise")
    parser.add_argument("--vnn-sample-split", action="store_true", help="use disjoint halves of the K passes for the mean and variance estimates in the vnn_ddpm loss")
    parser.add_argument("--init-from", default="", type=str, help="checkpoint path; load model weights (only) before training")
    parser.add_argument("--freeze-means", action="store_true", help="train only the stds-Linears of VariationalLinear layers; all other weights frozen")
    parser.add_argument("--vnn-sigma-layers", choices=["all", "last"], default="all", help="which layers carry weight noise; 'last' disables stds everywhere except the output layer (deterministic trunk)")
    parser.add_argument("--vnn-sigma-init", default=1.0, type=float, help="scale factor on stds-Linear weights at init; small values (e.g. 0.01) start the network near-deterministic while keeping every layer variational")
    parser.add_argument("--vnn-mean-weight", choices=["schedule", "model"], default="schedule", help="weighting of the KL mean term: 1/beta_tilde (schedule; matches the kl baseline, no transient amplification) or 1/(floor+mc_var) (model; legacy exact-KL value)")
    parser.add_argument("--image-dir", default="./images/train", type=str)
    parser.add_argument("--exp_str", default="0", type=str)
    parser.add_argument("--chkpt-dir", default="./chkpts", type=str)
    parser.add_argument("--chkpt-intv", default=100, type=int, help="frequency of saving a checkpoint")
    parser.add_argument("--eval-intv", default=10, type=int)
    parser.add_argument("--seed", default=1234, type=int, help="random seed")
    parser.add_argument("--resume", action="store_true", help="to resume training from a checkpoint")
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--mid-features", default=128, type=int)
    parser.add_argument("--num-temporal-layers", default=3, type=int)

    parser.add_argument('--num_modes', type=int, help='Number of Modes (for 1D only)', default=3)
    parser.add_argument('--modes', type=int, nargs='+', help='Means of the Gaussians (for 1D only)', default=[1, 2, 3])
 
    parser.add_argument("--generations", default=1, type=int)
    parser.add_argument("--num_sample_images", default=10_000_000, type=int)
 
    parser.add_argument("--wandb_project_name", default="synthetic", type=str)
    parser.add_argument("--wandb_entity", default="cmu-research", type=str)
    parser.add_argument("--log_results", action="store_true", help="log results to wandb")

    args = parser.parse_args()
    return args

def vnn_tag(args):
    # run-name tag for the vnn arms, e.g. vnnK16mws / vnnhybK16w0.5
    if args.loss_type not in ("vnn_ddpm", "vnn_hybrid"):
        return []
    tag = ("vnnhyb" if args.loss_type == "vnn_hybrid" else "vnn") + f"K{args.mc_samples}"
    if args.vnn_sigma_layers == "last":
        tag += "L"
    if args.vnn_sigma_init != 1.0:
        tag += f"si{args.vnn_sigma_init:g}"
    if args.loss_type == "vnn_ddpm" and args.vnn_mean_weight == "schedule":
        tag += "mws"
    if args.loss_type == "vnn_hybrid" and args.vlb_weight is not None:
        tag += f"w{args.vlb_weight:g}"
    return [tag]

def main():

    args = parse_arguments()
    assert args.num_modes == len(args.modes) # Number of modes should be equal to the number of means.

    if "1d" in args.dataset:
        dataset_name = args.dataset + f"_{args.num_modes}_" + "".join([str(mode) for mode in args.modes])
    else:
        dataset_name = args.dataset
    args.store_name = "_".join([
        dataset_name, str(args.size), "g",str(args.generations),"e",str(args.epochs), f"t{args.timesteps}", f"m{args.mid_features}",
        f"nl{args.num_temporal_layers}", f"b{args.beta_schedule}",
    ] + vnn_tag(args) + [
        f"seed{args.seed}", args.exp_str
    ])
    # set seed
    seed_all(args.seed)
    print(args)

    if args.log_results:
        wandb.init(project=args.wandb_project_name,
                                   entity=args.wandb_entity, name=args.store_name)
        wandb.config.update(args)
        wandb.run.log_code(".")


    # prepare toy data
    in_features = 1 if "1d" in args.dataset else 2
    dataset = args.dataset
    data_size = args.size
    root = os.path.expanduser(args.root)
    batch_size = args.batch_size
    num_batches = data_size // batch_size
    chkpt_dir = args.chkpt_dir + f"/{args.store_name}"
    if not os.path.exists(chkpt_dir):
        os.makedirs(chkpt_dir)

    for gen in range(args.generations): 
        if args.log_results:
            wandb.log({'gen':gen})
        print("Generation: ", gen)
        if gen==0:
            trainloader = DataStreamer(dataset, batch_size=batch_size, num_batches=num_batches, modes=args.modes)
            print("Max and Min of dataset: ", np.max(trainloader.dataset.data), np.min(trainloader.dataset.data))
            np.save(f"{chkpt_dir}/real_dataset.npy", trainloader.dataset.data)
        else:
            dataset_gen = np.load(f"{args.chkpt_dir}/{args.store_name}/gen_dataset_{gen-1}.npy")
            print("Dataset Gen: ", dataset_gen.shape)
            trainloader = DataStreamer(dataset_gen, batch_size=batch_size, num_batches=num_batches, modes=args.modes)

        # training parameters
        device = torch.device(args.device)
        epochs = args.epochs

        # diffusion parameters
        beta_schedule = args.beta_schedule
        beta_start, beta_end = args.beta_start, args.beta_end
        timesteps = args.timesteps
        betas = get_beta_schedule(
            beta_schedule, beta_start=beta_start, beta_end=beta_end, timesteps=timesteps)
        model_mean_type = args.model_mean_type
        model_var_type = args.model_var_type
        loss_type = args.loss_type
        diffusion = GaussianDiffusion(
            betas=betas, model_mean_type=model_mean_type, model_var_type=model_var_type, loss_type=loss_type,
            mc_samples=args.mc_samples, mc_samples_eval=args.mc_samples_eval, vnn_floor=args.vnn_floor,
            vnn_sample_mode=args.vnn_sample_mode, vnn_sample_split=args.vnn_sample_split,
            vnn_mean_weight=args.vnn_mean_weight, vlb_weight=args.vlb_weight)

        # model parameters
        out_features = 2 * in_features if model_var_type == "learned" else in_features
        mid_features = args.mid_features
        model = Decoder(in_features, mid_features, args.num_temporal_layers)
        model.to(device)

        if args.init_from:
            init_path = os.path.expanduser(args.init_from)
            try:
                init_chkpt = torch.load(init_path, map_location=device)
            except Exception:
                init_chkpt = torch.load(init_path, map_location=device, weights_only=False)
            model.load_state_dict(init_chkpt["model"] if "model" in init_chkpt else init_chkpt)
            print(f"Initialized model weights from {init_path}")
        if args.freeze_means:
            for p in model.parameters():
                p.requires_grad_(False)
            unfrozen = 0
            for m in model.modules():
                if type(m).__name__ == "VariationalLinear" and m.stds is not None:
                    for p in m.stds.parameters():
                        p.requires_grad_(True)
                        unfrozen += p.numel()
            total = sum(p.numel() for p in model.parameters())
            print(f"freeze-means: training {unfrozen}/{total} parameters (stds-Linears only)")
        if args.vnn_sigma_layers == "last":
            disabled = 0
            for layer_name, m in model.named_modules():
                if type(m).__name__ == "VariationalLinear" and layer_name != "out_fc":
                    m.stds = None  # forward() then adds zero noise for this layer
                    disabled += 1
            print(f"vnn-sigma-layers=last: stds disabled on {disabled} layers; out_fc carries the noise")
        if args.vnn_sigma_init != 1.0:
            scaled = 0
            with torch.no_grad():
                for m in model.modules():
                    if type(m).__name__ == "VariationalLinear" and m.stds is not None:
                        for p in m.stds.parameters():
                            p.mul_(args.vnn_sigma_init)
                        scaled += 1
            print(f"vnn-sigma-init: scaled stds weights of {scaled} layers by {args.vnn_sigma_init:g}")

        # track mu/sigma activations per variational layer
        model.vnn_stats = {}

        def _make_hook(layer_name, kind):
            def hook(_module, _inp, out):
                model.vnn_stats[f"{kind}/{layer_name}"] = out.abs().mean().item()
            return hook

        for layer_name, m in model.named_modules():
            if type(m).__name__ == "VariationalLinear":
                m.means.register_forward_hook(_make_hook(layer_name, "mu"))
                if m.stds is not None:
                    m.stds.register_forward_hook(_make_hook(layer_name, "sigma"))

        # training parameters
        lr = args.lr
        beta1, beta2 = args.beta1, args.beta2
        optimizer = Adam(model.parameters(), lr=lr, betas=(beta1, beta2))

        # checkpoint path
        chkpt_dir = args.chkpt_dir + f"/{args.store_name}"
        if not os.path.exists(chkpt_dir):
            os.makedirs(chkpt_dir)
        chkpt_path = os.path.join(chkpt_dir, f"ddpm_{dataset}_gen_{gen}.pt")

        # set up image directory
        image_dir = os.path.join(args.image_dir, f"{dataset}", args.store_name)
        if not os.path.exists(image_dir):
            os.makedirs(image_dir)

        # scheduler
        warmup = args.lr_warmup
        scheduler = lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda t: min((t + 1) / warmup, 1.0)) if warmup > 0 else None

        # load trainer
        grad_norm = 0  # gradient global clipping is disabled
        eval_intv = args.eval_intv
        chkpt_intv = args.chkpt_intv
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            diffusion=diffusion,
            epochs=epochs,
            trainloader=trainloader,
            scheduler=scheduler,
            grad_norm=grad_norm,
            device=device,
            eval_intv=eval_intv,
            chkpt_intv=chkpt_intv, gen=gen,args=args
        )

        print("Len of trainloader: ", len(trainloader))
        print("Data size: ", data_size)
        plt.figure(figsize=(6, 6))
        dataloader_dataset = trainloader.dataset
        if in_features==1:
            # Visualize histogram in case of 1D input.
            # Set log scale
            plt.yscale("log")
            plt.hist(dataloader_dataset.data, bins=100, alpha=0.7, edgecolor='black')
        else:
            plt.scatter(*np.hsplit(dataloader_dataset.data, 2), s=0.5, alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"{image_dir}/gen_{gen}.jpg")
        plt.close()


        # max_eval_count = min(data_size, 30000)
        max_eval_count = max(args.num_sample_images, data_size)#min(data_size, data_size)
        print("Max eval count: ", max_eval_count)
        # eval_batch_size = min(max_eval_count, 30000)
        eval_batch_size = min(max_eval_count, 1_000_000)
        print("Eval batch size: ", eval_batch_size)
        xlim, ylim = infer_range(trainloader.dataset)
        value_range = (xlim, ylim)
        true_data = iter(trainloader)
        if in_features==1:
            evaluator = Evaluator1D(
                true_data=np.concatenate([
                    next(true_data) for _ in range(min(max_eval_count // eval_batch_size, args.size//args.batch_size))
                ]), eval_batch_size=eval_batch_size, max_eval_count=max_eval_count, value_range=value_range)
        else:
            evaluator = Evaluator(
                true_data=np.concatenate([
                    next(true_data) for _ in range(max_eval_count // eval_batch_size)
                ]), eval_batch_size=eval_batch_size, max_eval_count=max_eval_count, value_range=value_range)
        if args.resume:
            try:
                trainer.load_checkpoint(chkpt_path)
            except FileNotFoundError:
                print("Checkpoint file does not exist!")
                print("Starting from scratch...")

        gen_dataset = trainer.train(evaluator, chkpt_path=chkpt_path, image_dir=image_dir, xlim=xlim, ylim=ylim)
        np.save(f"{chkpt_dir}/gen_dataset_{gen}.npy", gen_dataset)
        print(gen_dataset.shape)
        if "1d" in args.dataset:
            # Set log scale
            plt.yscale("log")
            plt.hist(gen_dataset, bins=100, alpha=0.7, edgecolor='black')
        else:
            plt.scatter(*np.hsplit(gen_dataset, 2), s=0.5, alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"{chkpt_dir}/generated_{gen}.jpg")
        plt.close()

        if args.log_results:
            wandb.log({f"Gen": wandb.Image(f"{chkpt_dir}/generated_{gen}.jpg", caption=f"Gen {gen + 1}")})

if __name__ == "__main__":
    main()