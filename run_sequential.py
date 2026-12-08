import argparse
import torch
from run_job import run_job


torch.set_grad_enabled(False)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_name", type=str, default="")
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--label_scale", type=float, default=1)
    parser.add_argument("--gaussian_data", action="store_true", default=False)
    parser.add_argument("--he_init", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=1e7)
    parser.add_argument("--no_valid_init_check", action="store_true", default=False)
    parser.add_argument("--invalid_end_early", action="store_true", default=False)
    parser.add_argument("--precision", type=int, default=64) 
    parser.add_argument("--loss_tolerance", type=float, default=1e-20)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--wandb_dir", type=str, default="")
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--log_every_k_epochs", type=int, default=1000)
    parser.add_argument("--save_model_every_k_epochs", type=int, default=10000)
    parser.add_argument("--save_final_model_only", action="store_true", default=False)
    parser.add_argument("--save_no_metrics", action="store_true", default=False)
    return parser.parse_args()

# Args
args = parse_args()
print(f"Args={args}")

rows = []
with open(args.config_name) as f:
    next(f)  # skip header
    for line in f:
        parts = line.split()
        rows.append(parts)

for param_setup in rows:
    print(param_setup)
    run_job(args.data_seed, int(param_setup[1]), int(param_setup[2]), args.label_scale, args.gaussian_data, int(param_setup[5]), float(param_setup[4]), args.he_init, args.lr, args.num_epochs, args.no_valid_init_check, int(param_setup[3]), args.invalid_end_early, args.precision, args.loss_tolerance, args.output_dir, args.wandb_dir, args.wandb_project, args.wandb_name, args.log_every_k_epochs, args.save_model_every_k_epochs, args.save_final_model_only, args.save_no_metrics)