import argparse
from utils import set_seed
from data import generate_data_torch
from network import TwoLayerReLUTorch
import os
import wandb
import shutil
import torch
import numpy as np
import inspect

torch.set_grad_enabled(False)

def float_constant(value):
    if value == "e":
        return np.e
    return float(value)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--d", type=int, default=16)
    parser.add_argument("--label_scale", type=float, default=10)
    parser.add_argument("--gaussian_data", action="store_true", default=False)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--he_init", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=1e7)
    parser.add_argument("--no_valid_init_check", action="store_true", default=False)

    parser.add_argument("--aggregate_run_id", type=int, default=0)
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
    parser.add_argument("--save_only_weight_norm", action="store_true", default=False)
    parser.add_argument("--save_no_metrics", action="store_true", default=False)
    return parser.parse_args()

def run_job(data_seed, n, d, label_scale, gaussian_data, m, alpha, he_init, lr, num_epochs, no_valid_init_check, aggregate_run_id, invalid_end_early, precision, loss_tolerance, output_dir, wandb_dir, wandb_project, wandb_name, log_every_k_epochs, save_model_every_k_epochs, save_final_model_only, save_no_metrics):
    torch.set_grad_enabled(False)
    if precision == 32:
        precision_dtype = torch.float32
    else:
        precision_dtype = torch.float64

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    ########
    cur_output_dir = os.path.join(output_dir,f"alpha{alpha}_n{n}_m{m}")
    cur_wandb_name = wandb_name+f"_n{n}_m{m}"
    ########

    os.makedirs(cur_output_dir, exist_ok=True)
    set_seed(data_seed)
    x, y = generate_data_torch(n, d, label_scale, precision_dtype, device, gaussian_data)
    final_path = os.path.join(cur_output_dir, f"final_norm_n{n}_m{m}_run{aggregate_run_id}.npz")
    if not os.path.exists(final_path):
        # orth = x @ x.T
        # print(orth)
        set_seed(aggregate_run_id)
        model = TwoLayerReLUTorch(d, m, alpha, precision_dtype, device, he_init)
        if invalid_end_early and not model.are_params_valid(x, y):
            print("Invalid initialisation so run ended early")
            vector_norm = {
                'norms':1e10,
                'nnz_neurons': 1e10
            }
            np.savez(final_path, **vector_norm)
            return 1e10, 1e10, None
        else:
        
            if not no_valid_init_check:
                model.get_valid_initial_params(x, y)

            initial_activation_matrix = model.get_activation_matrix(x).T
            if not save_final_model_only:
                model.save_model(os.path.join(cur_output_dir, f"initial_run{aggregate_run_id}.npz"))

            if wandb_dir != "":
                os.makedirs(wandb_dir, exist_ok=True)    
                run = wandb.init(
                    project=wandb_project,
                    name=cur_wandb_name+f"_alpha{alpha}_n{n}_m{m}_run{aggregate_run_id}",
                    dir=wandb_dir, 
                    mode="online"
                )

            for cur_epoch in range(num_epochs):
                outs = model.forward(x)
                cur_loss = model.mse_loss(outs, y)
                model.backward(lr)
                if cur_epoch % log_every_k_epochs == 0:
                    cur_A = model.get_activation_matrix(x).T
                    check_on_active = torch.any(torch.logical_and(cur_A == 1,initial_activation_matrix == 0))
                    log_report = {"Loss": cur_loss, "Logged Loss": np.log10(cur_loss), "Unexpected activation": 1 if check_on_active else 0}
                    fitted_points = torch.where(abs(outs/y-1) < 0.95)[0]
                    log_report["Fraction Fitted"] = len(fitted_points) / y.shape[0]


                    wandb.log(log_report, step=cur_epoch)
                if cur_epoch % save_model_every_k_epochs == 0 and not save_final_model_only:
                    model.save_model(os.path.join(cur_output_dir, f"model_epoch_{cur_epoch}_run{aggregate_run_id}.npz"))
                
                if cur_loss < loss_tolerance:
                    print(f"Early stopping at epoch {cur_epoch} with loss {cur_loss}")
                    break

            # Final eval
            cur_A = model.get_activation_matrix(x).T
            check_on_active = torch.any(torch.logical_and(cur_A == 1,initial_activation_matrix == 0))
            log_report = {"Loss": cur_loss, "Logged Loss": np.log10(cur_loss), "Unexpected activation": 1 if check_on_active else 0}

            if not save_no_metrics:
                mvn = model.get_vector_norm_squared_beta()
                nnz = model.get_nnz_neurons()
                vector_norm = {
                    'norms': mvn,
                    'nnz_neurons': nnz
                }
                np.savez(final_path, **vector_norm)
            else:
                mvn, nnz = None, None
            # Final save
            model.save_model(os.path.join(cur_output_dir, f"model_final_n{n}_m{m}_run{aggregate_run_id}.npz"))

            print("We made it to the end")
            run.finish()
            full_dir = os.path.dirname(run.dir)
            shutil.rmtree(full_dir, ignore_errors=True)  # deletes local files
            print(f"Deleted local wandb at: {full_dir}")
            return mvn, nnz, final_path

def args_to_list(func, args_namespace):
    params = inspect.signature(func).parameters
    return [getattr(args_namespace, name) for name in params]

if __name__ == "__main__":
    # Args
    args = parse_args()
    print(f"Args={args}")
    arg_list = args_to_list(run_job, args)
    run_job(*arg_list)