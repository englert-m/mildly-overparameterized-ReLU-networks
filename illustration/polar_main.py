import argparse
from utils import set_seed, effective_rank
from data import generate_data
from network import TwoLayerReLU
import os
import wandb
import shutil
import numpy as np
from dynamics import predict_dynamics

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--use_qr_data", action="store_true", default=False)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--alpha_logged", type=float, default=-345.387763949) # this is ln(1e-150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=1e7)
    parser.add_argument("--no_valid_init_check", action="store_true", default=False)
    parser.add_argument("--incremental_init", action="store_true", default=False)
    parser.add_argument("--precision", type=int, default=64)
    parser.add_argument("--loss_tolerance", type=float, default=1e-20)

    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--wandb_dir", type=str, default="")
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--log_every_k_epochs", type=int, default=1000)
    parser.add_argument("--log_dynamics", action="store_true", default=True)
    parser.add_argument("--save_model_every_k_epochs", type=int, default=10000)
    return parser.parse_args()


# Args
args = parse_args()
print(f"Args={args}")
if args.output_dir != "":
    os.makedirs(args.output_dir, exist_ok=True)


if args.wandb_dir != "":
    os.makedirs(args.wandb_dir, exist_ok=True)    
    run = wandb.init(
        config=vars(args),
        project=args.wandb_project,
        name=args.wandb_name,
        dir=args.wandb_dir, 
        mode="online"
    )

if args.precision == 32:
    precision_dtype = np.float32
elif args.precision == 128:
    precision_dtype = np.float128
else:
    precision_dtype = np.float64

set_seed(args.seed)
x, y = generate_data(args.n, args.d, precision_dtype, args.use_qr_data)
# save data to wandb if using
if args.wandb_dir != "":
    run.config.update({"data_x": x, "data_y": y})

model = TwoLayerReLU(args.d, args.m, args.alpha_logged, precision_dtype, args.incremental_init, x, y)
if not args.no_valid_init_check:
    model.get_valid_initial_params(x, y)

initial_activation_matrix = model.get_activation_matrix(x).T
if args.log_dynamics:
    dynamics_brace = predict_dynamics(initial_activation_matrix, x, y)
    # reorder the neurons in the model according to the predicted fitting order
    new_order = dynamics_brace["fitting_order"] + [i for i in range(model.hidden_size) if i not in dynamics_brace["fitting_order"]]
    model.w = model.w[:, new_order]
    model.a = model.a[new_order]
    initial_activation_matrix = model.get_activation_matrix(x).T
    dynamics_brace = predict_dynamics(initial_activation_matrix, x, y)
    all_js = np.stack(dynamics_brace["j_values"])

if args.output_dir != "":
    model.save_model(os.path.join(args.output_dir, "initial.npz"))

weight_snapshot_epochs = []
w_snapshots = []
a_snapshots = []
weight_multiplier_logged_snapshots = []

stop = False
for cur_epoch in range(args.num_epochs):
    outs = model.forward(x)
    cur_loss = model.mse_loss(outs, y)
    model.backward(args.lr)

    if cur_loss < args.loss_tolerance:
        print(f"Early stopping at epoch {cur_epoch} with loss {cur_loss}")
        stop = True

    if args.wandb_dir != "" and (cur_epoch % args.log_every_k_epochs == 0 or stop):
        ljs = model.get_ljs() 
        cur_A = model.get_activation_matrix(x).T
        check_on_active = np.any(np.logical_and(cur_A == 1,initial_activation_matrix == 0))
        log_report = {"Loss": cur_loss, "Logged Loss": np.log(cur_loss), "Unexpected activation": 1 if check_on_active else 0}
        if args.precision <= 64:
            log_report["Effective Rank"] = effective_rank(model.w)
        for i in range(len(ljs)):
            log_report[f"Lj_{i}"] = ljs[i]

        if model.w.shape[1] < 10: # only log if not too many neurons
            neuron_norms_logged = model.get_neuron_norms_logged()
            for j, norm_logged in enumerate(neuron_norms_logged):
                log_report[f"Neuron_Norm_Log_{j}"] = norm_logged
        fitted_points = np.where(outs/y >= 0.5)[0]
        log_report["Fraction Fitted"] = len(fitted_points) / y.shape[0]
        
        for i in range(outs.shape[0]):
            log_report[f"Output_{i}"] = outs[i].item() / y[i].item()

        if model.w.shape[1] < 20:
            weight_snapshot_epochs.append(cur_epoch)
            w_snapshots.append(model.w.copy())
            a_snapshots.append(model.a.copy())
            weight_multiplier_logged_snapshots.append(model.weight_multiplier_logged.copy())

        wandb.log(log_report, step=cur_epoch)
    if args.output_dir != "" and (cur_epoch % args.save_model_every_k_epochs == 0 or stop):
        model.save_model(os.path.join(args.output_dir, f"model_epoch_{cur_epoch}.npz"))

    if stop:
        break
    

if args.wandb_dir != "":
    ljs = model.get_ljs() 
    cur_A = model.get_activation_matrix(x).T
    check_on_active = np.any(np.logical_and(cur_A == 1,initial_activation_matrix == 0))
    log_report = {"Loss": cur_loss, "Logged Loss": np.log(cur_loss), "Unexpected activation": 1 if check_on_active else 0}
    if args.precision <= 64:
        log_report["Effective Rank"] = effective_rank(model.w)
    for i in range(len(ljs)):
        log_report[f"Lj_{i}"] = ljs[i]

    wandb.log(log_report, step=cur_epoch)
if args.output_dir != "":
    model.save_model(os.path.join(args.output_dir, "model_final.npz"))

if len(weight_snapshot_epochs) > 0:
    history_save_dir = args.output_dir if args.output_dir != "" else (args.wandb_dir if args.wandb_dir != "" else ".")
    os.makedirs(history_save_dir, exist_ok=True)
    history_path = os.path.join(history_save_dir, "weight_history.npz")
    np.savez(
        history_path,
        epochs=np.asarray(weight_snapshot_epochs, dtype=np.int64),
        w=np.stack(w_snapshots, axis=0),
        a=np.stack(a_snapshots, axis=0),
        weight_multiplier_logged=np.stack(weight_multiplier_logged_snapshots, axis=0),
    )
    print(f"Saved in-memory weight history at: {history_path}")
    if args.wandb_dir != "":
        wandb.save(history_path)

if args.wandb_dir != "":
    run_identifier = run.path
    predicted_times = dynamics_brace["jump_times"]
    predicted_times = [-args.n*t * args.alpha_logged/args.lr for t in predicted_times]
    run.config.update({"predicted_times": predicted_times})
    run.config.update({
        "gradients": [
            [gradient.tolist() for gradient in stage_gradients]
            for stage_gradients in dynamics_brace["gradients"]
        ]
    })
    run.finish()
    
    full_dir = os.path.dirname(run.dir)
    shutil.rmtree(full_dir, ignore_errors=True)  # deletes local files
    print(f"Deleted local wandb at: {full_dir}")