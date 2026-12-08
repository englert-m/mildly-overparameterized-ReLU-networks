# Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning and Implicit Bias

Scripts for data generation for Figures 1, 3, and 4 are in the `illustration` folder. For example run:

```bash
uv run illustration/polar_main.py --seed=5 --n=64 --d=64 --m=6 --alpha_logged=-500 --lr=0.01 --num_epochs=10000000 --wandb_dir=wandb_files --wandb_project=saddle_to_saddle --wandb_name=n64_m6_alpha-500 --log_every_k_epochs=2000 --save_model_every_k_epochs=2000
```

Data is logged to wandb and can be visualized or downloaded from there.

For the remaining figures, scripts are in the root folder.

Start by creating the config files using `write_config.py`.

```bash
uv run write_config.py
```

## Example commands to run experiments

```bash
uv run run_sequential.py --config="config/config_n_on_squaredNorm.txt" --data_seed=5 --label_scale=1 --lr=0.5 --num_epochs=1000000 --no_valid_init_check --precision=32 --loss_tolerance=1e-10 --output_dir="output/n_on_squaredNorm" --wandb_dir="wandb_files" --wandb_project="saddle_to_saddle" --wandb_name="n_on_squaredNorm" --log_every_k_epochs=10000 --save_final_model_only --save_no_metrics

uv run run_sequential.py --config="config/config_n32_d32.txt" --data_seed=5 --label_scale=1 --lr=1 --num_epochs=1000000 --no_valid_init_check --precision=64 --loss_tolerance=1e-10 --output_dir="output/a-30_n32_d32" --wandb_dir="wandb_files" --wandb_project="saddle_to_saddle" --wandb_name="a-30_n32_d32" --log_every_k_epochs=10000 --save_final_model_only --save_no_metrics

uv run run_sequential.py --config="config/config_n32_d32.txt" --data_seed=5 --label_scale=1 --he_init --lr=0.001 --num_epochs=1000000 --no_valid_init_check --precision=64 --loss_tolerance=1e-10 --output_dir="output/he_n32_d32" --wandb_dir="wandb_files" --wandb_project="saddle_to_saddle" --wandb_name="he_n32_d32" --log_every_k_epochs=10000 --save_final_model_only --save_no_metrics
```

## Example commands for plotting experiment data

```bash
uv run generate_sqaured_norm_plots.py --data_seed=5 --n_dir="output/n_on_squaredNorm" --m_dir="output/a-30_n32_d32" --he_dir="output/he_n32_d32"
```

This will generate two LaTeX files that when compiled produce plots as in Figures 5 and 6.