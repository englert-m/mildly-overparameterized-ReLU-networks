import os
import numpy as np
from utils import set_seed, generate_agg_ids


def n_on_squaredNorm_write_config(ns, n_agg_runs, config_txt_name, inside_log=1e-3):
    row_fmt = "{:<30}{:<30}{:<30}{:<30}{:<30}{}\n"
    with open(config_txt_name, "w", encoding="utf-8") as f:
        f.write(row_fmt.format("ArrayTaskID", "n", "d", "AggregateRunID", "Alpha", "m"))
        set_seed(30)
        agg_seeds = generate_agg_ids(n_agg_runs)
        array_id = 1
        for n in sorted(ns, reverse=True):
            m = int(np.ceil((np.log(n)+np.log(10000))/(np.log(4)-np.log(3))))
            alpha_logged = np.log(inside_log)-np.log(m)/2
            alpha = np.e**alpha_logged
            for agg_num in agg_seeds:
                f.write(row_fmt.format(array_id, n, n, agg_num, alpha, m))
                array_id += 1

def write_config(ms, n, d, n_agg_runs, config_txt_name, log_inside=1e-30):
    row_fmt = "{:<30}{:<30}{:<30}{:<30}{:<30}{}\n"
    with open(config_txt_name, "w", encoding="utf-8") as f:
        f.write(row_fmt.format("ArrayTaskID", "n", "d", "AggregateRunID", "Alpha", "m"))
        set_seed(30)
        agg_seeds = generate_agg_ids(n_agg_runs)
        array_id = 1
        for m in sorted(ms, reverse=True):
            alpha_logged = np.log(log_inside)-np.log(m)/2
            alpha = np.exp(alpha_logged)
            for agg_num in agg_seeds:
                f.write(row_fmt.format(array_id, n, d, agg_num, alpha, m))
                array_id += 1

if not os.path.exists("config"):
    os.makedirs("config")

n = 32
d = 32
ms = np.unique(np.round(np.geomspace(int(np.ceil((np.log(d)+np.log(10000))/(np.log(4)-np.log(3)))), min(100000, 2**d), num=20)).astype(int)) 
write_config(ms, n, d, 3, "config/config_n32_d32.txt", 1e-30) 

ns = np.unique(np.round(np.geomspace(2, 100000, num=20)).astype(int))
ns = ns[ns > 30]
n_on_squaredNorm_write_config(ns, 3, "config/config_n_on_squaredNorm.txt", 1e-30)