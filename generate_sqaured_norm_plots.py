import argparse
import glob
import os
import re
import numpy as np
import torch
from data import generate_labels_torch, optimal_norm_squared
from utils import set_seed

HEADER = [
    r"\documentclass[tikz,border=2pt]{standalone}",
    r"\usepackage{pgfplots}",
    r"\pgfplotsset{compat=1.18}",
    r"\usepgfplotslibrary{fillbetween}",
    r"\begin{document}",
    r"\begin{tikzpicture}",
    r"\begin{axis}[width=12cm, height=7.2cm, xmode=log, ymode=log,",
    r"  xminorticks=false, yminorticks=false, ylabel={Squared norm}, grid=major,",
]
FOOTER = [r"\end{axis}", r"\end{tikzpicture}", r"\end{document}", ""]

AVG, MIN, MAX, OPT = 1, 2, 3, 4  # row = [x, avg, min, max, opt]


def read_rows(root, key, data_seed, label_scale):
    rows = []
    for folder in glob.glob(os.path.join(root, "alpha*_n*_m*")):
        n, m = map(int, re.search(r"_n(\d+)_m(\d+)$", folder).groups())
        sq = []
        for path in glob.glob(os.path.join(folder, "model_final_*.npz")):
            d = np.load(path)
            sq.append((d["a"] ** 2).sum() + (d["w"] ** 2).sum())
        if not sq:
            continue
        set_seed(data_seed)  # same labels as in run_job.py
        y = generate_labels_torch(n, label_scale, torch.float64, torch.device("cpu"))
        opt = optimal_norm_squared(y).item()
        rows.append([n if key == "n" else m, np.mean(sq), min(sq), max(sq), opt])
    return sorted(rows)


def coords(rows, col):
    return " ".join(f"({r[0]},{r[col]:.16g})" for r in rows)


def n_plot(rows):
    return "\n".join(HEADER + [
        r"  xlabel={$n$}, legend pos=north west]",
        r"\addplot[blue, thick, mark=*] coordinates {" + coords(rows, AVG) + "};",
        r"\addlegendentry{achieved squared norm of parameters}",
        r"\addplot[red!80!black, thick, mark=*] coordinates {" + coords(rows, OPT) + "};",
        r"\addlegendentry{optimal squared norm of parameters}",
        r"\addplot[name path=lo, draw=none] coordinates {" + coords(rows, MIN) + "};",
        r"\addplot[name path=hi, draw=none] coordinates {" + coords(rows, MAX) + "};",
        r"\addplot[blue!18] fill between[of=hi and lo];",
    ] + FOOTER)


def m_plot(small, he, mark):
    return "\n".join(HEADER + [
        r"  xlabel={$m$}, legend columns=1, legend style={at={(0.5,-0.18)}, anchor=north}]",
        r"\addplot[orange!85!black, thick, mark=" + mark + "] coordinates {" + coords(he, AVG) + "};",
        r"\addlegendentry{achieved squared norm of parameters (He initialization)}",
        r"\addplot[blue, thick, mark=" + mark + "] coordinates {" + coords(small, AVG) + "};",
        r"\addlegendentry{achieved squared norm of parameters (small initialization)}",
        r"\addplot[red!80!black, thick] coordinates {" + coords(small, OPT) + "};",
        r"\addlegendentry{optimal squared norm of parameters}",
        r"\addplot[name path=slo, draw=none] coordinates {" + coords(small, MIN) + "};",
        r"\addplot[name path=shi, draw=none] coordinates {" + coords(small, MAX) + "};",
        r"\addplot[blue!16] fill between[of=shi and slo];",
        r"\addplot[name path=hlo, draw=none] coordinates {" + coords(he, MIN) + "};",
        r"\addplot[name path=hhi, draw=none] coordinates {" + coords(he, MAX) + "};",
        r"\addplot[orange!20] fill between[of=hhi and hlo];",
    ] + FOOTER)


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


parser = argparse.ArgumentParser()
parser.add_argument("--n_dir", help="output dir of the n sweep, e.g. output/n_on_squaredNorm")
parser.add_argument("--m_dir", help="output dir of the m sweep, small init")
parser.add_argument("--he_dir", help="output dir of the m sweep, He init")
parser.add_argument("--data_seed", type=int, default=5)
parser.add_argument("--label_scale", type=float, default=1)
args = parser.parse_args()

if args.n_dir:
    rows = read_rows(args.n_dir, "n", args.data_seed, args.label_scale)
    write("n_on_squaredNorm.tex", n_plot(rows))

if args.m_dir and args.he_dir:
    small = read_rows(args.m_dir, "m", args.data_seed, args.label_scale)
    he = read_rows(args.he_dir, "m", args.data_seed, args.label_scale)
    write("m_on_squaredNorm_markers.tex", m_plot(small, he, "*"))
