import random
import numpy as np

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

def effective_rank(A):
    s = np.linalg.svd(A, compute_uv=False)
    p = s / np.abs(s).sum()
    return np.exp(-np.sum(p * np.log(p)))