import numpy as np
import torch

def generate_labels_torch(d, label_scale, precision_dtype, device):
    y = np.random.standard_normal(d) * label_scale

    while np.any(y==0):
        for i in range(y.shape[0]):
            if y[i] == 0:
                y[i] = np.random.standard_normal((1))[0] * label_scale

    return torch.tensor(y, dtype=precision_dtype, device=device)

def generate_data_torch(n, d, label_scale, precision_dtype, device, gaussian_data=False):
    y = generate_labels_torch(n, label_scale, precision_dtype, device)
    if gaussian_data:
        return torch.randn((n,d), dtype=precision_dtype, device=device), y
    return None, y

def optimal_norm_squared(y):
    return 2*(torch.sqrt(torch.sum((y[y > 0])**2)) + torch.sqrt(torch.sum((y[y < 0])**2)))