import numpy as np

def generate_data(n, d, precision_dtype=np.float64, qr_x=True, with_gmm_labels=False, with_multi_gmm_centres=True, gmm_centres=1, gmm_label_scale = 1):
    rand_mat = np.random.standard_normal((n, d))
    if qr_x:
        q, _ = np.linalg.qr(rand_mat, mode="reduced")
        x = q.T
    else:
        x = np.identity(d)[:n]

    if with_gmm_labels:
        y =gmm_label_scale * (0.5 * (-1 + np.random.standard_normal(n)) + 0.5 * (1 + np.random.standard_normal(n)))
    elif with_multi_gmm_centres:
        bottom= -np.ceil(gmm_centres/2)
        y = np.zeros(n)
        split_size = n // (gmm_centres)
        for centre in range(gmm_centres):
            if centre == gmm_centres-1:
                y[split_size*centre:] = gmm_label_scale * (bottom + centre) * np.random.standard_normal(y.shape[0] - (split_size*centre))
            else:
                y[split_size*centre:split_size*(centre+1)] = gmm_label_scale * (bottom + centre) * np.random.standard_normal(split_size)
    else:
        y = np.random.standard_normal(n) * 10

    while np.any(y==0):
        for i in range(y.shape[0]):
            if y[i] == 0:
                y[i] = np.random.standard_normal((1))[0]
    y = np.abs(y) # enforce positive labels
    return x.astype(precision_dtype), y.astype(precision_dtype)