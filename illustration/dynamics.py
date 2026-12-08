import numpy as np
import copy

def mirror_gradients(activation_matrix, X, y):
    m, _ = activation_matrix.shape
    gradients = []
    norms = []

    for j in range(m):
        idx = activation_matrix[j] == 1    
        if idx.any():
            D_j = X[idx].T @ y[idx]
        else:
            D_j = np.zeros(X.shape[1])

        gradients.append(D_j)
        norms.append(np.linalg.norm(D_j).item())

    return gradients, norms

def update_values(norms, j_t, t):
    norms = np.array(norms)
    jump_times = np.full_like(norms, np.inf)
    for i in range(jump_times.shape[0]):
        if norms[i] != 0:
            jump_times[i] =  -j_t[i] / norms[i]
    j_star = np.argmin(jump_times)

    delta = jump_times[j_star]
    j_next = j_t + delta * norms
    t_next = t + delta

    return j_next, t_next, j_star

def update_activation(activation_matrix, fitted_data):
    activation_matrix[:, fitted_data] = 0
    return activation_matrix

def predict_dynamics(activation_matrix, X, y):
    m, n = activation_matrix.shape

    t = 0.0
    j_t = np.ones(m) * -1
    beta_t = np.zeros((m, n))

    jump_times = [t]
    beta_values = [np.zeros((m, n))]
    j_values = [np.ones(m) * -1]
    fitting_order = []
    fitted_data_list = []

    gradient_list = []      # D_j^{(k)}
    gradient_norms = []     # || D_j^{(k)}||

    # step = 0
    while np.linalg.norm(activation_matrix) > 1e-10:

        gradients, norms = mirror_gradients(activation_matrix, X, y)
        gradient_list.append(gradients)
        gradient_norms.append(norms)
        j_t, t, j_star = update_values(norms, j_t, t)
        beta_t[j_star] = beta_t[j_star] - n * gradients[j_star]
        jump_times.append(t)
        j_values.append(copy.deepcopy(j_t))
        beta_values.append(copy.deepcopy(beta_t))
        fitting_order.append(j_star)
        fitted_data = np.where(activation_matrix[j_star] != 0)[0].tolist()
        fitted_data_list.append(fitted_data)
        activation_matrix = update_activation(activation_matrix, fitted_data)

    return {
        "gradients": gradient_list, # list of lists, where each sublist contains tensors giving the gradient for each neuron
        "gradient_norms": gradient_norms, # list of lists, where each sublist contains the norm of the tensors giving the gradient for each neuron 
        "jump_times": jump_times, # list of 1-d tensors, where each tensor is the time of the next jump
        "fitting_order": fitting_order, # list of ints giving order in which neurons fit
        "fitted_data": fitted_data_list, # list of lists of ints where each sublist contains the data fitted at this saddle
        "beta_values": beta_values,
        "j_values": j_values, # list of tensors, where each entry of the tensor is the exponent of an unfitted neuron (\ell_j for us in the paper)
    }
