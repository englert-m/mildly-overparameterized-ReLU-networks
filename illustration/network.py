import numpy as np

class TwoLayerReLU:
    def __init__(self, input_size, hidden_size, alpha_logged, precision_dtype=np.float64, incremental_init=False, x=None, y=None):
        self.input_size, self.hidden_size, self.alpha_logged, self.precision_dtype = input_size, hidden_size, alpha_logged, precision_dtype

        self.weight_multiplier_logged = (self.alpha_logged * np.ones(self.hidden_size)).astype(self.precision_dtype)

        if incremental_init:
            self.incremental_init(x, y)
        else:
            self.initialise_params()
        
    def initialise_params(self):
        self.w = np.random.standard_normal((self.input_size, self.hidden_size))
        # each row must be balanced 
        for i in range(self.hidden_size):
            self.w[:,i] = (self.w[:,i] / np.linalg.vector_norm(self.w[:,i]))

        self.a = ((np.random.binomial(size=(self.hidden_size), n=1, p=0.5) * 2) - 1)
        self.a, self.w = self.a.astype(self.precision_dtype), self.w.astype(self.precision_dtype)
        # Enforce positive second layer
        self.a = np.abs(self.a)

    def are_params_valid(self, x, y):
        # Check if for all of the multiplications the signs do not align for each point
        activations = self.relu(np.matmul(x, self.w)) > 0 #: (B, H)
        for i in range(activations.shape[0]):
            multi = y[i] * activations[i] * self.a
            if np.all(multi <= 0): # to deal with negative zero
                return False
        return True

    def incremental_init(self, x, y):
        first_neuron = True
        while first_neuron or not self.are_params_valid(x, y):
            new_w_neuron = np.random.standard_normal((self.input_size, 1))
            new_w_neuron = (new_w_neuron / np.linalg.vector_norm(new_w_neuron))
            new_a_neuron = ((np.random.binomial(size=(1), n=1, p=0.5) * 2) - 1)
            if first_neuron:
                self.w = new_w_neuron
                self.a = new_a_neuron
            else:
                self.w = np.hstack((self.w, new_w_neuron))
                self.a = np.append(self.a, new_a_neuron)
            first_neuron = False

        self.hidden_size = self.a.shape[0]
        print(f"Incremental initialisation gave us {self.hidden_size}, {self.w.shape}, {self.a.shape}")
    
    def get_valid_initial_params(self, x, y):
        ctr = 0
        while not self.are_params_valid(x, y):
            ctr+=1
            # print(f"{ctr} counter up")
            self.initialise_params()
        print(f"Took {ctr} resets for the initialisations to be valid")
        
    def relu(self, x):
        return np.maximum(0, x)
    
    def get_activation_matrix(self, x):
        return np.where(self.relu(np.matmul(x, self.w)) > 0, 1, 0)
        
    def forward(self, x): # x: (B, D)
        self.mem_x = x
        self.mem_intermediate = self.relu(np.matmul(x, self.w)) #: (B, H)
        return np.matmul(self.mem_intermediate, self.a * np.exp(2 * self.weight_multiplier_logged))  #: (B)
    
    def mse_loss(self, z, y):
        self.final_diff = z-y
        return (1/(2*z.shape[0])) * np.sum(np.square(self.final_diff))
    
    def backward(self, lr):
        da = np.matmul(self.mem_intermediate.T, self.final_diff) / self.final_diff.shape[0] # (H)
        d_inter = np.matmul(self.final_diff.reshape((self.final_diff.shape[0], 1)), self.a.reshape(1, self.hidden_size)) * (self.mem_intermediate > 0) # (B, H)
        dw = np.matmul(self.mem_x.T, d_inter) / self.final_diff.shape[0] # (B, D)

        self.a = self.a - lr * da
        self.w = self.w - lr * dw
        # Rescale only the neurons whose output weight magnitude exceeds e.
        # Keep doing this until every |a_j| <= e.
        over_limit = np.abs(self.a) > np.exp(1)
        while np.any(over_limit):
            self.weight_multiplier_logged[over_limit] += 1
            self.a[over_limit] = self.a[over_limit] * np.exp(-1)
            self.w[:, over_limit] = self.w[:, over_limit] * np.exp(-1)
            over_limit = np.abs(self.a) > np.exp(1)


    def get_ljs(self):
        return [-(np.log(np.linalg.vector_norm(self.w[:,j]))+self.weight_multiplier_logged)/self.alpha_logged for j in range(self.w.shape[1])]

    def get_vector_norm(self):
            flat_w = np.array(self.w).flatten()
            combined = np.concatenate([self.a, flat_w])
            return np.linalg.vector_norm(combined, ord=2)
    
    def get_neuron_norms_logged(self):
        return [np.log(np.linalg.vector_norm(self.w[:,j])) + self.weight_multiplier_logged[j] for j in range(self.w.shape[1])]

    def save_model(self, file_path):
        network_params = {
            'a': self.a,
            'w': self.w,
            'alpha_logged': self.alpha_logged,
            'weight_multiplier_logged': self.weight_multiplier_logged
        }
        np.savez(file_path, **network_params)

    def load_model(self, file_path, precision_dtype=np.float64):
        weights_dir = np.load(file_path)
        self.a = weights_dir["a"].astype(precision_dtype)
        self.w = weights_dir["w"].astype(precision_dtype)
        self.alpha_logged = weights_dir["alpha_logged"].astype(precision_dtype)
        self.weight_multiplier_logged = weights_dir["weight_multiplier_logged"].astype(precision_dtype)
        self.input_size, self.hidden_size, self.precision_dtype = self.w.shape[0], self.w.shape[1], precision_dtype