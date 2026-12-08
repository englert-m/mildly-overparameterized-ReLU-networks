import torch
import numpy as np

class TwoLayerReLUTorch:
    def __init__(self, input_size, hidden_size, alpha, precision_dtype, device, he_init=False):
        self.input_size, self.hidden_size, self.alpha, self.precision_dtype, self.device = input_size, hidden_size, alpha, precision_dtype, device
        self.a = None
        self.w = None
        self.mem_x = None
        self.mem_intermediate = None
        self.final_diff = None
        self.he_init = he_init

        self.initialise_params(he_init)

    def initialise_params(self, he_init=False):
        if he_init:
            ik = 1/np.sqrt(self.input_size)
            self.w = ((torch.rand((self.input_size, self.hidden_size)) * 2) - 1) * ik
            hk = 1/np.sqrt(self.hidden_size)
            self.a = ((torch.rand((self.hidden_size)) * 2) - 1) * hk
        else:
            self.w = torch.randn((self.input_size, self.hidden_size))
            self.w = self.w / torch.linalg.vector_norm(self.w, axis=0) * self.alpha
            # each row must be balanced
            self.a = torch.tensor((np.random.binomial(size=(self.hidden_size), n=1, p=0.5) * 2) - 1) * self.alpha
        self.a, self.w = self.a.to(self.precision_dtype).to(self.device), self.w.to(self.precision_dtype).to(self.device)

    def are_params_valid(self, x, y):
        # Check if for all of the multiplications the signs do not align for each point
        if x is None:
            activations = torch.nn.functional.relu(self.w) > 0 #: (B, H)
        else:
            activations = torch.nn.functional.relu(torch.matmul(x, self.w)) > 0 #: (B, H)
            
        for i in range(activations.shape[0]):
            multi = y[i] * activations[i] * self.a
            if torch.all(multi <= 0): # to deal with negative zero
                return False
        return True


    def get_valid_initial_params(self, x, y):
        ctr = 0
        while not self.are_params_valid(x, y):
            ctr+=1
            # print(f"{ctr} counter up")
            self.initialise_params(self.he_init)
        print(f"Took {ctr} resets for the initialisations to be valid")

    def get_activation_matrix(self, x=None):
        if x is None:
            return torch.where(torch.nn.functional.relu(self.w) > 0, 1, 0)
        return torch.where(torch.nn.functional.relu(torch.matmul(x, self.w)) > 0, 1, 0)

    def forward(self, x=None): # x: (B, D)
        self.mem_x = x
        if x is None:
            self.mem_intermediate = torch.nn.functional.relu(self.w) #: (B, H)
            return torch.matmul(self.mem_intermediate, self.a)  #: (B)
        self.mem_intermediate = torch.nn.functional.relu(torch.matmul(x, self.w)) #: (B, H)
        return torch.matmul(self.mem_intermediate, self.a)  #: (B)

    def mse_loss(self, z, y):
        self.final_diff = z-y
        loss = (1/(2*z.shape[0])) * torch.sum(torch.square(self.final_diff))
        return loss.item()

    def backward(self, lr):
        da = torch.matmul(self.mem_intermediate.T, self.final_diff) / self.final_diff.shape[0]
        d_inter = torch.matmul(self.final_diff.reshape((self.final_diff.shape[0], 1)), (self.a).reshape(1, self.hidden_size)) * (self.mem_intermediate > 0) # (B, H) # has to be scaled by a_weight
        if self.mem_x is None:
            dw = d_inter / self.final_diff.shape[0]
        else:
            dw = torch.matmul(self.mem_x.T, d_inter) / self.final_diff.shape[0] 

        self.a = self.a - lr * da
        self.w = self.w - lr * dw

    def get_vector_norm(self):
        v = torch.cat([self.w.view(-1), self.a])
        return torch.norm(v).item()
    
    def get_vector_norm_squared_beta(self):
        betas = torch.mul(self.w, self.a)
        return 2*torch.sum(torch.linalg.vector_norm(betas, dim=0)).cpu().item()

    def get_nnz_neurons(self):
        norms = torch.linalg.vector_norm(self.w, dim=0) * torch.abs(self.a)
        max_norm = norms.max()
        nz_neurons = torch.nonzero(norms > max_norm * 0.5, as_tuple=False).squeeze(1)
        nnzs = nz_neurons.size(0)

        for i in range(nz_neurons.numel()):
                ni = self.w[:, nz_neurons[i]] *  self.a[i]
                for j in range(i + 1, nz_neurons.numel()):
                    nj = self.w[:, nz_neurons[j]] * self.a[j]
                    cos = torch.dot(ni, nj) / (torch.linalg.vector_norm(ni) * torch.linalg.vector_norm(nj))
                    # all_cossims[i, j] = cos

                    if cos > 0.5:
                        nnzs -= 1
                        break
        return nnzs

    def save_model(self, file_path):
        network_params = {
            'a': self.a.detach().cpu().numpy(),
            'w': self.w.detach().cpu().numpy(),
            'alpha': self.alpha,
        }
        np.savez(file_path, **network_params)

    def load_model(self, file_path, device, precision_dtype):
        weights_dir = np.load(file_path)
        self.a = torch.tensor(weights_dir["a"], dtype=precision_dtype, device=device)
        self.w = torch.tensor(weights_dir["w"], dtype=precision_dtype, device=device)
        self.alpha = weights_dir["alpha"]
        self.input_size, self.hidden_size = self.w.size(0), self.w.size(1)
        self.precision_dtype, self.device = precision_dtype, device
