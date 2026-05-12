import torch
from torch.utils.data import DataLoader, TensorDataset
from nflows import transforms, distributions, flows
from matplotlib import pyplot as plt

def corner_lower_triangle(samples:list, param_names=None, figsize=10, bins=30, marked_val=None, labels=None):
    """
    Parameters:
    - samples: ndarray, shape (N, D)
    - param_names: list of str, 参数名列表（可选）
    - figsize: 图像大小
    - bins: 直方图 bin 数
    """
    n_params = samples[0].shape[1]
    if param_names is None:
        param_names = [f"Param {i+1}" for i in range(n_params)]

    fig, axes = plt.subplots(n_params, n_params, figsize=(figsize, figsize))
    plt.subplots_adjust(wspace=0.05, hspace=0.05)

    if labels is None:
        labels = [f'sample{i}' for i in range(len(samples))]

    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]

            if i < j:
                ax.set_visible(False)  # 上三角隐藏
            elif i == j:
                for idx, isample in enumerate(samples):
                    if i == j == 0:
                        ax.hist(isample[:, i], bins=bins, alpha=0.7, histtype='step', density=True, label=labels[idx])
                        ax.legend()
                    else:
                        ax.hist(isample[:, i], bins=bins, alpha=0.7, histtype='step', density=True)
                if i < n_params - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(param_names[i])
                ax.set_yticklabels([])
            else:  # i > j，下三角
                for isample in samples:
                    ax.scatter(isample[:, j], isample[:, i], s=1, alpha=1)
                if marked_val is not None:
                    ax.scatter(marked_val[j], marked_val[i], s=100, marker='*', c='r')
                if i < n_params - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(param_names[j])
                if j > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(param_names[i])

    plt.tight_layout()
    
    return fig

# ======== utils ========
def clamp_unit(u, eps=1e-6):
    """Clamp to (0,1) for logit stability."""
    return u.clamp(min=eps, max=1 - eps)

def logit(u, eps=1e-6):
    u = clamp_unit(u, eps)
    return torch.log(u) - torch.log1p(-u)  # log(u/(1-u))

def sigmoid(y):
    return torch.sigmoid(y)


# ======== build base flow ========
def build_flow(dim, n_layers=5, hidden_features=128):
    t_list = []
    for _ in range(n_layers):
        t_list.append(
            transforms.MaskedAffineAutoregressiveTransform(
                features=dim, hidden_features=hidden_features
            )
        )
        t_list.append(transforms.RandomPermutation(features=dim))
    transform = transforms.CompositeTransform(t_list)
    base = distributions.StandardNormal([dim])
    return flows.Flow(transform, base)


# ======== train flow on logit-transformed samples ========
def train_flow_on_bounded_samples(
    samples,
    a, b,
    n_layers=5, hidden_features=128,
    batch_size=512, n_epochs=1000, lr=1e-3,
    device=None, verbose=True
):
    """
    samples: (N, D) tensor with x_i in [a_i, b_i]
    a, b: shape (D,) tensor or list of floats
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X = samples.to(device)
    if X.dim() == 1:
        X = X.unsqueeze(-1)
    N, D = X.shape

    a = torch.as_tensor(a, dtype=X.dtype, device=device).view(1, -1)
    b = torch.as_tensor(b, dtype=X.dtype, device=device).view(1, -1)

    # map to R^D
    U = (X - a) / (b - a)
    Y = logit(U)

    flow = build_flow(D, n_layers, hidden_features).to(device)
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(Y), batch_size=batch_size, shuffle=True)

    for epoch in range(1, n_epochs + 1):
        total_loss = 0.0
        for (batch_y,) in loader:
            loss = -flow.log_prob(batch_y).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if verbose and (epoch % max(1, n_epochs // 10) == 0):
            print(f"[{epoch:4d}/{n_epochs}] loss = {total_loss / len(loader):.4f}")

    return flow, a, b


# ======== wrapper distribution ========
class BoundedFlowPrior(torch.distributions.Distribution):
    """
    A flow-based distribution defined on [a_i, b_i]^D.
    Compatible with sbi / ltu-ili priors (supports sample and log_prob).
    """
    arg_constraints = {}
    support = torch.distributions.constraints.real
    has_rsample = False

    def __init__(self, flow, a, b, eps=1e-6):
        super().__init__(validate_args=False)
        self.flow = flow
        self.a = torch.as_tensor(a, dtype=torch.get_default_dtype(), device=next(flow.parameters()).device).view(1, -1)
        self.b = torch.as_tensor(b, dtype=torch.get_default_dtype(), device=next(flow.parameters()).device).view(1, -1)
        self.eps = eps

    def sample(self, sample_shape=torch.Size()):
        if isinstance(sample_shape, int):
            sample_shape = torch.Size([sample_shape])
        N = int(torch.prod(torch.tensor(sample_shape)))
        y = self.flow.sample(N)  # (N, D)
        x = self.a + (self.b - self.a) * sigmoid(y)
        return x.reshape(sample_shape + x.shape[1:])

    def log_prob(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        a, b = self.a, self.b
        u = clamp_unit((x - a) / (b - a), self.eps)
        y = logit(u, self.eps)
        # log|dy/dx| = -log(b-a) - log(u) - log(1-u)
        logabsdet = (-torch.log(b - a) - torch.log(u) - torch.log1p(-u)).sum(dim=-1)
        return self.flow.log_prob(y) + logabsdet

    # def __deepcopy__(self, memo):
    #     """避免 deepcopy flow 内部参数出错"""
    #     cls = self.__class__
    #     result = cls.__new__(cls)
    #     memo[id(self)] = result
    #     for k, v in self.__dict__.items():
    #         if k == "flow":
    #             setattr(result, k, v)  # 共享同一个flow对象
    #         else:
    #             setattr(result, k, copy.deepcopy(v, memo))
    #     return result

if __name__ == "__main__":
    import pickle
    from utils import load_data_from_cache

    device = "cuda"
    
    param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w']
    prior_low = [0.15, 0.04, 0.93, 0.5, 0.65, -1.25]
    prior_high = [0.45, 0.05, 1.00, 1.3, 0.75, -0.75]

    cache_dir = "./tmp/" ## cache dir
    specify = "vlens_tomo_large_narrow" ## specified cache name
    infer_type = "NPE"
    result_dir = f"./results/{infer_type}/{specify}/" ## result dir
    train_x_narrow, train_theta_narrow, val_x_narrow, val_theta_narrow = load_data_from_cache(cache_dir, specify, device=device)

    TRAIN = False

    if TRAIN:

        flow, a_t, b_t = train_flow_on_bounded_samples(
            torch.tensor(train_theta_narrow).float(), 
            torch.tensor(prior_low), 
            torch.tensor(prior_high), 
            n_epochs=1000, 
            hidden_features=128,
            device=device
            )
        
        prior = BoundedFlowPrior(flow, a_t, b_t)

        with open("tmp/prior_cpars.pkl", "wb") as f:
            pickle.dump(prior, f)

    else:
        with open("tmp/prior_cpars.pkl", "rb") as f:
            prior = pickle.load(f)

    new_samples = prior.sample(1000)
    fig = corner_lower_triangle([train_theta_narrow.detach().cpu().numpy(), new_samples.detach().cpu().numpy()], bins=15)
    fig.savefig("figs/prior.png", dpi=400)
