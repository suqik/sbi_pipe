import numpy as np
from matplotlib import pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

from torch.utils.data import Dataset, DataLoader

from utils import load_data_from_cache

device = "cuda" if torch.cuda.is_available() else "cpu"

class HeteroscedasticFCNN(nn.Module):
    def __init__(self, input_dim=42, param_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, param_dim * 2)
        )
        # self.fc1 = nn.Linear(input_dim, 64)
        # self.fc2 = nn.Linear(64, 64)
        # self.fc3 = nn.Linear(64, param_dim * 2)  # output: μ + logσ

        self.param_dim = param_dim

    def forward(self, x):
        # x = F.relu(self.fc1(x))
        # x = F.relu(self.fc2(x))
        # out = self.fc3(x)
        out = self.net(x)

        mu = out[:, :self.param_dim]
        log_sigma = out[:, self.param_dim:]   # log σ

        return mu, log_sigma

class DummyDataset(Dataset):
    def __init__(self, x, y, mean_x, std_x, mean_y, std_y):
        self.x = (x - mean_x) / std_x
        self.y = y
        # self.y = (y - mean_y) / std_y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def gaussian_nll(mu, log_sigma, target):
    # sigma^2 = exp(2 * log_sigma)
    inv_var = torch.exp(-2 * log_sigma)

    nll = 0.5 * ( (mu - target)**2 * inv_var + 2 * log_sigma )
    return nll.mean()

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        mu, log_sigma = model(x)
        loss = gaussian_nll(mu, log_sigma, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def validate(model, loader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            mu, log_sigma = model(x)
            loss = gaussian_nll(mu, log_sigma, y)

            total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)

def predict_on_val(model, val_loader, device):
    model.eval()
    all_mu = []
    all_log_sigma = []
    all_target = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            mu, log_sigma = model(x)

            all_mu.append(mu)
            all_log_sigma.append(log_sigma)
            all_target.append(y)

    pred_mu = torch.cat(all_mu, dim=0).detach().cpu().numpy()            # (N, 6)
    pred_sigma = torch.exp(torch.cat(all_log_sigma, 0)).detach().cpu().numpy()  # (N,6)
    true_theta = torch.cat(all_target, dim=0).detach().cpu().numpy()     # (N, 6)

    return pred_mu, pred_sigma, true_theta

def plot_one_to_one_with_error(pred, sigma, true, param_names=None, param_low=None, param_high=None):
    n_params = pred.shape[1]

    if param_names is None:
        param_names = [f"θ{i+1}" for i in range(n_params)]

    plt.figure(figsize=(15, 10))

    for i in range(n_params):
        plt.subplot(2, 3, i+1)

        # 画 μ ± 1σ
        plt.errorbar(
            true[:, i], pred[:, i],
            yerr=sigma[:, i],
            fmt='o', markersize=3, alpha=0.5, capsize=2
        )

        # 1:1 line
        mn = min(true[:, i].min(), pred[:, i].min())
        mx = max(true[:, i].max(), pred[:, i].max())
        plt.plot([mn, mx], [mn, mx], 'r--')

        if param_low is not None and param_high is not None:
            plt.xlim(param_low[i], param_high[i])
            plt.ylim(param_low[i], param_high[i])

        plt.xlabel(f"True {param_names[i]}")
        plt.ylabel(f"Pred {param_names[i]}")
        plt.title(f"{param_names[i]}")
        plt.grid(True)

    plt.tight_layout()
    plt.savefig("fcn_results/one_to_one.png", dpi=400)
### ==============   Training   ===============

if sys.argv[1] == "train":

    cache_dir = "./tmp/" ## cache dir
    stats_name_list = ['vlens_tomo_small', 'vlens_tomo_large']

    for idx, istats in enumerate(stats_name_list):
        specify = f"{istats}_narrow"
        itrain_x_narrow, train_theta_narrow, ival_x_narrow, val_theta_narrow = load_data_from_cache(cache_dir, specify, device=device)
        train_x_narrow = itrain_x_narrow if idx == 0 else torch.cat([train_x_narrow, itrain_x_narrow], dim=1)
        val_x_narrow = ival_x_narrow if idx == 0 else torch.cat([val_x_narrow, ival_x_narrow], dim=1)

    mean_x = torch.mean(train_x_narrow, dim=0)
    std_x = torch.std(train_x_narrow, dim=0)

    mean_y = torch.mean(train_theta_narrow, dim=0)
    std_y = torch.std(train_theta_narrow, dim=0)

    train_set = DummyDataset(train_x_narrow, train_theta_narrow, mean_x, std_x, mean_y, std_y)
    val_set   = DummyDataset(val_x_narrow, val_theta_narrow, mean_x, std_x, mean_y, std_y)

    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=256)

    model = HeteroscedasticFCNN(input_dim=train_x_narrow.shape[1], param_dim=train_theta_narrow.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model = model.to(device)

    EPOCHS = 500
    best_val = float("inf")

    for ep in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss   = validate(model, val_loader, device)

        print(f"Epoch {ep+1:03d}: train={train_loss:.4f}, val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "fcn_results/best_model.pth")

### ==============   Validation   ===============

if sys.argv[1] == "val":

    cache_dir = "./tmp/" ## cache dir
    stats_name_list = ['vlens_tomo_small', 'vlens_tomo_large']

    for idx, istats in enumerate(stats_name_list):
        specify = f"{istats}_narrow"
        itrain_x_narrow, train_theta_narrow, ival_x_narrow, val_theta_narrow = load_data_from_cache(cache_dir, specify, device=device)
        train_x_narrow = itrain_x_narrow if idx == 0 else torch.cat([train_x_narrow, itrain_x_narrow], dim=1)
        val_x_narrow = ival_x_narrow if idx == 0 else torch.cat([val_x_narrow, ival_x_narrow], dim=1)

    mean_x = torch.mean(train_x_narrow, dim=0)
    std_x = torch.std(train_x_narrow, dim=0)

    mean_y = torch.mean(train_theta_narrow, dim=0)
    std_y = torch.std(train_theta_narrow, dim=0)

    train_set = DummyDataset(train_x_narrow, train_theta_narrow, mean_x, std_x, mean_y, std_y)
    val_set   = DummyDataset(val_x_narrow, val_theta_narrow, mean_x, std_x, mean_y, std_y)

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=64)

    model = HeteroscedasticFCNN(input_dim=train_x_narrow.shape[1], param_dim=train_theta_narrow.shape[1])
    model.load_state_dict(torch.load("fcn_results/best_model.pth", map_location=device))
    model = model.to(device)
    model.eval()

    pred_theta, pred_sigma, true_theta = predict_on_val(model, val_loader, device)

    plot_one_to_one_with_error(pred_theta, pred_sigma, true_theta,
                                param_names=['Om', 'Ob', 'ns', 's8', 'h', 'w0'], 
                                param_low=[0.15, 0.04, 0.93, 0.5, 0.65, -1.25], 
                                param_high=[0.45, 0.05, 1.00, 1.3, 0.75, -0.75])
