import json
from functools import partial
import numpy as np
from astropy.table import Table
from tqdm import tqdm
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import tarp
from tqdm import trange

def load_data(fname, ftype='txt', xcol=None, dcol=1, xmin=-np.inf, xmax=np.inf, xcolname=None, dcolname='ds'):
    if ftype == 'txt':            
        if xcol is None:
            data = np.loadtxt(fname, usecols=dcol)
            return data
        else:
            tmp = np.loadtxt(fname, usecols=(xcol, dcol))
            x = tmp[:,0]
            data = tmp[:,1]
                
            return data, x
    
    if ftype == "npy":
        if xcol is None:
            tmp = np.load(fname)
            data = tmp[:, dcol]
            return data
        else:
            tmp = np.load(fname)
            x = tmp[:,xcol]
            data = tmp[:,dcol]
    
            return data, x

    if ftype == "fits":
        if xcolname is None:
            tb = Table.read(fname)
            data = tb[dcolname]
            return data
        else:
            tb = Table.read(fname)
            x = tb[xcolname]
            data = tb[dcolname]

            return data, x

    if ftype == "npz":
        if xcol is None:
            f = np.load(fname)
            data = f[dcolname]
            return data
        else:
            f = np.load(fname)
            x = f[xcol]
            data = f[dcolname]

            return data
    
def load_cosmo(fname:str):

    '''
    Load cosmo parameters from COSMO-HOD json file.
    '''

    with open(fname, "r") as f:
        cosmo_tot_dict = json.load(f)

    cosmo_labels = []
    cosmo_params = []

    for icosmo_str in cosmo_tot_dict.keys():
        cosmo_params.append([
            cosmo_tot_dict[icosmo_str]['cpar']['Om'],
            cosmo_tot_dict[icosmo_str]['cpar']['Ob'],
            cosmo_tot_dict[icosmo_str]['cpar']['H0'],
            cosmo_tot_dict[icosmo_str]['cpar']['ns'],
            cosmo_tot_dict[icosmo_str]['cpar']['s8'],
            cosmo_tot_dict[icosmo_str]['cpar']['w0'],
        ])
        cosmo_labels.append(int(icosmo_str[5:]))

    return cosmo_params, cosmo_labels

def load_cosmo_hod(param_file):

    with open(param_file, "r") as f:
        cosmo_hod_dict = json.load(f)

    nSim = 0
    for icosmo_str in cosmo_hod_dict.keys():
        if len(cosmo_hod_dict[icosmo_str]) > 1:
            nSim += 1
    
    print(nSim)

    cosmo_labels = np.zeros(nSim, dtype=int)
    cosmo_params = np.empty((nSim, 6))
    hod_params = np.empty((nSim, 10, 5)) # nSim x nHOD_per_Sim x nHOD_params

    icosmo = 0
    for icosmo_str in (cosmo_hod_dict.keys()):
        # icosmo = int(icosmo_str[5:])
        if len(cosmo_hod_dict[icosmo_str]) > 1:
            cosmo_params[icosmo] = np.array([
                cosmo_hod_dict[icosmo_str]['cpar']['Om'],
                cosmo_hod_dict[icosmo_str]['cpar']['Ob'],
                cosmo_hod_dict[icosmo_str]['cpar']['ns'],
                cosmo_hod_dict[icosmo_str]['cpar']['s8'],
                cosmo_hod_dict[icosmo_str]['cpar']['H0']/100,
                cosmo_hod_dict[icosmo_str]['cpar']['w0'],
            ])

            cosmo_labels[icosmo] = (int(icosmo_str[5:]))

            for ihod in range(10):
                hod_params[icosmo, ihod] = cosmo_hod_dict[icosmo_str][f'HOD{ihod}'][:-1]
            
            icosmo += 1

    return cosmo_params, cosmo_labels, hod_params

def load_single_data(fname, stats_name):
    if stats_name == "vsf":
        data = load_data(fname, ftype='npz', dcolname='fRv')
    elif stats_name == "vlens" or stats_name == "gglens":
        data = load_data(fname, ftype='fits', dcolname='ds')
    elif stats_name == "vclus":
        x, ori_data = load_data(fname, ftype='txt', xcol=0, dcol=3)
        data = ori_data*x**2
    elif stats_name == "wp":
        x, ori_data = load_data(fname, ftype='txt', xcol=0, dcol=3)
        data = ori_data*x
    elif stats_name == "monopole":
        ori_data, x = load_data(fname, ftype='txt', xcol=0, dcol=3)
        data = x**2 * ori_data
    elif stats_name == "quadpole":
        ori_data, x = load_data(fname, ftype='txt', xcol=0, dcol=4)
        data = x**2 * ori_data
    elif stats_name == "hexpole":
        ori_data, x = load_data(fname, ftype='txt', xcol=0, dcol=5)
        data = x**2 * ori_data
    elif stats_name == "ngal":
        data = load_data(fname, ftype='txt', dcol=0)
    elif stats_name == "wtheta":
        data = load_data(fname, ftype='npz', dcolname='wtheta')
    elif stats_name == "gammat":
        data = load_data(fname, ftype='npz', dcolname='gammat')
    # elif stats_name == "cosmic_shear" or stats_name == "cosmic_shear_rots":
    elif "cosmic_shear" in stats_name:
        xi_plus  = load_data(fname, ftype='npz', dcolname='xi_plus')
        xi_minus = load_data(fname, ftype='npz', dcolname='xi_minus')
        data = np.append(xi_plus, xi_minus)
    else:
        raise NotImplementedError("Not implemented yet")

    return data

def run_loading_cosmo_data(sim_label, stats_name, data_dir, fname_fmt, cosmo_lbs, cosmo_pars, info="Loading", nrots=0):

    data_vec = []
    curr_params = []

    for icosmo in tqdm(sim_label, desc=info):
        if nrots == 0:
            fname = fname_fmt.format(cosmo_lbs[int(icosmo)])
            tmp = load_single_data(os.path.join(data_dir, fname), stats_name)
            data_vec.append(tmp)
            curr_params.append(cosmo_pars[int(icosmo)])
        else:
            for irot in range(nrots):
                fname = fname_fmt.format(cosmo_lbs[int(icosmo)], int(irot))
                tmp = load_single_data(os.path.join(data_dir, fname), stats_name)
                data_vec.append(tmp)
                curr_params.append(cosmo_pars[int(icosmo)])

    data_vec = np.asarray(data_vec)
    curr_params = np.asarray(curr_params)

    return data_vec, curr_params

def run_loading_cosmo_hod_data(sim_label, stats_name, data_dir, fname_fmt, cosmo_lbs, cosmo_pars, hod_pars, info="Loading"):
    data_vec = []
    curr_params = []
    for icosmo in tqdm(sim_label, desc=info):
        for ihod in range(10):
            fname = fname_fmt.format(cosmo_lbs[int(icosmo)], ihod)

            tmp = load_single_data(os.path.join(data_dir, fname), stats_name)
            data_vec.append(tmp)
            curr_params.append(np.append(cosmo_pars[int(icosmo)], hod_pars[int(icosmo), ihod]))

    print(f"Total cosmologies: {len(data_vec)//10}")
    data_vec = np.asarray(data_vec)
    curr_params = np.asarray(curr_params)

    return data_vec, curr_params

### separate training & validation set ###
def sep_train_val(nSim, outdir, sample_type, val_ratio=0.1, seed=1114):

    nval = int(val_ratio*nSim)
    ntrain = nSim - nval
    
    rng = np.random.default_rng(seed=seed)
    train_sim_label = rng.choice(nSim, ntrain, replace=False)
    val_sim_label = np.delete(np.arange(nSim), train_sim_label)
    
    print(f"Training set: {ntrain}, Validation set: {nval}")
    
    np.savetxt(os.path.join(outdir, f"training_set_labels_{sample_type}.txt"), train_sim_label, fmt="%d")
    np.savetxt(os.path.join(outdir, f"validation_set_labels_{sample_type}.txt"), val_sim_label, fmt="%d")

    return train_sim_label, val_sim_label

def make_train_val_data_cache(
        train_sim_label, val_sim_label, 
        cosmo_pars, cosmo_lbs, 
        stats_name, data_dir, fname_fmt, cache_dir="./tmp/", 
        specify=None,
        nrots=0
        ):
    ### load training & validation data, and make parameters ###
    print(f"data dictionary: {data_dir}")
    
    # make up parameters
    theta = cosmo_pars.copy()

    # training data
    data_vec, curr_params = run_loading_cosmo_data(
        train_sim_label, stats_name, 
        data_dir, fname_fmt, cosmo_lbs, 
        theta, info="Loading train",
        nrots=nrots
        )

    print(len(data_vec))

    if specify is not None:
        cache_name = f"train_x_theta_{specify}.npz"
    else:
        cache_name = "train_x_theta.npz"
    np.savez(os.path.join(cache_dir, cache_name), x=data_vec, theta=curr_params)
    
    # validation data
    data_vec, curr_params = run_loading_cosmo_data(
        val_sim_label, stats_name, 
        data_dir, fname_fmt, cosmo_lbs, 
        theta, info="Loading val",
        nrots=nrots,
        )

    print(len(data_vec))

    if specify is not None:
        cache_name = f"val_x_theta_{specify}.npz"
    else:
        cache_name = "val_x_theta.npz"
    np.savez(os.path.join(cache_dir, cache_name), x=data_vec, theta=curr_params)

def make_train_val_data_cache_whod(train_sim_label, val_sim_label, cosmo_pars, cosmo_lbs, hod_pars, stats_name, data_dir, fname_fmt, cache_dir="./tmp/", specify=None):
    ### load training & validation data, and make parameters ###
    print(f"data dictionary: {data_dir}")

    # training data
    data_vec, curr_params = run_loading_cosmo_hod_data(train_sim_label, stats_name, data_dir, fname_fmt, cosmo_lbs, cosmo_pars, hod_pars, info="Loading train")

    print(len(data_vec))

    if specify is not None:
        cache_name = f"train_x_theta_{specify}.npz"
    else:
        cache_name = "train_x_theta.npz"
    np.savez(os.path.join(cache_dir, cache_name), x=data_vec, theta=curr_params)
    
    # validation data
    data_vec, curr_params = run_loading_cosmo_hod_data(val_sim_label, stats_name, data_dir, fname_fmt, cosmo_lbs, cosmo_pars, hod_pars, info="Loading val")

    print(len(data_vec))

    if specify is not None:
        cache_name = f"val_x_theta_{specify}.npz"
    else:
        cache_name = "val_x_theta.npz"
    np.savez(os.path.join(cache_dir, cache_name), x=data_vec, theta=curr_params)

def load_data_from_cache(cache_dir, specify, device="cpu"):
    if specify is not None:
        cache_tname = f"train_x_theta_{specify}.npz"
        cache_vname = f"val_x_theta_{specify}.npz"
    else:
        cache_tname = f"train_x_theta.npz"
        cache_vname = f"val_x_theta.npz"

    dv_par = np.load(f"{cache_dir}/{cache_tname}")
    train_x = dv_par['x']
    train_theta = dv_par['theta']

    dv_par = np.load(f"{cache_dir}/{cache_vname}")
    val_x = dv_par['x']
    val_theta = dv_par['theta']

    if "cuda" in device:
        train_x = torch.from_numpy(train_x).float().to(device)
        train_theta = torch.from_numpy(train_theta).float().to(device)
        val_x = torch.from_numpy(val_x).float().to(device)
        val_theta = torch.from_numpy(val_theta).float().to(device)

    return train_x, train_theta, val_x, val_theta


def apply_scale_cut(data_vector, cut_low, cut_high):

    if cut_low == "None":
        if cut_high != "None":
            cutted_data_vector = data_vector[:,:int(cut_high)]
        else:
            cutted_data_vector = data_vector
    else:
        if cut_high == "None":
            cutted_data_vector = data_vector[:,int(cut_low):]
        else:
            cutted_data_vector = data_vector[:,int(cut_low):int(cut_high)]

    return cutted_data_vector

class SummaryNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        ## bottle neck like fully connected network
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim//2),
            nn.ReLU(),
            nn.Linear(input_dim//2, input_dim//4),
            nn.ReLU(),
            nn.Linear(input_dim//4, input_dim//8),
            nn.ReLU(),
            nn.Linear(input_dim//8, input_dim//4),
            nn.ReLU(),
            nn.Linear(input_dim//4, input_dim//2),
            nn.ReLU(),
            nn.Linear(input_dim//2, input_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)
    
def run_tarp_test(
        val_x, val_theta, 
        posterior,
        num_samples=1000,
        used_param_labels=-1,
        bootstrap=True,
        ):

    num_dims = val_theta.shape[1]

    # samples_for_tarp = np.empty((num_samples, num_sims, num_dims))

    samples_batch = posterior.sample_batched(
        sample_shape = (num_samples,),
        x = val_x,
    )

    samples_for_tarp = samples_batch.detach().cpu().numpy()
    
    if isinstance(used_param_labels, int):
        if used_param_labels >= 0 and used_param_labels < num_dims:
            val_theta = val_theta[:, used_param_labels]
            samples_for_tarp = samples_for_tarp[:, :, used_param_labels]
    if isinstance(used_param_labels, list) or isinstance(used_param_labels, tuple):
        val_theta = val_theta[:, used_param_labels]
        samples_for_tarp = samples_for_tarp[:, :, used_param_labels]

    val_theta = val_theta.detach().cpu().numpy()

    ecp_bs, alpha = tarp.get_tarp_coverage(
        samples_for_tarp, 
        val_theta,
        references='random',
        metric='euclidean',
        norm=True,
        bootstrap=bootstrap
    )

    return ecp_bs, alpha