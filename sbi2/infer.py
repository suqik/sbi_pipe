import os, sys
import numpy as np
import json
import torch
import pickle
from matplotlib import pyplot as plt

from utils import load_data_from_cache, SummaryNet, apply_scale_cut, run_tarp_test
from tqdm import trange

from sbi.analysis import pairplot, plot_tarp

def run_single_test(posterior, obs:torch.Tensor, truths:torch.Tensor=None, nsamples=10000, burn_in=0.2, **kwargs):
    samples = posterior.sample((nsamples,), x=obs)#.detach().cpu().numpy()
    samples_show = samples.detach().cpu().numpy()
    for key, value in kwargs.items():
        if key == "labels":
            labels = value
        
        else:
            labels = [f'param{i}' for i in range(samples.shape[1])]

    if truths is not None:
        fig, _ = pairplot(
            samples_show[int(burn_in*nsamples):],
            points=truths.unsqueeze(0).detach().cpu().numpy(),
            upper='contour',
            diag='kde',
            figsize=(8,8),
            labels=labels,
            upper_kwargs=dict(levels=[0.393, 0.675]),
        )
    else:
        fig, _ = pairplot(
            samples_show[int(burn_in*nsamples):],
            upper='contour',
            diag='kde',
            figsize=(8,8),
            labels=labels,
            upper_kwargs=dict(levels=[0.393, 0.675]),
        ) 

    return samples, fig

def run_pred_vs_truths(posterior, val_x, val_theta, **kwargs):
    pred_vs_truth = np.empty((val_theta.shape[0], 3, val_theta.shape[1])) # pred, pred_err, truth
    tot_samples = posterior.sample_batched((1000,), x=val_x, show_progress_bars=True)
    tot_samples = tot_samples.detach().cpu().numpy()
    pred_vs_truth[:,0] = np.median(tot_samples, axis=0)
    pred_vs_truth[:,1] = np.std(tot_samples, axis=0)
    pred_vs_truth[:,2] = val_theta.detach().cpu().numpy()

    # for idx in trange(0,len(val_x)):
    #     isamples = posterior.sample((10_000,), x=val_x[idx], show_progress_bars=False)
    #     isamples = isamples.detach().cpu().numpy()
    #     pred_vs_truth[idx,0] = np.median(isamples, axis=0)
    #     pred_vs_truth[idx,1] = isamples.std(axis=0)
    #     pred_vs_truth[idx,2] = val_theta[idx].detach().cpu().numpy()

    for key, value in kwargs.items():
        if key == "labels":
            param_names = value
        elif key == "nrow":
            nrow = value
        elif key == "ncol":
            ncol = value
        elif key == "theta_min":
            theta_min = value
        elif key == "theta_max":
            theta_max = value

        else:
            param_names = [key for key in range(val_theta.shape[1])]
            nrow = 1
            ncol = val_theta.shape[1]
            theta_min = None
            theta_max = None
    
    base_figsize = (5,4)
    fig = plt.figure(figsize=(base_figsize[0]*ncol, base_figsize[1]*nrow))
    for count, i_param in enumerate(range(val_theta.shape[1])):
        ax = fig.add_subplot(nrow, ncol, count+1)
        ax.errorbar(pred_vs_truth[:,2,i_param], pred_vs_truth[:,0,i_param], pred_vs_truth[:,1,i_param], fmt='o',alpha=0.3)
        ax.plot((0,1), (0,1), transform=ax.transAxes, ls='--', c='k')
        ax.set_xlabel(param_names[i_param])
        if theta_min is not None and theta_max is not None:
            ax.set_xlim(theta_min[count], theta_max[count])
            ax.set_ylim(theta_min[count], theta_max[count])
        ax.grid()

    return pred_vs_truth, fig

if __name__ == "__main__":
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(device)

    if len(sys.argv) != 2:
        print("Usage: python train.py config")
        exit()

    config_fname = sys.argv[1]
    if not os.path.isfile(config_fname):
        raise FileNotFoundError(f"Cannot find file {config_fname}")

    ### load config file
    with open(config_fname, "r") as f:
        config_params = json.load(f)

    HOD = config_params['GENERAL']['wHOD']

    if not HOD:
        param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w0']
    else:
        param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w0', 'logMcut', 'sigma_logM', 'logM1', 'k', 'alpha']

    sample_type = config_params['GENERAL']['sample_type'] 
    ofilebase = config_params['GENERAL']['ofilebase']
    infer_type = config_params['GENERAL']['infer_type'] 
    cache_dirbase = config_params['GENERAL']['cache_dir'] 
    cache_dir = os.path.join(cache_dirbase, sample_type) ## cache dir

    if infer_type == "NPE":
        def constraint(x):
            # x: tensor of shape (..., 6)
            x0, x1 = x[..., 0], x[..., 3]
            return (2.5*x0 + x1 > 1.27) & (2.5*x0 + x1 < 1.80)
        result_dir = f"./results/{infer_type}_real_prior/{ofilebase}/" ## result dir
    if infer_type == "NPSE" or infer_type == "FMPE":
        result_dir = f"./results/{infer_type}_uniform_prior/{ofilebase}/" ## result dir
    if infer_type == "NLE":
        result_dir = f"./results/{infer_type}/{ofilebase}/"
    
    ### load data
    probe_type = config_params['GENERAL']['probe_type']
    # ===============  single stats  =================
    if probe_type == "single":
        stats_name = config_params['GENERAL']['stats_name']  ## can be `vlens`, `wtheta`, `gammat`

        scale_cut_low  = config_params['GENERAL']['scale_cut_low']
        scale_cut_high = config_params['GENERAL']['scale_cut_high']

        ifilebase = f"{stats_name}_{sample_type}"
        train_x, train_theta, val_x, val_theta = load_data_from_cache(cache_dir, ifilebase, device=device)
        
        train_x = apply_scale_cut(train_x, scale_cut_low, scale_cut_high)
        val_x   = apply_scale_cut(val_x, scale_cut_low, scale_cut_high)
    # ================================================

    ### ========= multi statis ==========
    if probe_type == "multi":
        stats_name_list = config_params['GENERAL']['stats_name_list']

        scale_cut_low_list  = config_params['GENERAL']['scale_cut_low_list']
        scale_cut_high_list = config_params['GENERAL']['scale_cut_high_list']
        
        for idx, istats in enumerate(stats_name_list):
            ifilebase = f"{istats}_{sample_type}"
            itrain_x, train_theta, ival_x, val_theta = load_data_from_cache(cache_dir, ifilebase, device=device)
            
            itrain_x = apply_scale_cut(itrain_x, scale_cut_low_list[idx], scale_cut_high_list[idx])
            ival_x   = apply_scale_cut(ival_x, scale_cut_low_list[idx], scale_cut_high_list[idx])

            if itrain_x.dim() == 1:
                itrain_x = torch.unsqueeze(itrain_x, 1)
            if ival_x.dim() == 1:
                ival_x = torch.unsqueeze(ival_x, 1)
            train_x = itrain_x if idx == 0 else torch.cat([train_x, itrain_x], dim=1)
            val_x = ival_x if idx == 0 else torch.cat([val_x, ival_x], dim=1)
    # ================================================

    ### load posterior
    with open(os.path.join(result_dir, f"{infer_type}_posterior.pkl"), "rb") as f:
        posterior = pickle.load(f)
        
    # for idx, itheta in enumerate(val_theta):
    #     if (itheta[0] > 0.28) & (itheta[0] < 0.32) & \
    #        (itheta[3] > 0.80) & (itheta[3] < 0.85) & \
    #        (itheta[5] > -1.1) & (itheta[5] < -0.9):
            
    #         print(idx, itheta)

    ## ======================================================================================================
    ### single test
    if config_params['INFER_ARGS']['SINGLE_TEST']:
        test_idx = config_params['INFER_ARGS']['test_idx']

        if not HOD:
            obs = val_x[test_idx]
            truths = val_theta[test_idx]
        else:
            obs = val_x[test_idx*10]
            truths = val_theta[test_idx*10]

        print("Data vector shape -> {}".format(obs.shape))
        print("Truths: {}".format(param_names))
        print(truths)

        samples, fig = run_single_test(posterior, obs, truths, labels=param_names, nsamples=10000)
        ### get MAP
        log_probs = posterior.log_prob(samples, x=obs)
        map_idx = torch.argmax(log_probs)
        MAP = samples[map_idx]

        np.savez(os.path.join(result_dir, f"samples_val{test_idx}.npz"), 
                samples=samples.detach().cpu().numpy(), 
                truths=truths.detach().cpu().numpy(), 
                MAP=MAP.detach().cpu().numpy())
        
        fig.savefig(os.path.join(result_dir, f"pairplot_val{test_idx}.png"), dpi=300)
    ## ======================================================================================================

    ## ======================================================================================================

    ### pred vs truth
    if config_params['INFER_ARGS']['PRED_VS_TRUTH']:
        if not HOD:
            pred_vs_truth, fig = run_pred_vs_truths(posterior, val_x[:], val_theta[:], labels=param_names, nrow=1, ncol=6,
                                                    theta_min=[0.15, 0.04, 0.93, 0.5, 0.65, -1.25], 
                                                    theta_max=[0.45, 0.05, 1.00, 1.3, 0.75, -0.75]
                                                    )
        else:
            pred_vs_truth, fig = run_pred_vs_truths(posterior, val_x[:], val_theta[:], labels=param_names, nrow=2, ncol=6,
                                                    theta_min=[0.15, 0.04, 0.93, 0.5, 0.65, -1.25, 12.5, 0.0, 12.5, 0.0, 0.0], 
                                                    theta_max=[0.45, 0.05, 1.00, 1.3, 0.75, -0.75, 13.5, 3.0, 15, 10.0, 2.0]
                                                    )

        fig.savefig(os.path.join(result_dir, f"pred_vs_truth.png"), dpi=300)
    ## ======================================================================================================

    ## ======================================================================================================

    ### TARP test
    if config_params['INFER_ARGS']['TARP']:
        ecp_bs, alpha = run_tarp_test(
            val_x, val_theta,
            posterior, 
            num_samples=3000,
            used_param_labels=[0,3],
            bootstrap=True
        )

        k_sigma = [1, 2, 3]

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ax.plot([0, 1], [0, 1], ls='--', color='k', label = "Ideal case")
        ax.plot(alpha, ecp_bs.mean(axis=0), c='b', label='TARP')
        for k in k_sigma:
            ax.fill_between(alpha, ecp_bs.mean(axis=0) - k * ecp_bs.std(axis=0), ecp_bs.mean(axis=0) + k * ecp_bs.std(axis=0), alpha = 0.2, color='b')
        ax.legend()
        ax.set_ylabel("Expected Coverage")
        ax.set_xlabel("Credibility Level")
        fig.savefig(os.path.join(result_dir, f"TARP_om_s8.png"), dpi=300)