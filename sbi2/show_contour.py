import numpy as np
from getdist import plots, MCSamples
import matplotlib.pyplot as plt
import os

def figure_of_merit(chain):
    """
    Compute the Figure of Merit (FoM) for a 2D parameter constraint.

    Parameters
    ----------
    chain : array_like, shape (N, 2)
        MCMC samples of two parameters.

    Returns
    -------
    fom : float
        Figure of Merit, defined as 1 / sqrt(det(Cov)).
    cov : ndarray, shape (2, 2)
        Covariance matrix of the parameters.
    """
    chain = np.asarray(chain)

    if chain.ndim != 2 or chain.shape[1] != 2:
        raise ValueError("Input chain must have shape (N, 2).")

    # Covariance matrix (rowvar=False: columns are parameters)
    cov = np.cov(chain, rowvar=False)

    # Determinant of covariance matrix
    det_cov = np.linalg.det(cov)

    if det_cov <= 0:
        raise ValueError("Covariance matrix determinant must be positive.")

    fom = 1.0 / np.sqrt(det_cov)

    return fom, cov

def add_MCSamples(samples, MAPs, stats_name, infer_type, sample_file, param_names, param_prior_dict=None, return_truths=False, return_FoM=False, FoMs={}, wHOD=False):
    print(f"Load samples from {sample_file}")

    f = np.load(sample_file)
    npy_sample = f['samples']

    if wHOD:
        npy_sample = npy_sample[:, :6] # Only keep cosmological params

    samples[stats_name+"_"+infer_type] = MCSamples(samples=npy_sample, names=param_names, settings={'ignore_rows': 0.1}, ranges=param_prior_dict)
    MAPs[stats_name+"_"+infer_type] = f['MAP']
    FoM_isample, _ = figure_of_merit(npy_sample[:, [0,3]])
    FoMs[stats_name+"_"+infer_type] = FoM_isample

    return_tuples = (samples, MAPs)
    if return_truths:
        truths = f['truths']
        return_tuples += (truths,)
    
    ### FIXME: Currently only return FoM of (Om, sigma8)
    if return_FoM:
        return_tuples += (FoMs,)

    return return_tuples

    # if return_truths:
    #     truths = f['truths']
    #     return samples, MAP, truths
    # else:
    #     return samples, MAP
    
HOD = True

test_idx = 1

param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w0']

# Load the samples
samples = {}
truths = None

param_prior_dict = {'Om': [0.15, 0.45],
                    'Ob': [0.04, 0.05],
                    'ns': [0.93, 1.00],
                    's8': [0.5, 1.3],
                    'h': [0.65, 0.75],
                    'w0': [-1.25, -0.75]}

### sample specifications
stats_name_list = ['wtheta_cmass_high_ngal_z0.4_0.5', 'wtheta_cmass_high_ngal_z0.5_0.6', 'wtheta_cmass_high_ngal_z0.4_0.5_wtheta_cmass_high_ngal_z0.5_0.6']

infer_type_list = ['NPE','NPE','NPE']
wHOD_list = [True,True,True]
### plot specifications
filled=[True,True,False]
color_list = ["#006FED", "#E03424", "black"]
contour_lw=[2,2,3]

# sample_file_fmt = "results/{}_uniform_prior/{}_narrow/"+f"samples_val{test_idx}.npz"
sample_file_fmt = "results/{}_uniform_prior/{}_narrow/"+f"samples_data.npz"

MAPs = {}
FoMs = {}

for istats, (stats_name, infer_type, wHOD) in enumerate(zip(stats_name_list, infer_type_list, wHOD_list)):
    sample_file = sample_file_fmt.format(infer_type, stats_name)
    if istats == 0:
        # samples, MAPs, truths, FoMs = add_MCSamples(samples, MAPs, stats_name, infer_type, sample_file, param_names, param_prior_dict, return_truths=True, return_FoM=True, FoMs=FoMs, wHOD=wHOD)
        samples, MAPs, FoMs = add_MCSamples(samples, MAPs, stats_name, infer_type, sample_file, param_names, param_prior_dict, return_truths=False, return_FoM=True, FoMs=FoMs, wHOD=wHOD)
    else:
        samples, MAPs, FoMs = add_MCSamples(samples, MAPs, stats_name, infer_type, sample_file, param_names, param_prior_dict, return_FoM=True, FoMs=FoMs, wHOD=wHOD)

### Add truths
markers = {}
# for i in range(6):
#     markers[param_names[i]] = [truths[i]]

### Create a 1D plot
print("Draw figure")
g = plots.get_subplot_plotter()

### Plot the posterior distribution
g.triangle_plot([samples[istats+"_"+iinfer_type] for (istats, iinfer_type) in zip(stats_name_list, infer_type_list)], 
                labels=param_names, 
                legend_labels=[istats+"_"+iinfer_type for (istats, iinfer_type) in zip(stats_name_list, infer_type_list)], 
                filled=filled,
                contour_lw=contour_lw,
                contour_colors=color_list,
                markers=markers
                )

### Add MAPs
# clist = ['k', 'r', 'b']
# for i in range(6):
#     # for istats, stats_name in enumerate(stats_name_list):
#     #     g.subplots[i,i].axvline(MAPs[stats_name][i], color=clist[istats], linestyle='-', lw=1)
#     g.subplots[i,i].axvline(truths[i], color='g', linestyle='--', lw=3)

### Add FoMs
for istats, (istats_name, i_infer_type) in enumerate(zip(stats_name_list, infer_type_list)):
    g.add_text(f"FoM = {FoMs[istats_name+"_"+infer_type]:.2f}", x=0.1, y=0.2-istats*0.06, ax=g.subplots[3,0], color=color_list[istats])

### Add test set sample label
# g.add_text(f"val{test_idx}", x=0.8, y=0.8, ax=g.subplots[0,0])

# Save the plot
# g.export(f"figs/cmp_combine_lowz_cmass_hod_npe_val{test_idx}.png", dpi=400)
g.export(f"figs/cmp_bins_wtheta_cmass_hod_npe_data.png", dpi=400)

# sample_file = f"results/vlens_narrow/samples_val{test_idx}.npz"
# f = np.load(sample_file)
# npy_sample = f['samples']
# truths = f['truths']

# samples['vlens'] = MCSamples(samples=npy_sample, names=param_names, settings={'ignore_rows': 0.1}, ranges=param_prior_dict)
# samples['vlens_wo_prior'] = MCSamples(samples=npy_sample, names=param_names, settings={'ignore_rows': 0.1})

# # Create a 1D plot
# g = plots.get_subplot_plotter()

# # Plot the posterior distribution
# g.triangle_plot([samples['vlens'], samples['vlens_wo_prior']], 
#                 labels=param_names, 
#                 legend_labels=['vlens', 'vlens_wo_prior'], 
#                 filled=[False, False],
#                 contour_ls=['-', '--'],
#                 markers={param_names[i]: truths[i] for i in range(6)})

# # Save the plot
# g.export("figs/cmp_w_wo_prior.png", dpi=400)