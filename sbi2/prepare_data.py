import os
from utils import *
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

def plot_corner_multi(
    samples_list,
    title=None,
    labels=None,
    colors=None,
    names=None,
    figsize=(12, 12),
    bins=40,
    s=2,
    alpha=0.25,
    hist_alpha=0.35,
    histtype="stepfilled",
):
    """
    Plot a 6-parameter corner plot for multiple sample sets.

    Parameters
    ----------
    samples_list : list of ndarray
        Each element should have shape (N, 6).
    labels : list of str, optional
        Parameter labels, length 6.
    colors : list of str, optional
        Colors for each sample set.
    names : list of str, optional
        Names for legend.
    figsize : tuple, optional
        Figure size.
    bins : int, optional
        Number of bins for 1D histograms.
    s : float, optional
        Scatter point size.
    alpha : float, optional
        Scatter transparency.
    hist_alpha : float, optional
        Histogram transparency.
    histtype : str, optional
        Histogram type, e.g. "step", "stepfilled".

    Returns
    -------
    fig, axes
    """
    if not isinstance(samples_list, (list, tuple)):
        raise TypeError("samples_list must be a list or tuple of ndarray")

    nsample_sets = len(samples_list)
    if nsample_sets == 0:
        raise ValueError("samples_list is empty")

    checked_samples = []
    for k, samples in enumerate(samples_list):
        arr = np.asarray(samples)
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise ValueError(f"samples_list[{k}] must have shape (N, 6)")
        checked_samples.append(arr)

    ndim = 6

    if labels is None:
        labels = [f"$x_{i+1}$" for i in range(ndim)]
    if len(labels) != ndim:
        raise ValueError("labels must have length 6")

    if colors is None:
        default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        colors = [default_colors[i % len(default_colors)] for i in range(nsample_sets)]
    if len(colors) < nsample_sets:
        raise ValueError("colors must have at least as many entries as samples_list")

    if names is None:
        names = [f"set {i+1}" for i in range(nsample_sets)]
    if len(names) < nsample_sets:
        raise ValueError("names must have at least as many entries as samples_list")

    fig, axes = plt.subplots(ndim, ndim, figsize=figsize)

    # global ranges from all sample sets
    mins = np.min(np.vstack(checked_samples), axis=0)
    maxs = np.max(np.vstack(checked_samples), axis=0)
    pads = 0.05 * (maxs - mins + 1e-12)
    mins -= pads
    maxs += pads

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]

            if i == 0 and j == 0 and title is not None:
                ax.set_title(title)

            if i < j:
                ax.axis("off")
                continue

            if i == j:
                # diagonal: 1D histogram
                for samples, color in zip(checked_samples, colors):
                    ax.hist(
                        samples[:, j],
                        bins=bins,
                        range=(mins[j], maxs[j]),
                        density=True,
                        color=color,
                        alpha=hist_alpha,
                        histtype=histtype,
                        linewidth=1.2,
                    )
                ax.set_xlim(mins[j], maxs[j])
                ax.set_yticks([])
                if i < ndim - 1:
                    ax.set_xticklabels([])

            else:
                # lower triangle: scatter
                for samples, color in zip(checked_samples, colors):
                    ax.scatter(
                        samples[:, j],
                        samples[:, i],
                        s=s,
                        alpha=alpha,
                        color=color,
                        edgecolors="none",
                        rasterized=True,
                    )
                ax.set_xlim(mins[j], maxs[j])
                ax.set_ylim(mins[i], maxs[i])

                if i < ndim - 1:
                    ax.set_xticklabels([])
                if j > 0:
                    ax.set_yticklabels([])

            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=12)
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=12)

    # legend
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=colors[k], label=names[k], markersize=6)
        for k in range(nsample_sets)
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=11)
        
    plt.tight_layout(rect=[0, 0, 0.96, 1])
    return fig, axes

''' ================================================================================== '''
### ========================    Load cosmology and HOD parameters   ============================

param_dir = "/home/suchen/Program/SBI_Void/simulator/CosmoGrid/"
wide_narrow_split_cosmo_label = 8963

# cosmo_params, cosmo_labels, hod_params = load_cosmo_hod(os.path.join(param_dir, "hod_5params_dict_high_ngal_wcosmo2_ws8.json"))
# cosmo_params, cosmo_labels, hod_params = load_cosmo_hod(os.path.join(param_dir, "hod_5params_dict_Nsat1000.json"))
cosmo_params, cosmo_labels, hod_params = load_cosmo_hod(os.path.join(param_dir, "hod_5params_dict_free_ngal_cmass.json"))

### separate total sample to wide range and narrow range
wide_slt = cosmo_labels < wide_narrow_split_cosmo_label
narrow_slt = cosmo_labels >= wide_narrow_split_cosmo_label
cosmo_params_wide = np.array(cosmo_params[wide_slt])
cosmo_labels_wide = np.array(cosmo_labels[wide_slt])
hod_params_wide = hod_params[wide_slt]
nSim_wide = len(cosmo_params_wide)

cosmo_params_narrow = np.array(cosmo_params[narrow_slt])
cosmo_labels_narrow = np.array(cosmo_labels[narrow_slt])
hod_params_narrow = hod_params[narrow_slt]
nSim_narrow = len(cosmo_params_narrow)

# fig = plt.figure(figsize=(5,5))
# plt.scatter(cosmo_params_narrow[:,0], cosmo_params_narrow[:,3], s=1)
# x_show = np.linspace(0.15, 0.45, 100)
# plt.plot(x_show, -2.5*x_show + 1.27, c='k', lw=1)
# plt.plot(x_show, -2.5*x_show + 1.80, c='k', lw=1)
# plt.grid()
# plt.xlim(0.15, 0.45)
# plt.ylim(0.5, 1.3)
# plt.savefig("show_om_s8_prior.png", dpi=400)
# ### ========================    Separate training-validation sets   ============================
val_ratio = 0.1
sample_type = "narrow"

if sample_type == "narrow":
    curr_nSim = nSim_narrow
    curr_cosmo_params = cosmo_params_narrow
    curr_cosmo_labels = cosmo_labels_narrow
    curr_hod_params = hod_params_narrow

elif sample_type == "wide":
    curr_nSim = nSim_wide
    curr_cosmo_params = cosmo_params_wide
    curr_cosmo_labels = cosmo_labels_wide
    curr_hod_params = hod_params_wide

elif sample_type == "all":
    curr_nSim = nSim_narrow + nSim_wide
    curr_cosmo_params = cosmo_params
    curr_cosmo_labels = cosmo_labels
    curr_hod_params = hod_params

cache_dir = f"tmp/{sample_type}/"

if not os.path.isdir(cache_dir):
    os.makedirs(cache_dir)

if not os.path.exists(f"{cache_dir}/training_set_labels_{sample_type}.txt"):
    train_sim_label, val_sim_label = sep_train_val(
        curr_nSim, cache_dir, sample_type,
        val_ratio=val_ratio, 
        seed=1114
        )
    
    ### show train -- val figure
    train_sim_cosmos = curr_cosmo_params[train_sim_label]
    val_sim_cosmos   = curr_cosmo_params[val_sim_label]
    fig, axes = plot_corner_multi(
        samples_list=[train_sim_cosmos, val_sim_cosmos],
        title=sample_type,
        labels=[r"$\Omega_m$", r"$\Omega_b$", r"$n_s$", r"$\sigma_8$", r"$h$", r"$w_0$"],
        colors=['orange', 'b'],
        names=['Train', 'Val'],
        alpha=1,
        hist_alpha=1,
        histtype='step',
        bins=20
    )

    fig.savefig(f"{cache_dir}/train_val_samples.png", dpi=400, bbox_inches='tight')

else:
    train_sim_label = np.loadtxt(f"{cache_dir}/training_set_labels_{sample_type}.txt")
    val_sim_label = np.loadtxt(f"{cache_dir}/validation_set_labels_{sample_type}.txt")


### ========================    Load summary statistics   ============================
### input specifications
STATS_WITH_HOD = ["wtheta", "wp", "gammat", "ngal", "monopole", "quadpole", "hexpole"]
stats_name = "hexpole"  ## can be `vlens`, `wtheta`, `gammat`, `cosmic_shear`, 'ngal'
database = "cmass_z0.45_0.6"
data_dir = f"/home/suchen/Program/SBI_Void/simulator/CosmoGrid/{stats_name}/{database}/"
if stats_name == "cosmic_shear":
    fname_fmt = "cosmo_{:06d}_"+f"{stats_name}.npz"
elif stats_name == "cosmic_shear_rots" or stats_name == "cosmic_shear_rots_pure":
    fname_fmt = "cosmo_{:06d}_cosmic_shear_rot{:d}.npz"
elif stats_name == "wp":
    fname_fmt = "cosmo_{:06d}_hod{:d}_"+f"{stats_name}.dat"
elif stats_name == "monopole" or stats_name == "quadpole" or stats_name == "hexpole":
    data_dir = f"/home/suchen/Program/SBI_Void/simulator/CosmoGrid/mpoles/{database}/"
    fname_fmt = "cosmo_{:06d}_hod{:d}_"+f"mpoles.dat"
elif stats_name == "ngal":
    fname_fmt = "cosmo_{:06d}_hod{:d}_"+f"{stats_name}.txt"
else:
    fname_fmt = "cosmo_{:06d}_HOD_{:d}_"+f"{stats_name}.npz"

### output specifications
specify = f"{stats_name}_{database}_{sample_type}"

### alert
print("\n"+"="*60)
print(f"Loading {stats_name}")
print(f"Sample type: {sample_type}")
print(f"Data dir: {data_dir}")
print(f"Data name fmt: {fname_fmt}")
print("="*60+"\n")

if stats_name in STATS_WITH_HOD:
    make_train_val_data_cache_whod(
        train_sim_label, val_sim_label, curr_cosmo_params, curr_cosmo_labels, curr_hod_params,
        stats_name, data_dir, fname_fmt, 
        cache_dir=cache_dir, specify=specify)
    
elif stats_name == "cosmic_shear":
    make_train_val_data_cache(
        train_sim_label, val_sim_label, curr_cosmo_params, curr_cosmo_labels, 
        stats_name, data_dir, fname_fmt, 
        cache_dir=cache_dir, specify=specify)

elif stats_name == "cosmic_shear_rots" or stats_name == "cosmic_shear_rots_pure":
    make_train_val_data_cache(
        train_sim_label, val_sim_label, curr_cosmo_params, curr_cosmo_labels, 
        stats_name, data_dir, fname_fmt, 
        cache_dir=cache_dir, specify=specify,
        nrots=12
        )