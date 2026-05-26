import os, sys
import json
import pickle
import torch

from utils import load_data_from_cache, SummaryNet, apply_scale_cut

from sbi.utils import BoxUniform, RestrictedPrior
from sbi.inference import NPE, NPSE, NLE, FMPE
from sbi.neural_nets import posterior_nn, likelihood_nn, posterior_flow_nn

from sbi.analysis import plot_summary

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
    print(f"HOD: {HOD}")

    sample_type = config_params['GENERAL']['sample_type'] 
    infer_type = config_params['GENERAL']['infer_type']
    ofilebase = config_params['GENERAL']['ofilebase']
    cache_dirbase = config_params['GENERAL']['cache_dir'] 
    cache_dir = os.path.join(cache_dirbase, sample_type) ## cache dir

    ### make results dictionary
    if infer_type == "NPE":
        result_dir = f"./results/{infer_type}_real_prior/{ofilebase}/" ## result dir
    if infer_type == "NPSE" or infer_type == "FMPE":
        result_dir = f"./results/{infer_type}_uniform_prior/{ofilebase}/" ## result dir
    if infer_type == "NLE":
        result_dir = f"./results/{infer_type}/{ofilebase}/"

    if not os.path.isdir(result_dir):
        os.makedirs(result_dir)

    ### specify parameter infos
    if not HOD:
        param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w']
        if sample_type == "narrow":
            prior_low = [0.15, 0.04, 0.93, 0.5, 0.65, -1.25]
            prior_high = [0.45, 0.05, 1.00, 1.3, 0.75, -0.75]
            def constraint(x):
                # x: tensor of shape (..., 6)
                x0, x1 = x[..., 0], x[..., 3]
                return (2.5*x0 + x1 > 1.27) & (2.5*x0 + x1 < 1.80)
            
        if sample_type == "all":
            raise NotImplementedError

    else:
        param_names = ['Om', 'Ob', 'ns', 's8', 'h', 'w0', 'logMcut', 'sigma_logM', 'logM1', 'k', 'alpha']
        if sample_type == "narrow":
            prior_low = [0.15, 0.04, 0.93, 0.5, 0.65, -1.25, 12.5, 0.0, 12.5, 0.0, 0.0]
            prior_high = [0.45, 0.05, 1.00, 1.3, 0.75, -0.75, 13.5, 3.0, 15, 10.0, 2.0]
            def constraint(x):
                # x: tensor of shape (..., 6)
                x0, x1 = x[..., 0], x[..., 3]
                return (2.5*x0 + x1 > 1.27) & (2.5*x0 + x1 < 1.80)
            
        if sample_type == "all":
            raise NotImplementedError

    ### specify sbi network setups
    # model = "zuko_nsf"
    model = config_params['TRAIN_ARGS']['model']
    if model == "zuko_maf":
        model_args = {
            'hidden_features': config_params['TRAIN_ARGS']['hidden_features'],
            'num_transforms': config_params['TRAIN_ARGS']['num_transforms']
        }
        # hidden_features = config_params['TRAIN_ARGS']['hidden_features']
        # num_transforms = config_params['TRAIN_ARGS']['num_transforms']
    if model == "transformer":
        model_args = {
            'hidden_features': config_params['TRAIN_ARGS']['hidden_features'],
            'num_layers': config_params['TRAIN_ARGS']['num_layers'],
            'num_heads': config_params['TRAIN_ARGS']['num_heads']
        }
        # hidden_features = config_params['TRAIN_ARGS']['hidden_features']
        # num_layers = config_params['TRAIN_ARGS']['num_layers']
        # num_heads  = config_params['TRAIN_ARGS']['num_heads']

    training_args = {
        'training_batch_size': config_params['TRAIN_ARGS']['batch_size'],
        'learning_rate': config_params['TRAIN_ARGS']['lr'],
        'stop_after_epochs': config_params['TRAIN_ARGS']['stop_after_epoch']
    }
    # batch_size = config_params['TRAIN_ARGS']['batch_size']
    # lr = config_params['TRAIN_ARGS']['lr']
    # stop_after_epoch = config_params['TRAIN_ARGS']['stop_after_epoch']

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

    # =================  multi stats  ================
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

    ### define prior
    param_prior_low = torch.tensor(prior_low).to(device)
    param_prior_high = torch.tensor(prior_high).to(device)
    sbi_prior = BoxUniform(low=param_prior_low, high=param_prior_high)
    sbi_prior_restrict = RestrictedPrior(sbi_prior, accept_reject_fn=constraint, device=device)

    # test_samples = sbi_prior_restrict.sample(sample_shape=(1000,))
    # test_samples_npy = test_samples.detach().cpu().numpy()
    # from matplotlib import pyplot as plt
    # plt.scatter(test_samples_npy[:,0], test_samples_npy[:,2], s=1)
    # plt.savefig("test_restrict_prior.png", dpi=400)

    ### specify inference model
    if infer_type == "NPE":
        embedding_net = SummaryNet(input_dim=train_x.shape[-1])

        density_estimator_build_fun = posterior_nn(
            model = model, **model_args
            # embedding_net=embedding_net
        )
        # inference = NPE(density_estimator=density_estimator_build_fun, device=device, prior=sbi_prior)
        inference = NPE(density_estimator=density_estimator_build_fun, device=device, prior=sbi_prior_restrict)

    if infer_type == "NLE":
        density_estimator_build_fun = likelihood_nn(
            model = model, **model_args
            # embedding_net=embedding_net
        )
        inference = NLE(density_estimator=density_estimator_build_fun, device=device)
    
    if infer_type == "NPSE":
        inference = NPSE(prior=sbi_prior, sde_type='ve', device=device)
    
    if infer_type == "FMPE":
        net_builder = posterior_flow_nn(
            model=model, **model_args
        )
        inference = FMPE(prior=sbi_prior, vf_estimator=net_builder, device=device)

    ### training
    print("="*70)
    print(f"Data shape: param -> {train_theta.shape}; data vector -> {train_x.shape}")
    print("="*70)
    inference.append_simulations(train_theta, train_x, data_device=device)
    inference.train(**training_args)

    ### save results

    fig, _ = plot_summary(
        inference,
        tags=["training_loss", "validation_loss"],
        figsize=(10, 2),
        ymin = -13,
        ymax = -3
    )

    fig.savefig(os.path.join(result_dir, "loss.png"), dpi=300)

    ### build posterior
    if infer_type == "NPE" or infer_type == "FMPE":
        posterior = inference.build_posterior()
    if infer_type == "NPSE":
        posterior = inference.build_posterior(sample_with='sde')
    if infer_type == "NLE":
        posterior = inference.build_posterior(prior=sbi_prior)

    ### save the posterior
    ofile = os.path.join(result_dir, f"{infer_type}_posterior.pkl")
    print(f"\nSave to {ofile}")
    with open(ofile, "wb") as f:
        pickle.dump(posterior, f)

    ### save the training args
    train_arg_ofile = os.path.join(result_dir, f"training_args.json")
    model_args.update(training_args)
    with open(train_arg_ofile, "w+") as f:
        json.dump(model_args, f)
