import json
from functools import partial
import numpy as np
from astropy.table import Table
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import os
import torch

class CosmoGridData(object):
    def __init__(self, narrow_wide_split=8963, whod=False):
        self.narrow_wide_split = narrow_wide_split

        self.cosmo_label_params_narrow = {}
        self.cosmo_label_params_wide = {}

        if whod:
            self.WHOD = True
        else:
            self.WHOD = False

        self.nSim_wide = 0
        self.nSim_narrow = 0

        self.train_cosmo_label_params_narrow = None
        self.train_cosmo_label_params_wide = None

        self.val_cosmo_label_params_narrow = None
        self.val_cosmo_label_params_wide = None

        self.train_data_vectors_narrow = {}
        self.val_data_vectors_narrow = {}

        self.train_data_vectors_wide = {}
        self.val_data_vectors_wide = {}

    def load_params(self, fname):
        if self.WHOD:
            self.load_cpar_hod_par(fname)
        else:
            self.load_cpar(fname)

    def load_cpar(self, cpar_file):
        if self.WHOD:
            raise ValueError("WHOD is True, need use `load_cpar_hod_par`")
        if not os.path.exists(cpar_file):
            raise ValueError(f"File `{cpar_file}` not found")
        with open(cpar_file, "r") as f:
            cosmo_tot_dict = json.load(f)

        for icosmo_str in cosmo_tot_dict.keys():
            if int(icosmo_str[5:]) < self.narrow_wide_split:
                self.cosmo_label_params_wide[icosmo_str] = np.append([
                    cosmo_tot_dict[icosmo_str]['Om'],
                    cosmo_tot_dict[icosmo_str]['Ob'],
                    cosmo_tot_dict[icosmo_str]['ns'],
                    cosmo_tot_dict[icosmo_str]['s8'],
                    cosmo_tot_dict[icosmo_str]['h'],
                    cosmo_tot_dict[icosmo_str]['w'],
                ])
            else:
                self.cosmo_label_params_narrow[icosmo_str] = np.append([
                    cosmo_tot_dict[icosmo_str]['Om'],
                    cosmo_tot_dict[icosmo_str]['Ob'],
                    cosmo_tot_dict[icosmo_str]['ns'],
                    cosmo_tot_dict[icosmo_str]['s8'],
                    cosmo_tot_dict[icosmo_str]['h'],
                    cosmo_tot_dict[icosmo_str]['w'],
                ])

        self.nSim_wide = len(self.cosmo_label_params_wide.keys())
        self.nSim_narrow = len(self.cosmo_label_params_narrow.keys())

    def load_cpar_hod_par(self, cpar_hpar_file):
        if not self.WHOD:
            raise ValueError("WHOD is False, need use `load_cpar`")
        if not os.path.exists(cpar_hpar_file):
            raise ValueError(f"File `{cpar_hpar_file}` not found")
        with open(cpar_hpar_file, "r") as f:
            cosmo_hod_dict = json.load(f)

        for icosmo, icosmo_str in enumerate(cosmo_hod_dict.keys()):
            if len(cosmo_hod_dict[icosmo_str]) > 0:
                if int(icosmo_str[5:]) < self.narrow_wide_split:
                    self.cosmo_label_params_wide[icosmo_str] = {}
                    cpar = np.array([
                        cosmo_hod_dict[icosmo_str]['cpar']['Om'],
                        cosmo_hod_dict[icosmo_str]['cpar']['Ob'],
                        cosmo_hod_dict[icosmo_str]['cpar']['ns'],
                        cosmo_hod_dict[icosmo_str]['cpar']['s8'],
                        cosmo_hod_dict[icosmo_str]['cpar']['H0']/100,
                        cosmo_hod_dict[icosmo_str]['cpar']['w0'],
                    ])
                    for ihod in range(10):
                        hpar = cosmo_hod_dict[icosmo_str][f'HOD{ihod}'][:-1]
                        self.cosmo_label_params_wide[icosmo_str][f"_HOD{ihod}"] = np.append(cpar, hpar)

                else:
                    self.cosmo_label_params_narrow[icosmo_str] = {}
                    cpar = np.array([
                        cosmo_hod_dict[icosmo_str]['cpar']['Om'],
                        cosmo_hod_dict[icosmo_str]['cpar']['Ob'],
                        cosmo_hod_dict[icosmo_str]['cpar']['ns'],
                        cosmo_hod_dict[icosmo_str]['cpar']['s8'],
                        cosmo_hod_dict[icosmo_str]['cpar']['H0']/100,
                        cosmo_hod_dict[icosmo_str]['cpar']['w0'],
                    ])
                    for ihod in range(10):
                        hpar = cosmo_hod_dict[icosmo_str][f'HOD{ihod}'][:-1]
                        self.cosmo_label_params_narrow[icosmo_str][f"_HOD{ihod}"] = np.append(cpar, hpar)

        self.nSim_narrow = len(self.cosmo_label_params_narrow.keys())
        self.nSim_wide = len(self.cosmo_label_params_wide.keys())

    def split_train_val(self, val_ratio=0.1, seed=1329):
        data_dict_wide = self.cosmo_label_params_wide
        data_dict_narrow = self.cosmo_label_params_narrow

        self.train_cosmo_label_params_wide, self.val_cosmo_label_params_wide = self.__split_by_cosmo(
            data_dict_wide,
            val_ratio, seed, 
        )

        self.train_cosmo_label_params_narrow, self.val_cosmo_label_params_narrow = self.__split_by_cosmo(
            data_dict_narrow,
            val_ratio, seed, 
        )

    def __split_by_cosmo(data_dict, test_size=0.2, random_state=42):
        all_cosmos = list(data_dict.keys())

        train_cosmos, val_cosmos = train_test_split(
            all_cosmos, 
            test_size=test_size,
            random_state=random_state
        )

        train_dict = {k: data_dict[k] for k in train_cosmos}
        val_dict   = {k: data_dict[k] for k in val_cosmos}

        return train_dict, val_dict

    def load_data(fname, ftype='txt', xcol=None, dcol=1, xcolname=None, dcolname='ds'):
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
            if xcolname is None:
                f = np.load(fname)
                data = f[dcolname]
                return data
            else:
                f = np.load(fname)
                x = f[xcolname]
                data = f[dcolname]
                return data, x

    def load_data_intermediate(self, cosmo_label_par_dict, load_func, fname_fmt):
        tmp_dict = {}
        for icosmo_str in cosmo_label_par_dict.keys():
            tmp_dict[icosmo_str] = {}
            try:
                tmp_dict[icosmo_str] = load_func(fname_fmt.format(icosmo_str))
            except:
                continue

        return tmp_dict

    def load_data_whod_intermediate(self, cosmo_label_par_dict, load_func, fname_fmt):
        tmp_dict = {}
        for icosmo_str in cosmo_label_par_dict.keys():
            tmp_dict[icosmo_str] = {}
            for ihod in range(10):
                try:
                    tmp_dict[icosmo_str][f"HOD{ihod}"] = load_func(fname_fmt.format(icosmo_str, ihod))
                except:
                    continue

        return tmp_dict

    def load_void_lensing_data(self, fname_fmt, **kwargs):
        ### TODO: apply cut
        load_func = partial(
            self.load_data,
            ftype='fits',
            dcolname='ds'
        )
        if self.WHOD:
            self.train_data_vectors_narrow['vlens'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vlens'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vlens'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vlens'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )

        else:
            self.train_data_vectors_narrow['vlens'] = self.load_data_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vlens'] = self.load_data_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vlens'] = self.load_data_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vlens'] = self.load_data_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )

    def load_void_size_func_data(self, fname_fmt, **kwargs):
        ### TODO: apply cut
        load_func = partial(
            self.load_data,
            ftype='npz',
            dcolname='fRv'
        )
        if self.WHOD:
            self.train_data_vectors_narrow['vsf'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vsf'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vsf'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vsf'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )

        else:
            self.train_data_vectors_narrow['vsf'] = self.load_data_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vsf'] = self.load_data_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vsf'] = self.load_data_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vsf'] = self.load_data_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )

    def load_void_clustering_data(self, fname_fmt, **kwargs):
        ### TODO: apply cut

        def load_func(fname):
            data, x = self.load_data(fname, ftype='txt', xcol=0, dcol=3)
            return x**2 * data

        if self.WHOD:
            self.train_data_vectors_narrow['vclus'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vclus'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vclus'] = self.load_data_whod_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vclus'] = self.load_data_whod_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )

        else:
            self.train_data_vectors_narrow['vclus'] = self.load_data_intermediate(
                self.train_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_narrow['vclus'] = self.load_data_intermediate(
                self.val_cosmo_label_params_narrow,
                load_func,
                fname_fmt
            )
            self.train_data_vectors_wide['vclus'] = self.load_data_intermediate(
                self.train_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
            self.val_data_vectors_wide['vclus'] = self.load_data_intermediate(
                self.val_cosmo_label_params_wide,
                load_func,
                fname_fmt
            )
