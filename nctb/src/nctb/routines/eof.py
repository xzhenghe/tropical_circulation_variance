'''
Calculate EOF modes and projections
- input desired 1st EOF mode 
- project data onto that mode 
- calculate the variance explained
'''

import numpy as np
import xarray as xr
from numba import guvectorize, float64
from nctb.routines.fbm import fbm_make_positive, fbm_normalize


@guvectorize(
    [(float64[:,:], float64[:], 
      float64[:], float64[:], float64[:])], 
    '(t,l),(l)->(l),(),()', 
    target='parallel'
)
def calc_eof_gridpoint(
    OMEGA, FBM, 
    PROJECTED_VAR, FBM_VAR, TOTAL_VAR
):
    n = OMEGA.shape[0] - 1

    pcs = np.dot(OMEGA, FBM)
    PROJECTED_VAR[:] = np.var(pcs) * np.square(FBM)

    covar = (OMEGA.T @ OMEGA) / n
    FBM_VAR[0] = FBM.T @ covar @ FBM
    TOTAL_VAR[0] = np.trace(covar)


def calc_eof(OMEGA, FBM):
    names = ['PROJECTED_VAR', 'FBM_VAR', 'TOTAL_VAR']
    ds_all = xr.apply_ufunc(
        calc_eof_gridpoint,
        OMEGA, FBM, 
        input_core_dims=[['time', 'lev'], ['lev']],
        output_core_dims=[['lev'], [], []],
        dask='parallelized',
        output_dtypes=[np.float64]*3,
        dask_gufunc_kwargs={'allow_rechunk': True}
    )
    data_vars = {}
    for da, name in zip(ds_all, names):
        da.name = name
        data_vars[name] = da

    ds = xr.Dataset(data_vars)
    return ds


def calc_eof_season(OMEGA: xr.DataArray, FBM: xr.DataArray, OMEGA_ensmean: xr.DataArray):
    OMEGA_anom = (OMEGA - OMEGA_ensmean).fillna(0)
    FBM = fbm_normalize(fbm_make_positive(FBM))

    seasons = []
    ds_eof_all = []
    OMEGA_gb = OMEGA_anom.groupby('time.season')
    for season, OMEGA_season in OMEGA_gb:
        FBM_season = FBM.sel(season=season)
        ds_eof = calc_eof(OMEGA_season, FBM_season)
        ds_eof_all.append(ds_eof)
        seasons.append(season)

    season_dim = xr.DataArray(data=seasons, dims=['season'])
    ds = xr.concat(ds_eof_all, dim=season_dim)
    return ds