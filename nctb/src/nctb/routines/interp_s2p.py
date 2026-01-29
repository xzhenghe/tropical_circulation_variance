import numpy as np
import xarray as xr
from numba import guvectorize, float64


@guvectorize(
    [(float64[:], float64[:], float64[:], float64[:])], 
    '(n),(n),(m)->(m)',
    target='parallel'
)
def interp_s2p_nb(X, P_real, P_sigma, X_interp):
    P_real = np.log(P_real)
    P_sigma = np.log(P_sigma)

    X_new = np.interp(P_sigma, P_real, X)

    P_sfc = P_real[-1]
    for i in range(len(P_real)-1, -1, -1):
        if P_sfc < P_sigma[i]:
            X_new[i] = np.nan
        else:
            break

    X_interp[:] = X_new


def interp_s2p_xr(X, P_real, P_sigma):
    X_interp = xr.apply_ufunc(
        interp_s2p_nb, 
        X, P_real, P_sigma,
        input_core_dims=[
            ['lev'],
            ['lev'],
            ['lev_new']
        ], 
        output_core_dims=[
            ['lev_new']
        ], 
        output_dtypes=[np.float64],
        dask='parallelized',
        keep_attrs=True
    )
    
    X_interp = X_interp.rename(lev_new='lev').assign_coords(lev=P_sigma.data)
    X_interp['lev'].attrs.update({
        'axis': 'Z',
        'positive': 'down',
        'long_name': 'real pressure coordinate',
        'units': 'hPa',
        'standard_name': 'atmosphere_pressure_coordinate'
    })
    
    return X_interp


def interp_s2p(X, PS, interp_coefs):
    A = (interp_coefs['hyam'] * interp_coefs['P0']) / 100
    B = interp_coefs['hybm'] / 100
    
    lev_real = A + B * PS
    lev_sigma = interp_coefs['lev']

    ds_interp = interp_s2p_xr(X, lev_real, lev_sigma)
    return ds_interp