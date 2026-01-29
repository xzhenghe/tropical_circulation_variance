'''
Calculate GMS using FBM
'''

import xarray as xr
from nctb.routines.fbm import fbm_make_positive


c_p = 1004 # J/kg/K
L_v = 2264e3 # J/kg
g = 9.80665 # m/s^2


## Overall GMS

def calc_MSE(T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray):
    return c_p * T + L_v * Q + g * Z3


def calc_GMS_dpMSE(
    T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray, FBM: xr.DataArray, 
    time_mean=True
):
    MSE = calc_MSE(T, Q, Z3)
    dp_MSE = MSE.differentiate(coord='lev')

    if time_mean:
        dp_MSE_season = dp_MSE.groupby('time.season').mean('time')
    else:
        dp_MSE_season = dp_MSE
    
    FBM_dp_MSE = (FBM * dp_MSE_season).fillna(0)
    GMS = -FBM_dp_MSE.integrate(coord='lev') / FBM.max(dim='lev')
    return GMS, dp_MSE_season


def calc_gms(
    T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray, FBM: xr.DataArray, 
    GMS_name='GMS', dp_MSE_name='dpMSE',
    time_mean=True
):
    FBM = fbm_make_positive(FBM)
    GMS, dp_MSE = calc_GMS_dpMSE(T, Q, Z3, FBM, time_mean=time_mean)

    GMS.name = GMS_name
    dp_MSE.name = dp_MSE_name

    ds = xr.Dataset(
        data_vars={
            GMS_name: GMS,
            dp_MSE_name: dp_MSE
        }
    )
    return ds


## GMS components

def calc_MSE_components(T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray):
    T_e = c_p * T
    Q_e = L_v * Q 
    Z3_e = g * Z3
    return T_e, Q_e, Z3_e


def diff_int_FBM(X, FBM):
    X_dp = X.differentiate(coord='lev')
    FBM_X_dp = (FBM * X_dp).fillna(0)

    FBM_max = FBM.max(dim='lev')
    FBM_max = FBM_max.where(FBM_max != 0)

    GMS = -FBM_X_dp.integrate(coord='lev') / FBM_max
    return GMS


def calc_GMS_components(
    T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray, FBM: xr.DataArray, 
    GMS_name='GMS', GMS_T_name='GMS_T', GMS_Q_name='GMS_Q', GMS_Z3_name='GMS_Z3',
    time_mean=False, fbm_positive=False
):
    if not fbm_positive:
        FBM = fbm_make_positive(FBM)
    T_e, Q_e, Z3_e = calc_MSE_components(T, Q, Z3)

    GMS_T = diff_int_FBM(T_e, FBM)
    GMS_Q = diff_int_FBM(Q_e, FBM)
    GMS_Z3 = diff_int_FBM(Z3_e, FBM)
    GMS = GMS_T + GMS_Q + GMS_Z3

    GMS.name = GMS_name
    GMS_T.name = GMS_T_name
    GMS_Q.name = GMS_Q_name
    GMS_Z3.name = GMS_Z3_name

    ds = xr.Dataset(
        data_vars={
            GMS_name: GMS,
            GMS_T_name: GMS_T,
            GMS_Q_name: GMS_Q,
            GMS_Z3_name: GMS_Z3,
        }
    )
    return ds


## Storage

def calc_storage(
    T: xr.DataArray, Q: xr.DataArray, Z3: xr.DataArray,
    MSE_int_name='MSE_int', MSE_diff_name='MSE_diff', time_mean=True
):
    MSE = calc_MSE(T, Q, Z3)
    MSE_int = MSE.integrate('lev') / g
    MSE_diff = MSE_int.diff('time') / MSE_int.time.diff('time').dt.total_seconds()

    MSE_int.name = MSE_int_name
    MSE_diff.name = MSE_diff_name

    ds = xr.Dataset(
        data_vars={
            MSE_int_name: MSE_int.isel(time=slice(1, None)),
            MSE_diff_name: MSE_diff
        }
    )
    return ds