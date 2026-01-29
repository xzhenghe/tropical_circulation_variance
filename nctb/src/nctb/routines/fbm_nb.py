'''
Calculate first baroclinic mode from averaged profiles
- use numba to speed up calculations, but no unit checking
'''

import numpy as np
import xarray as xr
import numba as nb
import scipy.interpolate as spinterp



#----------------------------#
# Helpers                    #
#----------------------------#


@nb.njit
def cumulative_trapezoid_nb(y, x, initial):
    res = np.empty_like(y)
    res[0] = initial

    d = x[1:] - x[:-1]
    res[1:] = np.cumsum(d * (y[1:] + y[:-1]) / 2.0)
    return res


@nb.njit
def trapezoid_nb(y, x):
    d = x[1:] - x[:-1]
    return np.sum(d * (y[1:] + y[:-1]) / 2.0)


@nb.guvectorize(
    [(nb.float64[:], nb.float64[:], nb.intp[:])], 
    '(n)->(n),()'
)
def fill_nan_first(A, out, idx):
    out[:] = A
    for i, x in enumerate(A):
        if not np.isnan(x):
            break
    if i > 0:
        out[:i] = A[i]
    idx[0] = i


def fill_nan_first_xr(ds, lev_name='lev'):    
    return xr.apply_ufunc(
        fill_nan_first,
        ds,
        input_core_dims=[[lev_name]],
        output_core_dims=[[lev_name], []],
        output_dtypes=[np.float64, np.intp],
        dask='parallelized'
    )


@nb.guvectorize(
    [(nb.float64[:], nb.float64[:], nb.intp[:])], 
    '(n)->(n),()'
)
def fill_nan_last(A, out, idx):
    out[:] = A
    for i in range(len(A)-1, -1, -1):
        x = A[i]
        if not np.isnan(x):
            break
    if i < len(A) - 1:
        out[i+1:] = A[i]
    idx[0] = i


def fill_nan_last_xr(ds, lev_name='lev'):    
    return xr.apply_ufunc(
        fill_nan_last,
        ds,
        input_core_dims=[[lev_name]],
        output_core_dims=[[lev_name], []],
        output_dtypes=[np.float64, np.intp],
        dask='parallelized'
    )


@nb.guvectorize(
    [(nb.float64[:], nb.bool[:], nb.float64[:])], 
    '(n),()->(n)'
)
def set_nan_if(A, b, out):
    if b:
        out[:] = A
    else:
        out[:] = np.nan


@nb.njit
def find_pressure_idx(P, P0):
    # assume pressure decreasing, find idx of P_0
    i = np.searchsorted(P[::-1], P0)
    return len(P) - i


def interp_levs_xr(P, Y, P_new, lev_name, lev_name_new):
    def _interp(x, y, x_new):
        s = spinterp.make_interp_spline(x, y, axis=-1)
        return s(x_new)
    
    return xr.apply_ufunc(
        _interp,
        P, Y, P_new,
        input_core_dims=[[lev_name]]*2 + [[lev_name_new]],
        output_core_dims=[[lev_name_new]],
        output_dtypes=[np.float64],
        dask='parallelized'
    )


def linspace_like_lev_xr(lev, N, lev_name='lev_new'):
    lev = lev.to_numpy()
    X = np.linspace(lev[0], lev[-1], N)
    return xr.DataArray(
        X, coords={lev_name: X}
    )



#----------------------------#
# 1st baroclinic mode        #
#----------------------------#


@nb.njit
def calc_e_s_nb(T):
    # [K] -> [hPa]
    # https://en.wikipedia.org/wiki/Vapour_pressure_of_water
    T = T - 273.15 # convert to celsius
    x = 18.678 - T / 234.5
    y = T / (257.14 + T)
    e_s = 0.61121 * np.exp(x * y)
    return e_s * 10 # convert to hPa


@nb.njit
def calc_q_s_nb(e_s, P):
    # [hPa, hPa] -> [-]
    # Vallis 2nd ed., pg. 676
    epsilon = 0.6219569100577033
    return epsilon * e_s / P


@nb.njit
def calc_q_t_nb(T, q_s):
    # [K, -] -> [-]
    # Wills et al. 2017 (A2)
    RvdRd = 1.607828426421411 # consts.Rv / consts.Rd, []

    A = 13488279.50518222 # consts.Lv * consts.Lv / (consts.Cp_d * consts.Rv), [K^2]
    B = q_s / (T*T)
    C = 1 + (RvdRd - 1) * q_s
    return A * B * C
    

@nb.njit
def calc_z_t_nb(P, P_s):
    # [hPa, hPa] -> [-]
    # Wills et al. 2017 (A3)
    A = -0.28571428571428564 # consts.Rd / consts.Cp_d, []
    B = np.log(P / P_s)
    return A * B


@nb.njit
def calc_A1_nb(q_t, z_t, i_lcl, P):
    kappa = 0.28571428571428564 # consts.kappa.magnitude

    # Wills et al. 2017 (A5)
    A = 1 + q_t + z_t
    A1 = A[i_lcl] / A
    A1[:i_lcl] = (P[:i_lcl] / P[i_lcl])**kappa
    return A1


@nb.njit
def calc_A1plus_nb(A1, P):
    AP = A1 / P
    return cumulative_trapezoid_nb(AP, P, initial=0)


@nb.njit
def calc_V1_nb(A1plus, P, i_tpp):
    P_diff = P[i_tpp - 1] - P[0]
    C = trapezoid_nb(A1plus[:i_tpp], P[:i_tpp]) / P_diff
    return A1plus - C


@nb.njit
def calc_omega_nb(V1, P, PS):
    return cumulative_trapezoid_nb(V1, P, initial=0) / PS



#----------------------------#
# 1st BM helpers             #
#----------------------------#


def fbm_make_positive_flip(FBM):
    FBM = -FBM
    return FBM.where(FBM > 0, other=0)


def fbm_make_positive(FBM: xr.DataArray):
    if FBM.sel(lev=600, method='nearest').sum() < 0:
        FBM = - FBM
    return FBM.where(FBM > 0, other=0)


def fbm_normalize(FBM: xr.DataArray):
    return FBM / np.sqrt(xr.dot(FBM, FBM, dim='lev'))



#----------------------------#
# Combined functions         #
#----------------------------#

@nb.guvectorize(
    [(
        nb.float64[:], nb.float64[:], # T, P
        nb.float64, nb.float64, nb.float64, # PS, P_tpp, P_lcl
        nb.float64[:] # omega
    )], 
    '(n),(n),(),(),()->(n)'
)
def first_baroclinic_mode_tpp_nb(T, P, PS, P_tpp, P_lcl, omega):
    # assumes pressure coordinates are in DECREASING order
    if np.isnan(P_tpp):
        omega[:] = 0
        return
    
    i_base = 0
    for i, plev in enumerate(P):
        if plev < PS:
            i_base = i
            break

    if P[i_base] < P_lcl:
        omega[:] = 0
        return

    T = T[i_base:]
    P = P[i_base:]
    omega[:i_base] = 0

    # saturation specific pressure and humidity
    e_s = calc_e_s_nb(T)
    q_s = calc_q_s_nb(e_s, P)

    # dq/dT and dz/dT
    q_t = calc_q_t_nb(T, q_s)
    z_t = calc_z_t_nb(P, PS)

    i_tpp = find_pressure_idx(P, P_tpp)
    i_lcl = find_pressure_idx(P, P_lcl)

    A1 = calc_A1_nb(q_t, z_t, i_lcl, P=P) # give pressure here
    A1plus = calc_A1plus_nb(A1, P)
    V1 = calc_V1_nb(A1plus, P, i_tpp)
    omega[i_base:] = calc_omega_nb(V1, P, PS)


def first_baroclinic_mode_tpp_xr(T, P, PS, P_tpp, P_lcl, lev_name='lev'):
    return xr.apply_ufunc(
        first_baroclinic_mode_tpp_nb,
        T, P, PS, P_tpp, P_lcl,
        input_core_dims=[[lev_name]]*2 + [[]]*3,
        output_core_dims=[[lev_name]],
        output_dtypes=[np.float64],
        dask='parallelized'
    )


def fbm_single_axis_tpp(
    P, T, PS, P_tpp, 
    N=1000, 
    lev_name='lev', 
    lev_name_new='lev_new'
):

    P_new = linspace_like_lev_xr(P, N, lev_name_new)[::-1] # interp to decreasing order
    T_fill, T_idx = fill_nan_last_xr(T)
    T_interp = interp_levs_xr(P, T_fill, P_new, lev_name, lev_name_new)

    omega = first_baroclinic_mode_tpp_xr(
        T_interp, P_new, PS, P_tpp, 
        P_lcl=850, lev_name=lev_name_new
    )

    s_flip_lev = {lev_name_new: np.s_[::-1]}
    omega_interp = interp_levs_xr(
        P_new.isel(s_flip_lev), 
        omega.isel(s_flip_lev), 
        P, 
        lev_name_new, 
        lev_name
    )
    return omega_interp


def calc_fbm_tpp(T, PS, P_tpp, N=1000, omega_mode_name='OMEGAMODE', tpp_name='TROPOPAUSE'):
    # interp -> vectorize over non-core dims -> back into ds
    P = T.lev
    ds_omega = fbm_single_axis_tpp(P, T, PS, P_tpp, N=N)
    ds_omega.name = omega_mode_name
    return ds_omega



def fbm_tropics_nb(T, PS, P_tpp):
    def sel(ds: xr.DataArray):
        ds = ds.sel(lat=slice(-30, 30))
        # ds = ds.groupby('time.season').mean(dim='time', skipna=True)
        return ds
    
    return calc_fbm_tpp(sel(T), sel(PS), sel(P_tpp), N=500)