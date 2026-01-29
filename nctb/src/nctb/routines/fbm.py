'''
Calculate first baroclinic mode from averaged profiles
'''

import numpy as np
import xarray as xr
import scipy.interpolate as spinterp
import scipy.integrate as spi

import metpy.calc as mpcalc
from metpy.units import units
import metpy.constants as consts
import pint

from nctb.io import CESM2VarEns



@units.wraps(units.kilopascal, 
             (units.degC, None))
def calc_e_s(T, method='Buck'):
    # https://en.wikipedia.org/wiki/Vapour_pressure_of_water
    if method == 'Tetens':
        x = 17.67 * T / (T + 243.04)
        return 0.61094 * np.exp(x)
    
    elif method == 'Buck':
        x = 18.678 - T / 234.5
        y = T / (257.14 + T)
        return 0.61121 * np.exp(x * y)


@units.wraps(units.dimensionless, 
             (units.kilopascal, units.kilopascal))
def calc_q_s(e_s, P):
    # Vallis 2nd ed., pg. 676
    return consts.epsilon * e_s / P


@units.wraps(units.dimensionless, 
             (units.kelvin, units.dimensionless))
def calc_q_t(T, q_s):
    # Wills et al. 2017 (A2)
    T = T * units.kelvin

    A = consts.Lv * consts.Lv / (consts.Cp_d * consts.Rv)
    B = q_s / (T*T)
    C = 1 + (consts.Rv / consts.Rd - 1) * q_s
    return A * B * C
    

@units.wraps(units.dimensionless, 
            (units.hectopascal, units.hectopascal))
def calc_z_t(P, P_s):
    # Wills et al. 2017 (A3)
    A = - consts.Rd / consts.Cp_d
    B = np.log(P / P_s)
    return A * B


def calc_A1(q_t, z_t, i_lcl, correct_below_lcl=True, P=None):
    # Wills et al. 2017 (A5)
    A = 1 + q_t + z_t
    A1 = A[i_lcl] / A

    if correct_below_lcl:
        if P is None:
            raise ValueError('to correct below LCL, must provide P')
        A1[:i_lcl] = (P[:i_lcl] / P[i_lcl])**consts.kappa.magnitude

    return A1


def calc_A1plus(A1, P):
    AP = A1 / P
    return spi.cumulative_trapezoid(AP, P, initial=0)


def int_lims(y, x, lims):
    return spi.trapezoid(y[lims], x[lims])


def calc_V1(A1plus, P, i_tpp):
    P_diff = P[i_tpp - 1] - P[0]
    C = int_lims(A1plus, P, lims=slice(0, i_tpp)) / P_diff
    return A1plus - C


def calc_omega(V1, P, PS):
    return spi.cumulative_trapezoid(V1, P, initial=0) / PS


def find_pressure_idx(P, P0):
    # assume pressure decreasing, find idx of P_0
    i = np.searchsorted(P, P0, sorter=np.arange(len(P)-1, -1, -1))
    return len(P) - i


def calc_lapse_rate_P(T, P):
    z = mpcalc.pressure_to_height_std(P)
    lapse_rate = np.diff(T) / np.diff(z)
    return lapse_rate


def calc_lapse_rate_Z(T, Z):
    lapse_rate = np.diff(T) / np.diff(Z)
    return lapse_rate


def find_tropopause_idx(T, P, lapse_rate_limit=-2, Z=None):
    # assume pressure decreasing
    # where dT/dz > -2 K/km
    lapse_rate_limit *= units.kelvin / units.kilometer

    # search only above 600 hPa 
    i_low = find_pressure_idx(P, 600 * units.hectopascal)

    if Z is not None:
        lapse_rate = calc_lapse_rate_Z(T[i_low:], Z[i_low:])
    else:
        lapse_rate = calc_lapse_rate_P(T[i_low:], P[i_low:])
    
    i = np.argwhere(lapse_rate > lapse_rate_limit)[0][0]

    return i_low + i


def find_tropopause_idx_coldpoint(T, P, Z=None):
    return np.argmin(T)


def find_lcl_idx(T, P, P_lcl):
    # assume pressure decreasing
    return find_pressure_idx(P, P_lcl)


def first_baroclinic_mode(
        T, P, PS, P_lcl=850 * units.hectopascal, 
        return_A1=False, Z=None, with_coldpoint=True,
        return_tpp=True,
    ):
    # all should be numpy arrays with defined pint units
    input = [T, P, PS, P_lcl]
    for x in input:
        if not isinstance(x, pint.Quantity):
            raise TypeError('inputs must be of type pint.Quantity')
    
    def check(x, base_unit):
        if not x.check(base_unit):
            raise ValueError('invalid type')
    
    check(T, '[temperature]')
    for x in input[1:]:
        check(x, '[pressure]')

    # convert to consistent units 
    T = T.to('kelvin')
    P = P.to('hectopascal')
    PS = PS.to('hectopascal')

    if Z is not None:
        check(Z, '[length]')
        Z = Z.to('meter')

    # ensure decreasing pressure coordinates (assume sorted)
    has_flipped = False
    if np.all(P[1:] >= P[:-1]):
        T = T[::-1]
        P = P[::-1]

        if Z is not None:
            Z = Z[::-1]
        
        has_flipped = True


    # saturation specific pressure and humidity
    e_s = calc_e_s(T, method='Buck')
    q_s = calc_q_s(e_s, P)

    # dq/dT and dz/dT
    q_t = calc_q_t(T, q_s)
    z_t = calc_z_t(P, PS)

    if with_coldpoint:
        i_tpp = find_tropopause_idx_coldpoint(T, P, Z=Z)
    else:
        i_tpp = find_tropopause_idx(T, P, Z=Z)
    
    i_lcl = find_lcl_idx(T, P, P_lcl)

    A1 = calc_A1(q_t, z_t, i_lcl, P=P) # give pressure here
    A1plus = calc_A1plus(A1, P)
    V1 = calc_V1(A1plus, P.magnitude, i_tpp)
    omega = calc_omega(V1, P, PS)

    if has_flipped:
        if return_A1:
            return q_t[::-1], A1[::-1], omega.magnitude[::-1]
        else:
            return omega.magnitude[::-1]
    else:
        if return_A1:
            return q_t, A1, omega.magnitude
        else:
            return omega.magnitude


def interp_levs(P, Y, N=250, linear=True, P_new=None):
    if P[0] >= P[-1]:
        raise ValueError('pressure must be increasing')

    if P_new is None:
        P_new = np.linspace(P[0], P[-1], N)

    if linear:
        Y_new = np.interp(P_new, P, Y)
    else:
        f = spinterp.interp1d(P, Y, kind='cubic', assume_sorted=False)
        Y_new = f(P_new)

    return P_new, Y_new


def fbm_single_axis(P, T, Z, PS, N=1000):
    linear_interp = False
    P_interp, T_interp = interp_levs(P, T, N=N, linear=linear_interp)
    _, Z_interp = interp_levs(P, Z, N=N, linear=linear_interp)

    T_interp = T_interp * units.kelvin
    P_interp = P_interp * units.hectopascal
    PS = PS * units.pascal
    Z_interp = Z_interp * units.meter

    omega = first_baroclinic_mode(T_interp, P_interp, PS, Z=Z_interp, with_coldpoint=True)
    tpp_idx = find_tropopause_idx_coldpoint(T_interp, P_interp, Z=Z_interp)
    tpp = P_interp[tpp_idx]

    _, omega_interp = interp_levs(P_interp, omega, linear=linear_interp, P_new=P)
    return omega_interp, tpp.magnitude


def calc_fbm(T, Z3, PS, omega_mode_name='OMEGAMODE', tpp_name='TROPOPAUSE'):
    # interp -> vectorize over non-core dims -> back into ds
    P = T.lev

    ds_omega, ds_tpp = xr.apply_ufunc(
        fbm_single_axis,
        P, T, Z3, PS,
        input_core_dims=[['lev']]*3 + [[]],
        output_core_dims=[['lev'], []],
        vectorize=True,
        output_dtypes=[np.float64, np.float64],
        dask='parallelized'
    )
    ds_omega.name = omega_mode_name
    ds_tpp.name = tpp_name

    ds = xr.Dataset({
        'T': T,
        'Z': Z3,
        'PS': PS,
        omega_mode_name: ds_omega,
        tpp_name: ds_tpp
    })

    return ds


def fbm_tropics(T, Z3, PS):
    def sel(ds: xr.DataArray):
        ds = ds.sel(lat=slice(-30, 30))
        ds = ds.mean(dim=['lat', 'lon'])
        ds = ds.groupby('time.season').mean(dim='time')
        return ds
    
    return calc_fbm(sel(T), sel(Z3), sel(PS))


def fbm_tropics_monthly(T, Z3, PS):
    def sel(ds: xr.DataArray):
        ds = ds.sel(lat=slice(-30, 30))
        ds = ds.mean(dim=['lat', 'lon'])
        return ds
    
    return calc_fbm(sel(T), sel(Z3), sel(PS))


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
# User defined tropopause    #
#----------------------------#


def first_baroclinic_mode_tpp(
        T, P, PS, P_tpp,
        P_lcl=850 * units.hectopascal, 
        return_A1=False, 
    ):
    # all should be numpy arrays with defined pint units
    input = [T, P, PS, P_tpp, P_lcl]
    for x in input:
        if not isinstance(x, pint.Quantity):
            raise TypeError('inputs must be of type pint.Quantity')
    
    def check(x, base_unit):
        if not x.check(base_unit):
            raise ValueError('invalid type')
    
    check(T, '[temperature]')
    for x in input[1:]:
        check(x, '[pressure]')

    # convert to consistent units 
    T = T.to('kelvin')
    P = P.to('hectopascal')
    PS = PS.to('hectopascal')
    P_tpp = P_tpp.to('hectopascal')

    # ensure decreasing pressure coordinates (assume sorted)
    has_flipped = False
    if np.all(P[1:] >= P[:-1]):
        T = T[::-1]
        P = P[::-1]
        
        has_flipped = True


    # saturation specific pressure and humidity
    e_s = calc_e_s(T, method='Buck')
    q_s = calc_q_s(e_s, P)

    # dq/dT and dz/dT
    q_t = calc_q_t(T, q_s)
    z_t = calc_z_t(P, PS)

    i_tpp = find_pressure_idx(P, P_tpp)
    i_lcl = find_pressure_idx(P, P_lcl)

    A1 = calc_A1(q_t, z_t, i_lcl, P=P) # give pressure here
    A1plus = calc_A1plus(A1, P)
    V1 = calc_V1(A1plus, P.magnitude, i_tpp)
    omega = calc_omega(V1, P, PS)

    if has_flipped:
        if return_A1:
            return q_t[::-1], A1[::-1], omega.magnitude[::-1]
        else:
            return omega.magnitude[::-1]
    else:
        if return_A1:
            return q_t, A1, omega.magnitude
        else:
            return omega.magnitude


def fbm_single_axis_tpp(P, T, PS, P_tpp, N=1000):
    if np.isnan(P_tpp):
        print('tpp is nan')
        return np.full_like(P, np.nan, dtype=np.float64)

    linear_interp = False
    P_interp, T_interp = interp_levs(P, T, N=N, linear=linear_interp)

    T_interp = T_interp * units.kelvin
    P_interp = P_interp * units.hectopascal
    PS = PS * units.pascal
    P_tpp = P_tpp * units.hectopascal

    omega = first_baroclinic_mode_tpp(T_interp, P_interp, PS, P_tpp)

    _, omega_interp = interp_levs(P_interp, omega, linear=linear_interp, P_new=P)
    return omega_interp


def calc_fbm_tpp(T, PS, P_tpp, omega_mode_name='OMEGAMODE', tpp_name='TROPOPAUSE'):
    # interp -> vectorize over non-core dims -> back into ds
    P = T.lev

    ds_omega = xr.apply_ufunc(
        fbm_single_axis_tpp,
        P, T, PS, P_tpp,
        input_core_dims=[['lev']]*2 + [[]]*2,
        output_core_dims=[['lev']],
        vectorize=True,
        output_dtypes=[np.float64],
        dask='parallelized'
    )
    ds_omega.name = omega_mode_name

    ds = xr.Dataset({
        'T': T,
        'PS': PS,
        'P_tpp': P_tpp,
        omega_mode_name: ds_omega
    })

    return ds