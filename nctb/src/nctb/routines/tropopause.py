import math

import numba as nb
import xarray as xr

import numpy as np
from numpy.polynomial import Polynomial


@nb.njit
def linear_interp_nb(x, x0, y0, x1, y1):
    m = (y1 - y0) / (x1 - x0)
    return y0 + (x - x0) * m



#----------------------------------#
# Lapse rate 2K/km                 #
#----------------------------------#


@nb.guvectorize(
    [(nb.float64[:], nb.float64[:], nb.float64, nb.float64[:])], 
    '(n),(n),()->()',
)
def find_intersect(X, Y, Y0, X0):
    # assumes that Y decreases with increasing X
    i1 = -1
    for i in range(len(Y)-1, -1, -1):
        if Y[i] > Y0:
            i1 = i
            break
        elif Y[i] == Y0:
            X0[:] = X[i]
            return

    # if no matches or invalid match found
    if i1 == -1 or i1 == len(Y) - 1:
        X0[:] = np.nan
        return

    i0 = i1 + 1

    X0[:] = linear_interp_nb(Y0, Y[i0], X[i0], Y[i1], X[i1])


def find_tropopause(TdZ, lapse_rate=-2):
    P = TdZ.lev
    assert np.all(np.diff(P.to_numpy()) >= 0)

    tpp = xr.apply_ufunc(
        find_intersect, 
        P, TdZ, lapse_rate,
        input_core_dims=[
            ['lev'],
            ['lev'],
            []
        ], 
        output_core_dims=[[]], 
        output_dtypes=[np.float64],
        dask='parallelized',
        keep_attrs=True
    )
    return tpp



#----------------------------------#
# Lapse rate WMO 2K/km             #
#----------------------------------#


@nb.guvectorize(
    [(
        nb.float64[:], nb.float64[:],  nb.float64, # X, Y, Y0
        nb.float64[:], nb.float64, # Z, Z_lim
        nb.float64[:], nb.bool[:] # X0, is_unique
    )], 
    '(n),(n),(),(n),()->(),()',
)
def find_intersect_check_unique(X, Y, Y0, Z, Z_lim, X0, is_unique):
    # assumes that Y decreases with increasing X
    i1 = -1
    for i in range(len(Y)-1, -1, -1):
        if Y[i] > Y0:
            i1 = i
            break
        elif Y[i] == Y0:
            X0[:] = X[i]
            is_unique[:] = True
            return

    i0 = i1 + 1

    # search before to check if another intersect exists
    is_unique[:] = True
    Z_start = Z[i1]
    for i in range(i1, -1, -1):
        if Z[i] - Z_start > Z_lim:
            # print(i, i1, Z[i] - Z_start)
            break

        if Y[i] < Y0:
            is_unique[:] = False
            break

    X0[:] = linear_interp_nb(Y0, Y[i0], X[i0], Y[i1], X[i1])


def find_tropopause_wmo(TdZ, Z3, lapse_rate=-2, Z_lim=2000):
    P = TdZ.lev
    assert np.all(np.diff(P.to_numpy()) >= 0)

    tpp, is_unique = xr.apply_ufunc(
        find_intersect_check_unique, 
        P, TdZ, lapse_rate, Z3, Z_lim,
        input_core_dims=[
            ['lev'],
            ['lev'],
            [],
            ['lev'],
            []
        ], 
        output_core_dims=[[], []], 
        output_dtypes=[np.float64, np.bool],
        dask='parallelized',
        keep_attrs=True
    )
    ds = xr.Dataset({
        'tpp': tpp,
        'is_unique': is_unique,
    })
    return ds



#----------------------------------#
# Coldpoint (python)               #
#----------------------------------#


def find_minima(X, Y, fit_range=3, deg=3):
    i_min = np.argmin(Y)
    i0 = i_min - fit_range
    i1 = i_min + fit_range + 1

    if i0 < 0:
        raise IndexError('Fit range below minimum')
    if i1 >= len(Y):
        raise IndexError('Fit range above maximum')

    p = Polynomial.fit(X[i0:i1], Y[i0:i1], deg)
    roots = p.deriv().roots()
    root_vals = p(roots)
    return roots[np.argmin(root_vals)]


def find_coldpoint_tpp(T, fit_range=3, deg=3):
    P = T.lev
    assert np.all(np.diff(P.to_numpy()) >= 0)

    tpp = xr.apply_ufunc(
        find_minima, 
        P, T,
        input_core_dims=[
            ['lev'],
            ['lev'],
        ], 
        output_core_dims=[[]], 
        output_dtypes=[np.float64],
        kwargs={'fit_range': fit_range, 'deg': deg},
        dask='parallelized',
        vectorize=True,
        keep_attrs=True
    )
    return tpp



#----------------------------------#
# Polynomial helpers               #
#----------------------------------#
# code from: https://gist.github.com/kadereub/9eae9cff356bb62cdbd672931e8e5ec4?permalink_comment_id=3519457


@nb.njit
def _coeff_mat(x, deg):

    mat_ = np.ones(shape=(x.shape[0],deg + 1))
    mat_[:, 1] = x

    if deg > 1:
        for n in range(2, deg + 1):
            # here, the pow()-function was turned into multiplication, which gave some speedup for me (up to factor 2 for small degrees, ...
            # ... which is the normal application case)
            mat_[:, n] = mat_[:, n-1] * x

    # evaluation of the norm of each column by means of a loop
    scale_vect = np.empty((deg + 1, ))
    for n in range(0, deg + 1):
        
        # evaluation of the column's norm (stored for later processing)
        col_norm = np.linalg.norm(mat_[:, n])
        scale_vect[n] = col_norm
        
        # scaling the column to unit-length
        mat_[:, n] /= col_norm

    return mat_, scale_vect
    
@nb.njit
def _fit_x(a, b, scales):
    # linalg solves ax = b
    det_ = np.linalg.lstsq(a, b)[0]
    # due to the stabilization, the coefficients have the wrong scale, which is corrected now
    det_ /= scales

    return det_

@nb.njit
def polyfit(x, y, deg):
    a, scales_ = _coeff_mat(x, deg)
    p = _fit_x(a, y, scales_)
    return p

@nb.njit
def polyder(p):
    '''Differentiate polynomial p.'''
    d = np.zeros(shape = (p.shape[0] - 1))
    for n in range(d.shape[0]):
        d[n] = (n + 1) * p[n + 1]
    return d

@nb.njit
def polyval(p, x):
    '''Evaluate polynomial p(x) using Horner's Method.

    New numpy.polynomial.Polynomial format:
        p[0] + p[1] * x + p[2] * x^2 + ...
    '''
    result = np.zeros_like(x)
    for coeff in p[::-1]:
        result = x * result + coeff
    return result

@nb.njit
def polyroot(p):
    return np.roots(p[::-1])

@nb.njit
def polyroot_quadratic(p):
    # only returns real roots 
    
    res = np.zeros(2, np.float64)
    is_real = True

    if len(p) != 3:
        raise ValueError('polynomial is not a quadratic')

    # check if real roots
    a, b, c = p[2], p[1], p[0]
    d = b*b - 4*a*c
    if d > 0:
        d2 = math.sqrt(d)

        res[0] = (-b + d2) / (2*a)
        res[1] = (-b - d2) / (2*a)
    elif d == 0:
        res[0] = -b/(2*a)
        res[1] = np.nan
    else:
        is_real = False

    return (is_real, res)



#----------------------------------#
# Coldpoint (numba)                #
#----------------------------------#


@nb.guvectorize(
    [(
        nb.float64[:], nb.float64[:], # X, Y
        nb.float64[:] # X_min
    )], 
    '(n),(n)->()',
)
def find_minima_nb(X, Y, X_min):
    fit_range = 3
    deg = 3

    i_min = np.argmin(Y)
    i0 = i_min - fit_range
    i1 = i_min + fit_range + 1

    if i0 < 0:
        print('Fit range below minimum')
        X_min[:] = -1
        return
    if i1 >= len(Y):
        print('Fit range above maximum')
        X_min[:] = -2
        return

    p = polyfit(X[i0:i1], Y[i0:i1], deg)
    p_div = polyder(p)
    # roots = polyroot(p_div)
    is_real, roots = polyroot_quadratic(p_div)
    if is_real:
        root_vals = polyval(p, roots)
        X_min[:] = roots[np.argmin(root_vals)]
    else:
        X_min[:] = np.nan


def find_coldpoint_tpp_nb(T):
    P = T.lev
    assert np.all(np.diff(P.to_numpy()) >= 0)

    tpp = xr.apply_ufunc(
        find_minima_nb, 
        P, T,
        input_core_dims=[
            ['lev'],
            ['lev'],
        ], 
        output_core_dims=[[]], 
        output_dtypes=[np.float64],
        dask='parallelized',
        keep_attrs=True
    )
    tpp.name = 'tpp'
    return tpp


def find_coldpoint_tpp_tropics(T):
    T = T.sel(lat=slice(-30, 30), lev=slice(0, 400))
    return find_coldpoint_tpp_nb(T)