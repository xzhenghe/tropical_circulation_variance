'''
Calculate variance over some time period
- option to subtract ensmean before
'''

from typing import Optional
import xarray as xr


def variance(X: xr.DataArray, X_ensmean: xr.DataArray, season=False):
    X_anom = X - X_ensmean

    if season:
        X_anom = X_anom.groupby('time.season')

    return X_anom.var(dim='time', skipna=True)


def variance_season(X: xr.DataArray, X_ensmean: xr.DataArray):
    return variance(X, X_ensmean, season=True)