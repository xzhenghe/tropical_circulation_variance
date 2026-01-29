import datetime
import cftime
import numpy as np
import xarray as xr
from nctb.io import CESM2VarEns


def rolling_month(
    arr: xr.DataArray, 
    time_window, time_stride, 
    time_dim='time', window_dim='time_window'
):
    res = arr.rolling(time=time_window) \
        .construct(window_dim, sliding_window_view_kwargs={"automatic_rechunk": False}) \
        .isel(time=slice(time_window-1, None, time_stride))
    new_time_coord = res[time_dim] - datetime.timedelta(days=time_window * 15) # center coordinates
    res = res.assign_coords({time_dim: new_time_coord})
    return res


def calc_rolling_gbseason(ds: xr.DataArray, time_window, time_stride):
    fake_time_window = [
        cftime.datetime(year, month, 1) 
        for year in range(1900, 1900+30) 
        for month in list(range(2, 13)) + [1]
    ]
    
    ds_rolling = rolling_month(ds, time_window=time_window, time_stride=time_stride)
    ds_tw = ds_rolling.assign_coords(time_window=fake_time_window)
    return ds_tw.groupby('time_window.season')


def rename_append(ds: xr.Dataset, append_str):
    return ds.rename({
        name: f'{name}_{append_str}'
        for name in ds.keys()
    })


def calc_rolling_mean(ds: xr.Dataset):
    ds_rolling = calc_rolling_gbseason(ds, 30*12, 10*12)
    return ds_rolling.mean('time_window', skipna=True)


def calc_rolling_var(ds_anom: xr.Dataset):
    ds_rolling = calc_rolling_gbseason(ds_anom, 30*12, 10*12)
    return ds_rolling.var('time_window', skipna=True)


def load_concat(data_dir, LoadClass=CESM2VarEns):
    ds_hist = LoadClass(data_dir).filegroup['BHISTsmbb'].load_data()
    ds_ssp = LoadClass(data_dir).filegroup['BSSP370smbb'].load_data()
    ds = xr.concat([ds_hist, ds_ssp], dim='time')
    return ds