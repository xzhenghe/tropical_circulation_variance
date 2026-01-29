'''
Convenience functions to extract time ranges and combine processed datasets consistently
'''

import xarray as xr

SLICE_DIM_NAME = 'time_slice'

def get_time_slice(ds, start_year: int, N_years):
    T = ds.time
    start_date = T.sel(time=f'{start_year}').min().values[()]
    start_month = start_date.month

    if start_month == 1:
        end_year = start_year + N_years - 1
        end_month = 12
    else:
        end_year = start_year + N_years
        end_month = start_month - 1

    time_slice = slice(
        f'{start_year}-{start_month:02}', 
        f'{end_year}-{end_month:02}'
    )
    return time_slice, start_date


def sel_years(ds, start_year, N_years):
    return sel_time(ds, get_time_slice(ds, start_year, N_years)[0])


def sel_time(ds, time_slice: slice):
    # automatically slice on `time` or `time_slice` on what's present
    dims = ds.dims
    if 'time' in dims:
        return ds.sel(time=time_slice)
    elif SLICE_DIM_NAME in dims:
        return ds.sel({SLICE_DIM_NAME: time_slice.start})
    else:
        raise KeyError(f'Unable to find time-like dimension to select in: {dims}')


def map_time_slices(
        func, dss: list[xr.DataArray], 
        start_years: list[int], N_years,
        slice_dim_name=SLICE_DIM_NAME,
        dss_no_slice=[],
        **kwargs
    ):
    # func is assumed to remove the time dimension
    # only ds[0] must have dimension `time`, otherwise `time_slice` is ok
    dss = list(dss)
    
    start_dates = []
    ds_mapped = []
    for year in start_years:
        time_slice, start_date = get_time_slice(dss[0], year, N_years)
        ds_sliced = (sel_time(ds, time_slice).squeeze() for ds in dss)
        ds_new = func(*ds_sliced, *dss_no_slice, **kwargs)

        start_dates.append(start_date)
        ds_mapped.append(ds_new)
    
    slice_coords = xr.DataArray(data=start_dates, dims=[slice_dim_name])
    ds_concat = xr.concat(ds_mapped, dim=slice_coords)
    return ds_concat