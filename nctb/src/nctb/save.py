'''
Save xarray dataset/dataarray with chunking and compression
'''

import xarray as xr
from operator import itemgetter
import logging


def get_chunk_size(da):
    # not sure if there is a better way to do this
    shape = list(da.shape)
    t_size = da['time'].size
    for i, s in enumerate(shape):
        if s == t_size:
            shape[i] = 1

    if 'ensemble' in da.dims:
        ens_size = da['ensemble'].size
        for i, s in enumerate(shape):
            if s == ens_size:
                shape[i] = 1
    
    return tuple(shape)


def get_encoding(da, compress=False):
    chunk_size = get_chunk_size(da)
    params = {
        'contiguous': False,
        'chunksizes': chunk_size,
    }
    
    if compress:
        params.update({
            'shuffle': True,
            'compression': 'zlib',
            'complevel': 1
        })
    
    da.encoding = params
    encoding = {
        da.name: params
    }

    return encoding


def largest_variable(ds):
    sizes = ((n, x.size) for n, x in ds.variables.items())
    max_name = max(sizes, key=itemgetter(1))[0]
    return max_name


def largest_variable_repeat(ds):
    # take into account when multiple variables have the same size
    sizes = [(n, x.size) for n, x in ds.variables.items()]
    max_size = max(sizes, key=itemgetter(1))[1]
    return [s[0] for s in sizes if s[1] == max_size]


def ND_variables(ds):
    return [n for n, x in ds.variables.items() if len(x.dims) > 2]


def save_nc(dsa, fp, chunk_time=True, compress=False):
    if compress and not chunk_time:
        raise ValueError('Cannot compress dataset but not chunk')
    
    if chunk_time:
        if isinstance(dsa, xr.DataArray):
            encoding = get_encoding(dsa, compress)
            logging.debug(f'Saving DataArray with encoding {encoding}')
        elif isinstance(dsa, xr.Dataset):
            primary_variables = ND_variables(dsa)

            encoding = {}
            for pv in primary_variables:
                encoding.update(get_encoding(dsa[pv], compress))
            
            logging.debug(f'Saving Dataset with encoding {encoding}')
        else:
            raise TypeError(f'dsa is of invalid type {type(dsa)}')
        
        return dsa.to_netcdf(fp, encoding=encoding, compute=False)
    else:
        return dsa.to_netcdf(fp, compute=False)