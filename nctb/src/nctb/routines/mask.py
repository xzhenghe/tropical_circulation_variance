import xarray as xr


def mask_below_sfc(
    da: xr.DataArray, 
    PS: xr.DataArray, 
    P_lev, 
    PS_unit=None,
    other=0
):
    # P_sfc should be in hPa
    # masks single level data

    if PS_unit is None:
        PS_unit = PS.attrs['units']
    
    match PS_unit:
        case 'Pa':
            P_lev *= 100
        case 'hPa':
            pass
        case _:
            raise ValueError('invalid unit for PS')
    
    return da.where(PS > P_lev, other=other)