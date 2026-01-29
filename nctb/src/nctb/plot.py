'''
Useful helper functions for plotting
'''

import xarray as xr


def adjust_longitude(dataset: xr.Dataset, central_longitude) -> xr.Dataset:
    """Swaps longitude coordinates from range (0, 360) to (-180, 180)"""
    lon_name = "lon"  # whatever name is in the data

    # Adjust lon values to make sure they are within (-180, 180)
    dataset["_longitude_adjusted"] = xr.where(
        dataset[lon_name] > central_longitude + 180, dataset[lon_name] - 360, dataset[lon_name]
    )
    dataset = (
        dataset.swap_dims({lon_name: "_longitude_adjusted"})
        .sel(**{"_longitude_adjusted": sorted(dataset._longitude_adjusted)})
        .drop_vars(lon_name)
    )

    dataset = dataset.rename({"_longitude_adjusted": lon_name})
    return dataset