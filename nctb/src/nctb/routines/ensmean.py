
def ensmean(ds):
    return ds.mean(dim='ensemble', skipna=False, keep_attrs=True)