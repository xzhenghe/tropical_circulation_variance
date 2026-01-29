'''
Analysis routines to make heatmaps with aggregated data 
- given histogram bins, aggregate data using some function
- plotting functions 
'''

import xarray as xr
import numpy as np
import numba as nb
import scipy.stats as sps

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as colors



def flatten(ds: xr.DataArray):
    return ds.to_numpy().flatten()



def plot_heatmap_combined(
    X, Y, Z, 
    bins=None, bins_x=None, bins_y=None, 
    pre_process=None, size_scale=None,
    plot_bg=True, bg_alpha=0.3,
    plot_plevel=False, plevel_lim=0.05,
    skipna=False,
    ax=None,
    add_cbar=True,
    cbar_label=None,
    cbar_kwargs={},
    **plot_kwargs,
):
    if pre_process is None:
        pre_process = flatten
    X, Y, Z = xr.broadcast(X, Y, Z)
    X_flat = pre_process(X)
    Y_flat = pre_process(Y)
    Z_flat = pre_process(Z)

    if skipna:
        mask_X = np.isnan(X_flat)
        mask_Y = np.isnan(Y_flat)
        mask_Z = np.isnan(Z_flat)
        mask = mask_X | mask_Y | mask_Z
        X_flat = X_flat[~mask]
        Y_flat = Y_flat[~mask]
        Z_flat = Z_flat[~mask]


    if bins_x is not None and bins_y is not None:
        bins = [bins_x, bins_y]

    if ax is None:
        fig, ax = plt.subplots(layout='constrained')
    plt.sca(ax)
    
    A = np.histogram2d(X_flat, Y_flat, bins=bins)
    B = np.histogram2d(X_flat, Y_flat, weights=Z_flat, bins=bins)
    Z_count = A[0]
    Z_avg = B[0] / A[0]

    if plot_plevel:
        Z_std = np.sqrt(calc_hist2d_agg(X_flat, Y_flat, Z_flat, *bins, agg_func=np.nanvar))
        plevels = t_test(Z_avg, Z_std, Z_count)

    xedges = A[1]
    yedges = A[2]

    dx = xedges[1] - xedges[0]
    dy = yedges[1] - yedges[0]


    kwargs = {
        'cmap': 'RdBu_r',
        'norm': colors.CenteredNorm(0)
    }
    kwargs.update(plot_kwargs)

    cmp = mpl.colormaps[kwargs['cmap']]
    norm = kwargs['norm']
    get_color = lambda x: cmp(norm(x))
    
    if size_scale is None:
        size_scale = np.max(Z_count)
    size_norm = lambda x: (x / size_scale)

    for (ix, iy), avg in np.ndenumerate(Z_avg):
        count = Z_count[ix,iy]

        if count == 0:
            continue

        size = np.sqrt(size_norm(count)) if count < size_scale else 1
        
        color = get_color(avg)
        light_color = bg_alpha * np.array(color) + (1 - bg_alpha)

        w, h = dx * size, dy * size
        xy = (
            xedges[ix] + dx * (1 - size) / 2, 
            yedges[iy] + dy * (1 - size) / 2
        )

        rect_fg = plt.Rectangle(
            xy, w, h,
            facecolor=color, edgecolor='none',
            zorder=2
        )
        rect_bg = plt.Rectangle(
            (xedges[ix], yedges[iy]), dx, dy,
            facecolor=light_color, edgecolor='none',
            zorder=1
        )

        ax.add_patch(rect_fg)
        if plot_bg:
            ax.add_patch(rect_bg)
    
    ax.autoscale_view()
    ax.invert_yaxis()

    if add_cbar:
        from matplotlib.cm import ScalarMappable
        plt.colorbar(
            ScalarMappable(norm=norm, cmap=cmp), 
            ax=ax, 
            label=cbar_label,
            **cbar_kwargs
        )

    plt.axvline(0, c='black', lw=1)
    plt.axhline(0, c='black', lw=1)

    return A, B


def t_test(mean, std, N, df=None):
    if df is None:
        df = N - 1
    t = np.abs(mean) * np.sqrt(N) / std
    p = sps.t.sf(t, df=df)
    return p * 2 # two-tailed test


def calc_hist2d_agg(X, Y, Z, xedges, yedges, agg_func=np.nanvar):
    hist_shape = (len(xedges) - 1, len(yedges) - 1)
    z_agg = np.zeros(hist_shape, dtype=np.float64)
    for i in range(hist_shape[0]):
        for j in range(hist_shape[1]):
            lxbe = xedges[i]
            uxbe = xedges[i+1]
            lybe = yedges[j]
            uybe = yedges[j+1]

            xcond_base = (X >= lxbe)
            ycond_base = (Y >= lybe)

            if i < len(xedges) - 2:
                xcond = xcond_base & (X < uxbe)
            else:
                xcond = xcond_base & (X <= uxbe)

            if j < len(yedges) - 2:
                ycond = ycond_base & (Y < uybe)
            else:
                ycond = ycond_base & (Y <= uybe)

            idx_in_bin = np.where(xcond & ycond)[0]
            z_vals_in_bin = Z[idx_in_bin]

            if z_vals_in_bin.size > 0:
                v_z = agg_func(z_vals_in_bin)
            else:
                v_z = np.nan
            z_agg[i,j] = v_z
    
    return z_agg