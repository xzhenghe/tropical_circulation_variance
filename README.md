# Tropical Circulation Variance Response to Climate Change: Competing Influences of Energy Budget Variability and Gross Moist Stability

Companion code repository for the manuscript "Tropical Circulation Variance Response to Climate Change: Competing Influences of Energy Budget Variability and Gross Moist Stability" submitted to the Journal of Climate. The CESM2-LE model data (Rogers et al. 2021, https://doi.org/10.5194/esd-12-1393-2021) needs to be downloaded separately and processed with scripts in `data_processing` to reproduce the analysis.


## Project structure
- `nctb`: NetCDF Toolbox (nctb) custom python package to help with the data analysis
- `data_processing`: notebooks to take raw data and process it for analysis
- `notebooks`: contains all code used to generate the plots


## Figure in manuscript and corresponding notebook (in `notebooks` folder)
- Fig. 1: `omega_monthly_var.ipynb`
- Fig. 2: `omega_monthly_var_horizontal.ipynb`
- Fig. 3: `gms_monthly_var.ipynb`
- Fig. 4: `nei_components.ipynb`
- Fig. 5: `nei_components.ipynb`
- Fig. 6: `nei_components.ipynb`
- Fig. 7: `time_evolution.ipynb`
- Fig. 8: `map_colored_change.ipynb`
- Fig. 9: `correlation_summary.ipynb`
- Fig. 10: `heatmap_plot_comparison.ipynb`
- Fig. 11: N/A
- Fig. 12: `fbm_projection_vertical.ipynb`
- Fig. A1: `gms_var_relative.ipynb`
- Fig. B1: `gms_monthly_var.ipynb`
- Fig. C1: `gms_monthly_var_spatial.ipynb`