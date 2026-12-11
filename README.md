# Tropical Circulation Variance Response to Climate Change: Competing Influences of Energy Budget Variability and Gross Moist Stability

Companion code repository for the manuscript "Tropical Circulation Variance Response to Climate Change: Competing Influences of Energy Budget Variability and Gross Moist Stability" submitted to the Journal of Climate. The CESM2-LE model data (Rogers et al. 2021, https://doi.org/10.5194/esd-12-1393-2021) needs to be downloaded separately and processed with scripts in `data_processing` to reproduce the analysis.


## Project structure
- `nctb`: NetCDF Toolbox (nctb) custom python package to help with the data analysis
- `data_processing`: notebooks to take raw data and process it for analysis
- `notebooks`: contains all code used to generate the plots


## Figures in the manuscript and corresponding notebook (in `notebooks` folder)
- Fig. 1: `response_statistical_power.ipynb` (`min_ensemble_power.pdf` and `min_ensemble_regions_OMEGA.pdf`)
- Fig. 2: `omega_monthly_var.ipynb` (`OMEGA_var_levlat_diff_2070vs1970.pdf`)
- Fig. 3: `mse_budget_plots.ipynb` (`OMEGA_std_spatial_latlon_combined_2070vs1970.pdf`)
- Fig. 4: `mse_budget_histogram.ipynb` (`mse_budget_changes_DJF.pdf`)
- Fig. 5: `map_colored_change.ipynb` (`change_map_h1970_f2070.pdf`)
- Fig. 6: `heatmap_plot_comparison.ipynb` (`heatmap_NEIvsGMStoOMEGA_wtheory.pdf`)
- Fig. 7: `mse_budget_plots.ipynb` (`MSE_budget_var_overview_DJF.pdf`)
- Fig. 8: `mse_budget_plots.ipynb` (`MSE_budget_var_Fsfctoa_DJF.pdf`)
- Fig. 9: `mse_budget_plots.ipynb` (`MSE_budget_var_HT_DJF.pdf`)
- Fig. 10: `mse_budget_plots.ipynb` (`GMS_sigma_spatial_latlon_combined_2070vs1970.pdf`)
- Fig. 11: `gms_monthly_var.ipynb` (`GMS_latlon_combined_2070vs1970.pdf`)
- Fig. 12: `gms_sigma_fbm_comparison.ipynb` (`gms_sigma_fbm_response_Ocean.pdf`)
- Fig. 13: N/A (schematic)
- Fig. A1: `mse_budget_verification.ipynb` (`'MSE_budget_mean_spatial_DJF.pdf` and `budget_time_series_regional_hist_{east,west}_pacific.pdf`)
- Fig. B1: `mse_budget_plots.ipynb` (`MSE_budget_var_gms_comps_sum_DJF.pdf`)
- Fig. B2: `gms_monthly_var.ipynb` (`GMS_1_TZ3_Q_combined_2070vs1970_DJF.pdf`)
- Fig. D1: `fbm_projection_vertical_mean.ipynb` (`fbm_proj_vertint_R2_latlon_seasons.pdf`)


## Figures in the supplement and corresponding notebook (in `notebooks` folder)
- Fig. S1: `fbm_vertical_profile.ipynb` (`fbm_profile.pdf`)
- Fig. S2: `omega_monthly_var_horizontal.ipynb` (`OMEGA_var_latlon_clim_2085vs1985.pdf`)
- Fig. S3: `mse_budget_histogram.ipynb` (`mse_budget_changes_JJA.pdf`)
- Fig. S4: `mse_budget_plots.ipynb` (`MSE_budget_var_overview_JJA.pdf`)
- Fig. S5: `mse_budget_plots.ipynb` (`MSE_budget_var_Fsfctoa_JJA.pdf`)
- Fig. S6: `mse_budget_plots.ipynb` (`MSE_budget_var_HT_JJA.pdf`)
- Fig. S7: `gms_sigma_fbm_comparison.ipynb` (`gms_sigma_fbm_response_Land.pdf`)
- Fig. S8: `gms_monthly_var_spatial.ipynb` (`tropopause_latlon_seasonal_2070vs1970.pdf`)