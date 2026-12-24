# PyMC Bayesian Experiments

Hands-on experiments with `pymc.dims`, `ZarrTrace`, `MvGaussianRandomWalk`, and `pymc-extras`.

- `01_hierarchical_dims_zarr.py` - Hierarchical Rajasthan monthly temperature model using `pymc.dims` and `ZarrTrace`.
- `02_dadvi_rajasthan_temps.py` - Fitting the hierarchical Rajasthan temperature model with `pymc_extras.inference.dadvi.dadvi.fit_dadvi` (tested `gradient_backend="jax"` deprecation; subsequently superseded upstream by `pymc-devs/pymc-extras#831`).
- `03_mv_grw_rajasthan_temps.py` - Multivariate Gaussian random walk (`pm.MvGaussianRandomWalk` with `dims=("month", "city")`) on Rajasthan monthly temperatures, verifying unoptimized (`Mode(optimizer=None)`) shape/steps evaluation (`pymc-devs/pymc#8572`).
