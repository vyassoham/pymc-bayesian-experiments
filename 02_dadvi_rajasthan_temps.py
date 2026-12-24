"""Day 2 experiment: Fit the hierarchical Rajasthan temperature model with fit_dadvi."""
import warnings
import numpy as np
import pymc as pm
from pymc_extras.inference.dadvi.dadvi import fit_dadvi

cities = ["Bikaner", "Jodhpur", "Jaipur"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
temps = np.array([
    [23.0, 26.5, 32.5, 38.5, 42.0, 41.5, 37.5, 36.0, 36.5, 35.5, 30.0, 24.5],
    [24.5, 27.5, 33.0, 38.0, 41.0, 39.5, 35.5, 34.0, 35.0, 35.5, 30.5, 26.0],
    [22.5, 25.5, 31.5, 37.0, 40.5, 39.5, 34.5, 33.0, 34.0, 33.5, 29.0, 24.0],
])

with pm.Model(coords={"city": cities, "month": months}) as model:
    mu_global = pm.Normal("mu_global", mu=32.0, sigma=5.0)
    sigma_city = pm.HalfNormal("sigma_city", sigma=3.0)
    sigma_month = pm.HalfNormal("sigma_month", sigma=5.0)

    city_offset = pm.Normal("city_offset", mu=0.0, sigma=sigma_city, dims="city")
    month_offset = pm.Normal("month_offset", mu=0.0, sigma=sigma_month, dims="month")
    sigma_obs = pm.HalfNormal("sigma_obs", sigma=2.0)

    mu = mu_global + city_offset[:, None] + month_offset[None, :]
    pm.Normal("y", mu=mu, sigma=sigma_obs, observed=temps, dims=("city", "month"))

    print("=== Running fit_dadvi (default / pytensor) ===")
    idata_pt = fit_dadvi(
        model=model,
        optimizer_method="L-BFGS-B",
        n_fixed_draws=20,
        n_draws=200,
        random_seed=42,
        progressbar=False,
        compile_kwargs={"mode": "FAST_COMPILE"},
    )
    print("mu_global mean:", float(idata_pt.posterior["mu_global"].mean()))
    print("city_offset mean:", idata_pt.posterior["city_offset"].mean(dim=("chain", "draw")).values)

    print("\n=== Running fit_dadvi with gradient_backend='jax' ===")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            idata_jax = fit_dadvi(
                model=model,
                optimizer_method="L-BFGS-B",
                gradient_backend="jax",
                n_fixed_draws=20,
                n_draws=200,
                random_seed=42,
                progressbar=False,
                compile_kwargs={"mode": "FAST_COMPILE"},
            )
            print("JAX call succeeded; posterior mu_global mean:", float(idata_jax.posterior["mu_global"].mean()))
            print("Warnings:", [f"{w.category.__name__}: {w.message}" for w in caught])
        except Exception as exc:
            print(f"JAX call raised {type(exc).__name__}: {exc}")
