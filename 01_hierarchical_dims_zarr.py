"""Day 1 experiment: Hierarchical temperature model with pymc.dims + ZarrTrace."""
import shutil
from pathlib import Path
import numpy as np
import pymc as pm
import pymc.dims as pmd
from zarr.storage import LocalStore
from pymc.backends.zarr import ZarrTrace

cities = ["Bikaner", "Jodhpur", "Jaipur"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
temps = np.array([
    [23.0, 26.5, 32.5, 38.5, 42.0, 41.5, 37.5, 36.0, 36.5, 35.5, 30.0, 24.5],
    [24.5, 27.5, 33.0, 38.0, 41.0, 39.5, 35.5, 34.0, 35.0, 35.5, 30.5, 26.0],
    [22.5, 25.5, 31.5, 37.0, 40.5, 39.5, 34.5, 33.0, 34.0, 33.5, 29.0, 24.0],
])

with pm.Model(coords={"city": cities, "month": months}) as model:
    mu_global = pmd.Normal("mu_global", mu=32.0, sigma=5.0)
    sigma_city = pmd.HalfNormal("sigma_city", sigma=3.0)
    sigma_month = pmd.HalfNormal("sigma_month", sigma=5.0)

    city_offset = pmd.Normal("city_offset", mu=0.0, sigma=sigma_city, dims="city")
    month_offset = pmd.Normal("month_offset", mu=0.0, sigma=sigma_month, dims="month")
    sigma_obs = pmd.HalfNormal("sigma_obs", sigma=2.0)

    mu = mu_global + city_offset + month_offset
    pmd.Normal("y", mu=mu, sigma=sigma_obs, observed=pmd.as_xtensor(temps, dims=("city", "month")))

    store_path = Path("rajasthan_temps.zarr")
    if store_path.exists():
        shutil.rmtree(store_path)
    trace = ZarrTrace(store=LocalStore(store_path))
    idata = pm.sample(
        draws=200,
        tune=200,
        chains=2,
        cores=1,
        trace=trace,
        random_seed=42,
        progressbar=False,
    )

print("Divergences:", int(idata.sample_stats["sampler_0__diverging"].sum()))
print("Posterior city_offset mean:", idata.posterior["city_offset"].mean(dim=("chain", "draw")).values)



