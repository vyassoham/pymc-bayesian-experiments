"""Day 3 experiment: Multivariate Gaussian Random Walk on Rajasthan monthly temperatures.

Models the joint monthly evolution across Bikaner, Jodhpur, and Jaipur using
``pm.MvGaussianRandomWalk`` with ``dims=("month", "city")`` and verifies that
evaluating the unoptimized shape/steps graph (``Mode(optimizer=None)``) does
not fail with ``AssertionError`` from ``support_shape_offset`` being subtracted
from the vector ``city`` dimension (pymc-devs/pymc#8572).
"""

import numpy as np
import pymc as pm
import pytensor

from pytensor.compile.mode import Mode

cities = ["Bikaner", "Jodhpur", "Jaipur"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Shape (12, 3): rows are months, columns are cities
temps = np.array(
    [
        [23.0, 24.5, 22.5],
        [26.5, 27.5, 25.5],
        [32.5, 33.0, 31.5],
        [38.5, 38.0, 37.0],
        [42.0, 41.0, 40.5],
        [41.5, 39.5, 39.5],
        [37.5, 35.5, 34.5],
        [36.0, 34.0, 33.0],
        [36.5, 35.0, 34.0],
        [35.5, 35.5, 33.5],
        [30.0, 30.5, 29.0],
        [24.5, 26.0, 24.0],
    ]
)

with pm.Model(coords={"month": months, "city": cities}) as model:
    mu_step = np.zeros(len(cities))
    chol = np.eye(len(cities)) * 3.0
    init_dist = pm.MvNormal.dist(mu=np.full(len(cities), 24.0), chol=np.eye(len(cities)) * 5.0)
    latent = pm.MvGaussianRandomWalk(
        "latent_temp",
        mu=mu_step,
        chol=chol,
        init_dist=init_dist,
        dims=("month", "city"),
    )
    sigma_obs = pm.HalfNormal("sigma_obs", sigma=2.0)
    pm.Normal("y", mu=latent, sigma=sigma_obs, observed=temps, dims=("month", "city"))

steps_val = pytensor.function([], latent.owner.inputs[2], mode=Mode(optimizer=None))()
shape_val = pytensor.function([], latent.shape, mode=Mode(optimizer=None))()
print(f"Unoptimized steps: {steps_val}")
print(f"Unoptimized latent_temp.shape: {shape_val}")
assert steps_val == 11
np.testing.assert_array_equal(shape_val, [12, 3])
print("OK: latent_temp shape and steps evaluated cleanly without rewrites.")
