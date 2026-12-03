"""The ring test: how far a DISCO's own residual structure pulls a companion.

The quoted errors (curvature at the best fit times √χ²_red) assume the excess over the
noise is white. Calibration residuals are not white, and how much they move a companion
depends on its separation and brightness. The ring test measures that directly:

1. fit the product with its companions;
2. subtract the best fit, leaving the residual (noise and calibration structure);
3. put the tested companion back, with its fitted separation and flux, at other position
   angles around the star, and refit everything from the truth each time;
4. the scatter of the refits about the truth is the error.

No noise is added: the residual already holds this product's noise and systematics. It
cannot see what every position angle shares (a plate scale, a contrast bias that does not
depend on angle); `mean_*` shows a shared offset if there is one. The angles are not fully
independent, since the residual structure is smooth on the sky.

    import ring_test
    result = ring_test.ring_test(disco, {"b": (dra, ddec, flux)}, "b")
    result["errors"]  # ring rms against the formal and √χ²-scaled errors

Fable review 2026-12, finding E and section 7 item 6. Same model as Virgil's fits in the
notebooks (amigo.discos.to_virgil, virgil.likelihood.whitened_residuals).
"""

import jax
import jax.numpy as np
import numpy as onp
import pandas as pd
from scipy.optimize import least_squares

from amigo.discos import Disco, to_virgil
from virgil.likelihood import whitened_residuals
from virgil.models import PointSource, System


def build(x, names):
    """The star and one point source per name, from x = (dra, ddec, log flux) per name (mas)."""
    x = np.reshape(x, (-1, 3))
    return System(
        star=PointSource(),
        **{
            name: PointSource(flux=np.exp(p[2]), dra=p[0], ddec=p[1])
            for name, p in zip(names, x)
        },
    )


def polar(dra, ddec):
    """Separation (mas) and PA (deg east of north)."""
    return float(onp.hypot(dra, ddec)), float(onp.degrees(onp.arctan2(dra, ddec)) % 360)


def directions(dra, ddec):
    """Unit vectors along the radius and towards increasing PA."""
    sep = onp.hypot(dra, ddec)
    return onp.array([dra, ddec]) / sep, onp.array([ddec, -dra]) / sep


def with_data(disco, values):
    """The same product with other coefficient values."""
    return Disco(values, disco.uncertainty, disco.operator, disco.uv, disco.wavelength, disco.transform)


class Fitter:
    """Least squares of the star and point sources to a product's whitened values."""

    def __init__(self, names):
        self.names = list(names)
        residuals = lambda x, data: whitened_residuals(build(x, self.names), data)
        self.residuals = jax.jit(residuals)
        self.jacobian = jax.jit(jax.jacfwd(residuals))

    def __call__(self, data, start):
        x0 = onp.ravel(start).astype(float)
        result = least_squares(
            lambda x: onp.asarray(self.residuals(np.asarray(x), data)),
            x0,
            jac=lambda x: onp.asarray(self.jacobian(np.asarray(x), data)),
            x_scale=onp.tile([1.0, 1.0, 0.05], len(self.names)),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=200,
        )
        return result.x, float(2 * result.cost), bool(result.success)


def ring_test(disco, start, test, n_angles=36, exclude=25.0, lost=60.0):
    """Ring test of companion `test` in one product.

    disco: the amigo Disco (a product of the pipeline).
    start: {name: (dra, ddec, flux)} for every companion in the model, in mas, as a
        start for the best fit (for example B_fits[name][0]); each is refitted.
    test: the companion to move round the ring; the others stay in the model and are
        refitted each time from their best fit.
    n_angles: injection angles, evenly spaced in PA from the fitted one.
    exclude: angles within this many degrees of any companion's fitted PA, the tested
        one's included, are left out: there the test measures confusion between two
        sources, or the subtracted companion's own residual, not the calibration.
    lost: a refit further than this (mas) from the truth, or one that fails, has lost
        the companion; it is counted, not used in the scatter.

    Returns a dict:
        best: {name: (sep mas, PA deg, Δmag)} of the best fit;
        chi2_reduced: of the best fit, over N - 3 x companions;
        injections: one row per angle (PA, offsets along the radius and across it in
            mas, in PA in degrees, in Δmag, and whether it was lost);
        errors: the rms of the kept injections, their mean (a shared offset), and the
            formal and √χ²_red-scaled errors at the best fit, for the radius (mas), across
            it (mas), the PA (deg) and Δmag.
    """
    names = list(start)
    k = names.index(test)
    fit = Fitter(names)
    data = to_virgil(disco)
    x0 = onp.array([[dra, ddec, onp.log(flux)] for dra, ddec, flux in start.values()])
    best, chi2, ok = fit(data, x0)
    if not ok:
        raise ValueError("The best fit did not converge")
    n = disco.data.size
    chi2_red = chi2 / (n - best.size)

    def prediction(x):
        return disco.data + disco.uncertainty * onp.asarray(fit.residuals(np.asarray(x), data))

    residual = disco.data - prediction(best)

    # formal errors of the tested companion at the best fit
    J = onp.asarray(fit.jacobian(np.asarray(best), data))
    cov = onp.linalg.inv(J.T @ J)[3 * k : 3 * k + 3, 3 * k : 3 * k + 3]
    dra, ddec, log_flux = best[3 * k : 3 * k + 3]
    sep, pa = polar(dra, ddec)
    radial, across = directions(dra, ddec)
    formal = {
        "radial (mas)": onp.sqrt(radial @ cov[:2, :2] @ radial),
        "across (mas)": onp.sqrt(across @ cov[:2, :2] @ across),
        "PA (deg)": onp.degrees(onp.sqrt(across @ cov[:2, :2] @ across) / sep),
        "Δmag": 2.5 / onp.log(10) * onp.sqrt(cov[2, 2]),
    }

    angles = pa + 360.0 * onp.arange(n_angles) / n_angles
    avoid = [polar(*best[3 * i : 3 * i + 2])[1] for i in range(len(names))]
    angles = [a for a in angles if min(abs((a - b + 180) % 360 - 180) for b in avoid) >= exclude]
    rows = []
    for angle in angles:
        truth = best.copy()
        truth[3 * k : 3 * k + 2] = sep * onp.sin(onp.radians(angle)), sep * onp.cos(onp.radians(angle))
        injected = to_virgil(with_data(disco, residual + prediction(truth)))
        refit, _, converged = fit(injected, truth)
        offset = refit[3 * k : 3 * k + 2] - truth[3 * k : 3 * k + 2]
        r, t = directions(*truth[3 * k : 3 * k + 2])
        sep_fit, pa_fit = polar(*refit[3 * k : 3 * k + 2])
        rows.append(
            {
                "PA (deg)": angle % 360,
                "radial (mas)": float(offset @ r),
                "across (mas)": float(offset @ t),
                "PA offset (deg)": (pa_fit - angle + 180) % 360 - 180,
                "Δmag": float(-2.5 / onp.log(10) * (refit[3 * k + 2] - log_flux)),
                "lost": bool(onp.hypot(*offset) > lost or not converged),
            }
        )
    injections = pd.DataFrame(rows)
    kept = injections[~injections["lost"]]
    columns = {"radial (mas)": "radial (mas)", "across (mas)": "across (mas)", "PA (deg)": "PA offset (deg)", "Δmag": "Δmag"}
    errors = pd.DataFrame(
        {
            "ring rms": {q: float(onp.sqrt(onp.mean(kept[c] ** 2))) for q, c in columns.items()},
            "ring mean": {q: float(kept[c].mean()) for q, c in columns.items()},
            "formal": {q: float(v) for q, v in formal.items()},
            "formal x √χ²": {q: float(v * onp.sqrt(chi2_red)) for q, v in formal.items()},
        }
    )
    errors["ring / scaled"] = errors["ring rms"] / errors["formal x √χ²"]
    return {
        "best": {
            name: (*polar(*best[3 * i : 3 * i + 2]), float(-2.5 / onp.log(10) * best[3 * i + 2]))
            for i, name in enumerate(names)
        },
        "chi2_reduced": chi2_red,
        "injections": injections,
        "lost": int(injections["lost"].sum()),
        "errors": errors,
    }
