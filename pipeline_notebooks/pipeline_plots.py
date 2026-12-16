"""Fit-quality plots for an amigo-pipeline output folder.

Everything here reads the saved products, so it works on a finished run without
refitting. The uv-plane maps rebuild log-visibility from the saved basis modes and
coefficients: the same linear map the DISCOs use, so the maps carry exactly the
information the binary fit sees, laid out in the uv plane.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as onp
import pandas as pd

RESIDUAL_CMAP = plt.get_cmap("RdBu_r").copy()
RESIDUAL_CMAP.set_bad("#bdbdbd")


def _stage_dirs(output):
    output = Path(output)
    for name in ("instrument", "reference"):
        if (output / name / "fit.json").exists():
            yield name, output / name
    for path in sorted((output / "visibility").glob("*/fit.json")):
        yield "visibility", path.parent


def _residuals(path):
    """Per-exposure whitened residuals, scaled so a perfect fit has unit RMS per pixel."""
    rows = json.loads((path / "pixels.json").read_text())
    for row in rows:
        item = onp.load(path / row["file"])
        # the pixels' part only: with column_noise="gaussian" the offsets' prior terms follow it
        whitened = item["whitened"][: item["data"].size].reshape(item["data"].shape)
        image = onp.full(tuple(item["shape"]), onp.nan)
        # Summing over slopes and dividing by sqrt(n) keeps unit variance per pixel.
        image[item["rows"], item["columns"]] = whitened.sum(-1) / onp.sqrt(whitened.shape[-1])
        yield row, image, float(onp.sqrt(onp.mean(whitened**2)))


def fit_summary(output):
    """One row per exposure per fit: convergence and whitened residual RMS (1 = noise-limited)."""
    records = []
    for stage, path in _stage_dirs(output):
        fit = json.loads((path / "fit.json").read_text())
        for row, _, rms in _residuals(path):
            records.append(
                {
                    "stage": stage,
                    "exposure": row["exposure"],
                    "filter": row["filter"],
                    "role": row["role"],
                    "residual_rms_sigma": rms,
                    "status": fit["status"],
                    "gradient": fit["gradient"],
                    "minutes": fit["seconds"] / 60,
                }
            )
    return pd.DataFrame(records).set_index(["stage", "exposure"])


def fit_chi2(output):
    """One row per exposure per fit: χ² of the whitened residuals and their number, for comparing runs."""
    records = []
    for stage, path in _stage_dirs(output):
        for row in json.loads((path / "pixels.json").read_text()):
            whitened = onp.load(path / row["file"])["whitened"]
            records.append(
                {
                    "stage": stage,
                    "exposure": row["exposure"],
                    "filter": row["filter"],
                    "role": row["role"],
                    "chi2": float(onp.sum(whitened**2)),
                    "n": int(whitened.size),
                }
            )
    return pd.DataFrame(records).set_index(["stage", "exposure"])


def residual_grid(output, limit=10.0, keys=None):
    """Whitened detector residuals per exposure: point-source fit (top) vs visibility fit (bottom).

    keys picks the exposures to draw (default all), for datasets too big for one row.
    """
    point, vis = {}, {}
    for stage, path in _stage_dirs(output):
        for row, image, rms in _residuals(path):
            (vis if stage == "visibility" else point)[row["exposure"]] = (row, image, rms)
    order = sorted(
        (k for k in vis if keys is None or k in keys),
        key=lambda k: (vis[k][0]["filter"], vis[k][0]["role"], k),
    )
    fig, axes = plt.subplots(
        2, len(order), figsize=(2.7 * len(order), 6.2), layout="constrained", squeeze=False
    )
    for col, key in enumerate(order):
        for row_index, (label, results) in enumerate(
            [("point-source fit", point), ("visibility fit", vis)]
        ):
            ax = axes[row_index, col]
            if key not in results:
                ax.set_axis_off()
                continue
            row, image, rms = results[key]
            m = ax.imshow(
                image,
                origin="lower",
                cmap=RESIDUAL_CMAP,
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            ax.set_title(f"{row['filter']} {row['role']}\n{key}\nRMS {rms:.2f}σ", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label)
    fig.colorbar(m, ax=axes, shrink=0.8, label="Whitened residual (σ)")
    fig.suptitle("Detector residuals (1σ RMS = noise-limited; grey = masked pixels)")
    return fig


def _full_plane(half):
    """Fill the uv grid from its first half using V(-u) = conj V(u); log V(0) = 0."""
    n = 2 * half.size + 1
    flat = onp.zeros(n, dtype=half.dtype if onp.iscomplexobj(half) else float)
    flat[: half.size] = half
    flat[half.size + 1 :] = onp.conj(half[::-1])
    side = int(round(onp.sqrt(n)))
    return flat.reshape(side, side)


def _uv_inputs(output, name, disco):
    output = Path(output)
    filt = name.split("_")[1]
    basis = onp.load(output / "basis" / filt / "basis.npz")
    calibration = dict(onp.load(output / "assembly" / name / "calibration.npz"))
    modes = basis["modes"]
    power = _full_plane((onp.abs(modes) ** 2).sum(0)).real
    sampled = power > 1e-3 * power.max()
    half = float(basis["uv"].max()) / float(disco.wavelength) / 1e6
    return modes, calibration, sampled, [-half, half, -half, half]


def _uv_panel(ax, image, extent, sampled, limit, title):
    m = ax.imshow(
        onp.where(sampled, image, onp.nan),
        origin="lower",
        extent=extent,
        cmap=RESIDUAL_CMAP,
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=10)
    plt.colorbar(m, ax=ax, fraction=0.046, pad=0.03)


def _robust_limit(images, sampled):
    return max(float(onp.quantile(onp.abs(im[sampled]), 0.99)) for im in images)


def _label_axes(axes):
    for ax in axes[-1]:
        ax.set_xlabel("u (Mλ)")
    for ax in axes[:, 0]:
        ax.set_ylabel("v (Mλ)")


def uv_visibilities(output, name, disco):
    """Fitted log-visibility in the uv plane: science, calibrator and their difference.

    Science and calibrator share a colour scale per row so the instrument signature
    common to both is visible; the calibrated column has its own scale.
    """
    modes, calibration, sampled, extent = _uv_inputs(output, name, disco)
    maps = {
        key: _full_plane(calibration[key] @ modes)
        for key in ("science", "calibrator", "calibrated")
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), layout="constrained")
    for r, (part, label) in enumerate([(onp.real, "ln|V|"), (onp.imag, "phase (rad)")]):
        raw = _robust_limit([part(maps["science"]), part(maps["calibrator"])], sampled)
        for c, (key, image) in enumerate(maps.items()):
            limit = raw if key != "calibrated" else _robust_limit([part(image)], sampled)
            _uv_panel(axes[r, c], part(image), extent, sampled, limit, f"{key.capitalize()}: {label}")
    _label_axes(axes)
    fig.suptitle(f"{name}: fitted log-visibility (instrument frame; grey = not sampled)")
    return fig


def uv_model_comparison(output, name, disco, source, label="model"):
    """Calibrated log-visibility vs a Virgil source model, per uv point in units of σ.

    Both are projected onto the observable subspace (the null removed), exactly as
    in the DISCO, so this is the DISCO comparison drawn in the uv plane. Neighbouring
    uv points are correlated, so the per-point RMS is a guide, not a chi-squared.
    """
    modes, calibration, sampled, extent = _uv_inputs(output, name, disco)
    kernel = calibration["kernel"]
    projector = kernel.T @ onp.linalg.solve(kernel @ kernel.T, kernel)
    u, v = disco.sky_uv
    log_model = onp.log(onp.asarray(source.model(u, v, disco.wavelength)))
    model_latent = onp.real(log_model @ modes.conj().T)
    data = _full_plane(projector @ calibration["calibrated"] @ modes)
    model = _full_plane(projector @ model_latent @ modes)
    covariance = projector @ calibration["covariance"] @ projector.T
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), layout="constrained")
    for r, (part, quantity, real_modes) in enumerate(
        [(onp.real, "ln|V|", modes.real), (onp.imag, "phase", modes.imag)]
    ):
        sigma = onp.sqrt(onp.einsum("ik,ij,jk->k", real_modes, covariance, real_modes))
        sigma = _full_plane(sigma).real
        with onp.errstate(divide="ignore", invalid="ignore"):  # sigma = 0 only off the mask
            panels = {
                "Data": part(data) / sigma,
                label.capitalize(): part(model) / sigma,
                "Residual": (part(data) - part(model)) / sigma,
            }
        limit = _robust_limit([panels["Data"]], sampled)
        for c, (key, image) in enumerate(panels.items()):
            title = f"{key}: {quantity} / σ"
            if key == "Residual":
                title += f"  (RMS {onp.sqrt(onp.mean(image[sampled] ** 2)):.2f})"
            _uv_panel(axes[r, c], image, extent, sampled, limit, title)
    _label_axes(axes)
    fig.suptitle(f"{name}: calibrated visibilities vs {label} (instrument frame)")
    return fig


def correlation_whitened(results, discos, columns=4):
    """Virgil's fit_correlation plot with every DISCO value over its own σ: one panel per product.

    ``results`` are Virgil BinaryPipeline results (star + one companion) and ``discos`` the
    DISCOs they fit, both keyed by product. Virgil draws data and model in projected units,
    where σ spans ~40x across one DISCO's modes, so the noisiest modes set the scatter; over σ,
    each point counts as it does in χ². At the best fit the residual is orthogonal to the model,
    so the correlation r is close to the square root of the share of the star-only χ² that the
    companion removes, and the cloud of model against data has slope r²: a flat cloud means most
    of the DISCO signal is something the one-companion model can't fit.
    """
    from amigo.discos import to_virgil
    from virgil.likelihood import whitened_residuals

    names = list(results)
    ncols = min(columns, len(names))
    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), squeeze=False, layout="constrained"
    )
    for ax in axes.flat[len(names) :]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        data = to_virgil(discos[name])
        values = onp.asarray(data.vis).reshape(-1)
        sigma = onp.asarray(data.d_vis).reshape(-1)
        residual = onp.asarray(whitened_residuals(results[name].model("best"), data))
        data_w = values / sigma
        model_w = data_w + residual  # whitened_residuals is (model - data) / σ
        r = onp.corrcoef(data_w, model_w)[0, 1]
        r_projected = onp.corrcoef(values, model_w * sigma)[0, 1]
        chi2 = results[name].summary["chi2"]
        removed = 1 - chi2["companion_reduced"] / chi2["null_reduced"]
        limit = 1.05 * max(onp.abs(data_w).max(), onp.abs(model_w).max())
        ax.plot(data_w, model_w, ".", ms=2.5, alpha=0.5)
        ax.plot([-limit, limit], [-limit, limit], "k--", lw=0.8)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), title=name)
        ax.set(xlabel="data / σ", ylabel="model / σ")
        ax.set_box_aspect(1)
        ax.text(
            0.03,
            0.97,
            f"r = {r:.2f} (projected units: {r_projected:.2f})\n"
            f"companion removes {100 * removed:.0f}% of χ² (√ = {onp.sqrt(removed):.2f})\n"
            f"χ²/N: star {chi2['null_reduced']:.1f} → with companion {chi2['companion_reduced']:.1f}",
            transform=ax.transAxes,
            va="top",
            fontsize="small",
        )
    fig.suptitle("Best fit against data, each value over its own σ")
    return fig


def search_map(output, name, best=None, ax=None, title="Δχ² (point companion)"):
    """Virgil's search map (``plots/search_delta_chi2.png``) redrawn from its ``grids.h5``.

    Virgil's own figure puts the best fit's legend in black on the dark map, so only its cyan
    marker shows. Here the legend's text is white. ``best`` is (ΔRA, ΔDEC) in mas, for
    example the binary fit's companion position; None draws no marker.
    """
    import h5py
    from virgil.plotting import plot_grid_map

    with h5py.File(Path(output) / "binary" / name / "grids.h5", "r") as f:
        grid = {k: onp.asarray(f["axes"][k]) for k in ("dra", "ddec", "flux")}
        delta_chi2 = onp.asarray(f["search/delta_chi2"])
    fig, ax = plot_grid_map(delta_chi2, grid, kind="loglike", label="Δχ²", title=title, ax=ax)
    ax.set_ylabel("ΔDEC (mas)")
    if best is not None:
        ax.scatter(*best, marker="o", s=40, facecolors="none", edgecolors="cyan", label="Virgil's best fit")
        ax.legend(loc="upper right", labelcolor="w", frameon=False)
    return fig, ax
