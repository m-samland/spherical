"""Check fitted waffle spots against the waffle pattern and take a robust star centre (#319).

A bright source next to a waffle spot can capture that spot's fit. The diagonal intersection then puts
the star centre pixels off in every frame, and the seed iteration of the centring step locks the error
in. Each frame's four spots are therefore checked against the predicted pattern, and when one spot
disagrees the centre comes from the other three.

The three-spot centre uses a template measured on the same sequence, not an ideal square. The measured
pattern is a parallelogram (diagonals 0.06 to 0.52 degrees off perpendicular, depending on instrument and
waffle orientation, measured over the spectral library), and a square would put the centre 0.1 to 0.5 px off.

The check runs on the fitted spot positions only, so this module needs no images and imports nothing
from the centring step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAPTURE_FLOOR_PX = 1.0
CAPTURE_TOLERANCE_LOD = 0.5
# Measured over the develop spectral library (2026-11-30). The IFS value differs from the 102 degrees
# used to place the search boxes, which stay unchanged so that existing centres do not move.
PATTERN_ANGLE_OFFSET_DEG = {"IRDIS": 0.0, "IFS": 100.5}

SPOT_OK = "ok"
SPOT_FIT_FAILED = "fit_failed"
SPOT_CAPTURE = "capture"

FOUR = "four"
THREE = "three"
THREE_SQUARE = "three_square"
UNCHECKED = "unchecked"
FAILED = "failed"


def spot_directions(orientation: str, instrument: str) -> np.ndarray:
    """Unit vectors from the star to the four waffle spots, in the spot order of the search boxes.

    Args:
        orientation: The frame's resolved waffle orientation, ``"x"`` or ``"+"``.
        instrument: ``"IRDIS"`` or ``"IFS"``, case-insensitive.

    Returns:
        Array of shape ``(4, 2)`` with ``(x, y)`` unit vectors.

    Raises:
        ValueError: If the instrument is not IRDIS or IFS.
    """
    instrument = str(instrument).upper()
    if instrument not in PATTERN_ANGLE_OFFSET_DEG:
        raise ValueError(f"Unknown instrument {instrument!r}; expected IRDIS or IFS.")
    base = PATTERN_ANGLE_OFFSET_DEG[instrument] + (45.0 if orientation == "x" else 0.0)
    angles = np.radians(base + 90.0 * np.arange(4))
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def capture_tolerance_px(lod_px: float) -> float:
    """Largest distance of a spot from the predicted pattern that still counts as consistent."""
    return max(CAPTURE_FLOOR_PX, CAPTURE_TOLERANCE_LOD * float(lod_px))


def spot_residuals(spots: np.ndarray, centre: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radial and tangential offsets of each spot from the pattern placed at ``centre``.

    The pattern radius is the median spot radius about ``centre``, which tolerates one bad spot.

    Args:
        spots: Shape ``(4, 2)``, NaN for a failed fit.
        centre: Shape ``(2,)``.
        directions: Shape ``(4, 2)`` from `spot_directions`.

    Returns:
        ``(radial, tangential)``, each of shape ``(4,)``, NaN where the spot or the centre is NaN.
    """
    spots = np.asarray(spots, dtype=float)
    centre = np.asarray(centre, dtype=float)
    offsets = spots - centre
    radii = np.hypot(offsets[:, 0], offsets[:, 1])
    if not np.isfinite(radii).any():
        nan = np.full(4, np.nan)
        return nan, nan.copy()
    residual = offsets - np.nanmedian(radii) * directions
    radial = np.sum(residual * directions, axis=1)
    tangential = directions[:, 0] * residual[:, 1] - directions[:, 1] * residual[:, 0]
    return radial, tangential


def three_spot_centre(spots: np.ndarray, template: np.ndarray, left_out: int) -> np.ndarray:
    """Star centre from three spots and the pattern template (spot offsets from the star)."""
    keep = [s for s in range(4) if s != left_out]
    return np.mean(np.asarray(spots, dtype=float)[keep] - np.asarray(template, dtype=float)[keep], axis=0)


@dataclass
class FrameCentre:
    """Robust centre of one frame and channel, with the status of each spot."""

    centre: np.ndarray
    estimator: str
    left_out: int
    status: np.ndarray
    radial: np.ndarray
    tangential: np.ndarray


def _distance(radial, tangential):
    return np.hypot(radial, tangential)


def _each_spot_agrees_with_the_others(spots, intersection, directions, tolerance_px, template) -> bool:
    """True when every spot lies within the tolerance of where the other three put it.

    A sideways pull on one spot tilts its diagonal and moves the intersection by half the pull, so its
    residual about the intersection is only half its displacement. Predicting each spot from the other
    three shows the full displacement.
    """
    if template is None:
        radius = np.median(np.hypot(*(spots - intersection).T))
        template = radius * directions
    for j in range(4):
        predicted = three_spot_centre(spots, template, j) + template[j]
        if np.hypot(*(spots[j] - predicted)) > tolerance_px:
            return False
    return True


def frame_centre(spots, intersection, directions, tolerance_px, template) -> FrameCentre:
    """Centre of one frame from the spots that agree with the waffle pattern.

    Args:
        spots: Shape ``(4, 2)`` fitted spot positions, NaN for a failed fit.
        intersection: Shape ``(2,)`` four-spot diagonal intersection, NaN if a spot failed.
        directions: Shape ``(4, 2)`` from `spot_directions` for this frame's orientation.
        tolerance_px: From `capture_tolerance_px`.
        template: Shape ``(4, 2)`` measured spot offsets from the star, or ``None`` to use the ideal
            square. The square's radius is half the length of the intact diagonal, because a radius error
            enters the three-spot mean at a third of its size and the predicted radius is off by up to
            1.7 %.

    Returns:
        A `FrameCentre`. With all four spots consistent the centre is ``intersection`` itself.
    """
    spots = np.asarray(spots, dtype=float)
    intersection = np.asarray(intersection, dtype=float)
    finite = np.isfinite(spots).all(axis=1)
    status = np.where(finite, SPOT_OK, SPOT_FIT_FAILED).astype("<U10")

    if finite.all() and np.isfinite(intersection).all():
        radial, tangential = spot_residuals(spots, intersection, directions)
        if np.all(_distance(radial, tangential) <= tolerance_px) and _each_spot_agrees_with_the_others(
            spots, intersection, directions, tolerance_px, template
        ):
            return FrameCentre(intersection, FOUR, -1, status, radial, tangential)

    best = None
    for j in range(4):
        keep = [s for s in range(4) if s != j]
        if not finite[keep].all():
            continue
        if template is not None:
            offsets = template
        else:
            pair = [(j + 1) % 4, (j + 3) % 4]
            offsets = 0.5 * np.hypot(*(spots[pair[0]] - spots[pair[1]])) * directions
        centre = three_spot_centre(spots, offsets, j)
        masked = spots.copy()
        masked[j] = np.nan
        radial, tangential = spot_residuals(masked, centre, directions)
        worst = np.max(_distance(radial, tangential)[keep])
        if finite[j]:
            radius = np.median(np.hypot(*(spots[keep] - centre).T))
            left = spots[j] - centre - radius * directions[j]
            left_bad = np.hypot(*left) > tolerance_px
        else:
            left_bad = True
        if worst <= tolerance_px and left_bad and (best is None or worst < best[2]):
            best = (j, centre, worst)

    if best is not None:
        j, centre, _ = best
        status[j] = SPOT_CAPTURE if finite[j] else SPOT_FIT_FAILED
        radial, tangential = spot_residuals(spots, centre, directions)
        estimator = THREE if template is not None else THREE_SQUARE
        return FrameCentre(centre, estimator, j, status, radial, tangential)

    if np.isfinite(intersection).all():
        radial, tangential = spot_residuals(spots, intersection, directions)
        status[finite & (_distance(radial, tangential) > tolerance_px)] = SPOT_CAPTURE
    else:
        radial = tangential = np.full(4, np.nan)
    return FrameCentre(np.full(2, np.nan), FAILED, -1, status, radial, tangential)


def pattern_templates(spots: np.ndarray, intersections: np.ndarray, accepted: np.ndarray,
                      orientations: np.ndarray) -> dict[str, np.ndarray]:
    """Median spot offsets from the star over the accepted frames, per waffle orientation.

    Args:
        spots: Shape ``(n_frames, 4, 2)``.
        intersections: Shape ``(n_frames, 2)``.
        accepted: Shape ``(n_frames,)``, frames whose four spots all agree with the pattern.
        orientations: Shape ``(n_frames,)``, ``"x"`` or ``"+"``.

    Returns:
        Orientation to template of shape ``(4, 2)``, for orientations with at least one accepted frame.
    """
    orientations = np.asarray(orientations)
    templates = {}
    for orient in np.unique(orientations):
        sel = accepted & (orientations == orient)
        if sel.any():
            templates[str(orient)] = np.median(spots[sel] - intersections[sel][:, None, :], axis=0)
    return templates


@dataclass
class RobustCentres:
    """Robust centres of a whole sequence and how each was obtained."""

    centres: np.ndarray
    estimator: np.ndarray
    left_out: np.ndarray
    spot_status: np.ndarray
    radial: np.ndarray
    tangential: np.ndarray
    diagonal_difference: np.ndarray
    unchecked_groups: list[tuple[int, str]] = field(default_factory=list)


def _channel_templates(spot_centers, intersections, accepted, orientations, wavelengths_nm):
    """Templates per channel and orientation, borrowed from the nearest channel when a channel has none."""
    n_wave = spot_centers.shape[0]
    own = [pattern_templates(spot_centers[k], intersections[k], accepted[k], orientations) for k in range(n_wave)]
    templates = []
    for k in range(n_wave):
        chosen = {}
        for orient in np.unique(orientations):
            orient = str(orient)
            donors = [j for j in range(n_wave) if orient in own[j]]
            if not donors:
                continue
            j = min(donors, key=lambda j: abs(wavelengths_nm[j] - wavelengths_nm[k]))
            chosen[orient] = own[j][orient] * (wavelengths_nm[k] / wavelengths_nm[j])
        templates.append(chosen)
    return templates


def robust_centres(spot_centers, intersections, wavelengths_nm, lod_px, orientations, instrument) -> RobustCentres:
    """Robust star centre of every frame and channel of a waffle sequence.

    Args:
        spot_centers: Shape ``(n_wave, n_frames, 4, 2)`` fitted spot positions, NaN for a failed fit.
        intersections: Shape ``(n_wave, n_frames, 2)`` four-spot diagonal intersections.
        wavelengths_nm: Shape ``(n_wave,)``.
        lod_px: Shape ``(n_wave,)``, lambda/D in pixels.
        orientations: Shape ``(n_frames,)`` resolved waffle orientation of each frame.
        instrument: ``"IRDIS"`` or ``"IFS"``.

    Returns:
        A `RobustCentres`. Frames whose four spots all agree keep their intersection unchanged.
    """
    spot_centers = np.asarray(spot_centers, dtype=float)
    intersections = np.asarray(intersections, dtype=float)
    wavelengths_nm = np.ravel(np.asarray(wavelengths_nm, dtype=float))
    lod_px = np.ravel(np.asarray(lod_px, dtype=float))
    orientations = np.asarray([str(o) for o in orientations])
    n_wave, n_frames = spot_centers.shape[:2]
    directions = {o: spot_directions(o, instrument) for o in np.unique(orientations)}
    tolerances = [capture_tolerance_px(lod_px[k]) for k in range(n_wave)]

    accepted = np.zeros((n_wave, n_frames), dtype=bool)
    for k in range(n_wave):
        for i in range(n_frames):
            first = frame_centre(spot_centers[k, i], intersections[k, i], directions[orientations[i]], tolerances[k], None)
            accepted[k, i] = first.estimator == FOUR
    templates = _channel_templates(spot_centers, intersections, accepted, orientations, wavelengths_nm)

    centres = np.full((n_wave, n_frames, 2), np.nan)
    estimator = np.full((n_wave, n_frames), FAILED, dtype="<U12")
    left_out = np.full((n_wave, n_frames), -1, dtype=np.int8)
    spot_status = np.full((n_wave, n_frames, 4), SPOT_FIT_FAILED, dtype="<U10")
    radial = np.full((n_wave, n_frames, 4), np.nan)
    tangential = np.full((n_wave, n_frames, 4), np.nan)
    for k in range(n_wave):
        for i in range(n_frames):
            result = frame_centre(spot_centers[k, i], intersections[k, i], directions[orientations[i]],
                                  tolerances[k], templates[k].get(orientations[i]))
            centres[k, i] = result.centre
            estimator[k, i] = result.estimator
            left_out[k, i] = result.left_out
            spot_status[k, i] = result.status
            radial[k, i] = result.radial
            tangential[k, i] = result.tangential

    # When no frame of any channel matches the pattern for an orientation, the pattern model does not fit
    # this data (another spot geometry, a wrong angle constant), and the raw intersections are kept, which
    # does no worse than before this check existed. A single channel failing throughout while others pass
    # is a bad channel, such as an IFS band edge with barely visible spots, and stays without a centre.
    unchecked_groups = []
    for orient in np.unique(orientations):
        sel = orientations == orient
        if (estimator[:, sel] != FAILED).any():
            continue
        for k in range(n_wave):
            has_raw = sel & np.isfinite(intersections[k]).all(axis=1)
            if has_raw.any():
                centres[k, has_raw] = intersections[k, has_raw]
                estimator[k, has_raw] = UNCHECKED
                spot_status[k, has_raw] = np.where(np.isfinite(spot_centers[k, has_raw]).all(-1), SPOT_OK, SPOT_FIT_FAILED)
                unchecked_groups.append((k, str(orient)))

    diagonal = (spot_centers[:, :, 0] + spot_centers[:, :, 2]) / 2 - (spot_centers[:, :, 1] + spot_centers[:, :, 3]) / 2
    diagonal[estimator != FOUR] = np.nan
    return RobustCentres(centres, estimator, left_out, spot_status, radial, tangential, diagonal, unchecked_groups)


def write_centre_diagnostics(path, result: RobustCentres, spot_centers, orientations, instrument, header_cards) -> None:
    """Write the per-spot and per-frame record of the robust centring to a FITS file.

    Args:
        path: Output path, usually ``additional_outputs/centre_diagnostics.fits``.
        result: From `robust_centres`.
        spot_centers: Shape ``(n_wave, n_frames, 4, 2)``, the fitted spots `result` was computed from.
        orientations: Shape ``(n_frames,)``.
        instrument: ``"IRDIS"`` or ``"IFS"``.
        header_cards: Extra primary-header cards, such as ``{"SEEDCONV": True}``.
    """
    from astropy.io import fits
    from astropy.table import Table

    spot_centers = np.asarray(spot_centers, dtype=float)
    n_wave, n_frames = spot_centers.shape[:2]
    channel, frame, spot = np.meshgrid(np.arange(n_wave), np.arange(n_frames), np.arange(4), indexing="ij")
    used = (
        (result.estimator[..., None] != FAILED)
        & (result.spot_status == SPOT_OK)
        & (spot != result.left_out[..., None])
    )
    spots_table = Table({
        "CHANNEL": channel.ravel().astype(np.int16),
        "FRAME": frame.ravel().astype(np.int32),
        "SPOT": spot.ravel().astype(np.int16),
        "X": spot_centers[..., 0].ravel(),
        "Y": spot_centers[..., 1].ravel(),
        "STATUS": result.spot_status.ravel(),
        "RADIAL": result.radial.ravel(),
        "TANGENTIAL": result.tangential.ravel(),
        "USED": used.ravel(),
    })
    channel2, frame2 = np.meshgrid(np.arange(n_wave), np.arange(n_frames), indexing="ij")
    orient = np.broadcast_to(np.asarray([str(o) for o in orientations], dtype="<U1"), (n_wave, n_frames))
    frames_table = Table({
        "CHANNEL": channel2.ravel().astype(np.int16),
        "FRAME": frame2.ravel().astype(np.int32),
        "X": result.centres[..., 0].ravel(),
        "Y": result.centres[..., 1].ravel(),
        "ESTIMATOR": result.estimator.ravel(),
        "LEFT_OUT": result.left_out.ravel().astype(np.int16),
        "ORIENT": orient.ravel(),
        "D_X": result.diagonal_difference[..., 0].ravel(),
        "D_Y": result.diagonal_difference[..., 1].ravel(),
    })
    primary = fits.PrimaryHDU()
    primary.header["CAPFLOOR"] = (CAPTURE_FLOOR_PX, "capture tolerance floor [px]")
    primary.header["CAPTOLLD"] = (CAPTURE_TOLERANCE_LOD, "capture tolerance [lambda/D]")
    primary.header["PHI0"] = (PATTERN_ANGLE_OFFSET_DEG[str(instrument).upper()], "pattern angle offset [deg]")
    primary.header["INSTRUME"] = str(instrument).upper()
    for key, value in header_cards.items():
        primary.header[key] = value
    hdul = fits.HDUList([
        primary,
        fits.BinTableHDU(spots_table, name="SPOTS"),
        fits.BinTableHDU(frames_table, name="FRAMES"),
    ])
    hdul.writeto(Path(path), overwrite=True)
