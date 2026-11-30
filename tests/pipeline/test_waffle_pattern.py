"""Waffle-pattern check and robust star centre (#319).

A bright source next to a waffle spot can capture that spot's fit. The centre is then taken from the
three spots that agree with the waffle pattern. The measured pattern is a parallelogram rather than a
square, so the three-spot centre uses a measured template.
"""
from __future__ import annotations

import numpy as np
import pytest

from spherical.pipeline.waffle_pattern import (
    capture_tolerance_px,
    frame_centre,
    spot_directions,
    three_spot_centre,
)

LOD = 4.45          # IRDIS K1 lambda/D in pixels
RADIUS = 50.0
TRUTH = np.array([120.3, 119.7])


def _pattern(centre, radius, orientation="+", instrument="IRDIS", skew_deg=0.0):
    """Four exact spots; ``skew_deg`` rotates the 1-3 pair so the diagonals are not perpendicular."""
    spots = np.asarray(centre) + radius * spot_directions(orientation, instrument)
    if skew_deg:
        a = np.radians(skew_deg)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        for s in (1, 3):
            spots[s] = centre + rot @ (spots[s] - centre)
    return spots


def _intersection(spots):
    """Intersection of the lines 0-2 and 1-3, like ``lines_intersect``."""
    p, r = spots[0], spots[2] - spots[0]
    q, s = spots[1], spots[3] - spots[1]
    cross = r[0] * s[1] - r[1] * s[0]
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / cross
    return p + t * r


def _call(spots, template=None, intersection=None, orientation="+", lod=LOD):
    if intersection is None:
        intersection = _intersection(spots) if np.isfinite(spots).all() else np.full(2, np.nan)
    return frame_centre(spots, intersection, spot_directions(orientation, "IRDIS"),
                        capture_tolerance_px(lod), template)


def test_spot_directions_follow_orientation():
    angle = lambda v: np.degrees(np.arctan2(v[1], v[0])) % 360  # noqa: E731
    assert angle(spot_directions("+", "IRDIS")[0]) == pytest.approx(0.0, abs=1e-9)
    assert angle(spot_directions("x", "IRDIS")[0]) == pytest.approx(45.0)
    assert angle(spot_directions("+", "IFS")[0]) == pytest.approx(100.5)
    assert angle(spot_directions("x", "ifs")[1]) == pytest.approx(235.5)
    assert np.allclose(np.hypot(*spot_directions("x", "IFS").T), 1.0)


def test_unknown_instrument_raises():
    with pytest.raises(ValueError):
        spot_directions("+", "ZIMPOL")


def test_capture_tolerance_has_a_floor():
    assert capture_tolerance_px(1.0) == 1.0
    assert capture_tolerance_px(4.45) == pytest.approx(2.225)


def test_four_spot_frame_returns_the_intersection_unchanged():
    spots = _pattern(TRUTH, RADIUS)
    intersection = _intersection(spots)
    result = _call(spots, intersection=intersection)
    assert np.array_equal(result.centre, intersection)
    assert result.estimator == "four"
    assert result.left_out == -1
    assert list(result.status) == ["ok"] * 4


@pytest.mark.parametrize("orientation", ["+", "x"])
@pytest.mark.parametrize("left_out", range(4))
def test_three_spot_centre_exact_for_parallelogram(orientation, left_out):
    spots = _pattern(TRUTH, RADIUS, orientation=orientation, skew_deg=0.5)
    template = spots - TRUTH
    assert three_spot_centre(spots, template, left_out) == pytest.approx(TRUTH, abs=1e-9)


@pytest.mark.parametrize("direction", ["radial", "tangential"])
def test_displaced_spot_is_flagged_and_recovered(direction):
    clean = _pattern(TRUTH, RADIUS, skew_deg=0.5)
    template = clean - TRUTH
    spots = clean.copy()
    u = spot_directions("+", "IRDIS")[2]
    step = u if direction == "radial" else np.array([-u[1], u[0]])
    spots[2] += 2 * LOD * step
    result = _call(spots, template=template)
    assert result.estimator == "three"
    assert result.left_out == 2
    assert result.status[2] == "capture"
    assert result.centre == pytest.approx(TRUTH, abs=1e-9)


def test_nan_spot_is_recovered():
    clean = _pattern(TRUTH, RADIUS)
    spots = clean.copy()
    spots[1] = np.nan
    result = _call(spots, template=clean - TRUTH)
    assert result.estimator == "three"
    assert result.left_out == 1
    assert result.status[1] == "fit_failed"
    assert result.centre == pytest.approx(TRUTH, abs=1e-9)


def test_two_displaced_spots_fail():
    clean = _pattern(TRUTH, RADIUS)
    spots = clean.copy()
    spots[0] += [2 * LOD, 0.0]
    spots[1] += [0.0, 2 * LOD]
    result = _call(spots, template=clean - TRUTH)
    assert result.estimator == "failed"
    assert np.isnan(result.centre).all()


def test_square_fallback_is_tagged():
    spots = _pattern(TRUTH, RADIUS)
    spots[3] += [0.0, -2 * LOD]
    result = _call(spots, template=None)
    assert result.estimator == "three_square"
    assert result.left_out == 3
    assert result.centre == pytest.approx(TRUTH, abs=1e-9)


def test_small_noise_keeps_four():
    rng = np.random.default_rng(1)
    spots = _pattern(TRUTH, RADIUS) + rng.normal(0, 0.1, (4, 2))
    assert _call(spots).estimator == "four"


# --------------------------------------------------------------------------
# Sequence level: templates, fallbacks and the diagnostics file.
# --------------------------------------------------------------------------

from spherical.pipeline.waffle_pattern import robust_centres, write_centre_diagnostics  # noqa: E402

WAVES = np.array([2110.0, 2251.0])
LODS = WAVES * 1e-9 / 7.99 * 206264806.2 / 12.25


def _sequence(n_frames=5, orientations=None, skew_deg=0.0, displaced=(), noise=0.0, rotate_deg=0.0, seed=0,
              rotate_channels=(0,)):
    """Spot positions of a two-channel IRDIS sequence with radii proportional to wavelength.

    ``displaced`` lists ``(channel, frame or None for all, spot)`` moved 3 lambda/D tangentially.
    ``rotate_deg`` rotates the whole pattern of the channels in ``rotate_channels`` against the prediction.
    """
    rng = np.random.default_rng(seed)
    orientations = np.array(orientations if orientations is not None else ["+"] * n_frames)
    spots = np.empty((2, n_frames, 4, 2))
    for k in range(2):
        for i in range(n_frames):
            spots[k, i] = _pattern(TRUTH, 10 * np.sqrt(2) * LODS[k], orientations[i], skew_deg=skew_deg)
            if k in rotate_channels and rotate_deg:
                a = np.radians(rotate_deg)
                rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                spots[k, i] = TRUTH + (spots[k, i] - TRUTH) @ rot.T
    spots += rng.normal(0, noise, spots.shape) if noise else 0.0
    for k, frame, s in displaced:
        frames = range(n_frames) if frame is None else [frame]
        for i in frames:
            u = spot_directions(orientations[i], "IRDIS")[s]
            spots[k, i, s] += 3 * LODS[k] * np.array([-u[1], u[0]])
    inter = np.array([[_intersection(spots[k, i]) for i in range(n_frames)] for k in range(2)])
    return spots, inter, orientations


def _robust(spots, inter, orientations):
    return robust_centres(spots, inter, WAVES, LODS, orientations, "IRDIS")


def test_clean_sequence_is_bit_identical():
    spots, inter, orient = _sequence(noise=0.05)
    result = _robust(spots, inter, orient)
    assert np.array_equal(result.centres, inter)
    assert (result.estimator == "four").all()


def test_template_falls_back_to_nearest_channel_scaled():
    spots, inter, orient = _sequence(skew_deg=0.5, displaced=[(1, None, 0)])
    result = _robust(spots, inter, orient)
    assert (result.estimator[1] == "three").all()
    assert (result.left_out[1] == 0).all()
    assert np.abs(result.centres[1] - TRUTH).max() < 1e-6


def test_mixed_orientation_uses_each_frames_header():
    spots, inter, orient = _sequence(n_frames=6, orientations=["x"] * 3 + ["+"] * 3, displaced=[(0, 4, 2)])
    result = _robust(spots, inter, orient)
    assert result.estimator[0, 4] == "three"
    assert np.abs(result.centres - TRUTH).max() < 1e-6


def test_all_nan_channel_stays_nan():
    spots, inter, orient = _sequence()
    spots[0] = np.nan
    inter[0] = np.nan
    result = _robust(spots, inter, orient)
    assert np.isnan(result.centres[0]).all()
    assert (result.estimator[0] == "failed").all()
    assert np.array_equal(result.centres[1], inter[1])


def test_square_fallback_when_no_channel_has_a_template():
    spots, inter, orient = _sequence(displaced=[(0, None, 1), (1, None, 1)])
    result = _robust(spots, inter, orient)
    assert (result.estimator == "three_square").all()
    assert np.abs(result.centres - TRUTH).max() < 1e-6


def test_model_mismatch_keeps_raw_intersection():
    """A wrong pattern model affects every channel of an orientation, so all of them fail the check."""
    spots, inter, orient = _sequence(rotate_deg=20.0, rotate_channels=(0, 1))
    result = _robust(spots, inter, orient)
    assert (result.estimator == "unchecked").all()
    assert np.array_equal(result.centres, inter)
    assert result.unchecked_groups == [(0, "+"), (1, "+")]


def test_single_hopeless_channel_stays_failed():
    """One channel whose spots are bad in every frame is a bad channel, not a wrong pattern model."""
    spots, inter, orient = _sequence(displaced=[(0, None, 0), (0, None, 1)])
    result = _robust(spots, inter, orient)
    assert (result.estimator[0] == "failed").all()
    assert np.isnan(result.centres[0]).all()
    assert result.unchecked_groups == []
    assert (result.estimator[1] == "four").all()


def test_diagonal_difference_only_for_four():
    spots, inter, orient = _sequence(displaced=[(0, 2, 3)], noise=0.05)
    result = _robust(spots, inter, orient)
    four = result.estimator == "four"
    assert np.isfinite(result.diagonal_difference[four]).all()
    assert np.isnan(result.diagonal_difference[~four]).all()
    expected = (spots[1, 0, 0] + spots[1, 0, 2]) / 2 - (spots[1, 0, 1] + spots[1, 0, 3]) / 2
    assert result.diagonal_difference[1, 0] == pytest.approx(expected)


def test_diagnostics_file_schema(tmp_path):
    from astropy.io import fits

    spots, inter, orient = _sequence(displaced=[(1, 1, 2)])
    result = _robust(spots, inter, orient)
    path = tmp_path / "centre_diagnostics.fits"
    write_centre_diagnostics(path, result, spots, orient, "IRDIS", {"SEEDCONV": True})
    with fits.open(path) as hdul:
        assert [h.name for h in hdul] == ["PRIMARY", "SPOTS", "FRAMES"]
        head = hdul[0].header
        assert head["SEEDCONV"] is True
        assert head["INSTRUME"] == "IRDIS"
        for key in ("CAPFLOOR", "CAPTOLLD", "PHI0"):
            assert key in head
        spots_t, frames_t = hdul["SPOTS"].data, hdul["FRAMES"].data
        assert len(spots_t) == 2 * 5 * 4 and len(frames_t) == 2 * 5
        assert set(spots_t.names) == {"CHANNEL", "FRAME", "SPOT", "X", "Y", "STATUS", "RADIAL", "TANGENTIAL", "USED"}
        assert set(frames_t.names) == {"CHANNEL", "FRAME", "X", "Y", "ESTIMATOR", "LEFT_OUT", "ORIENT", "D_X", "D_Y"}
        row = (frames_t["CHANNEL"] == 1) & (frames_t["FRAME"] == 1)
        assert frames_t["ESTIMATOR"][row][0] == "three" and frames_t["LEFT_OUT"][row][0] == 2
        sel = (spots_t["CHANNEL"] == 1) & (spots_t["FRAME"] == 1)
        assert list(spots_t["USED"][sel]) == [True, True, False, True]
        assert spots_t["STATUS"][sel][2] == "capture"


# --------------------------------------------------------------------------
# Final review fixes.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("factor", [1.2, 1.5])
def test_tangential_capture_below_two_tolerances_is_flagged(factor):
    """A sideways pull shifts the intersection by half, so the plain residuals stay below the tolerance."""
    clean = _pattern(TRUTH, RADIUS, skew_deg=0.5)
    spots = clean.copy()
    u = spot_directions("+", "IRDIS")[2]
    spots[2] += factor * capture_tolerance_px(LOD) * np.array([-u[1], u[0]])
    result = _call(spots, template=clean - TRUTH)
    assert result.estimator == "three"
    assert result.left_out == 2
    assert result.centre == pytest.approx(TRUTH, abs=1e-9)


def test_unchecked_frames_mark_their_spots_as_used(tmp_path):
    from astropy.io import fits

    spots, inter, orient = _sequence(rotate_deg=20.0, rotate_channels=(0, 1))
    result = _robust(spots, inter, orient)
    assert (result.spot_status[0] == "ok").all()
    path = tmp_path / "d.fits"
    write_centre_diagnostics(path, result, spots, orient, "IRDIS", {"SEEDCONV": True})
    table = fits.getdata(path, "SPOTS")
    assert table["USED"][table["CHANNEL"] == 0].all()


def test_ifs_logs_one_summary_warning():
    import logging

    from spherical.pipeline.steps.find_star import _log_spot_checks
    from spherical.pipeline.waffle_pattern import RobustCentres

    n_wave, n_frames = 39, 3
    estimator = np.full((n_wave, n_frames), "four", dtype="<U12")
    estimator[:, 0] = "three"
    status = np.full((n_wave, n_frames, 4), "ok", dtype="<U10")
    status[:, 0, 1] = "capture"
    left = np.full((n_wave, n_frames), -1, dtype=np.int8)
    left[:, 0] = 1
    nan = np.full((n_wave, n_frames, 4), np.nan)
    robust = RobustCentres(np.zeros((n_wave, n_frames, 2)), estimator, left, status, nan, nan,
                           np.zeros((n_wave, n_frames, 2)))
    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    logger = logging.getLogger("test_ifs_summary")
    logger.addHandler(Collect())
    logger.setLevel(logging.INFO)
    _log_spot_checks(robust, logger)
    warnings = [r for r in records if getattr(r, "status", None) == "spot_capture"]
    assert len(warnings) == 1


def test_model_mismatch_logs_one_warning_per_orientation():
    import logging

    from spherical.pipeline.steps.find_star import _log_spot_checks
    from spherical.pipeline.waffle_pattern import RobustCentres

    n_wave, n_frames = 39, 2
    estimator = np.full((n_wave, n_frames), "unchecked", dtype="<U12")
    status = np.full((n_wave, n_frames, 4), "ok", dtype="<U10")
    nan = np.full((n_wave, n_frames, 4), np.nan)
    robust = RobustCentres(np.zeros((n_wave, n_frames, 2)), estimator, np.full((n_wave, n_frames), -1, dtype=np.int8),
                           status, nan, nan, np.zeros((n_wave, n_frames, 2)), [(k, "x") for k in range(n_wave)])
    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    logger = logging.getLogger("test_mismatch_summary")
    logger.addHandler(Collect())
    logger.setLevel(logging.INFO)
    _log_spot_checks(robust, logger)
    assert len([r for r in records if getattr(r, "status", None) == "pattern_model_mismatch"]) == 1
