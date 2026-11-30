"""End to end: a companion next to a waffle spot must not shift the star centre (#319).

On GQ Lup IRDIS DB_H23 2017-06-15 the fit of one spot started on the companion's wing in the corner of
its search box, and re-seeding from the biased centres moved every box towards the companion. The
harness is a copy of the one in ``test_find_star_seed.py`` (there is no test package to import from),
with a companion added.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest
from astropy.io import fits

from spherical.pipeline.steps.find_star import WAFFLE_SPOT_FREQUENCY, fit_centers_in_parallel, lines_intersect

PIXEL = 12.25
WAVES = np.array([2110.0, 2251.0])
LODS = WAVES * 1e-9 / 7.99 * 180 / np.pi * 3600 * 1000 / PIXEL
CROP_X0, CROP_Y0 = 380, 425
FRAME = 220


def _spot(center_xy, lod, s):
    r = WAFFLE_SPOT_FREQUENCY * lod
    return np.array([center_xy[0] + r * np.cos(np.pi / 2 * s), center_xy[1] + r * np.sin(np.pi / 2 * s)])


def _gauss(xx, yy, xy, sigma, peak=1.0):
    return peak * np.exp(-((xx - xy[0]) ** 2 + (yy - xy[1]) ** 2) / (2 * sigma ** 2))


def _waffle_frame(center_xy, lod, companion=None, seed=0):
    """Four unit-peak waffle spots on an exponential halo, optionally with a companion.

    ``companion`` is ``(spot, distance_lod, peak)``: a source of the spot's width placed that many
    lambda/D radially outward from that spot.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:FRAME, :FRAME]
    img = np.zeros((FRAME, FRAME))
    sigma = lod / 2.355
    for s in range(4):
        img += _gauss(xx, yy, _spot(center_xy, lod, s), sigma)
    if companion is not None:
        s, distance_lod, peak = companion
        spot = _spot(center_xy, lod, s)
        outward = (spot - np.asarray(center_xy)) / np.hypot(*(spot - np.asarray(center_xy)))
        img += _gauss(xx, yy, spot + distance_lod * lod * outward, sigma, peak)
    r = np.hypot(xx - center_xy[0], yy - center_xy[1])
    r_spot = WAFFLE_SPOT_FREQUENCY * lod
    img += 0.3 * np.exp(-r / 40.0) / np.exp(-r_spot / 40.0)
    return img + rng.normal(0, 0.01, img.shape)


def _write_observation(tmp_path, true_centers, n_frames=3, companion=None):
    """``companion`` is ``(channel, spot, distance_lod, peak)``."""
    import pandas as pd

    cube = np.empty((2, n_frames, FRAME, FRAME), dtype=np.float32)
    for ch in range(2):
        comp = companion[1:] if companion is not None and companion[0] == ch else None
        for i in range(n_frames):
            cube[ch, i] = _waffle_frame(true_centers[ch], LODS[ch], comp, seed=10 * ch + i)
    header = fits.Header()
    header["HIERARCH SPHERICAL CROP APPLIED"] = True
    header["HIERARCH SPHERICAL CROP SIZE"] = FRAME
    for ch in range(2):
        header[f"HIERARCH SPHERICAL CROP X0 CH{ch}"] = CROP_X0
        header[f"HIERARCH SPHERICAL CROP Y0 CH{ch}"] = CROP_Y0
    fits.writeto(tmp_path / "center_cube.fits", cube, header, overwrite=True)
    fits.writeto(tmp_path / "wavelengths.fits", WAVES, overwrite=True)
    pd.DataFrame({
        "OCS WAFFLE ORIENT": ["+"] * n_frames,
        "INS COMB IFLT": ["DB_K12"] * n_frames,
    }).to_csv(tmp_path / "frames_info_center.csv", index=False)


def _observation():
    from unittest.mock import MagicMock

    obs = MagicMock()
    obs.observation = {"INSTRUMENT": ["IRDIS"], "FILTER": ["DB_K12"], "WAFFLE_MODE": [True]}
    obs.frames = {"CORO": None}
    return obs


def _cropped_nominal():
    from spherical.pipeline.steps.irdis_preprocess import NOMINAL_STAR_POSITIONS_K_BAND

    nominal = np.array(NOMINAL_STAR_POSITIONS_K_BAND, dtype=float)
    nominal[:, 0] -= CROP_X0
    nominal[:, 1] -= CROP_Y0
    return nominal


# 2 lambda/D outward puts the companion 1.5 px beyond the edge of the 16 px search box, so its wing is
# the brightest pixel in the box and the fit starts there, as on GQ Lup. At 2.5 lambda/D the spot only
# moved by 0.1 px, even at peak 10.
COMPANION = (1, 0, 2.0, 10.0)


@pytest.mark.parametrize("dy", [0.0, 3.0, 6.0, 10.0])
def test_capture_in_every_frame_is_recovered(tmp_path, dy):
    truth = _cropped_nominal() + np.array([0.3, dy])
    _write_observation(tmp_path, truth, companion=COMPANION)

    fit_centers_in_parallel(str(tmp_path), _observation(), ncpu=1, n_center_plots=0)

    spots = fits.getdata(tmp_path / "additional_outputs" / "spot_centers.fits")
    true_spot0 = _spot(truth[1], LODS[1], 0)
    off = np.hypot(*(spots[1, :, 0] - true_spot0).T)
    assert (~np.isfinite(off) | (off > 1.0)).any(), "the companion did not disturb the spot-0 fit"

    centers = fits.getdata(tmp_path / "image_centers.fits")
    for ch in range(2):
        assert np.abs(centers[ch] - truth[ch]).max() < 0.1, f"ch{ch}: {centers[ch]} vs {truth[ch]}"

    frames = fits.getdata(tmp_path / "additional_outputs" / "centre_diagnostics.fits", "FRAMES")
    ch1 = frames[frames["CHANNEL"] == 1]
    assert (ch1["ESTIMATOR"] == "three").all()
    assert (ch1["LEFT_OUT"] == 0).all()


def test_clean_sequence_matches_raw_intersection(tmp_path):
    truth = _cropped_nominal() + np.array([0.25, 0.0])
    _write_observation(tmp_path, truth)

    fit_centers_in_parallel(str(tmp_path), _observation(), ncpu=1, n_center_plots=0)

    spots = fits.getdata(tmp_path / "additional_outputs" / "spot_centers.fits")
    centers = fits.getdata(tmp_path / "image_centers.fits")
    raw = np.array([[lines_intersect(s[0], s[2], s[1], s[3]) for s in spots[ch]] for ch in range(2)])
    assert np.array_equal(centers, raw, equal_nan=True)
    frames = fits.getdata(tmp_path / "additional_outputs" / "centre_diagnostics.fits", "FRAMES")
    assert (frames["ESTIMATOR"] == "four").all()


def test_capture_warning_is_logged(tmp_path, caplog):
    truth = _cropped_nominal() + np.array([0.3, 0.0])
    _write_observation(tmp_path, truth, companion=COMPANION)

    with caplog.at_level(logging.WARNING):
        fit_centers_in_parallel(str(tmp_path), _observation(), ncpu=1, n_center_plots=0)

    records = [r for r in caplog.records if getattr(r, "status", None) == "spot_capture"]
    assert [getattr(r, "channel", None) for r in records] == [1]


def test_seed_counts_as_converged_when_the_last_reseed_settles(tmp_path, monkeypatch, caplog):
    """All three re-seeds may run and the last one still settle; only an unsettled last pass is a warning."""
    import spherical.pipeline.steps.find_star as find_star

    real = find_star.seed_boxes_would_move
    calls = {"n": 0}

    def moved(old, new):
        calls["n"] += 1
        return True if calls["n"] <= 3 else real(old, new)

    monkeypatch.setattr(find_star, "seed_boxes_would_move", moved)
    _write_observation(tmp_path, _cropped_nominal() + np.array([0.25, 0.0]))
    with caplog.at_level(logging.WARNING):
        fit_centers_in_parallel(str(tmp_path), _observation(), ncpu=1, n_center_plots=0)

    assert fits.getheader(tmp_path / "additional_outputs" / "centre_diagnostics.fits")["SEEDCONV"] is True
    assert not [r for r in caplog.records if getattr(r, "status", None) == "seed_not_converged"]
