"""Tests for the IRDIS branch of the shared find_centers step (Phase 5)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits


def _make_center_cube_file(tmp_path, shape=(2, 4, 60, 60), apply_crop=False, crop_offset=(0, 0)):
    cube = np.zeros(shape, dtype=np.float32)
    header = fits.Header()
    header["HIERARCH SPHERICAL CROP APPLIED"] = apply_crop
    if apply_crop:
        header["HIERARCH SPHERICAL CROP SIZE"] = shape[-1]
        header["HIERARCH SPHERICAL CROP X0 CH0"] = int(crop_offset[0])
        header["HIERARCH SPHERICAL CROP Y0 CH0"] = int(crop_offset[1])
        header["HIERARCH SPHERICAL CROP X0 CH1"] = int(crop_offset[0])
        header["HIERARCH SPHERICAL CROP Y0 CH1"] = int(crop_offset[1])
    path = tmp_path / "center_cube.fits"
    fits.writeto(path, cube, header, overwrite=True)
    return path


class TestFitCentersInParallelInstrumentDispatch:
    def test_ifs_path_passes_ifs_and_the_explicit_default_guess(self, tmp_path):
        """IFS seeds on the cube centre.

        `measure_center_waffle` would apply this default itself, but the seed
        has to be an explicit array so the second pass can refine it (#144).
        """
        from spherical.pipeline.steps import find_star

        _make_center_cube_file(tmp_path, shape=(39, 4, 60, 60))
        fits.writeto(tmp_path / "wavelengths.fits", np.linspace(1000, 1600, 39), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["OBS_YJ"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IFS"], "FILTER": ["OBS_YJ"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        with patch.object(find_star, "parallel_map_ordered", return_value=[]) as pm:
            try:
                find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)
            except Exception:
                pass
            args_list = pm.call_args.kwargs.get("args_list") or pm.call_args.args[1]
            assert all(a[-2] == "IFS" for a in args_list)
            assert all(a[-1].shape == (39, 2) for a in args_list)
            assert all(np.all(a[-1] == 128.0) for a in args_list)

    def test_irdis_path_passes_nominal_center_guess(self, tmp_path):
        from spherical.pipeline.steps import find_star
        from spherical.pipeline.steps.irdis_preprocess import NOMINAL_STAR_POSITIONS_K_BAND

        _make_center_cube_file(tmp_path)
        fits.writeto(tmp_path / "wavelengths.fits", np.array([2110.0, 2251.0]), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["DB_K12"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IRDIS"], "FILTER": ["DB_K12"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        with patch.object(find_star, "parallel_map_ordered", return_value=[]) as pm:
            try:
                find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)
            except Exception:
                pass
            args_list = pm.call_args.kwargs.get("args_list") or pm.call_args.args[1]
            assert all(a[-2] == "IRDIS" for a in args_list)
            expected = np.array(NOMINAL_STAR_POSITIONS_K_BAND, dtype=np.float64)
            for a in args_list:
                cg = a[-1]
                assert cg is not None
                assert cg.shape == (2, 2)
                np.testing.assert_allclose(cg, expected, atol=1e-6)


class TestCropAwareNominalShift:
    def test_crop_offset_subtracted_from_nominal(self, tmp_path):
        from spherical.pipeline.steps import find_star
        from spherical.pipeline.steps.irdis_preprocess import NOMINAL_STAR_POSITIONS_K_BAND

        crop_offset = (455, 494)
        _make_center_cube_file(tmp_path, apply_crop=True, crop_offset=crop_offset)
        fits.writeto(tmp_path / "wavelengths.fits", np.array([2110.0, 2251.0]), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["DB_K12"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IRDIS"], "FILTER": ["DB_K12"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        with patch.object(find_star, "parallel_map_ordered", return_value=[]) as pm:
            try:
                find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)
            except Exception:
                pass
            args_list = pm.call_args.kwargs.get("args_list") or pm.call_args.args[1]
            cg = args_list[0][-1]
            expected = np.array(NOMINAL_STAR_POSITIONS_K_BAND, dtype=np.float64).copy()
            expected[:, 0] -= crop_offset[0]
            expected[:, 1] -= crop_offset[1]
            np.testing.assert_allclose(cg, expected, atol=1e-6)


class TestMeasureCenterWaffleDispatchBug:
    def test_irdis_no_longer_falls_through_to_else_raise(self):
        """The paired-if bug at find_star.py:472-478 must be fixed so IRDIS
        does not raise 'Only IRDIS and IFS instruments known.'"""
        from spherical.pipeline.steps.find_star import measure_center_waffle

        cube = np.zeros((1, 1, 60, 60), dtype=np.float32)
        wavelengths = np.array([2110.0])
        center_guess = np.array([[30.0, 30.0]])

        with pytest.raises(Exception) as exc_info:
            measure_center_waffle(
                cube=cube,
                wavelengths=wavelengths,
                waffle_orientation="+",
                frames_info=None,
                bpm_cube=None,
                outputdir="/tmp",
                instrument="IRDIS",
                center_guess=center_guess,
                crop=False,
                crop_center=None,
                fit_background=True,
                fit_symmetric_gaussian=True,
                high_pass=False,
                save_plot=False,
                save_path=None,
            )
        assert "Only IRDIS and IFS" not in str(exc_info.value)


class TestCrossChannelOffset:
    def test_written_from_fitted_centers(self, tmp_path):
        """Empirical offset = nanmedian_t(image_centers[1] - image_centers[0])."""
        from spherical.pipeline.steps import find_star

        _make_center_cube_file(tmp_path)
        fits.writeto(tmp_path / "wavelengths.fits", np.array([2110.0, 2251.0]), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["DB_K12"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IRDIS"], "FILTER": ["DB_K12"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        # ch0 ≈ (100, 200), ch1 ≈ (101, 187) with a few NaNs to exercise nanmedian.
        image_centers_full = np.array([
            [[100.0, 200.0], [100.5, 200.2], [np.nan, np.nan], [99.8, 199.9]],
            [[101.0, 187.0], [101.2, 187.1], [100.9, 187.4], [np.nan, np.nan]],
        ], dtype=np.float32)
        # parallel_map_ordered returns a list of per-frame 4-tuples;
        # fit_centers_in_parallel concatenates on axis=1.
        fake_results = [
            (
                np.full((2, 1, 4, 2), np.nan, dtype=np.float32),  # spot_centers (n_wave, 1, nspots, 2)
                np.zeros((6, 1), dtype=np.float32),             # spot_distances (6, 1)
                image_centers_full[:, i:i + 1, :],              # image_centers  (2, 1, 2)
                np.zeros((2, 1), dtype=np.float32),             # spot_amplitudes (2, 1)
            )
            for i in range(4)
        ]
        with patch.object(find_star, "parallel_map_ordered", return_value=fake_results):
            find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)

        offset_path = tmp_path / "additional_outputs" / "cross_channel_offset.fits"
        assert offset_path.exists()
        offset = fits.getdata(str(offset_path))
        assert offset.shape == (2,)
        # ch1 - ch0 per component, per time:
        #   x diffs: 1.0, 0.7, nan, nan  → nanmedian = 0.85
        #   y diffs: -13.0, -13.1, nan, nan → nanmedian = -13.05
        np.testing.assert_allclose(offset[0], 0.85, atol=1e-3)
        np.testing.assert_allclose(offset[1], -13.05, atol=1e-3)

    def test_overwritten_on_second_run(self, tmp_path):
        from spherical.pipeline.steps import find_star

        _make_center_cube_file(tmp_path)
        fits.writeto(tmp_path / "wavelengths.fits", np.array([2110.0, 2251.0]), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["DB_K12"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IRDIS"], "FILTER": ["DB_K12"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        (tmp_path / "additional_outputs").mkdir(exist_ok=True)
        sentinel = np.array([99.0, -99.0], dtype=np.float32)
        fits.writeto(
            tmp_path / "additional_outputs" / "cross_channel_offset.fits",
            sentinel,
            overwrite=True,
        )

        image_centers_full = np.array([[[100.0, 200.0]], [[101.0, 187.0]]], dtype=np.float32)
        # One result per frame of the four-frame cube, as the real pool returns.
        fake_results = [(
            np.full((2, 1, 4, 2), np.nan, dtype=np.float32),
            np.zeros((6, 1), dtype=np.float32),
            image_centers_full,
            np.zeros((2, 1), dtype=np.float32),
        )] * 4
        with patch.object(find_star, "parallel_map_ordered", return_value=fake_results):
            find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)

        offset = fits.getdata(
            str(tmp_path / "additional_outputs" / "cross_channel_offset.fits")
        )
        np.testing.assert_allclose(offset, [1.0, -13.0], atol=1e-3)

    def test_not_written_for_ifs(self, tmp_path):
        from spherical.pipeline.steps import find_star

        _make_center_cube_file(tmp_path, shape=(39, 4, 60, 60))
        fits.writeto(tmp_path / "wavelengths.fits", np.linspace(1000, 1600, 39), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["OBS_YJ"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {"INSTRUMENT": ["IFS"], "FILTER": ["OBS_YJ"], "WAFFLE_MODE": [True]}
        observation.frames = {"CORO": None}

        with patch.object(find_star, "parallel_map_ordered", return_value=[]):
            try:
                find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)
            except Exception:
                pass

        assert not (tmp_path / "additional_outputs" / "cross_channel_offset.fits").exists()


class TestFitBackgroundAlwaysOn:
    """``fit_background`` no longer depends on the observation's frame inventory.

    It used to be ``len(frames['CORO']) == 0``, a proxy for "the stellar halo was
    already subtracted from the CENTER frames". That is only true when the IFS-only
    ``subtract_coro_from_center`` is enabled (off by default), and it also flipped
    on a waffle sequence carrying a few stray CORO exposures (#129).
    """

    def _fit_background_flag(self, tmp_path, waffle_mode, coro_frames):
        from spherical.pipeline.steps import find_star

        _make_center_cube_file(tmp_path, shape=(2, 4, 60, 60))
        fits.writeto(tmp_path / "wavelengths.fits", np.array([2110.0, 2251.0]), overwrite=True)
        pd.DataFrame({
            "OCS WAFFLE ORIENT": ["+"] * 4,
            "INS COMB IFLT": ["DB_K12"] * 4,
        }).to_csv(tmp_path / "frames_info_center.csv", index=False)

        observation = MagicMock()
        observation.observation = {
            "INSTRUMENT": ["IRDIS"],
            "FILTER": ["DB_K12"],
            "WAFFLE_MODE": [waffle_mode],
        }
        observation.frames = {"CORO": coro_frames}

        with patch.object(find_star, "parallel_map_ordered", return_value=[]) as pm:
            try:
                find_star.fit_centers_in_parallel(str(tmp_path), observation, ncpu=1)
            except Exception:
                pass
            args_list = pm.call_args.kwargs.get("args_list") or pm.call_args.args[1]
        flags = {a[5] for a in args_list}
        assert len(flags) == 1
        return flags.pop()

    @pytest.mark.parametrize(
        "waffle_mode, coro_frames",
        [
            (True, None),              # pure waffle sequence
            (True, [1, 2]),            # waffle sequence with stray CORO frames (#129)
            (False, list(range(64))),  # non-waffle CENTER-before/after sequence
        ],
    )
    def test_background_is_always_fitted(self, tmp_path, waffle_mode, coro_frames):
        assert self._fit_background_flag(tmp_path, waffle_mode, coro_frames) is True


class TestCrossChannelOffsetIsDetectorFrame:
    def test_offset_unchanged_by_cropping(self):
        """Same physical star positions, cropped or not, must give the same offset."""
        from spherical.pipeline.steps.find_star import cross_channel_offset_detector_frame

        # Measured centres in detector coordinates.
        detector = np.array([
            [[480.0, 524.7], [480.2, 524.6]],
            [[482.5, 511.4], [482.7, 511.3]],
        ])
        uncropped = cross_channel_offset_detector_frame(detector, x0=None, y0=None)
        np.testing.assert_allclose(uncropped, [2.5, -13.3], atol=1e-4)

        x0 = np.array([352, 354])
        y0 = np.array([397, 383])
        crop = detector.copy()
        crop[:, :, 0] -= x0[:, None]
        crop[:, :, 1] -= y0[:, None]
        cropped = cross_channel_offset_detector_frame(crop, x0=x0, y0=y0)
        np.testing.assert_allclose(cropped, uncropped, atol=1e-5)

    def test_naive_difference_would_be_wrong(self):
        """Guards the regression: without the correction the offset collapses."""
        from spherical.pipeline.steps.find_star import cross_channel_offset_detector_frame

        detector = np.array([[[480.0, 524.7]], [[482.5, 511.4]]])
        x0 = np.array([352, 354])
        y0 = np.array([397, 383])
        crop = detector.copy()
        crop[:, :, 0] -= x0[:, None]
        crop[:, :, 1] -= y0[:, None]
        naive = [
            float(np.nanmedian(crop[1, :, 0] - crop[0, :, 0])),
            float(np.nanmedian(crop[1, :, 1] - crop[0, :, 1])),
        ]
        np.testing.assert_allclose(naive, [0.5, 0.7], atol=1e-5)
        np.testing.assert_allclose(
            cross_channel_offset_detector_frame(crop, x0=x0, y0=y0),
            [2.5, -13.3],
            atol=1e-4,
        )
