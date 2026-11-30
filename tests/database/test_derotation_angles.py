"""Parallactic and derotation angles across the sidereal-time wrap (#167).

HR 8799 (RA 23h08m, Dec +21.2 deg) on 2016-11-18 UT transits while the local sidereal
time wraps from 24h to 0h. The hour angle ``LST - RA`` must stay continuous through that
wrap, or the derotation angle jumps by 360 deg and the table's ``ROTATION`` reports
343 deg instead of 17 deg.
"""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.time import Time

from spherical.database.metadata import compute_angles, compute_times, parallactic_angle, sexagesimal_to_deg

PARANAL_LAT = -24.6268


def _hr8799_frames(times):
    """``frames_info`` as ``compute_times`` leaves it: times are ``datetime64[ns]``."""
    times = pd.to_datetime(np.asarray(times))
    n = len(times)
    return pd.DataFrame(
        {
            "MJD": np.full(n, 57710.0),
            "DP.ID": [f"SPHER.{i}" for i in range(n)],
            "INS4 DROT2 RA": np.full(n, 230818.7775),
            "INS4 DROT2 DEC": np.full(n, 211341.84),
            "TEL GEOLON": np.full(n, -70.4045),
            "TEL GEOLAT": np.full(n, PARANAL_LAT),
            "TEL GEOELEV": np.full(n, 2648.0),
            "TIME START": times,
            "TIME": times,
            "TIME END": times,
            "SEQ ARM": ["IRDIS"] * n,
            "INS4 DROT2 MODE": ["ELEV"] * n,
            "INS4 DROT2 POSANG": np.zeros(n),
        }
    )


def test_parallactic_angle_is_periodic_in_hour_angle():
    """+0.9 h and -23.1 h are the same hour angle and must give the same angle."""
    dec = Angle(21.2, u.deg)
    lat = Angle(PARANAL_LAT, u.deg)
    pa = parallactic_angle(Angle([0.9, -23.1], u.hourangle), dec, lat)
    assert np.isclose(pa[0].value, pa[1].value)


def test_derotation_angle_is_continuous_across_the_lst_wrap():
    times = pd.date_range("2016-11-18T00:39:23", "2016-11-18T02:08:26", periods=40)
    frames = _hr8799_frames(times)

    compute_angles(frames)

    derot = frames["DEROT ANGLE"].to_numpy()
    assert np.max(np.abs(np.diff(derot))) < 5.0
    assert abs(derot[-1] - derot[0]) < 30.0
    ha = frames["HOUR ANGLE"].to_numpy()
    assert np.all((ha >= -12) & (ha < 12))


def test_parallactic_angle_matches_the_eso_header():
    """TEL PARANG START of three files of the real sequence, compared modulo 360 deg."""
    times = np.array(
        ["2016-11-18T00:39:23.4864", "2016-11-18T00:49:22.3532", "2016-11-18T01:07:26.6513"]
    )
    frames = _hr8799_frames(times)

    compute_angles(frames)

    header = np.array([167.688, 164.684, 159.432])
    diff = (frames["PARANG START"].to_numpy() - header + 180.0) % 360.0 - 180.0
    assert np.all(np.abs(diff) < 0.1)


def test_a_declination_just_south_of_the_equator_keeps_its_sign():
    """-00d05m30s is ``INS4 DROT2 DEC = -530.0``; its degree part is -0, which must not drop the sign (#229)."""
    frames = _hr8799_frames(pd.date_range("2016-11-18T00:39:23", periods=2, freq="10min"))
    frames["INS4 DROT2 DEC"] = -530.0

    compute_angles(frames)

    assert np.allclose(frames["DEC"].to_numpy(), -(5 / 60 + 30 / 3600))


def test_field_tracking_does_not_rotate():
    """In field tracking North is set by POSANG, not by the parallactic angle (#187)."""
    frames = _hr8799_frames(pd.date_range("2016-11-18T00:39:23", "2016-11-18T02:08:26", periods=10))
    frames["INS4 DROT2 MODE"] = "SKY"
    frames["INS4 DROT2 POSANG"] = 10.0

    compute_angles(frames)

    assert np.allclose(frames["DEROT ANGLE"].to_numpy(), 10.0 - 1.75)


def _archive_frames(files, arm, mode):
    """``frames_info`` of a sequence from per-file header values, one row per integration.

    ``files`` holds tuples (DP.ID, DATE-OBS, DET FRAM UTC, TEL ALT, TEL PARANG START, TEL PARANG END,
    INS4 DROT2 BEGIN, INS4 DROT2 END, INS4 DROT2 RA, INS4 DROT2 DEC, INS4 DROT2 POSANG, DIT, NDIT).
    """
    rows = []
    for dp_id, start, end, alt, pa0, pa1, begin, drot_end, ra, dec, posang, dit, ndit in files:
        for i in range(ndit):
            rows.append({
                "DP.ID": dp_id, "DATE-OBS": start, "DET FRAM UTC": end, "TEL ALT": alt,
                "TEL PARANG START": pa0, "TEL PARANG END": pa1, "INS4 DROT2 BEGIN": begin,
                "INS4 DROT2 END": drot_end, "INS4 DROT2 RA": ra, "INS4 DROT2 DEC": dec,
                "INS4 DROT2 POSANG": posang, "INS4 DROT2 MODE": mode, "DET SEQ1 DIT": dit,
                "DET DITDELAY": 0.0, "NAXIS3": ndit, "DIT INDEX": i, "SEQ ARM": arm,
                "TEL GEOLON": -70.4045, "TEL GEOLAT": PARANAL_LAT, "TEL GEOELEV": 2648.0,
            })
    frames = pd.DataFrame(rows)
    frames["DATE-OBS"] = pd.to_datetime(frames["DATE-OBS"])
    frames["DET FRAM UTC"] = pd.to_datetime(frames["DET FRAM UTC"])
    compute_times(frames)
    return frames


def _derotation_offset(frames):
    """DEROT ANGLE of ``frames`` minus the angle the same frames get after the clock fix."""
    corrected = frames.copy()
    nominal = frames.copy()
    nominal["MJD"] = nominal["MJD"] + 2000.0
    compute_angles(corrected)
    compute_angles(nominal)
    return ((corrected["DEROT ANGLE"] - nominal["DEROT ANGLE"] + 180.0) % 360.0 - 180.0).to_numpy()


PARANAL = EarthLocation.from_geodetic(-70.4045 * u.deg, PARANAL_LAT * u.deg, 2648.0 * u.m)
HR8799 = SkyCoord(sexagesimal_to_deg(np.array([230818.7775]), hours=True)[0] * u.deg,
                  sexagesimal_to_deg(np.array([211341.84]), hours=False)[0] * u.deg)


def _law_angle(times, mode, posang):
    """Control-law angle L (ALT, or ALT - PARANG + POSANG) of HR 8799 at ``times``."""
    times = Time(times, scale="utc", location=PARANAL)
    angle = HR8799.transform_to(AltAz(obstime=times, location=PARANAL)).alt.deg + 0.01  # refraction
    if mode == "SKY":
        ha = (times.sidereal_time("apparent") - HR8799.ra.to(u.hourangle)).wrap_at(12 * u.hourangle)
        angle = angle - parallactic_angle(ha, HR8799.dec, Angle(PARANAL_LAT, u.deg)).value + posang
    return angle


def _clock_offset_frames(mode, clock_offset_s, posang=0.0):
    """Six files of 4 x 64 s whose derotator ran on a clock offset by ``clock_offset_s``.

    INS4 DROT2 END is the control-law position at the file end shifted by the offset, and
    INS4 DROT2 BEGIN repeats it, as in the many files whose start value was read late.
    """
    starts = pd.date_range("2015-11-18T00:39:00", periods=6, freq="270s")
    ends = starts + pd.Timedelta(seconds=262)
    shift = pd.Timedelta(seconds=clock_offset_s)
    drot_end = _law_angle((ends + shift).to_numpy(), mode, posang) / 2
    alt = _law_angle(starts.to_numpy(), "ELEV", 0.0)
    times = Time(np.r_[starts.to_numpy(), ends.to_numpy()], scale="utc", location=PARANAL)
    ha = (times.sidereal_time("apparent") - HR8799.ra.to(u.hourangle)).wrap_at(12 * u.hourangle)
    pa = parallactic_angle(ha, HR8799.dec, Angle(PARANAL_LAT, u.deg)).value
    files = [(f"SPHER.{i}", str(s), str(e), alt[i], pa[i], pa[6 + i], drot_end[i], drot_end[i],
              230818.7775, 211341.84, posang, 64.0, 4) for i, (s, e) in enumerate(zip(starts, ends))]
    return _archive_frames(files, "IRDIS", mode)


def _expected_offset(frames, mode, clock_offset_s, posang=0.0):
    """-eps at each integration: the image sits at the nominal angle minus L(t) - L(t + dt)."""
    t = frames["TIME"].to_numpy()
    shift = np.timedelta64(int(clock_offset_s * 1e9), "ns")
    return -(_law_angle(t, mode, posang) - _law_angle(t + shift, mode, posang))


def test_pupil_tracking_drift_follows_the_clock_offset():
    """The image sits at the nominal angle minus the drift (Maire et al. 2016, Fig. 4; #323)."""
    frames = _clock_offset_frames("ELEV", -40.0)
    expected = _expected_offset(frames, "ELEV", -40.0)
    assert np.abs(expected).max() > 0.05
    assert np.allclose(_derotation_offset(frames), expected, atol=2e-3)


def test_field_tracking_drift_follows_the_clock_offset():
    frames = _clock_offset_frames("SKY", -40.0, posang=10.0)
    expected = _expected_offset(frames, "SKY", -40.0, posang=10.0)
    assert np.abs(expected).max() > 0.05
    assert np.allclose(_derotation_offset(frames), expected, atol=2e-3)


def test_the_start_value_of_the_derotator_is_not_used():
    """INS4 DROT2 BEGIN is often read at the end of the exposure (#323)."""
    frames = _clock_offset_frames("ELEV", -40.0)
    reference = _derotation_offset(frames)
    frames["INS4 DROT2 BEGIN"] = frames["INS4 DROT2 BEGIN"] + 3.0
    assert np.allclose(_derotation_offset(frames), reference)


def test_a_glitched_end_value_does_not_change_the_drift():
    frames = _clock_offset_frames("ELEV", -40.0)
    reference = _derotation_offset(frames)
    frames.loc[frames["DP.ID"] == "SPHER.2", "INS4 DROT2 END"] += 10.0
    assert np.allclose(_derotation_offset(frames), reference, atol=5e-3)


@pytest.mark.parametrize("missing", [0.0, -10000.0])
def test_without_usable_end_values_nothing_is_corrected(caplog, missing):
    """Missing header values are stored as 0, or as -10000 in the file table."""
    frames = _clock_offset_frames("ELEV", -40.0)
    frames["INS4 DROT2 END"] = missing
    with caplog.at_level("WARNING", logger="spherical.database.metadata"):
        offset = _derotation_offset(frames)
    assert np.allclose(offset, 0.0)
    assert "no usable INS4 DROT2 END" in caplog.text


def test_the_correction_stops_at_the_clock_fix():
    """The drift is still present until about 10:00 UT on 2016-07-12 (#323)."""
    frames = _clock_offset_frames("ELEV", -40.0)
    expected = _derotation_offset(frames)
    frames["MJD"] = Time("2016-07-12T06:00:00").mjd
    assert np.allclose(_derotation_offset(frames), expected)
    frames["MJD"] = Time("2016-07-12T13:00:00").mjd
    assert np.allclose(_derotation_offset(frames), 0.0)


def test_a_stationary_derotator_is_not_corrected():
    frames = _clock_offset_frames("ELEV", -40.0)
    frames["INS4 DROT2 MODE"] = "STAT"
    assert np.allclose(_derotation_offset(frames), 0.0)


def test_ifs_files_with_late_start_values_get_no_spurious_drift():
    """GQ Lup, 2015-05-05, IFS (archive headers).

    In the last three files INS4 DROT2 BEGIN equals END, and the start-based drift
    ALT - 2 DROT2 BEGIN is 0.83 deg; the simultaneous IRDIS files show 0.01 to 0.04 deg.
    """
    ra, dec = 155013.5356, -354146.0390
    files = [
        ("SPHER.2015-05-05T07:04:46.259", "2015-05-05T07:04:46.2592", "2015-05-05T07:09:10.2415", 68.765, 64.399, 66.001,
         214.3784, 213.972, ra, dec, 0.0, 64.0, 4),
        ("SPHER.2015-05-05T07:09:13.789", "2015-05-05T07:09:13.7885", "2015-05-05T07:13:37.7541", 67.940, 66.012, 67.510,
         213.5565, 213.556, ra, dec, 0.0, 64.0, 4),
        ("SPHER.2015-05-05T07:13:41.106", "2015-05-05T07:13:41.1060", "2015-05-05T07:18:05.1143", 67.107, 67.521, 68.945,
         213.1371, 213.132, ra, dec, 0.0, 64.0, 4),
        ("SPHER.2015-05-05T07:18:08.137", "2015-05-05T07:18:08.1376", "2015-05-05T07:22:32.1290", 66.266, 68.956, 70.294,
         212.7187, 212.710, ra, dec, 0.0, 64.0, 4),
    ]
    assert np.all(np.abs(_derotation_offset(_archive_frames(files, "IFS", "ELEV"))) < 0.05)


def test_a_long_ifs_sequence_with_late_start_values_gets_its_real_drift():
    """LP 852-7, 2016-04-14, IFS, 18 x 64 s per file (archive headers).

    INS4 DROT2 BEGIN lies within 0.2 deg of END although the derotator turns by about 3 deg
    per file, and the start-based drift is -3.95 deg. The simultaneous IRDIS files, whose start
    and end values agree, give a real drift of +0.13 deg (clock offset -33 s).
    """
    ra, dec = 120618.0990, -233842.5450
    files = [
        ("SPHER.2016-04-14T01:34:57.897", "2016-04-14T01:34:57.8971", "2016-04-14T01:54:43.4768", 66.677, -97.671, -97.209,
         215.3107, 215.525, ra, dec, 0.0, 64.0, 18),
        ("SPHER.2016-04-14T02:02:34.301", "2016-04-14T02:02:34.3012", "2016-04-14T02:22:19.9187", 72.961, -97.115, -97.283,
         218.4594, 218.667, ra, dec, 0.0, 64.0, 18),
        ("SPHER.2016-04-14T02:22:28.501", "2016-04-14T02:22:28.5010", "2016-04-14T02:42:14.1024", 77.494, -97.287, -98.819,
         220.7285, 220.931, ra, dec, 0.0, 64.0, 18),
        ("SPHER.2016-04-14T02:42:22.088", "2016-04-14T02:42:22.0882", "2016-04-14T03:02:07.8384", 82.020, -98.834, -106.864,
         222.9692, 223.163, ra, dec, 0.0, 64.0, 18),
    ]
    assert np.all(np.abs(_derotation_offset(_archive_frames(files, "IFS", "ELEV")) + 0.13) < 0.02)


def test_field_tracking_drift_correction_does_not_flip():
    """PZ Tel 2014-08-05, four IRDIS files 3.5 min apart (archive headers).

    The pupil-tracking drift term ALT - 2 DROT2 crosses 90 deg here and flipped the
    derotation angle by 180 deg; the field-tracking drift stays within 0.2 deg of 0 (#187).
    """
    ra, dec = 185415.87, -500936.31
    files = [
        ("SPHER.2014-08-06T04:47:35.964", "2014-08-06T04:47:35.9635", "2014-08-06T04:51:05.5408", 54.173, 56.715, 57.805,
         -16.5899, -17.3744, ra, dec, 329.23, 20.0, 10),
        ("SPHER.2014-08-06T04:51:08.826", "2014-08-06T04:51:08.8264", "2014-08-06T04:54:38.4156", 53.694, 57.826, 58.897,
         -17.3841, -18.1608, ra, dec, 329.23, 20.0, 10),
        ("SPHER.2014-08-06T04:54:41.128", "2014-08-06T04:54:41.1277", "2014-08-06T04:58:10.7157", 53.211, 58.907, 59.959,
         -18.1643, -18.9319, ra, dec, 329.23, 20.0, 10),
        ("SPHER.2014-08-06T04:58:13.512", "2014-08-06T04:58:13.5114", "2014-08-06T05:01:43.1005", 52.723, 59.969, 61.002,
         -18.9447, -19.7069, ra, dec, 329.23, 20.0, 10),
    ]
    frames = _archive_frames(files, "IRDIS", "SKY")
    compute_angles(frames)
    assert np.all(np.abs(frames["DEROT ANGLE"].to_numpy() - (329.23 - 1.75)) < 0.2)
