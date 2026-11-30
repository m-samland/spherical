import collections
import copy
import logging

import astropy.units as units
import numpy as np
import pandas as pd
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.table import Table
from astropy.time import Time

__all__ = ["prepare_dataframe", "compute_times", "compute_angles", "robust_derotator_position", "sexagesimal_to_deg"]

logger = logging.getLogger(__name__)

#: Until this moment the SPHERE derotator ran on a clock out of step with the telescope clock
#: (Maire et al. 2016, 2021). The repair is dated 2016-07-12, and the drift is still seen in
#: the data until about 10:00 UT that day (#323).
DROT2_CLOCK_FIX = Time('2016-07-12T12:00:00', scale='utc')
#: Per-file clock offsets beyond this (s) come from missing or glitched header values. The
#: largest offset of a sequence in the archive is about 105 s (#323).
MAX_CLOCK_OFFSET_S = 200.0
#: Drifts above this (deg) are applied but logged; they occur in field tracking near the zenith.
LARGE_DRIFT_DEG = 2.0

#: ``frames_info`` column marking integrations whose file had its derotator position replaced (#186).
DROT2_OUTLIER_COLUMN = "DROT2 POSITION OUTLIER"
#: A file whose derotator position lies further than this (arcsec) from the sequence median is an outlier.
DROT2_OUTLIER_ARCSEC = 60.0
#: Outliers are replaced only if all the other files lie within this (arcsec) of their median.
DROT2_CONSISTENT_ARCSEC = 10.0


def ensure_dataframe(data):
    if isinstance(data, pd.DataFrame):
        return data
    elif isinstance(data, Table):
        return data.to_pandas()
    else:
        raise TypeError("Input must be a pandas DataFrame or an astropy Table.")


def expand_frames_info(file_table_df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand one‑row‑per‑file into one‑row‑per‑DIT.

    Priority for the number of integrations (DITs) per file is:
    1. ``NAXIS3`` – what is *really* in the cube on disk
    2. ``DET NDIT`` – planned number from the header
    """
    # Choose the column that tells us how many integrations are *actually* present
    if 'NAXIS3' in file_table_df.columns and file_table_df['NAXIS3'].notna().all():
        ndit_col = file_table_df['NAXIS3'].astype(int)
    else:
        ndit_col = file_table_df['DET NDIT'].astype(int)

    # Repeat each original row *ndit* times
    repeated_df = file_table_df.loc[file_table_df.index.repeat(ndit_col)].copy()

    # Build a 0…NDIT‑1 counter for each original file
    dit_index = np.concatenate([np.arange(n) for n in ndit_col])
    repeated_df.insert(1, 'DIT INDEX', dit_index)

    # Optional: reset the index for cleanliness
    repeated_df = repeated_df.reset_index(drop=True)
    return repeated_df


def prepare_dataframe(file_table):
    """
    Normalize and expand a CHARIS frame table into a row-per-DIT DataFrame.

    Parameters
    ----------
    file_table : pd.DataFrame or astropy.table.Table
        Table containing CHARIS file metadata and headers.

    Returns
    -------
    pd.DataFrame
        A DataFrame with one row per DIT, including parsed and renamed header fields.
    """
    header_keys = collections.OrderedDict([
        ('TARG_ALPHA', 'TEL TARG ALPHA'),
        ('TARG_DELTA', 'TEL TARG DELTA'),
        ('TARG_PMA', 'TEL TARG PMA'),
        ('TARG_PMD', 'TEL TARG PMD'),
        ('DROT2_RA', 'INS4 DROT2 RA'),
        ('DROT2_DEC', 'INS4 DROT2 DEC'),
        ('INS4 DROT2 MODE', 'INS4 DROT2 MODE'),
        ('DROT2_BEGIN', 'INS4 DROT2 BEGIN'),
        ('DROT2_END', 'INS4 DROT2 END'),
        ('GEOLAT', 'TEL GEOLAT'),
        ('GEOLON', 'TEL GEOLON'),
        ('ALT_BEGIN', 'TEL ALT'),
        ('EXPTIME', 'EXPTIME'),
        ('SEQ1_DIT', 'DET SEQ1 DIT'),
        ('DIT_DELAY', 'DET DITDELAY'),
        ('NAXIS3', 'NAXIS3'),
        ('NDIT',   'DET NDIT'),
        ('DB_FILTER', 'INS COMB IFLT'),
        ('CORO', 'INS COMB ICOR'),
        ('ND_FILTER', 'INS4 FILT2 NAME'),
        ('SHUTTER', 'INS4 SHUT ST'),
        ('IFS_MODE', 'INS2 COMB IFS'),
        ('PRISM', 'INS2 OPTI2 ID'),
        ('LAMP', 'INS2 CAL'),
        ('DPR_TYPE', 'DPR TYPE'),
        ('DPR_TECH', 'DPR TECH'),
        ('DET_ID', 'DET ID'),
        ('SEQ_ARM', 'SEQ ARM'),
        ('DEROTATOR_MODE', 'INS4 COMB ROT'),
        ('PAC_X', 'INS1 PAC X'),
        ('PAC_Y', 'INS1 PAC Y'),
        ('READOUT_MODE', 'DET READ CURNAME'),
        ('WAFFLE_AMP', 'OCS WAFFLE AMPL'),
        ('WAFFLE_ORIENT', 'OCS WAFFLE ORIENT'),
        ('SPATIAL_FILTER', 'INS4 OPTI22 NAME'),
        ('AMBI_TAU', 'TEL AMBI TAU0'),
        ('AMBI_FWHM_START', 'TEL AMBI FWHM START'),
        ('AMBI_FWHM_END', 'TEL AMBI FWHM END'),
        ('AIRMASS', 'TEL AIRM START'),
        ('OBS_PROG_ID', 'OBS PROG ID'),
        ('OBS_PI_COI', 'OBS PI-COI NAME'),
        ('OBS_ID', 'OBS ID'),
        ('ORIGFILE', 'ORIGFILE'),
        ('DATE', 'DATE'),
        ('DATE_OBS', 'DATE-OBS'),
        ('SEQ_UTC', 'DET SEQ UTC'),
        ('FRAM_UTC', 'DET FRAM UTC'),
        ('MJD_OBS', 'MJD-OBS'),
    ])

    # Convert input to a DataFrame if needed
    frames_info_df = ensure_dataframe(copy.copy(file_table))

    # Rename columns to standard keys
    frames_info_df = frames_info_df.rename(columns=header_keys)

    # Expand to one row per DIT
    frames_info_df = expand_frames_info(frames_info_df)

    # Parse datetime columns
    frames_info_df['DATE-OBS'] = pd.to_datetime(frames_info_df['DATE-OBS'], utc=False)
    frames_info_df['DATE'] = pd.to_datetime(frames_info_df['DATE'], utc=False)
    frames_info_df['DET FRAM UTC'] = pd.to_datetime(frames_info_df['DET FRAM UTC'], utc=False)

    return frames_info_df


def parallactic_angle(ha, dec, geolat):
    '''
    Parallactic angle of a source in degrees

    Parameters
    ----------
    ha : array_like
        Hour angle, in hours. Any branch is accepted; it is wrapped to [-12h, 12h).

    dec : float
        Declination, in degrees

    geolat : float
        Observatory declination, in degrees

    Returns
    -------
    pa : array_like
        Parallactic angle values
    '''
    # The branch below needs the hour angle in [-12h, 12h). ``LST - RA`` spans (-24h, 24h),
    # so a sequence during which the sidereal time wraps past 0h would otherwise jump by
    # 360 deg (#167).
    ha = Angle(ha).wrap_at(12 * units.hourangle)
    pa = -np.arctan2(-np.sin(ha),
                     np.cos(dec) * np.tan(geolat) - np.sin(dec) * np.cos(ha))

    if (dec >= geolat):
        pa[ha < 0] += 360 * units.degree

    return np.degrees(pa)


def sexagesimal_to_deg(values, hours: bool) -> np.ndarray:
    """ESO ``HHMMSS.s`` (``hours=True``) or ``DDMMSS.s`` numbers in degrees, e.g. ``TARG_ALPHA`` or ``INS4 DROT2 DEC``."""
    values = np.asarray(values, dtype=float)
    sign = np.where(values < 0, -1.0, 1.0)
    values = np.abs(values)
    whole = np.floor(values / 1e4)
    minutes = np.floor((values - whole * 1e4) / 100.0)
    seconds = values - whole * 1e4 - minutes * 100.0
    degrees = sign * (whole + minutes / 60.0 + seconds / 3600.0)
    return degrees * 15.0 if hours else degrees


def _offset_arcsec(ra, dec, ra0, dec0) -> np.ndarray:
    """Small-angle distance (arcsec) of positions in degrees from ``(ra0, dec0)``, across RA 0/360."""
    d_ra = (ra - ra0 + 180.0) % 360.0 - 180.0
    return np.hypot(d_ra * np.cos(np.deg2rad(dec0)), dec - dec0) * 3600.0


def robust_derotator_position(ra_drot, dec_drot, file_id):
    """Give files whose derotator position disagrees with the rest of the sequence the position of the others (#186).

    In a few files, typically the last one of a sequence cut short, ``INS4 DROT2 RA``/``DEC``
    were written after the telescope had started to move away, while the start keywords show
    the star was still tracked. The field rotation follows the telescope's pointing, not a
    header keyword, so such a file takes the sequence's position and keeps its own times.

    A file is replaced only if the sequence has at least three files, it lies more than
    ``DROT2_OUTLIER_ARCSEC`` from the median position, the outliers are fewer than the other
    files, and all the other files lie within ``DROT2_CONSISTENT_ARCSEC`` of their median. A
    target that moves steadily is therefore left alone.

    Args:
        ra_drot: ``INS4 DROT2 RA`` per integration (``HHMMSS.s``).
        dec_drot: ``INS4 DROT2 DEC`` per integration (``DDMMSS.s``).
        file_id: Which file each integration belongs to.

    Returns:
        ``(ra_drot, dec_drot, outlier)``: copies of the positions with the outlying files
        replaced by the file closest to the median of the others, and a boolean array that is
        True for the integrations of the replaced files.
    """
    ra_drot = np.array(ra_drot, dtype=float)
    dec_drot = np.array(dec_drot, dtype=float)
    file_id = np.asarray(file_id)
    outlier = np.zeros(len(ra_drot), dtype=bool)
    files, first = np.unique(file_id, return_index=True)
    if len(files) < 3:
        return ra_drot, dec_drot, outlier
    ra = sexagesimal_to_deg(ra_drot[first], hours=True)
    dec = sexagesimal_to_deg(dec_drot[first], hours=False)
    if not np.all(np.isfinite(ra) & np.isfinite(dec)):
        return ra_drot, dec_drot, outlier
    bad = _offset_arcsec(ra, dec, np.median(ra), np.median(dec)) > DROT2_OUTLIER_ARCSEC
    good = ~bad
    if not bad.any() or good.sum() <= bad.sum():
        return ra_drot, dec_drot, outlier
    good_offset = _offset_arcsec(ra, dec, np.median(ra[good]), np.median(dec[good]))
    if np.max(good_offset[good]) >= DROT2_CONSISTENT_ARCSEC:
        return ra_drot, dec_drot, outlier
    reference = first[np.flatnonzero(good)[np.argmin(good_offset[good])]]
    outlier = np.isin(file_id, files[bad])
    ra_drot[outlier] = ra_drot[reference]
    dec_drot[outlier] = dec_drot[reference]
    return ra_drot, dec_drot, outlier


def compute_times(frames_info: pd.DataFrame) -> None:
    """
    Compute various time-related quantities for science frames.

    Parameters
    ----------
    frames_info : pandas.DataFrame
        DataFrame containing metadata for science frames.
        Required columns:

        - 'DATE-OBS' (datetime64[ns])
        - 'DET FRAM UTC' (datetime64[ns])
        - 'NAXIS3' (int)
        - 'DET SEQ1 DIT' (float, in seconds)
        - 'DET DITDELAY' (float, in seconds)
        - 'DIT INDEX' (int)
            - 'TEL GEOLON', 'TEL GEOLAT' (degrees)
            - 'TEL GEOELEV' (meters)
            - 'SEQ ARM' (string), must include 'IRDIS' or 'IFS'
    Returns
    -------
    None
        The function modifies the `frames_info` DataFrame in-place by adding:
        - 'TIME START', 'TIME', 'TIME END' (datetime64[ns])
        - 'MJD START', 'MJD', 'MJD END' (float)
    """
    
    instrument = frames_info['SEQ ARM'].unique()
    if len(instrument) != 1 or instrument[0] not in ('IRDIS', 'IFS'):
        return  # Instrument not supported for this computation

    instrument = instrument[0]  # safe to treat as scalar now

    # Extract relevant time and index columns
    time_start = frames_info['DATE-OBS'].to_numpy(dtype='datetime64[ns]')
    time_end = frames_info['DET FRAM UTC'].to_numpy(dtype='datetime64[ns]')
    ndit = frames_info['NAXIS3'].to_numpy(dtype=int)
    idx = frames_info['DIT INDEX'].to_numpy()

    # Compute time delta per subintegration
    time_delta = (time_end - time_start) / ndit

    # Convert DIT and DITDELAY from seconds to timedelta64[ms]
    DIT = np.array(frames_info['DET SEQ1 DIT'].to_numpy(dtype=float) * 1000, dtype='timedelta64[ms]')
    DITDELAY = np.array(frames_info['DET DITDELAY'].to_numpy(dtype=float) * 1000, dtype='timedelta64[ms]')

    # Compute start, mid, and end timestamps
    ts_start = time_start + time_delta * idx + DITDELAY
    ts = ts_start + DIT / 2
    ts_end = ts_start + DIT

    # Extract telescope geolocation (only first row used)
    geolon = Angle(frames_info['TEL GEOLON'].iloc[0], unit=units.degree)
    geolat = Angle(frames_info['TEL GEOLAT'].iloc[0], unit=units.degree)
    geoelev = frames_info['TEL GEOELEV'].iloc[0]
    location = (geolon, geolat, geoelev)

    # Compute MJDs
    ts_start_str = ts_start.astype(str).tolist()
    ts_str = ts.astype(str).tolist()
    ts_end_str = ts_end.astype(str).tolist()

    mjd_start = Time(ts_start_str, scale='utc', location=location).mjd
    mjd = Time(ts_str, scale='utc', location=location).mjd
    mjd_end = Time(ts_end_str, scale='utc', location=location).mjd

    # Update the DataFrame in-place
    frames_info['TIME START'] = ts_start
    frames_info['TIME'] = ts
    frames_info['TIME END'] = ts_end

    frames_info['MJD START'] = mjd_start
    frames_info['MJD'] = mjd
    frames_info['MJD END'] = mjd_end


def _fold_180(angle):
    return np.degrees(np.arctan(np.tan(np.radians(angle))))


def _wrap_180(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])]


def derotator_drift(frames_info, drot_mode, coord, earth_location, ra_hour, dec, geolat):
    """Derotator error of each integration before the clock fix of July 2016 (#323).

    Until then the derotator control unit ran on a clock offset by ``dt`` from the
    telescope clock. The derotator stood where its control law puts it at ``t + dt``,
    which rotates the image by ``-eps`` relative to the nominal angle, with
    ``eps(t) = -dt * dL/dt`` and ``L = ALT`` in pupil tracking, ``L = ALT - PARANG`` in
    field tracking (Maire et al. 2016, 2021). ``dt`` is one value per sequence, fitted on
    ``INS4 DROT2 END`` of every file, because ``INS4 DROT2 BEGIN`` is often read at the end
    of the exposure (in about half of the IFS science files).

    Args:
        frames_info: One sequence, one row per integration, after ``compute_times``.
        drot_mode: ``INS4 DROT2 MODE`` of the sequence.
        coord: Target coordinates.
        earth_location: Observatory location.
        ra_hour, dec, geolat: Right ascension, declination and latitude for the
            parallactic angle.

    Returns:
        ``eps`` in degrees, one value per row; 0 after the fix and in other modes.
    """
    n_rows = len(frames_info)
    pre_fix = frames_info['MJD'].to_numpy(dtype=float) < DROT2_CLOCK_FIX.mjd
    if drot_mode not in ('ELEV', 'SKY') or not pre_fix.any():
        return np.zeros(n_rows)

    def altitude(times):
        return coord.transform_to(AltAz(obstime=times, location=earth_location)).alt.deg

    def law_angle(times):
        angle = altitude(times)
        if drot_mode == 'SKY':
            ha = (times.sidereal_time('apparent') - ra_hour).wrap_at(12 * units.hourangle)
            angle = angle - parallactic_angle(ha, dec, geolat).value
        return angle

    def law_rate(times, step_s=15.0):
        step = step_s * units.s
        return _wrap_180(law_angle(times + step) - law_angle(times - step)) / (2 * step_s)

    files = frames_info.drop_duplicates('DP.ID')
    try:
        alt_start = files['TEL ALT'].to_numpy(dtype=float)
        drot_end = files['INS4 DROT2 END'].to_numpy(dtype=float)
        angle_end = -2.0 * drot_end
        if drot_mode == 'SKY':
            angle_end = (angle_end + files['INS4 DROT2 POSANG'].to_numpy(dtype=float)
                         - files['TEL PARANG END'].to_numpy(dtype=float))
        start = Time(files['DATE-OBS'].to_numpy(dtype='datetime64[ns]'), scale='utc', location=earth_location)
        end = Time(files['DET FRAM UTC'].to_numpy(dtype='datetime64[ns]'), scale='utc', location=earth_location)
    except KeyError as err:
        logger.warning('Derotator drift not corrected, header value missing: %s', err)
        return np.zeros(n_rows)

    # TEL ALT includes refraction and astropy's altitude does not, so only the change since
    # the start of the file is taken from astropy.
    angle_end = angle_end + alt_start + altitude(end) - altitude(start)
    rate_end = law_rate(end)
    with np.errstate(divide='ignore', invalid='ignore'):
        offset = -_fold_180(angle_end) / rate_end
    # Missing header values are stored as 0 in some tables and as -10000 in the file table.
    usable = (np.isfinite(offset) & (np.abs(offset) < MAX_CLOCK_OFFSET_S)
              & (alt_start > 0) & (alt_start <= 90) & (drot_end != 0) & (drot_end > -1000))
    if not usable.any():
        logger.warning('Derotator drift not corrected: no usable INS4 DROT2 END in %s',
                       ', '.join(files['DP.ID'].astype(str)))
        return np.zeros(n_rows)
    clock_offset = _weighted_median(offset[usable], np.abs(rate_end[usable]))

    times = Time(frames_info['TIME'].to_numpy(dtype='datetime64[ns]'), scale='utc', location=earth_location)
    drift = np.where(pre_fix, -clock_offset * law_rate(times), 0.0)
    if np.any(np.abs(drift) > LARGE_DRIFT_DEG):
        logger.warning('Derotator drift up to %.2f deg (clock offset %.1f s); applied.',
                       np.abs(drift).max(), clock_offset)
    return drift


def compute_angles(frames_info, true_north=-1.75):
    '''
    Compute the various angles associated to frames: RA, DEC, parang,
    pupil offset, final derotation angle

    Parameters
    ----------
    frames_info : dataframe
        The data frame with all the information on science frames
    '''

    drot_mode = frames_info['INS4 DROT2 MODE'].unique()
    if len(drot_mode) != 1:
        raise ValueError('Derotator mode has several values in the sequence')

    # RA/DEC
    # A file whose derotator position disagrees with the rest takes the sequence's (#186).
    ra_drot, dec_drot, outlier = robust_derotator_position(
        frames_info['INS4 DROT2 RA'].values.astype('float'),
        frames_info['INS4 DROT2 DEC'].values.astype('float'),
        frames_info['DP.ID'].to_numpy(),
    )
    frames_info[DROT2_OUTLIER_COLUMN] = outlier

    ra_hour = Angle(sexagesimal_to_deg(ra_drot, hours=True) / 15.0, units.hour)
    frames_info['RA'] = ra_hour.degree

    dec = Angle(sexagesimal_to_deg(dec_drot, hours=False), units.degree)
    frames_info['DEC'] = dec.value

    # calculate parallactic angles
    geolon = Angle(frames_info['TEL GEOLON'].values[0], units.degree)
    geolat = Angle(frames_info['TEL GEOLAT'].values[0], units.degree)
    geoelev = frames_info['TEL GEOELEV'].values[0]
    earth_location = EarthLocation.from_geodetic(geolon, geolat, geoelev)

    # Derotator drift before the clock fix of July 2016 (#323). Field tracking does not use
    # the parallactic angle, so there the drift enters the derotation angle directly.
    drift = derotator_drift(frames_info, drot_mode[0], SkyCoord(ra=ra_hour[0], dec=dec[0], frame='icrs'),
                            earth_location, ra_hour[0], dec[0], geolat)
    pa_correction = 0 if drot_mode == 'SKY' else -drift

    utc = Time(frames_info['TIME START'].values.astype(str), scale='utc', location=earth_location)
    lst = utc.sidereal_time('apparent')
    ha = (lst - ra_hour).wrap_at(12 * units.hourangle)
    pa = parallactic_angle(ha, dec[0], geolat)
    frames_info['PARANG START'] = pa.value + pa_correction
    frames_info['HOUR ANGLE START'] = ha.value
    frames_info['LST START'] = lst.value

    utc = Time(frames_info['TIME'].values.astype(str), scale='utc', location=earth_location)
    lst = utc.sidereal_time('apparent')
    ha = (lst - ra_hour).wrap_at(12 * units.hourangle)
    pa = parallactic_angle(ha, dec[0], geolat)
    frames_info['PARANG'] = pa.value + pa_correction
    frames_info['HOUR ANGLE'] = ha.value
    frames_info['LST'] = lst.value

    # Altitude and airmass
    j2000 = SkyCoord(ra=ra_hour, dec=dec, frame='icrs', obstime=utc)

    altaz = j2000.transform_to(AltAz(location=earth_location))

    frames_info['ALTITUDE'] = altaz.alt.value
    frames_info['AZIMUTH'] = altaz.az.value
    frames_info['AIRMASS'] = altaz.secz.value

    utc = Time(frames_info['TIME END'].values.astype(str),
               scale='utc', location=(geolon, geolat, geoelev))
    lst = utc.sidereal_time('apparent')
    ha = (lst - ra_hour).wrap_at(12 * units.hourangle)
    pa = parallactic_angle(ha, dec[0], geolat)
    frames_info['PARANG END'] = pa.value + pa_correction
    frames_info['HOUR ANGLE END'] = ha.value
    frames_info['LST END'] = lst.value

    # Derotation angles
    #
    # DEROT ANGLE = PARANG + PUP_OFFSET + INSTRUMENT_OFFSET + TRUE_NORTH
    #  PUP_OFFSET = +135.99 ± 0.11 (ELEV derotator mode, i.e. pupil tracking)
    # In field tracking (SKY) the field does not rotate and North is set by the
    # derotator position angle (Maire et al. 2016; IRDAP, van Holstein et al. 2020):
    # DEROT ANGLE = POSANG - DRIFT + INSTRUMENT_OFFSET + TRUE_NORTH
    #  INSTRUMENT_OFFSET
    #   IFS = -100.48 ± 0.10
    #   IRD =    0.00 ± 0.00
    #  TRUE_NORTH = -1.75 ± 0.08
    # The rotation sense is pinned in tests/pipeline/test_rotation_convention.py.

    instru = frames_info['SEQ ARM'].unique()
    if len(instru) != 1:
        raise ValueError('Sequence is mixing different instruments: {0}'.format(instru))
    if instru == 'IFS':
        instru_offset = -100.48
    elif instru == 'IRDIS':
        instru_offset = 0.0
    else:
        raise ValueError('Unkown instrument {0}'.format(instru))

    parang = frames_info['PARANG']
    if drot_mode == 'ELEV':
        pupoff = 135.99
    elif drot_mode == 'SKY':
        pupoff = frames_info['INS4 DROT2 POSANG'] - drift
        parang = 0
    elif drot_mode == 'STAT':
        pupoff = -100.48
    else:
        raise ValueError('Unknown derotator mode {0}'.format(drot_mode))

    frames_info['PUPIL OFFSET'] = pupoff + instru_offset

    # final derotation value
    frames_info['DEROT ANGLE'] = parang + pupoff + instru_offset + true_north
