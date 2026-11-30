import os
import warnings
from pathlib import Path
from typing import Tuple

import matplotlib.colors as colors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
from astropy.io import fits
from astropy.modeling import fitting, models
from matplotlib.backends.backend_pdf import PdfPages

from spherical.pipeline import transmission
from spherical.pipeline.fov import valid_fov_mask
from spherical.pipeline.imutils import cutout_stamp
from spherical.pipeline.logging_utils import optional_logger
from spherical.pipeline.parallel import parallel_map_ordered
from spherical.pipeline.steps.irdis_preprocess import (
    NOMINAL_STAR_POSITIONS_DEFAULT_VIGAN,
    crop_cards,
    nominal_star_positions,
    read_crop_origins,
)
from spherical.pipeline.waffle_pattern import (
    FAILED,
    SPOT_CAPTURE,
    SPOT_FIT_FAILED,
    THREE,
    THREE_SQUARE,
    robust_centres,
    write_centre_diagnostics,
)

global_cmap = 'inferno'

# Radial position of the waffle spots, in units of lambda/D.
#
# The DM waffle is applied at 10 cycles across the pupil in each of x and y, so
# the four spots land at 10*sqrt(2) lambda/D. Measured spot separations agree:
# over IFS and IRDIS, two targets and two epochs, the implied factor is
# 1.000 +/- 0.002, and flat across the IFS band except at the faint edges where
# the spot centroids degrade. See #144.
WAFFLE_SPOT_FREQUENCY = 10 * np.sqrt(2)

# VLT primary diameter and IRDIS plate scale as used by the waffle fit. Named so
# the crop floor and the fit cannot drift apart.
TELESCOPE_DIAMETER_M = 7.99
IRDIS_PIXEL_SCALE_MAS = 12.25

# Half-extent allowance per spot, in pixels, used only by `minimum_crop_size`.
# `star_centers_from_waffle_img_cube` cuts a `box = 8` half-width stamp, so 16 is
# deliberately double the real half-width: the floor is a safety bound, and the
# extra 8 px costs nothing at realistic crop sizes.
WAFFLE_SEARCH_BOX_ALLOWANCE_PX = 16

# Slack for a nominal seed calibrated on a different epoch. A coronagraph
# realignment moved the star ~9 px in y between Beta Pic 2014-12-07 and
# 51 Eri 2015-09-24 (#144); 10 px covers that.
STALE_SEED_SLACK_PX = 10


def _spot_inset_limits(sub):
    """Colour limits of a spot inset: zero to the peak, or the cutout's own range when nothing is positive.

    A cutout without positive pixels would otherwise give ``vmax < vmin``, which
    matplotlib rejects when the page is drawn (#246).
    """
    peak = float(np.nanmax(sub))
    if peak > 0:
        return 0.0, peak
    low = float(np.nanmin(sub))
    return low, peak if peak > low else low + 1.0


def resolve_waffle_orientation(value) -> tuple[str, bool]:
    """Waffle orientation ``'+'`` or ``'x'`` from a header value, and whether the value was missing.

    Headers from 2014 lack ``OCS WAFFLE ORIENT``, so the frames table holds ``'N/A'``
    or NaN. Their CENTER frames show the spots on the diagonals, so a missing value
    is taken as ``'x'`` (#247).

    Raises
    ------
    ValueError
        If the value is neither missing nor ``'+'`` or ``'x'``.
    """
    if value is None or pd.isna(value) or str(value).strip().upper() in ('', 'N/A', 'NONE'):
        return 'x', True
    if value in ('+', 'x'):
        return str(value), False
    raise ValueError(f"Unknown waffle orientation {value!r}, expected '+' or 'x'.")


def waffle_spot_box_centers(center_xy, lod, orient, center_offset=(0, 0)):
    """Integer ``(x, y)`` centres of the four waffle-spot search boxes.

    The waffle fit depends on its seed *only* through these integers, so two
    seeds that produce the same boxes produce bit-identical results. That is
    what makes the second-pass guard in `fit_centers_in_parallel` exact rather
    than a tuned threshold.

    Parameters
    ----------
    center_xy : sequence of float
        Seed star position ``(x, y)`` for this wavelength, in pixels.
    lod : float
        ``lambda / D`` at this wavelength, in pixels.
    orient : float
        Waffle orientation angle in radians (0 for ``'+'``, ``pi/4`` for ``'x'``,
        plus any instrument orientation offset).
    center_offset : tuple of int, optional
        Whole-pixel shift applied to the seed before placing the boxes.

    Returns
    -------
    np.ndarray
        Shape ``(4, 2)`` integer array of ``(x, y)`` box centres, in spot order.
    """
    cx_int = int(center_xy[0]) + center_offset[0]
    cy_int = int(center_xy[1]) + center_offset[1]
    return np.array(
        [
            (
                int(cx_int + WAFFLE_SPOT_FREQUENCY * lod * np.cos(orient + np.pi / 2 * s)),
                int(cy_int + WAFFLE_SPOT_FREQUENCY * lod * np.sin(orient + np.pi / 2 * s)),
            )
            for s in range(4)
        ],
        dtype=int,
    )


def lambda_over_d_pixels(wavelengths_nm, pixel_scale_mas=IRDIS_PIXEL_SCALE_MAS):
    """Return ``lambda / D`` in detector pixels for each wavelength.

    Parameters
    ----------
    wavelengths_nm : array_like
        Wavelengths in nanometres.
    pixel_scale_mas : float, optional
        Detector plate scale in milliarcseconds per pixel. Defaults to the
        IRDIS value.

    Returns
    -------
    np.ndarray
        ``lambda / D`` per wavelength, in pixels.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    return (
        wavelengths_nm * 1e-9 / TELESCOPE_DIAMETER_M
        * 180 / np.pi * 3600 * 1000 / pixel_scale_mas
    )


def minimum_crop_size(filter_comb):
    """Smallest odd crop that still contains all four waffle search boxes.

    ``floor = 2 * (WAFFLE_SPOT_FREQUENCY * lod + box_allowance + seed_slack)``,
    evaluated at the filter's longest wavelength and rounded up to the next odd
    integer.

    The radial term uses the full ``WAFFLE_SPOT_FREQUENCY`` (``10*sqrt(2)``)
    rather than a per-axis ``10``: with ``'+'`` waffle orientation the spots land
    on the axes at the full radius, so a per-axis ``10`` would under-size the
    crop for exactly those sequences.

    Parameters
    ----------
    filter_comb : str
        IRDIS filter combination string, e.g. ``"DB_K12"``.

    Returns
    -------
    int
        Minimum permissible odd ``crop_size`` in pixels.
    """
    wavelengths_nm = np.atleast_1d(
        np.asarray(transmission.wavelength_bandwidth_filter(filter_comb)[0], dtype=float)
    )
    lod = lambda_over_d_pixels(wavelengths_nm).max()
    half = WAFFLE_SPOT_FREQUENCY * lod + WAFFLE_SEARCH_BOX_ALLOWANCE_PX + STALE_SEED_SLACK_PX
    floor = 2 * int(np.ceil(half))
    return floor + 1 if floor % 2 == 0 else floor


def cross_channel_offset_detector_frame(image_centers, x0=None, y0=None):
    """Median ``(dx, dy)`` between the two IRDIS channels, in detector coordinates.

    Everything in ``converted/`` is in crop coordinates, and the two channels are
    cropped about their own stars, so their origins differ. A plain difference of
    the measured centres therefore loses exactly that origin difference: on
    K-band the true ``(2.5, -13.3)`` collapses to ``(0.5, 0.7)``. This file is
    consumed as a detector-frame quantity, so the origin difference is added
    back.

    Parameters
    ----------
    image_centers : np.ndarray
        Shape ``(2, n_frames, 2)`` — channel, frame, ``(x, y)``.
    x0, y0 : np.ndarray, optional
        Per-channel crop origins, shape ``(2,)``. ``None`` means uncropped.

    Returns
    -------
    np.ndarray
        ``(dx, dy)`` float32, in per-half detector pixels.
    """
    dx = float(np.nanmedian(image_centers[1, :, 0] - image_centers[0, :, 0]))
    dy = float(np.nanmedian(image_centers[1, :, 1] - image_centers[0, :, 1]))
    if x0 is not None and y0 is not None:
        dx += float(x0[1]) - float(x0[0])
        dy += float(y0[1]) - float(y0[0])
    return np.array([dx, dy], dtype=np.float32)


def seed_boxes_would_move(old_seed, new_seed) -> bool:
    """True when refining the seed would actually move a search box.

    Boxes are placed at ``int(int(seed) + radius*cos)``. Pixel coordinates are
    positive, so ``int`` is a floor there, and an integer shift of ``int(seed)``
    shifts every box by exactly that integer. The boxes therefore move if and
    only if the truncated seed moves, independent of wavelength and of the
    waffle orientation.

    That is what makes the second-pass guard in `fit_centers_in_parallel` exact
    rather than a tuned tolerance: when this returns ``False``, refitting would
    reproduce the first pass bit for bit.

    Channels whose refinement is not finite never trigger a refit, since a fit
    seeded from a failed measurement is worse than no refit at all.
    """
    old = np.asarray(old_seed, dtype=float)
    new = np.asarray(new_seed, dtype=float)
    usable = np.isfinite(old) & np.isfinite(new)
    if not usable.any():
        return False
    return bool(np.any(old[usable].astype(int) != new[usable].astype(int)))


def refine_center_seed(image_centers, seed):
    """Ensemble-median seed for the second waffle pass.

    The seed error is a property of the epoch and the instrument alignment, not
    of an individual frame, so it is estimated from every frame at once. That
    gains sqrt(N) over any single frame and is immune to one frame failing for
    unrelated reasons (open loop, cloud, faint spots). Per-frame re-seeding
    would feed a bad frame its own bad answer, which is the one case where
    iterating diverges instead of converging.

    Parameters
    ----------
    image_centers : np.ndarray
        Shape ``(n_wave, n_frames, 2)`` measured centres from the first pass.
    seed : np.ndarray
        Shape ``(n_wave, 2)`` seed used for the first pass. Channels whose
        median is not finite keep this value.

    Returns
    -------
    np.ndarray
        Shape ``(n_wave, 2)`` refined seed.
    """
    seed = np.asarray(seed, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN channels
        median = np.nanmedian(np.asarray(image_centers, dtype=float), axis=1)
    return np.where(np.isfinite(median), median, seed)


def frames_to_plot(n_frames: int, n_plots: int | None):
    """Indices of the frames to write a diagnostic plot for.

    Plotting is ~85% of the runtime of the centre-fitting step, and a full
    IFS observation emits over ten thousand diagnostic pages that nobody reads.
    A handful of frames spread across the sequence carries the same information.

    Parameters
    ----------
    n_frames : int
        Number of frames in the sequence.
    n_plots : int or None
        Maximum number of frames to plot. ``None`` plots every frame, ``0``
        disables plotting. The first and last frame are always included when
        anything is plotted at all.
    """
    if n_plots is None:
        return np.arange(n_frames)
    if n_plots <= 0 or n_frames <= 0:
        return np.empty(0, dtype=int)
    if n_plots >= n_frames:
        return np.arange(n_frames)
    if n_plots == 1:
        return np.array([0])
    return np.unique(np.linspace(0, n_frames - 1, n_plots).round().astype(int))


def extract_gaussian_parameters(model):
    """
    Extract Gaussian2D parameters from either a simple Gaussian2D model 
    or a compound model (Gaussian2D + Const2D).

    Parameters
    ----------
    model : astropy.modeling.Model
        Either a models.Gaussian2D or models.Gaussian2D + models.Const2D compound model

    Returns
    -------
    amplitude : float
        Amplitude parameter of the Gaussian2D component
    x_mean : float
        X center parameter of the Gaussian2D component  
    y_mean : float
        Y center parameter of the Gaussian2D component
    x_stddev : float
        X standard deviation parameter of the Gaussian2D component
    y_stddev : float
        Y standard deviation parameter of the Gaussian2D component
    background : float or None
        Background level from Const2D component, or None if not present
    """
    # Check if it's a compound model by looking for compound model attributes
    if hasattr(model, 'amplitude_0') and hasattr(model, 'amplitude_1'):
        # Compound model case (Gaussian2D + Const2D)
        # Parameters have _0 and _1 suffixes for the two components
        amplitude = model.amplitude_0.value
        x_mean = model.x_mean_0.value
        y_mean = model.y_mean_0.value
        x_stddev = model.x_stddev_0.value
        y_stddev = model.y_stddev_0.value
        background = model.amplitude_1.value
    else:
        # Simple Gaussian2D model case
        amplitude = model.amplitude.value
        x_mean = model.x_mean.value
        y_mean = model.y_mean.value
        x_stddev = model.x_stddev.value
        y_stddev = model.y_stddev.value
        background = None
        
    return amplitude, x_mean, y_mean, x_stddev, y_stddev, background


def lines_intersect(a1, a2, b1, b2):
    '''
    Determines the intersection point of two lines passing by points
    (a1,a2) and (b1,b2).

    See https://stackoverflow.com/questions/3252194/numpy-and-line-intersections

    Parameters
    ----------

    a, b : tuple of float
        Coordinates of points on line 1

    c, d : tuple of float
        Coordinates of points on line 2

    Returns
    -------
    tuple of float or None
        Returns None is lines are parallel, (cx,cy) otherwise.
    '''

    # make sure we have arrays
    a1 = np.array(a1)
    a2 = np.array(a2)
    b1 = np.array(b1)
    b2 = np.array(b2)

    # test lines
    da = a2 - a1                # vector from A1 to A2
    db = b2 - b1                # vector from B1 to B2
    dp = a1 - b1
    pda = [-da[1], da[0]]       # perpendicular to A1-A2 vector

    # parallel lines
    if (pda * db).sum() == 0:
        return None

    # find intersection
    denom = pda @ db
    num = pda @ dp

    return (num / denom) * db + b1

@optional_logger
def star_centers_from_waffle_img_cube(cube_cen, wave, waffle_orientation, center_guess, pixel,
                                      logger, orientation_offset=0., mask=None, fit_background=True,
                                      fit_symmetric_gaussian=True,
                                      mask_deviating=True,
                                      deviation_threshold=0.8, high_pass=False,
                                      center_offset=(0, 0), smooth=0,
                                      save_plot=True, save_path=None,
                                      verbose=False, reject_outside_box=True):
    '''
    Compute star center from waffle images (IRDIS CI, IRDIS DBI, IFS)

    Parameters
    ----------
    cube_cen : array_like
        IRDIFS waffle cube

    wave : array_like
        Wavelength values, in nanometers

    waffle_orientation : str
        String giving the waffle orientation '+' or 'x'. A missing value
        is taken as 'x', see `resolve_waffle_orientation`.

    mask : array_like
        Boolean bad pixel mask (True is bad pixel)

    center_guess : array
        Estimation of the image center as a function of wavelength.
        This should be an array of shape nwave*2.

    pixel : float
        Pixel scale, in mas/pixel

    orientation_offset : float
        Field orientation offset, in degrees

    high_pass : bool
        Apply high-pass filter to the image before searching for the
        satelitte spots. Default is False

    smooth : int
        Apply a gaussian smoothing to the images to reduce noise. The
        value is the sigma of the gaussian in pixel.  Default is no
        smoothing

    center_offset : tuple
        Apply an (x,y) offset to the default center position. The offset
        will move the search box of the waffle spots by the amount of
        specified pixels in each direction. Default is no offset

    save_path : str
        Path where to save the fit images. Default is None, which means
        that the plot is not produced

    logger : logging.Logger
        Log handler for the reduction. Default is root logger

    reject_outside_box : bool
        Store a fit whose centre ends beyond the region the first fit may
        reach (the search box plus 2 px) as failed. Default is True; switch it
        off only to find a seed, where a stale seed puts real spots there.

    Returns
    -------
    spot_centers : array_like
        Centers of each individual spot in each frame of the cube, NaN for a
        failed fit

    spot_dist : array_like
        The 6 possible distances between the different spots

    img_centers : array_like
        The star center in each frame of the cube, NaN when a spot failed

    spot_amplitudes : array_like
        Fitted amplitude of each spot, NaN for a failed fit

    '''

    # standard parameters
    nwave = wave.size
    loD = wave*1e-9/7.99 * 180/np.pi * 3600*1000/pixel

    # waffle parameters
    box = 8

    waffle_orientation, missing = resolve_waffle_orientation(waffle_orientation)
    if missing:
        logger.warning("Waffle orientation missing from the header, assuming 'x'.")

    if waffle_orientation == '+':
        orient = orientation_offset * np.pi / 180
    elif waffle_orientation == 'x':
        orient = orientation_offset * np.pi / 180 + np.pi / 4

    # spot fitting
    xx, yy = np.meshgrid(np.arange(2*box), np.arange(2*box))

    # multi-page PDF to save result
    if save_plot and save_path is not None:
        pdf = PdfPages(save_path)

    # loop over images
    spot_centers = np.empty((nwave, 4, 2))
    spot_dist = np.empty((nwave, 6))
    img_centers = np.empty((nwave, 2))
    spot_amplitudes = np.empty((nwave, 4))
    spot_centers[:] = np.nan
    spot_dist[:] = np.nan
    img_centers[:] = np.nan
    spot_amplitudes[:] = np.nan
    for idx, (wave, img) in enumerate(zip(wave, cube_cen)):
        if verbose:
            logger.info('   ==> wave {0:2d}/{1:2d} ({2:4.0f} nm)'.format(idx+1, nwave, wave))

        # remove any NaN
        if mask is not None:
            mask = mask.astype('bool')
            img[mask[idx]] = np.nan

        img = np.nan_to_num(img)

        # center guess (+offset)
        box_centers = waffle_spot_box_centers(
            center_guess[idx], loD[idx], orient, center_offset=center_offset
        )

        # optional high-pass filter
        if high_pass:
            img = img - ndimage.median_filter(img, 15, mode='mirror')

        # optional smoothing
        if smooth > 0:
            img = ndimage.gaussian_filter(img, smooth)

        # create plot if needed
        if save_path is not None and save_plot:
            fig = plt.figure('Waffle center - imaging', figsize=(8.3, 8))
            plt.clf()

            # if high_pass:
            norm = colors.PowerNorm(gamma=1, vmin=-1e-1, vmax=1e-1)
            # else:
            #     norm = colors.LogNorm(vmin=1e-2, vmax=1)

            col = ['green', 'blue', 'deepskyblue', 'purple']
            ax = fig.add_subplot(111)
            ax.imshow(img/img.max(), aspect='equal', norm=norm, interpolation='nearest',
                      cmap=global_cmap)
            ax.set_title(r'Image #{0} - {1:.0f} nm'.format(idx+1, wave))
            ax.set_xlabel('x position [pix]')
            ax.set_ylabel('y position [pix]')

        # satelitte spots
        for s in range(4):
            cx, cy = int(box_centers[s, 0]), int(box_centers[s, 1])

            # A negative slice start indexes from the far end, so an out-of-bounds
            # box yields a plausible-looking cutout from the wrong part of the
            # frame instead of an error. The crop floor should make this
            # unreachable; if it fires, the crop is too small for the band.
            if (
                cy - box < 0 or cx - box < 0
                or cy + box > img.shape[0] or cx + box > img.shape[1]
            ):
                raise ValueError(
                    f"Waffle search box {s} at (x={cx}, y={cy}) with half-width "
                    f"{box} falls outside the frame {img.shape}. The crop is too "
                    "small for this band, or the seed is badly stale."
                )

            sub = img[cy - box:cy + box, cx - box:cx + box].copy()
            if mask is not None:
                sub_mask = mask[idx][cy - box:cy + box, cx - box:cx + box]
            else:
                sub_mask = np.zeros_like(sub, dtype='bool')

            # bounds for fitting: spots slightly outside of the box are allowed
            gbounds = {
                'amplitude': (0.0, None),
                'x_mean': (-2.0, box*2+2),
                'y_mean': (-2.0, box*2+2),
                'x_stddev': (1.0, 20.0),
                'y_stddev': (1.0, 20.0)
            }

            # fit: Gaussian + constant
            # center_estimate = np.round(center_of_mass(sub)).astype('int')
            center_estimate = np.array(np.unravel_index(np.argmax(sub), sub.shape))
            # Check if estimated center is inside of box at all
            # if np.all(center_estimate > 0) and np.all(center_estimate < 2*box - 1):
            amplitude_estimate = sub[center_estimate[0], center_estimate[1]]
            cutout_median_flux_threshold = np.median(sub)
            if amplitude_estimate > cutout_median_flux_threshold:
                if fit_background:
                    g_init = models.Gaussian2D(amplitude=amplitude_estimate,
                                               x_mean=center_estimate[1],
                                               y_mean=center_estimate[0],
                                               x_stddev=loD[idx]/2.355,
                                               y_stddev=loD[idx]/2.355,
                                               theta=None, bounds=gbounds) + \
                        models.Const2D(amplitude=sub[~sub_mask].min())
                    if fit_symmetric_gaussian:
                        g_init.x_stddev_0.fixed = True
                        g_init.y_stddev_0.fixed = True
                        g_init.theta_0.fixed = True

                else:
                    g_init = models.Gaussian2D(amplitude=amplitude_estimate,
                                               x_mean=center_estimate[1],
                                               y_mean=center_estimate[0],
                                               x_stddev=loD[idx]/2.355,
                                               y_stddev=loD[idx]/2.355,
                                               theta=None, bounds=gbounds)
                    if fit_symmetric_gaussian:
                        g_init.x_stddev.fixed = True
                        g_init.y_stddev.fixed = True
                        g_init.theta.fixed = True
                fitter = fitting.LevMarLSQFitter()
                par = fitter(g_init, xx[~sub_mask], yy[~sub_mask], sub[~sub_mask])
                model = par(xx, yy)

                if fit_background:
                    # Keep the fitted pedestal before dropping the Const2D
                    # component. The refit below has to carry it: without it the
                    # Gaussian absorbs the local stellar halo and the reported
                    # amplitude is the spot *plus* the halo.
                    first_pass_background = float(par[1].amplitude.value)
                    par = par[0]
                else:
                    first_pass_background = None

                non_deviating_mask = abs(
                    (sub - model) / sub) < deviation_threshold  # Filter out
                non_deviating_mask = np.logical_and(non_deviating_mask, ~sub_mask)

                if np.sum(non_deviating_mask) < 6:
                    spot_centers[idx, s, 0] = np.nan
                    spot_centers[idx, s, 1] = np.nan
                    spot_amplitudes[idx, s] = np.nan
                    logger.warning("Not enough pixel left after masking deviating pixels for spot: %s.", s)
                    continue
                if mask_deviating:
                    # Extract parameters using helper function
                    amplitude, x_mean, y_mean, x_stddev, y_stddev, background = extract_gaussian_parameters(par)
                    g_init = models.Gaussian2D(
                        amplitude=amplitude,
                        x_mean=x_mean,
                        y_mean=y_mean,
                        x_stddev=x_stddev,
                        y_stddev=y_stddev)
                    if first_pass_background is None:
                        g_init.x_stddev.fixed = True
                        g_init.y_stddev.fixed = True
                        g_init.theta.fixed = True
                    else:
                        g_init = g_init + models.Const2D(amplitude=first_pass_background)
                        g_init.x_stddev_0.fixed = True
                        g_init.y_stddev_0.fixed = True
                        g_init.theta_0.fixed = True
                    par = fitter(g_init, xx[non_deviating_mask],
                                 yy[non_deviating_mask], sub[non_deviating_mask])
                    model = par(xx, yy)

                if idx == 1:
                    if verbose:
                        logger.debug(str(par))

                # Extract final parameters using helper function
                amplitude, x_mean, y_mean, x_stddev, y_stddev, background = extract_gaussian_parameters(par)

                # The refit has no bounds, so a centre beyond the region the first fit may reach, or
                # stopped on its edge, means the pixels did not constrain the spot. Clamping it would
                # store a failed fit as a plausible measurement (#286). The 2 px margin stays allowed,
                # because a stale seed puts real spots there and the re-seed needs them.
                lo, hi = gbounds['x_mean']
                tol = 1e-3
                if reject_outside_box and not (lo + tol < x_mean < hi - tol and lo + tol < y_mean < hi - tol):
                    spot_centers[idx, s] = np.nan
                    spot_amplitudes[idx, s] = np.nan
                    logger.debug("Fit of spot %s left its search box and is stored as NaN.", s)
                    continue

                cx_final = cx - box + x_mean
                cy_final = cy - box + y_mean

                spot_centers[idx, s, 0] = cx_final
                spot_centers[idx, s, 1] = cy_final
                spot_amplitudes[idx, s] = amplitude

                # plot sattelite spots and fit
                if save_path is not None and save_plot:
                    ax.plot([cx_final], [cy_final], marker='D', color=col[s], zorder=1000)
                    ax.add_patch(patches.Rectangle((cx-box, cy-box),
                                 2*box, 2*box, ec='white', fc='none'))

                    inset_vmin, inset_vmax = _spot_inset_limits(sub)
                    axs = fig.add_axes((0.17+s*0.2, 0.17, 0.1, 0.1))
                    axs.imshow(sub, aspect='equal', vmin=inset_vmin, vmax=inset_vmax, interpolation='nearest',
                               cmap=global_cmap)
                    axs.plot([x_mean], [y_mean], marker='D', color=col[s])
                    axs.set_xticks([])
                    axs.set_yticks([])

                    axs = fig.add_axes((0.17+s*0.2, 0.06, 0.1, 0.1))
                    axs.imshow(model, aspect='equal', vmin=inset_vmin, vmax=inset_vmax, interpolation='nearest',
                               cmap=global_cmap)
                    axs.set_xticks([])
                    axs.set_yticks([])
            else:
                spot_centers[idx, s, 0] = np.nan
                spot_centers[idx, s, 1] = np.nan
                spot_amplitudes[idx, s] = np.nan
                logger.warning("Center of light outside of sub-image and/or too small value at estimated center position.")
        # lines intersection
        intersect = lines_intersect(spot_centers[idx, 0, :], spot_centers[idx, 2, :],
                                    spot_centers[idx, 1, :], spot_centers[idx, 3, :])
        img_centers[idx] = intersect

        # scaling
        spot_dist[idx, 0] = np.sqrt(np.sum((spot_centers[idx, 0, :] - spot_centers[idx, 2, :])**2))
        spot_dist[idx, 1] = np.sqrt(np.sum((spot_centers[idx, 1, :] - spot_centers[idx, 3, :])**2))
        spot_dist[idx, 2] = np.sqrt(np.sum((spot_centers[idx, 0, :] - spot_centers[idx, 1, :])**2))
        spot_dist[idx, 3] = np.sqrt(np.sum((spot_centers[idx, 0, :] - spot_centers[idx, 3, :])**2))
        spot_dist[idx, 4] = np.sqrt(np.sum((spot_centers[idx, 1, :] - spot_centers[idx, 2, :])**2))
        spot_dist[idx, 5] = np.sqrt(np.sum((spot_centers[idx, 2, :] - spot_centers[idx, 3, :])**2))

        # finalize plot
        if save_path is not None and save_plot and np.all(np.isfinite(intersect)):
            ax.plot([spot_centers[idx, 0, 0], spot_centers[idx, 2, 0]],
                    [spot_centers[idx, 0, 1], spot_centers[idx, 2, 1]],
                    color='w', linestyle='dashed', zorder=900)
            ax.plot([spot_centers[idx, 1, 0], spot_centers[idx, 3, 0]],
                    [spot_centers[idx, 1, 1], spot_centers[idx, 3, 1]],
                    color='w', linestyle='dashed', zorder=900)

            ax.plot([intersect[0]], [intersect[1]], marker='+', color='w', ms=15)

            ext = 1000 / pixel
            ax.set_xlim(intersect[0]-ext, intersect[0]+ext)
            ax.set_ylim(intersect[1]-ext, intersect[1]+ext)

            plt.subplots_adjust(left=0.1, right=0.98, bottom=0.1, top=0.95)
            if save_plot and save_path is not None:
                # A diagnostic page must never fail the centre fit it documents.
                try:
                    pdf.savefig()
                except Exception as error:
                    logger.warning(f"Could not write the waffle diagnostic page for image {idx + 1}: {error}")
            # plt.savefig(os.path.splitext(save_path)[0]+'.png', dpi=300)

    if save_plot and save_path is not None:
        pdf.close()

    return spot_centers, spot_dist, img_centers, spot_amplitudes

@optional_logger
def measure_center_waffle(cube, outputdir, instrument, logger,
                          bpm_cube=None, wavelengths=None,
                          waffle_orientation=None,
                          frames_info=None,
                          center_guess=None,
                          crop=False,
                          crop_center=((480, 525), (483, 511)),
                          fit_background=True,
                          fit_symmetric_gaussian=False,
                          mask_deviating=True,
                          deviation_threshold=0.8,
                          high_pass=False,
                          save_plot=True,
                          save_path=None,
                          verbose=False,
                          reject_outside_box=True):
    
    # Detect if in single-frame mode and reshape
    single_frame_mode = cube.ndim == 3
    if single_frame_mode:
        cube = cube[:, np.newaxis, :, :]
        if frames_info is not None:
            frames_info = frames_info[:1]
    
    spot_centers = []
    spot_distances = []
    image_centers = []
    spot_amplitudes = []

    for i in range(cube.shape[1]):
        if verbose:
            logger.info("Frame: %d", i)
        if waffle_orientation is None and frames_info is not None:
            row = frames_info.iloc[i]
            waffle_orientation = row['OCS WAFFLE ORIENT']
        data = cube[:, i]  # fits.getdata(frames_info['FILE'][i])

        if save_path is not None:
            # Use external file path if provided
            plot_path = save_path
        else:
            plot_path = os.path.join(outputdir, f'CENTER_img_{i:03d}.pdf')

        if instrument == 'IRDIS':
            if wavelengths is None and frames_info is not None:
                wavelengths = np.array(transmission.wavelength_bandwidth_filter(
                    frames_info['INS COMB IFLT'].iloc[0])[0])
            pixel = 12.25
            orientation_offset = 0
            if center_guess is None:
                filter_comb = (
                    frames_info['INS COMB IFLT'].iloc[0]
                    if frames_info is not None else None
                )
                if filter_comb is not None:
                    center_guess = nominal_star_positions(filter_comb)
                else:
                    # No filter info → use the Vigan static default. The
                    # wavelength-based K-vs-H dispatch that used to live here
                    # was scientifically unsafe for filters other than
                    # DB_K12 / DB_H23 (see 2026-07-19 decision entry).
                    center_guess = np.array(
                        NOMINAL_STAR_POSITIONS_DEFAULT_VIGAN, dtype=np.float64
                    )
        elif instrument == 'IFS':
            pixel = 7.46
            orientation_offset = 102
            if center_guess is None:
                center_guess = np.array([128, 128])[None, :].repeat(cube.shape[0], axis=0)
        else:
            raise ValueError('Only IRDIS and IFS instruments known.')

        if crop:
            crop_center_orig = np.array(crop_center)
            box_center = np.array((data.shape[-2] // 2, data.shape[-1] // 2))
            center_offset = center_guess - crop_center_orig
            center_guess = box_center + center_offset

        spot_center, spot_distance, img_center, spot_amplitude = star_centers_from_waffle_img_cube(
            data, wave=wavelengths,
            waffle_orientation=waffle_orientation,
            mask=bpm_cube,  # TO BE ADDED TO FUNCTION
            center_guess=center_guess,
            pixel=pixel,
            orientation_offset=orientation_offset,  # CHECK IF THIS IS NONZERO FOR IRDIS
            fit_background=fit_background,
            fit_symmetric_gaussian=fit_symmetric_gaussian,
            mask_deviating=mask_deviating,
            deviation_threshold=deviation_threshold,
            high_pass=high_pass,
            center_offset=(0, 0),
            smooth=0,
            save_plot=save_plot,
            save_path=plot_path,
            verbose=verbose,
            reject_outside_box=reject_outside_box)

        spot_centers.append(spot_center)
        spot_distances.append(spot_distance)
        image_centers.append(img_center)
        spot_amplitudes.append(spot_amplitude)

        plt.close()

    spot_centers = np.swapaxes(np.array(spot_centers), 0, 1)
    spot_distances = np.swapaxes(np.array(spot_distances), 0, 1)
    image_centers = np.swapaxes(np.array(image_centers), 0, 1)
    spot_amplitudes = np.swapaxes(np.array(spot_amplitudes), 0, 1)

    return spot_centers, spot_distances, \
        image_centers, spot_amplitudes


def _fit_center_for_cube(args) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Worker function to process a single frame and extract waffle spot centers.
    Returns:
        index (int): original frame index
        spot_centers, spot_distances, image_centers, spot_amplitudes (arrays)
    """
    (
        index,
        frame_cube,
        frame_info,
        wavelengths,
        plot_dir,
        save_plot,
        fit_background,
        reject_outside_box,
        instrument,
        center_guess,
    ) = args
    assert frame_cube.ndim == 3, f"Expected (n_waves, H, W), got {frame_cube.shape}"

    plot_path = os.path.join(plot_dir, f'CENTER_img_{index:03d}.pdf') if save_plot else None
    frame_cube = frame_cube[:, np.newaxis, :, :]  # shape: (n_wavelengths, 1, H, W)

    spot_centers, spot_distances, image_centers, spot_amplitudes = measure_center_waffle(
        cube=frame_cube,
        wavelengths=wavelengths,
        waffle_orientation=None,
        frames_info=frame_info,
        bpm_cube=None,
        outputdir=plot_dir,
        instrument=instrument,
        center_guess=center_guess,
        crop=False,
        crop_center=None,
        fit_background=fit_background,
        fit_symmetric_gaussian=True,
        high_pass=False,
        save_plot=save_plot,
        save_path=plot_path,
        reject_outside_box=reject_outside_box,
    )

    return index, (spot_centers, spot_distances, image_centers, spot_amplitudes)

def _log_spot_checks(robust, logger):
    """Warn about channels whose centre needed fewer than four spots, once per channel or once for IFS."""
    estimator, status = robust.estimator, robust.spot_status
    recovered = np.isin(estimator, (THREE, THREE_SQUARE))
    n_capture = (status == SPOT_CAPTURE).sum(axis=(1, 2))
    n_three = recovered.sum(axis=1)
    n_failed = (estimator == FAILED).sum(axis=1)
    affected = np.flatnonzero((n_capture > 0) | (n_three > 0) | (n_failed > 0))

    def describe(capture, three, failed):
        return (f"{capture} waffle spot fit(s) disagree with the waffle pattern; {three} frame(s) centred on "
                f"three spots, {failed} frame(s) without a centre")

    # One line per channel is unreadable for the 39 IFS channels.
    if affected.size and estimator.shape[0] > 4:
        logger.warning(
            f"{affected.size} of {estimator.shape[0]} channels: "
            f"{describe(int(n_capture.sum()), int(n_three.sum()), int(n_failed.sum()))}.",
            extra={"step": "fit_centers", "status": "spot_capture", "channels": affected.tolist(),
                   "n_capture": int(n_capture.sum()), "n_three": int(n_three.sum()), "n_failed": int(n_failed.sum())},
        )
    else:
        for ch in affected:
            logger.warning(
                f"Channel {ch}: {describe(int(n_capture[ch]), int(n_three[ch]), int(n_failed[ch]))}.",
                extra={"step": "fit_centers", "status": "spot_capture", "channel": int(ch),
                       "n_capture": int(n_capture[ch]), "n_three": int(n_three[ch]), "n_failed": int(n_failed[ch])},
            )
    left = np.clip(robust.left_out, 0, 3)[..., None]
    rescued = (recovered & (robust.left_out >= 0)
               & (np.take_along_axis(status, left, axis=-1)[..., 0] == SPOT_FIT_FAILED)).sum()
    if rescued:
        logger.info(
            f"{int(rescued)} channel-frame(s) with a failed spot fit centred on the other three spots.",
            extra={"step": "fit_centers", "status": "info"},
        )
    for orient in sorted({o for _, o in robust.unchecked_groups}):
        channels = [ch for ch, o in robust.unchecked_groups if o == orient]
        logger.warning(
            f"Waffle orientation '{orient}': no frame of any channel matches the waffle pattern model, "
            f"so the spot check was not applied and the raw centres were kept in {len(channels)} channel(s).",
            extra={"step": "fit_centers", "status": "pattern_model_mismatch", "channels": channels},
        )


@optional_logger
def fit_centers_in_parallel(
    converted_dir: str,
    observation,
    logger,
    ncpu: int = 4,
    n_center_plots: int | None = 10,
):
    """Find and fit star centers in SPHERE/IFS coronagraphic data using waffle spots.

    This is the sixth step in the SPHERE/IFS data reduction pipeline. It locates
    and fits the star center position in each wavelength channel by measuring the
    positions of the four waffle spots (satellite spots) created by the coronagraph.
    The function processes data in parallel for efficiency.

    Required Input Files
    --------------------
    From previous step (bundle_output):

    ``converted_dir/center_cube.fits``
        Master cube of center data containing the waffle spot images.

    Generated Output Files
    ----------------------
    In ``converted_dir``:

    ``image_centers.fits``
        Star center positions for each wavelength channel from waffle spot fitting. When one spot
        disagrees with the waffle pattern (for example a companion captured its fit), the centre comes
        from the other three spots; with two or more it is NaN (#319).

    In ``converted_dir/additional_outputs/``:

    ``spot_centers.fits``
        Positions of the four waffle spots for each wavelength channel, NaN
        for a failed fit.
    ``spot_distances.fits``
        Distances of waffle spots from center for each wavelength channel.
    ``spot_fit_amplitudes.fits``
        Fitted amplitudes of waffle spots for each wavelength channel, NaN
        for a failed fit.
    ``centre_diagnostics.fits``
        Per spot and frame: whether the spot agreed with the waffle pattern and was used, and how each
        centre was obtained (four spots, three spots, unchecked or failed), with the diagonal difference.

    In ``converted_dir/center_plots/`` (if plotting is enabled): visualization plots
    of the center fitting results.

    Parameters
    ----------
    converted_dir : str
        Directory containing the center data cube.
    observation : IFSObservation or IRDISObservation
        Observation object containing:

        ``instrument`` (object)
            Instrument configuration for pixel scale and other parameters.
        ``frames`` (dict)
            Frame metadata for determining observation mode.
    ncpu : int, optional
        Number of CPU cores to use for parallel processing. Default is 4.
    n_center_plots : int or None, optional
        Maximum number of frames to write a diagnostic plot for, spread evenly
        across the sequence. ``None`` plots every frame, ``0`` disables plotting.
        Default is 10. Plotting dominates the runtime of this step, and a full
        IFS observation otherwise emits over ten thousand diagnostic pages.

    Returns
    -------
    None
        This function writes center fitting results to disk and does not return
        a value.

    Notes
    -----
    - Uses parallel processing to speed up center fitting
    - Fits the four waffle spots created by the coronagraph
    - Fits twice when the measured centres move the spot search boxes, so a
      stale nominal seed cannot bias the result (#144)
    - Re-seeds from centres that only use spots agreeing with the waffle pattern, so a
      captured spot cannot pull the search boxes towards a companion (#319)
    - Uses robust statistics to handle outliers in spot positions
    - Handles both single-frame and cube data formats
    - Includes quality metrics for fit assessment

    Examples
    --------
    >>> fit_centers_in_parallel(
    ...     converted_dir="/path/to/converted",
    ...     observation=obs,
    ...     ncpu=8
    ... )
    """

    logger.info("Starting fit_centers_in_parallel", extra={"step": "fit_centers", "status": "started"})
    center_cube, header = fits.getdata(os.path.join(converted_dir, 'center_cube.fits'), header=True)
    wavelengths = fits.getdata(os.path.join(converted_dir, 'wavelengths.fits'))
    frame_info_center = pd.read_csv(os.path.join(converted_dir, 'frames_info_center.csv'))
    # Resolved here because warnings logged inside the pool workers do not reach the pipeline log.
    orientations = [resolve_waffle_orientation(value) for value in frame_info_center['OCS WAFFLE ORIENT']]
    if any(missing for _, missing in orientations):
        logger.warning(
            "Waffle orientation missing from the CENTER headers, assuming 'x'.",
            extra={"step": "fit_centers", "status": "warning"},
        )
    frame_info_center['OCS WAFFLE ORIENT'] = [orientation for orientation, _ in orientations]

    plot_dir = os.path.join(converted_dir, 'center_plots/')
    os.makedirs(plot_dir, exist_ok=True)

    # Always fit the Const2D pedestal alongside each waffle spot.
    #
    # This used to be `len(observation.frames['CORO']) == 0`, a proxy for "the
    # stellar halo was already removed from the CENTER frames". That only ever
    # happens when `subtract_coro_from_center` is set, which is off by default and
    # is IFS-only (charis subtracts the nearest CORO raw frame as the background);
    # the IRDIS path fits its master-background scale on a star-masked region
    # precisely so the halo is *not* absorbed. So the proxy disagreed with the
    # thing it stood for in the default configuration, and it also flipped on a
    # waffle sequence that merely carries a few stray CORO exposures (#129).
    #
    # Fitting the pedestal unconditionally is safe: on a background-free cutout the
    # Const2D fits ~0 and the recovered centroids are identical to the no-pedestal
    # fit. It is also a small effect either way -- `mask_deviating` refits a bare
    # Gaussian on the surviving pixels, so the final model carries no background
    # term in either case, and the residual halo *gradient* (which a flat pedestal
    # cannot absorb) dominates what bias remains.
    fit_background = True
    n_frames = center_cube.shape[1]

    instrument = str(observation.observation["INSTRUMENT"][0]).upper()
    filter_comb = str(observation.observation["FILTER"][0])

    n_wave = center_cube.shape[0]
    crop_x0 = None
    crop_y0 = None
    if instrument == "IRDIS":
        nominal = nominal_star_positions(filter_comb)  # (2, 2) per-channel (x, y)
        origins = read_crop_origins(header)
        if origins is not None:
            crop_x0, crop_y0 = origins
            nominal = nominal.copy()
            nominal[:, 0] -= crop_x0
            nominal[:, 1] -= crop_y0
        center_guess = nominal
        logger.info(
            f"IRDIS nominal seed centers: ch0={tuple(nominal[0])}, ch1={tuple(nominal[1])}",
            extra={"step": "fit_centers", "status": "info"},
        )
    else:
        # Materialise the IFS default that `measure_center_waffle` would apply
        # itself, so the seed can be refined below like the IRDIS one.
        center_guess = np.array([128.0, 128.0])[None, :].repeat(n_wave, axis=0)

    plot_frames = set(int(i) for i in frames_to_plot(n_frames, n_center_plots))
    logger.info(
        f"Writing centre diagnostics for {len(plot_frames)} of {n_frames} frames.",
        extra={"step": "fit_centers", "status": "info"},
    )

    def _run_pass(seed, desc, reject_outside_box=True):
        args_list = [
            (
                i,
                center_cube[:, i, :, :],
                frame_info_center[i:i+1],
                wavelengths,
                plot_dir,
                i in plot_frames,
                fit_background,
                reject_outside_box,
                instrument,
                seed,
            )
            for i in range(n_frames)
        ]
        return parallel_map_ordered(
            func=_fit_center_for_cube,
            args_list=args_list,
            ncpu=ncpu,
            desc=desc,
        )

    lod_px = lambda_over_d_pixels(np.ravel(wavelengths), IRDIS_PIXEL_SCALE_MAS if instrument == "IRDIS" else 7.46)
    orientations = frame_info_center['OCS WAFFLE ORIENT'].to_numpy()

    def _robust(results):
        return robust_centres(
            np.concatenate([r[0] for r in results], axis=1),
            np.concatenate([r[2] for r in results], axis=1),
            np.ravel(wavelengths), lod_px, orientations, instrument,
        )

    # Self-correcting seed. The nominal is calibrated on one epoch, and a later
    # realignment of the coronagraph leaves it pointing several pixels off, which
    # walks the spots to the edge of their 16 px search box and biases the
    # measured centre (2.8 px on Beta Pic K1, #144). Re-seed from what each pass
    # measured until the boxes stop moving; about 10 px off this takes two steps.
    # These passes keep fits beyond the region a fit may reach, because with a
    # stale seed the real spots lie there. The final pass stores such fits as
    # failed (#286). The seed is taken from the robust centres: a companion that captures one spot in
    # every frame would otherwise pull the seed, and with it all four boxes, towards itself (#319).
    seed = center_guess
    seed_converged = True
    results = _run_pass(seed, "Measuring centers", reject_outside_box=False)
    for _ in range(3):
        refined_guess = refine_center_seed(_robust(results).centres, seed)
        if not seed_boxes_would_move(seed, refined_guess):
            break
        delta = refined_guess - seed
        if n_wave <= 4:
            summary = ", ".join(
                f"ch{ch}=({delta[ch, 0]:+.2f}, {delta[ch, 1]:+.2f})" for ch in range(n_wave)
            )
        else:
            # IFS has 39 channels; one line per channel is unreadable.
            summary = (
                f"median=({np.nanmedian(delta[:, 0]):+.2f}, {np.nanmedian(delta[:, 1]):+.2f}), "
                f"largest=({delta[np.nanargmax(np.abs(delta[:, 0])), 0]:+.2f}, "
                f"{delta[np.nanargmax(np.abs(delta[:, 1])), 1]:+.2f}) over {n_wave} channels"
            )
        logger.info(
            f"Seed moved the spot search boxes, refitting with the measured "
            f"centres. Delta vs seed: {summary} px.",
            extra={"step": "fit_centers", "status": "reseeded"},
        )
        seed = refined_guess
        results = _run_pass(seed, "Measuring centers (re-seeded)", reject_outside_box=False)
    else:
        seed_converged = not seed_boxes_would_move(seed, refine_center_seed(_robust(results).centres, seed))
        if not seed_converged:
            logger.warning(
                "The spot search boxes would still move after the last re-seed; the centres may be biased.",
                extra={"step": "fit_centers", "status": "seed_not_converged"},
            )
    if seed is center_guess:
        logger.info(
            "Seed already within a pixel of the measured centres, no re-seed needed.",
            extra={"step": "fit_centers", "status": "info"},
        )
    results = _run_pass(seed, "Measuring centers (failed fits rejected)")

    spot_centers_list, spot_distances_list, image_centers_list, spot_amplitudes_list = zip(*results)

    spot_centers = np.concatenate(spot_centers_list, axis=1)
    spot_distances = np.concatenate(spot_distances_list, axis=1)
    robust = _robust(results)
    image_centers = robust.centres
    spot_fit_amplitudes = np.concatenate(spot_amplitudes_list, axis=1)

    n_failed = int(np.isnan(spot_fit_amplitudes).sum())
    if n_failed:
        logger.warning(
            f"{n_failed} of {spot_fit_amplitudes.size} waffle spot fits failed and are stored as NaN.",
            extra={"step": "fit_centers", "status": "warning"},
        )
    empty = np.flatnonzero(~np.isfinite(image_centers).all(axis=-1).any(axis=1))
    if empty.size:
        logger.warning(
            f"No frame has a star centre in channels {empty.tolist()}.",
            extra={"step": "fit_centers", "status": "warning"},
        )

    additional_outputs_dir = Path(converted_dir) / 'additional_outputs'
    additional_outputs_dir.mkdir(exist_ok=True)

    if instrument == "IRDIS" and image_centers.shape[0] == 2:
        offset_path = additional_outputs_dir / "cross_channel_offset.fits"
        offset = cross_channel_offset_detector_frame(image_centers, crop_x0, crop_y0)
        fits.writeto(str(offset_path), offset, overwrite=True)
        logger.info(
            f"Wrote empirical cross-channel offset (dx, dy) = "
            f"({offset[0]:.3f}, {offset[1]:.3f}) px (detector frame).",
            extra={"step": "fit_centers", "status": "info"},
        )

    fits.writeto(additional_outputs_dir / 'spot_centers.fits', spot_centers, overwrite=True)
    fits.writeto(additional_outputs_dir / 'spot_distances.fits', spot_distances, overwrite=True)
    fits.writeto(additional_outputs_dir / 'spot_fit_amplitudes.fits', spot_fit_amplitudes, overwrite=True)
    write_centre_diagnostics(
        additional_outputs_dir / 'centre_diagnostics.fits', robust, spot_centers, orientations, instrument,
        {"SEEDCONV": seed_converged},
    )
    _log_spot_checks(robust, logger)
    fits.writeto(
        os.path.join(converted_dir, 'image_centers.fits'),
        image_centers,
        header=crop_cards(header),
        overwrite=True,
    )
    logger.info("Finished fit_centers_in_parallel", extra={"step": "fit_centers", "status": "success"})

@optional_logger
def star_centers_from_PSF_img_cube(cube, wave, pixel, logger, guess_center_yx=None,
                                   box_size=30,
                                   fit_background=False, fit_symmetric_gaussian=True,
                                   mask_deviating=True, deviation_threshold=0.8,
                                   exclude_edge_pixels=27,
                                   coronagraph_center_xy=None,
                                   coronagraph_mask_radius=30,
                                   mask=None, save_path=None,
                                   verbose=False,
                                   frame_number=None):
    """
    Compute the star center in each frame of a PSF image cube using 2D Gaussian fitting.

    This function fits a 2D Gaussian (with optional constant background) to estimate
    the centroid of a stellar PSF in each frame of a spectral image cube (e.g., IRDIS CI, DBI, or IFS data).
    It supports masking bad pixels, removing outlier pixels during fitting, and handling cases
    where the PSF peak is near the edge of the image.

    Parameters
    ----------
    cube : array_like
        Shape ``(nwave, ny, nx)``.
        PSF image cube, with one image per wavelength channel.

    wave : array_like
        Shape ``(nwave,)``.
        Wavelength values for each frame, in nanometers.

    pixel : float
        Pixel scale in milliarcseconds per pixel (mas/pixel).

    guess_center_yx : tuple of int or sequence of tuple of int, optional
        (y, x) coordinates of the initial guess for the PSF center, either one pair for
        every channel or one pair per channel (see :func:`guess_positions_per_channel`).
        If None, the center is automatically estimated by locating the brightest pixel of
        the wavelength median while avoiding the image edges.

    box_size : int, optional
        Half-size of the square sub-image used for fitting (default is 30, resulting in a 60×60 cutout).

    fit_background : bool, optional
        Whether to include a constant background level in the Gaussian fit.

    fit_symmetric_gaussian : bool, optional
        If True, the Gaussian fit is constrained to be circular (equal stddev in x and y, and no rotation).

    mask_deviating : bool, optional
        If True, pixels that deviate significantly from the model in the first fit are masked and
        the fit is repeated.

    deviation_threshold : float, optional
        Threshold on relative deviation (``|residual / model|``) used for masking deviating pixels.

    exclude_edge_pixels : int, optional
        Number of the image border pixels to exclude when guessing the center position
        in the absence of a user-provided guess (default is 25).

    coronagraph_center_xy : tuple of float, optional
        ``(x, y)`` of the coronagraph center. When given, a disc of
        ``coronagraph_mask_radius`` is excluded from the brightest-pixel search
        to reject residual coronagraphic imprints. When ``None`` (the default)
        no such mask is applied.

    coronagraph_mask_radius : int, optional
        Radius in pixels of the circular coronagraph mask (default is 30).

    mask : array_like of bool, optional
        Boolean mask array with same shape as `cube`, where True indicates bad pixels to exclude from fitting.

    save_path : str, optional
        Path to save a multi-page PDF with diagnostic plots. If None, no plots are saved.

    frame_number : int, optional
        Frame number for logging purposes (default is None).

    Returns
    -------
    image_centers : ndarray
        Shape ``(nwave, 2)``.
        Array of fitted star center positions for each frame, in (x, y) pixel coordinates.

    amplitudes : ndarray
        Shape ``(nwave,)``.
        Fitted peak amplitude of the Gaussian for each frame.

    Notes
    -----
    - The function uses a Levenberg-Marquardt least squares fitter.
    - If `fit_symmetric_gaussian` is True, standard deviations and angle of the Gaussian are fixed.
    - If the fitting fails or the mask removes too many pixels, NaNs are returned for that frame.
    """

    # standard parameters
    nwave = wave.size
    loD = wave*1e-9/7.99 * 180/np.pi * 3600*1000/pixel
    box = box_size

    # spot fitting
    xx, yy = np.meshgrid(np.arange(2 * box), np.arange(2 * box))
    
    if mask is not None:
        mask = mask.astype('bool')
            
    # multi-page PDF to save result
    if save_path is not None:
        pdf = PdfPages(save_path)

    # loop over wavelengths
    image_centers = np.empty((nwave, 2))
    amplitudes = np.empty(nwave)
    image_centers[:] = np.nan
    amplitudes[:] = np.nan

    # Initial centre guess, resolved to one (cy, cx) per wavelength channel
    if guess_center_yx is None:
        guess_center_yx = guess_position_psf(
            cube=cube,
            exclude_edge_pixels=exclude_edge_pixels,
            coronagraph_center_xy=coronagraph_center_xy,
            coronagraph_mask_radius=coronagraph_mask_radius,
            bad_pixel_mask=mask,
        )
    if np.ndim(guess_center_yx[0]) == 0:
        guesses = [tuple(guess_center_yx)] * nwave
    else:
        guesses = [tuple(g) for g in guess_center_yx]

    for idx, (wave, img) in enumerate(zip(wave, cube)):
        if verbose:
            logger.info('   ==> wave {0:2d}/{1:2d} ({2:4.0f} nm)'.format(idx+1, nwave, wave))
        cy, cx = guesses[idx]

        if mask is not None:
            img[mask[idx]] = np.nan
            img_mask = mask[idx]
        else:
            img_mask = np.zeros_like(img, dtype='bool')

        bad_mask = np.logical_or.reduce([~np.isfinite(img), img == 0., img_mask])
        img = np.nan_to_num(img)

        sub, sub_mask = cutout_stamp(img, cx, cy, box, mask=bad_mask, fill_val=False)

        # bounds for fitting: spots slightly outside of the box are allowed
        gbounds = {
            'amplitude': (0.0, None),
            'x_mean': (-2.0, box*2+2),
            'y_mean': (-2.0, box*2+2),
            'x_stddev': (0.3, 20.0),
            'y_stddev': (0.3, 20.0)
        }

        # fit: Gaussian + constant
        # center_estimate2 = np.round(center_of_mass(sub)).astype('int')
        center_estimate = np.array(np.unravel_index(np.argmax(sub), sub.shape))
        if np.all(center_estimate > 0) and np.all(center_estimate < 2*box - 1):
            amplitude_estimate = sub[center_estimate[0], center_estimate[1]]
            cutout_median_flux_threshold = np.median(sub)
            if amplitude_estimate > cutout_median_flux_threshold:
                if fit_background:
                    g_init = models.Gaussian2D(amplitude=amplitude_estimate,
                                                x_mean=center_estimate[1],
                                                y_mean=center_estimate[0],
                                                x_stddev=loD[idx]/2.355,
                                                y_stddev=loD[idx]/2.355,
                                                theta=None, bounds=gbounds) + \
                        models.Const2D(amplitude=sub[~sub_mask].min())
                    if fit_symmetric_gaussian:
                        g_init.x_stddev_0.fixed = True
                        g_init.y_stddev_0.fixed = True
                        g_init.theta_0.fixed = True

                else:
                    g_init = models.Gaussian2D(amplitude=amplitude_estimate,
                                                x_mean=center_estimate[1],
                                                y_mean=center_estimate[0],
                                                x_stddev=loD[idx]/2.355,
                                                y_stddev=loD[idx]/2.355,
                                                theta=None, bounds=gbounds)
                    if fit_symmetric_gaussian:
                        g_init.x_stddev.fixed = True
                        g_init.y_stddev.fixed = True
                        g_init.theta.fixed = True
                fitter = fitting.LevMarLSQFitter()
                par = fitter(g_init, xx[~sub_mask], yy[~sub_mask], sub[~sub_mask])
                model = par(xx, yy)

                non_deviating_mask = abs(
                    (sub - model) / model) < deviation_threshold  # Filter out
                non_deviating_mask = np.logical_and(non_deviating_mask, ~sub_mask)
                good_pixels = np.sum(non_deviating_mask)
                if good_pixels < 6:
                    image_centers[idx, 0] = np.nan
                    image_centers[idx, 1] = np.nan
                    amplitudes[idx] = np.nan
                    logger.warning(f"Frame index: {frame_number}. Wave index: {idx}. Number of pixels well fit by the model {good_pixels}. Setting center to NaN")
                    continue

                if mask_deviating:
                    # Extract parameters using helper function
                    amplitude, x_mean, y_mean, x_stddev, y_stddev, background = extract_gaussian_parameters(par)
                    if fit_background:
                        g_init = models.Gaussian2D(amplitude=amplitude,
                                                    x_mean=x_mean,
                                                    y_mean=y_mean,
                                                    x_stddev=x_stddev,
                                                    y_stddev=y_stddev,
                                                    theta=None, bounds=gbounds) + \
                            models.Const2D(amplitude=background)
                        if fit_symmetric_gaussian:
                            g_init.x_stddev_0.fixed = True
                            g_init.y_stddev_0.fixed = True
                            g_init.theta_0.fixed = True
                    else:
                        g_init = models.Gaussian2D(
                            amplitude=amplitude,
                            x_mean=x_mean,
                            y_mean=y_mean,
                            x_stddev=x_stddev,
                            y_stddev=y_stddev)
                        if fit_symmetric_gaussian:
                            g_init.x_stddev.fixed = True
                            g_init.y_stddev.fixed = True
                            g_init.theta.fixed = True

                    par = fitter(g_init, xx[non_deviating_mask],
                                    yy[non_deviating_mask], sub[non_deviating_mask])
                    model = par(xx, yy)
                if idx == 1:
                    if verbose:
                        logger.debug(str(par))

                # Extract final parameters using helper function
                amplitude, x_mean, y_mean, x_stddev, y_stddev, background = extract_gaussian_parameters(par)
                cx_final = cx - box + x_mean
                cy_final = cy - box + y_mean

                image_centers[idx, 0] = cx_final
                image_centers[idx, 1] = cy_final
                amplitudes[idx] = amplitude
        else:
            image_centers[idx, 0] = np.nan
            image_centers[idx, 1] = np.nan
            amplitudes[idx] = np.nan

        if save_path:
            plt.figure('PSF center - imaging', figsize=(8.3, 8))
            plt.clf()

            plt.subplot(111)
            plt.imshow(img/img.max(), aspect='equal', vmin=1e-6, vmax=1, norm=colors.LogNorm(),
                       interpolation='nearest', cmap=global_cmap)
            plt.plot([cx_final], [cy_final], marker='D', color='blue')
            plt.gca().add_patch(patches.Rectangle((cx-box, cy-box), 2*box, 2*box, ec='white', fc='none'))
            plt.title(r'Image #{0} - {1:.0f} nm'.format(idx+1, wave))

            ext = 1000 / pixel
            plt.xlim(cx_final-ext, cx_final+ext)
            plt.xlabel('x position [pix]')
            plt.ylim(cy_final-ext, cy_final+ext)
            plt.ylabel('y position [pix]')

            plt.subplots_adjust(left=0.1, right=0.98, bottom=0.1, top=0.95)

            pdf.savefig()

    if save_path:
        pdf.close()

    return image_centers, amplitudes

def guess_position_psf(cube, exclude_edge_pixels=25,
                      coronagraph_center_xy=None,
                      coronagraph_mask_radius=30,
                      bad_pixel_mask=None,
                      smooth_sigma_px=None):
    """
    Compute an initial guess for the PSF center position by finding the brightest
    pixel in a median-combined image, restricted to the usable field of view.

    Parameters
    ----------
    cube : array_like
        Shape ``(nwave, ny, nx)``.
        PSF image cube, with one image per wavelength channel.

    exclude_edge_pixels : int, optional
        Keep the guess this many pixels away from real detector edge effects --
        dead bands and unilluminated lenslets (default is 25). Measured inward
        from the invalid region; the array boundary is not excluded, and this is
        unrelated to the size of any stamp extracted later.

    coronagraph_center_xy : tuple of float, optional
        ``(x, y)`` of the coronagraph center. When given, a disc of
        ``coronagraph_mask_radius`` is excluded to reject residual coronagraphic
        imprints. When ``None`` (the default) no such mask is applied. Callers
        should pass the position measured by the centering step.

    coronagraph_mask_radius : int, optional
        Radius in pixels of the coronagraph mask (default is 30).

    bad_pixel_mask : array_like of bool, optional
        True at bad pixels, broadcastable to ``cube``. Reduced over leading axes
        by majority, because the guess is taken on a wavelength median: a pixel
        is suppressed when it is bad in more than half the channels.

    smooth_sigma_px : float, optional
        Gaussian width in pixels to smooth the image with before taking the
        brightest pixel. About the PSF core width, it lowers a hot pixel missing
        from ``bad_pixel_mask`` far more than the star (#296). ``None`` (the
        default) takes the brightest pixel of the unsmoothed image.

    Returns
    -------
    cy, cx : tuple of int
        (y, x) coordinates of the estimated PSF center position.

    Raises
    ------
    ValueError
        If no valid pixels remain after masking.
    """
    search_image = _psf_search_image(cube, exclude_edge_pixels, coronagraph_center_xy,
                                     coronagraph_mask_radius, bad_pixel_mask, smooth_sigma_px)
    cy, cx = np.unravel_index(np.argmax(search_image), search_image.shape)
    return cy, cx


def _psf_search_image(cube, exclude_edge_pixels, coronagraph_center_xy, coronagraph_mask_radius,
                      bad_pixel_mask, smooth_sigma_px):
    """Image in which :func:`guess_position_psf` takes the brightest pixel, ``-inf`` where excluded."""
    # median image for initial guess, exclude wavelength edges when nwave > 2
    # (charis edge-channel trim). For IRDIS DBI with only 2 channels, trimming
    # would leave an empty array and the guess would collapse to (0, 0).
    # The nanmedian legitimately encounters all-NaN spatial pixels wherever
    # detector dead regions overlap between the two per-half splits (~15% of
    # frame on IRDIS), which is not an error. Suppress the noisy RuntimeWarning
    # that would otherwise fire once per PSF-center call.
    cube = np.asarray(cube)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        if cube.shape[0] > 2:
            wave_median_image = np.nanmedian(cube[1:-1], axis=0)
        else:
            wave_median_image = np.nanmedian(cube, axis=0)

    ny, nx = cube.shape[-2], cube.shape[-1]

    # Shared footprint, eroded inward from the invalid region only.
    excluded = ~valid_fov_mask(cube, exclude_edge_pixels=exclude_edge_pixels)

    if coronagraph_center_xy is not None:
        mask_x, mask_y = coronagraph_center_xy
        y_grid, x_grid = np.ogrid[:ny, :nx]
        coronagraph_mask = ((x_grid - mask_x)**2 +
                           (y_grid - mask_y)**2) <= coronagraph_mask_radius**2
        excluded = np.logical_or(excluded, coronagraph_mask)

    if bad_pixel_mask is not None:
        bad_pixel_mask = np.asarray(bad_pixel_mask, dtype=bool)
        leading = tuple(range(bad_pixel_mask.ndim - 2))
        bpm_2d = (bad_pixel_mask.mean(axis=leading) > 0.5) if leading else bad_pixel_mask
        excluded = np.logical_or(excluded, bpm_2d)

    excluded = np.logical_or(excluded, ~np.isfinite(wave_median_image))

    if excluded.all():
        raise ValueError(
            "guess_position_psf: no valid pixels remain after field-of-view, "
            "coronagraph and bad-pixel masking"
        )

    if smooth_sigma_px:
        # Normalising by the smoothed footprint keeps excluded pixels from
        # pulling down the smoothed values next to them.
        values = ndimage.gaussian_filter(np.where(excluded, 0.0, wave_median_image), smooth_sigma_px)
        weights = ndimage.gaussian_filter((~excluded).astype(float), smooth_sigma_px)
        with np.errstate(invalid="ignore", divide="ignore"):
            wave_median_image = values / weights

    return np.where(excluded, -np.inf, wave_median_image)


def guess_positions_per_channel(cube, bad_pixel_mask=None, **kwargs):
    """One initial PSF guess per wavelength channel.

    ``guess_position_psf`` collapses the wavelength axis with a median before
    taking ``argmax``. On IFS that is harmless, the PSF sits at essentially the
    same place in every channel. On IRDIS it is wrong: the two channels are two
    detector halves whose stars are offset by 9 to 13 px (see
    :func:`cross_channel_offset_detector_frame`), and FLUX cubes are never
    cropped, so nothing re-registers them. The median then holds two
    half-amplitude blobs and ``argmax`` returns one of them, a guess that is
    wrong for at least one channel (#170).

    Parameters
    ----------
    cube : array_like
        Shape ``(nwave, ny, nx)``.
        PSF image cube.
    bad_pixel_mask : array_like of bool, optional
        True at bad pixels, shape ``(nwave, ny, nx)``. Each channel's guess
        sees only its own plane.
    **kwargs
        Passed on to :func:`guess_position_psf`.

    Returns
    -------
    list of tuple
        One ``(cy, cx)`` guess per channel, in channel order.
    """
    cube = np.asarray(cube)
    guesses = []
    for idx in range(cube.shape[0]):
        channel_mask = None if bad_pixel_mask is None else np.asarray(bad_pixel_mask)[idx]
        guesses.append(guess_position_psf(cube[idx:idx + 1], bad_pixel_mask=channel_mask, **kwargs))
    return guesses


def guess_positions_joint(cube, channel_offset_xy, bad_pixel_mask=None, smooth_sigma_px=None,
                          exclude_edge_pixels=25, coronagraph_center_xy=None, coronagraph_mask_radius=30):
    """One PSF guess per IRDIS channel, from the star seen in both channels at once.

    A hot pixel missing from the bad-pixel map can outshine the star in one
    channel and capture that channel's independent guess (#296). The star sits
    in both detector halves at a fixed offset, measured on the CENTER frames by
    :func:`cross_channel_offset_detector_frame`. Channel 1 is shifted onto
    channel 0 by that offset and the guess is the brightest pixel of the smaller
    of the two images. The star is bright in both and survives, while a hot pixel
    is bright in only one channel and is suppressed by the other.

    Parameters
    ----------
    cube : array_like
        Shape ``(2, ny, nx)``, the two IRDIS channels of one uncropped frame.
    channel_offset_xy : array_like
        ``(dx, dy)`` of the star in channel 1 relative to channel 0, in detector pixels.
    bad_pixel_mask : array_like of bool, optional
        True at bad pixels, shape ``(2, ny, nx)``.
    smooth_sigma_px, exclude_edge_pixels, coronagraph_center_xy, coronagraph_mask_radius
        As in :func:`guess_position_psf`.

    Returns
    -------
    guesses : list of tuple
        The joint ``(cy, cx)`` guess per channel.
    independent : list of tuple
        Each channel's own brightest pixel of the same search image, to compare against.
    """
    cube = np.asarray(cube)
    images = []
    for idx in range(2):
        channel_mask = None if bad_pixel_mask is None else np.asarray(bad_pixel_mask)[idx]
        images.append(_psf_search_image(cube[idx:idx + 1], exclude_edge_pixels, coronagraph_center_xy,
                                        coronagraph_mask_radius, channel_mask, smooth_sigma_px))
    independent = [tuple(int(v) for v in np.unravel_index(np.argmax(image), image.shape)) for image in images]

    dx, dy = (float(value) for value in channel_offset_xy)
    shift_y, shift_x = int(round(dy)), int(round(dx))
    ny, nx = cube.shape[-2:]
    channel_1_on_0 = np.full((ny, nx), -np.inf)
    channel_1_on_0[max(0, -shift_y):ny - max(0, shift_y), max(0, -shift_x):nx - max(0, shift_x)] = \
        images[1][max(0, shift_y):ny - max(0, -shift_y), max(0, shift_x):nx - max(0, -shift_x)]
    both = np.minimum(images[0], channel_1_on_0)
    if not np.isfinite(both).any():
        return independent, independent
    cy, cx = (int(v) for v in np.unravel_index(np.argmax(both), both.shape))
    guesses = [(cy, cx), (int(np.clip(cy + shift_y, 0, ny - 1)), int(np.clip(cx + shift_x, 0, nx - 1)))]
    return guesses, independent
