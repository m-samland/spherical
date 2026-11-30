---
stage: products
---

# Output products

After reading this page you can find every file a reduction writes and know which ones
to use for science. Axis order, units, centre and rotation of the files are on
[Conventions](../reference/conventions.md). The examples come from the 51 Eri sequence
of 2015-09-24.

## Where things go

A reduction writes raw data under `config.directories.raw_directory`, and reduction
products and TRAP results under `config.directories.reduction_directory`. `{target}` is the SIMBAD name with spaces replaced by `_`, for
example `*_51_Eri`.

::::{tab-set}
:sync-group: instrument

:::{tab-item} IFS
:sync: ifs

```text
raw_directory/IFS/
├── science/{target}/{filter}/{date}/
│   ├── CORO/  CENTER/  FLUX/        raw frames as downloaded from ESO
│   └── SPARTA/                      AO telemetry files and ambient-monitor replies
│                                    of observing_conditions, kept as a cache
└── calibration/{filter}/WAVECAL/    raw wavelength calibration frames

reduction_directory/IFS/
├── calibration/{filter}/{time}/     charis wavelength solution
├── observation/{target}/{filter}/{date}/
│   ├── reduction.log                human-readable log of the latest run
│   ├── reduction.jsonlog            the same as JSON lines, for reduction_status
│   ├── old_logs/                    logs of earlier runs, with a time stamp
│   ├── crash_report.txt             only if the reduction failed
│   └── optext/                      one folder per charis extraction method
│       ├── CORO/  CENTER/  FLUX/    one extracted cube per raw frame
│       ├── .extract_cubes.done      completion marker
│       └── converted/               the products, see below
└── trap/{target}/{filter}/{date}/   TRAP results, see below
```
:::

:::{tab-item} IRDIS
:sync: irdis

```text
raw_directory/IRDIS/
├── science/{target}/{filter}/{date}/
│   ├── CORO/  CENTER/  FLUX/        raw frames as downloaded from ESO
│   └── SPARTA/                      AO telemetry files and ambient-monitor replies
│                                    of observing_conditions, kept as a cache
└── calibration/{filter}/
    ├── FLAT/  BG_SCIENCE/           raw flats and background frames

reduction_directory/IRDIS/
├── calibration/{filter}/{date}/     master background, flat and bad-pixel map
├── observation/{target}/{filter}/{date}/
│   ├── reduction.log                human-readable log of the latest run
│   ├── reduction.jsonlog            the same as JSON lines, for reduction_status
│   ├── old_logs/                    logs of earlier runs, with a time stamp
│   ├── crash_report.txt             only if the reduction failed
│   └── converted/                   the products, see below
└── trap/{target}/{filter}/{date}/   TRAP results, see below
```
:::
::::

## The products folder

`converted/` holds the same files for both instruments, except where noted.
`{type}` is `coro`, `center` or `flux`.

```text
converted/
├── {type}_cube.fits                       data cube per frame type
├── {type}_ivar_cube.fits                  inverse variance of each cube
├── frames_info_{type}.csv                 one row per frame: times, PARANG, DEROT ANGLE, header values
├── frames_info_flux_selected.csv          the FLUX frames that enter the PSF and the flux scale
├── {type}_parallactic_angles.fits         IFS only: DEROT ANGLE per frame
├── wavelengths.fits                       channel wavelengths in nm
├── badpixel_map.fits                      IRDIS only: bad-pixel map per channel
├── image_centers.fits                     star position fitted in each CENTER frame
├── image_centers_fitted.fits              intermediate step of the clean-up
├── image_centers_fitted_robust.fits       star positions used by TRAP (see the note below)
├── center_plots/                          plots of the centre fits and their evolution
├── psf_cube_for_postprocessing.fits       stellar PSF from the FLUX frames, used by TRAP
├── psf_cube_for_postprocessing_unrepaired.fits  the PSF before repairing bad pixels, for checks
├── flux_amplitude_calibrated.fits         FLUX-frame photometry
├── flux_calibration_indices.csv           which FLUX block calibrates which science frames
├── spot_amplitude_variation.fits          stellar flux variation from the waffle spots
├── star_amplitude.fits                    star amplitude of every science frame and the PSF blocks, used by TRAP
├── flux_plots/                            plots of the flux calibration
├── conditions/                            adaptive optics (AO) telemetry from SPARTA and the ESO ambient
│                                          monitors per frame, see "The observing conditions" below
├── additional_outputs/                    intermediate measurements: spot and PSF stamps,
│                                          fitted amplitudes, ND attenuation, signal-to-noise,
│                                          flux_frame_vetting.csv, the vetting of every FLUX frame,
│                                          star_amplitude_blocks.csv, the table of the FLUX blocks,
│                                          and centre_diagnostics.fits, which waffle spots set the
│                                          star position in each frame, and why
├── coro_cube_aligned.fits                 only with align_frames: the science cube with the star
│                                          on the central pixel (center_cube_aligned.fits for
│                                          continuous waffle), no inverse variance
└── .align_frames.done                     only with align_frames: completion marker
```

`image_centers_fitted_robust.fits` has one entry per science frame for IRDIS and for
continuous-waffle IFS sequences. For other IFS sequences it has one entry per
CENTER frame, (39, 4, 2) for 51 Eri. TRAP averages them over the sequence and uses
that position, per wavelength, for every science frame
(`science_frames.normalize_centers_to_frames`).

Each position in `image_centers.fits` is where the two diagonals of the four
{term}`Waffle spots` cross. A spot that does not sit where the waffle pattern puts
it, for example because a bright companion next to it captured its fit, is left
out, and the position comes from the other three spots and the pattern measured
in the frames where all four agree. With two such spots the position of that frame
is NaN, and the later steps fill or skip it.
`additional_outputs/centre_diagnostics.fits` records these decisions in two tables.
`SPOTS` has a row for every channel, frame and spot with the fitted position, its
radial and tangential distance from the waffle pattern, a status (`ok`,
`fit_failed` or `capture`) and whether the spot was used. `FRAMES` has a row for
every channel and frame with the position and how it was obtained: `four` spots,
`three` spots, `three_square` (three spots and an ideal square pattern, when no
frame of the sequence had four good spots), `unchecked` (no frame of any channel matched the
pattern, so the plain crossing point was kept) or `failed`. For frames with four
spots it also gives the difference between the midpoints of the two diagonals in
pixels (`D_X`, `D_Y`), a measure of how well the spots agree.

For 51 Eri the IFS `coro_cube.fits` has shape (39, 256, 262, 262) and the IRDIS
`DB_K12` one (2, 256, 1024, 1024). The IFS `psf_cube_for_postprocessing.fits` has
shape (39, 2, 57, 57), one PSF per wavelength and FLUX block. Turning on
`bundle_hexagons` or `bundle_residuals` adds `{type}_hexagons_cube.fits` or
`{type}_residuals_cube.fits` for IFS.

The FLUX frame vetting removes FLUX frames that do not show the star and masks
single channels that fail.
`frames_info_flux_selected.csv` lists the frames it keeps, and every FLUX product
written after it has one entry per kept frame.
A masked channel is NaN for that frame in `flux_amplitude_calibrated.fits`.
A FLUX block or a whole channel without a good frame is NaN in
`psf_cube_for_postprocessing.fits`, so average the blocks with a NaN-aware mean.
`additional_outputs/flux_frame_vetting.csv` has a row for every FLUX frame and
channel with the measured quantities, the failed tests and the decision.
Its `frame` column counts the frames before the vetting, and `origfile` with
`DIT INDEX` identifies the raw frame.

### The star amplitude

The step `calibrate_star_amplitude` writes `star_amplitude.fits`, which tells TRAP how bright the star is in every science frame, relative to the mean PSF of the FLUX blocks it builds the PSF from.
A stable sequence gets amplitude 1, and a variable one follows the wavefront-sensor flux, anchored to the FLUX frames.
[Star amplitude](star-amplitude.md) explains the method, the fallbacks and what TRAP does with the file.

| Part of `star_amplitude.fits` | Holds |
|---|---|
| primary image | The amplitude, shape (wavelength, science frame), on the frame axis of `frames_info_coro.csv`, or of `frames_info_center.csv` for a {term}`Continuous waffle` sequence. NaN marks a bad frame in TRAP. |
| `BLOCKS` | A mask on the block axis of `psf_cube_for_postprocessing.fits`, 1 for the FLUX blocks that enter the PSF. Empty when there is no vetting table, and TRAP then uses every block. |
| `CHANNELS` | A table with the per-channel anchor, `scale` and `level`, and, in the spot mode, `spot_level_scatter`. NaN after a fallback, except `star_amplitude_mostly_filled`. |

The header records `MODE` (`constant`, `wfs` or `spots`), `REASON` (`stable`, `variable` or the fallback status), `LEVOFF` and `DROPDEP` (the level offset and the deepest drop that decide stable or variable), `DISAGREE` (how much the usable FLUX blocks disagree, median over channels) and `SCALEUNC` (half of it).
It also gives `NFLOOR` (frames below the WFS floor), `NFILLED` and `MAXGAP_S` (science frames without a WFS sample, and the longest gap in seconds), `FILLNMIN` (the fewest SPARTA readings behind an edge value of a filled gap), `SEGMENT` (the SPARTA segment that holds most science frames), `NWFSCFG` (the number of WFS configurations among the FLUX and science frames, undefined without `conditions/sparta_config.csv`), `WFSSTEP` (the ratio of the WFS flux after a change of WFS configuration to that before it, the one farthest from 1, undefined without a change), `WFSFLOOR` and `WAFMODE`.
`additional_outputs/star_amplitude_blocks.csv` has a row for every channel and FLUX block with the median flux, the median WFS flux (NaN in a WFS configuration without science frames), their ratio, whether the block is usable, whether it was excluded by hand with `star_amplitude_exclude_blocks`, and its position `psf_block` on the PSF cube axis (-1 for a block without a PSF).

### The observing conditions

The step `observing_conditions` writes `conditions/` for every observation, from the
{term}`SPARTA` telemetry and the ESO ambient monitors. See
[Star amplitude](star-amplitude.md#observing-conditions-per-frame) for what it queries.

| File in `conditions/` | Holds |
|---|---|
| `coverage.json` | What each source returned (`found`, `empty` or `failed`), the SPARTA files read, files listed but missing, time ranges without SPARTA samples (`gaps`) and, per quantity, the fraction of science frames with a directly measured value. Written only when no source failed, so it also marks the step as done. |
| `coverage_incomplete.json` | The same summary when a source failed. The next run of the reduction tries the step again. |
| `matched_{type}.csv` | One row per frame of `frames_info_{type}.csv`. Per quantity the mean over the frame (`visloop_flux_subap`, the WFS flux, `irloop_Flux_avg`, `dtts_dtts_flux` and `dtts_dtts_peak`, `atm_strehl_clean`, `atm_seeing`, `atm_tau0`), its scatter (`_std`), the number of samples and a flag `direct`, `interpolated` or `gap`, and the SPARTA `segment`. |
| `sparta_atm.csv`, `sparta_visloop.csv`, `sparta_irloop.csv`, `sparta_dtts.csv` | The SPARTA samples of the night with their start and end time and segment. They hold the atmospheric estimates, the visible-loop and infrared-loop flux, and the photometry of the differential tip-tilt sensor (DTTS) images. |
| `sparta_config.csv` | One row per SPARTA file with its WFS mode, spatial filter, WFS filter, ND filter, OB ID, waffle amplitude and segment. `calibrate_star_amplitude` selects its WFS samples by these columns. |
| `conditions.png` | The frames and all conditions on one time axis, see the example on [Star amplitude](star-amplitude.md#observing-conditions-per-frame). |

## The TRAP folder

TRAP names its files after the run settings. `ncomp038_frac0.15` means 38 principal
components from `temporal_components_fraction=0.15`, and `temporal` names the model.
One run writes these files.

```text
trap/{target}/{filter}/{date}/
├── detection_lam{NN}_{run}.fits           detection map of channel NN, shape (3, ny, nx)
├── detection_{run}.fits                   all channels, shape (channels, 3, ny, nx)
├── norm_detection_{run}.fits              signal-to-noise normalised per separation
├── uncertainty_image_{run}.fits           contrast uncertainty
├── median_uncertainty_image_{run}.fits    its median at each separation
├── contrast_table_{run}.csv  (.obj)       detection limits per channel and separation
├── reduction_config.obj, instrument.obj   TRAP's settings for this run (Python pickles)
├── template_matching/                     results combined with spectral templates, latest run
├── forced_spectra_{run}.csv               contrast spectra at the known positions (optional step)
├── trap_reduction.log, .jsonlog           TRAP log of the latest run
├── trap_crash_report.txt                  only if TRAP failed
├── .run_trap_detection.done               completion marker, holds the run it was written for
└── .run_trap_forced_extraction.done       completion marker, holds the run and the positions
```

The three planes of a {term}`Detection map` are the measured {term}`Contrast`, its
uncertainty, and the signal-to-noise, which is the first divided by the second
(`trap/reduction_wrapper.py`, `fill_detection_image`). For 51 Eri the IFS maps are
195 × 195 pixels for 37 channels, since the IFS preset leaves out the first and last
channel, and the IRDIS maps 163 × 163 for 2 channels.

The contrast tables have one row per channel and separation, with the columns
`wavelength_index`, `sep (pix)`, `sep (mas)`, the minimum contrast and the percentiles
`contrast_0.15` to `contrast_99.85`, and `snr_normalization`.

`template_matching/` holds, for each template (`flat`, `L-type`, `T-type`), the
contrast table, uncertainty maps and normalised detection map, and these candidate
tables. Its file names do not carry the run, so it holds the detection of the latest
run only, the one named in `.run_trap_detection.done`. Only the first entry of
`temporal_components_fraction` gets a detection.

`companion_table_{template}.csv`, `validated_companion_table_{template}.csv`
: Position and fit of each candidate, before and after validation.

`validated_companion_table_short_{template}.csv`
: One row per detected companion and channel, with `separation`, `position_angle`,
  `wavelength`, `contrast` and `uncertainty`. This is the spectrum and astrometry of a
  companion.

`overall_companion_detections.csv`, `overall_validated_companion_detections.csv`
: The candidates combined over the templates, with the template that fits best. The
  `_spectra` variants add one row per channel.

`per_channel_astrometry.csv`
: The fitted position of each detection in every channel.

The plots `contrast_plot_*.png` (and PDF) and `companion_spectra_*.pdf` show the same
results. IRDIS broadband observations (`BB_Y`, `BB_J`, `BB_H`, `BB_Ks`) carry the
same filter in both channels, so only the `flat` template is fitted for them. Narrow-band
and polarimetric observations skip template matching (`irdis_filters.py`).

```{common-mistake}
TRAP's tables give `wavelength` in µm (2.11 for the first `DB_K12` channel), while
spherical's `wavelengths.fits` is in nm (2110). `separation` and the relative
positions `x_relative` and `y_relative` are in pixels, and `position_angle` is in
degrees east of north.
```

## Files for science

| You want | Read |
|---|---|
| The spectrum or photometry and position of a companion | `template_matching/validated_companion_table_short_{template}.csv` |
| Detection limits | `contrast_table_{run}.csv`, or the one in `template_matching/` |
| A map to look for companions | `norm_detection_{run}.fits` |
| Data for your own post-processing | `coro_cube.fits`, `frames_info_coro.csv`, `image_centers_fitted_robust.fits` and `psf_cube_for_postprocessing.fits`, or `coro_cube_aligned.fits` |

For your own post-processing, read [Conventions](../reference/conventions.md) first.
The angle file `*_parallactic_angles.fits` holds `DEROT ANGLE`, not the parallactic
angle.

## Removing intermediate files

A finished reduction no longer needs its raw frames, calibrations and single-frame
cubes, and once TRAP has run you may not need the bundled cubes either. They are most
of a reduction's footprint, for 51 Eri 5.9 GB of IFS and 6.0 GB of IRDIS cubes.
`cleanup_pipeline_products` removes the stages you name, for IFS and IRDIS.

```python
from spherical.pipeline.cleanup import cleanup_pipeline_products

cleanup_pipeline_products(observations, config, stages={"extracted", "calibration"}, dry_run=True)
```

`raw`
: The observation's raw frames, found by their archive identifier. The frames of
  other observations stay, even in a shared calibration folder.

`calibration`
: The charis wavelength calibration (IFS) or the master calibrations (IRDIS).

`extracted`
: The extracted cubes of single frames (IFS only).

`cubes`
: The bundled cubes in `converted/`, including the aligned cube. Removed only after the
  TRAP detection finished.

Nothing is removed before the bundled cubes exist. The default `dry_run=True` only
prints what would be removed. To clean every observation as soon as it is finished,
set `config.steps.cleanup`, for example to `{"extracted", "calibration"}`. The
reduction removes the first three stages at its end, and `run_trap_on_observations`
removes `cubes` after the detection.

Both clean each observation before the next one starts. Since `execute_targets`
reduces the whole list before `run_trap_on_observations` starts, the bundled cubes of
every observation are on disk at the same time. To keep only one observation's cubes
at a time, call both for one observation after the other.

```python
for observation in observations:
    execute_targets([observation], config=config)
    run_trap_on_observations([observation], trap_config=trap_config,
                             reduction_config=config,
                             species_database_directory=species_database_directory)
```

A resumed run does not bring removed files back. Force a step to get them again.
Forcing a step up to the bundling rebuilds the raw frames, calibration and extracted
cubes it needs. After the cubes were removed, a run without `force` skips the
observation, and a forced run with the bundling step enabled rebuilds the cubes first
([Re-run part of a reduction](../how-to/rerun.md)). This includes a new
`temporal_components_fraction`, which TRAP otherwise picks up by itself.

Some files are shared. A wavelength calibration frame or an IRDIS flat can belong to
several observations, a charis calibration serves every observation with the same
wavelength calibration frame, and an IRDIS calibration folder every target observed in
the same band and night. Cleaning one observation removes them anyway, and an
unfinished observation that needs them downloads or builds them again.

Next: [Coming from another pipeline or instrument](other-pipelines.md)
