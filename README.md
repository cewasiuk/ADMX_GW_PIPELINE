# ADMX Run 1b — High-Frequency GW Pipeline (scaling build)

This folder takes the single-day `ADMX_GW_Pipeline.ipynb` notebook and wraps it
in the machinery needed to run **all of Run 1b (Jan–Oct 2018) on one machine**
— realistically a single Apple-silicon (M1) laptop.

**Nothing about the physics or the methodology of any stage was changed.** The
five stage modules are the originals, byte-for-byte:

```
binned4.py                FFT + receiver-flatten            -> *_binned.h5
hr_raw_prep.py            σ-cut + per-scan PSD + packaging   -> *_prepared.h5
psd_computation.py        cross-scan median PSD (per nibble) -> *_psd.h5
create_waveform_template  superradiant voltage template     (in memory)
matched_filter_core.py    complex SNR, candidates, strain    (per scan)
```

The only edited stage file is `config_file_handling.py`, and only to let it load
parameters for a whole nibble instead of a single day (details below). The new
code lives entirely in `orchestration/` and *calls* the originals.

---

## What the scaling layer adds

| Concern at month scale | How it's handled |
|---|---|
| A nibble spans weeks, but `param_date` loaded one day → ~95% of scans silently dropped | `load_parameter_df(nibble, param_date=None)` auto-discovers every `record_YYYY_MM_DD.txt` in the nibble window and concatenates them |
| Runs crash; you can't restart from scratch | SQLite **ledger** (`orchestration/ledger.py`): one row per scan, monotonic stage ladder `none→binned→prepared→mf→done`. Re-running the same command resumes |
| Tens of thousands of huge `*_binned.h5` won't fit on a laptop | **Streaming**: each file goes `binned → prepared → delete binned`. Only prepared scans persist (`--keep-binned` to opt out) |
| One machine, many scans | **Worker pool** sized from *free RAM* (not core count), with BLAS/FFT pinned to 1 thread per worker so N workers don't fight over the 4 performance cores |
| One bad `.dat` shouldn't kill a 12-hour run | Per-scan fault isolation; errors are logged to the ledger and the run continues |
| Reproducibility | Every output stamped with git hash, a sha256 of the run-definition YAML, and package versions (`orchestration/provenance.py`) |
| The notebook had no way to combine nibbles | `orchestration/combine.py` folds the `active_nibbles` into one Run-1b `h0(f)` limit, correctly combining overlapping frequency coverage |

The existing **batch cuts are reused, not reinvented**: timestamp/frequency cuts
via `RunConfig.is_scan_cut`, and the σ-excess cut inside `process_binned_h5`
(which sets `cut_reason`, honored downstream by `load_prepared_scan`). Cut scans
are flagged in the ledger and excluded from PSD/MF automatically.

---

## Install & run

```bash
pip install -r requirements.txt          # pycbc only needed for compute stages

# 0. sanity-check the machinery (no pycbc / no data needed)
python selftest.py

# 1. see what a run would touch (fast, read-only)
python run_pipeline_scale.py plan \
    --hr-root  /pnfs/admx/persistent/digitizer_timeseries \
    --param-dir /path/to/record_files

# 2. full run over active_nibbles, auto-tuned for this laptop
python run_pipeline_scale.py run \
    --hr-root  /pnfs/admx/persistent/digitizer_timeseries \
    --param-dir /path/to/record_files

# resume after a crash → identical command
python run_pipeline_scale.py run --hr-root ... --param-dir ...

# watch progress from another terminal (read-only, safe)
python run_pipeline_scale.py status

# re-fold per-nibble results into the Run-1b limit
python run_pipeline_scale.py combine
```

### Useful knobs

- `--nibbles nibble5 nibble6` — run a subset.
- `--seg-len 8` — coarser frequency bins → far smaller files and more parallel
  workers. At `seg_len=1` (native ~10 mHz) each scan is ~10⁷ samples; the
  superradiant matched filter integrates over the cavity linewidth (~18 kHz), so
  a resolution study (`seg_len` 1 vs 8 vs 64, compare recovered injection SNR and
  `h0`) usually lets you go coarser at no sensitivity cost — often a 10–60×
  win in disk and time.
- `--workers N` / `--mem-budget-gb G` — override the auto resource picker.
- `--keep-binned` — keep intermediates (debugging; needs lots of disk).
- `--overwrite` — force re-processing.

### Record file formats and `--hfet-noise-table`

Two on-disk record formats are supported, auto-detected by column count:

- **Full (12 columns)** — the original format, includes `Thfet` and
  `Attenuation` directly. Used as-is; no extra flag needed.
- **Reduced (9 columns)** — the current Fermilab
  `/exp/admx/data/Records/record_YYYY_MM_DD.txt` files. These omit `Thfet`
  and `Attenuation` because the original ADMX record-generation script
  (`writeMetaData`) derived them per scan via frequency interpolation against
  `run1b_combined_hfet_noise.yml`, rather than measuring them directly:
  ```
  hfet_noise      = np.interp(f0, freq_steps, hfet_noise_array)
  cavity_jpa_loss = np.interp(f0, freq_steps, cavity_jpa_loss_array)
  ```
  For this format, pass `--hfet-noise-table /path/to/run1b_combined_hfet_noise.yml`
  (a copy ships in this package). The parser reproduces that exact
  interpolation per scan using each scan's own `Cavity_Resonant_Frequency`,
  so `Thfet`/`Attenuation` come out numerically identical to what a
  12-column record for the same day contains — verified against a real
  2018-05-19 record to 9 decimal places (`selftest.py` includes this
  check). **Without this flag, reduced-format records raise a `ValueError`
  rather than silently computing invalid T_sys** — there's no safe default
  here, since T_sys feeds directly into the strain limit.

  Note the noise table covers 680–820 MHz; nibble1a dips slightly below
  it (starts at 675 MHz) and gets the 680 MHz edge value for those few
  scans (`np.interp`'s clamping behaviour — the same the original generator
  script had).

---

## M1 sizing, concretely

`PipelineConfig.resolved_workers()` picks `min(cores≤6, RAM_budget / per_worker)`
where `per_worker` ≈ 1.5 GB at `seg_len=1`, dropping to ~0.3 GB by `seg_len≥512`.
So an 8 GB M1 runs ~2 native-resolution workers or ~6 coarse ones; a 16 GB M1
runs ~4 / ~6. Each worker sets `VECLIB_MAXIMUM_THREADS=1` (Apple Accelerate) etc.
so the pool doesn't oversubscribe the performance cores. Memory, not cores, is
the binding constraint — the defaults are chosen accordingly.

---

## Outputs

By default the pipeline runs **disk-free**: prepared files are built in
node-local scratch, matched-filtered, and deleted immediately, so nothing
prepared ever accumulates. Only the small PSD and results persist:

```
pipeline_out/                          # --work-root (durable)
├── ledger.sqlite                      # resumable per-scan status + metrics
├── psd/<nibble>_psd.h5                # stacked noise PSD (from a subset)
└── results/
    ├── <nibble>_mf_results.h5         # per-nibble SNR / h0 / candidates
    ├── run1b_combined_limit.csv/.h5   # the Run-1b h0(f) exclusion curve
    └── run1b_candidates.csv           # scans above threshold, held out

<scratch>/<nibble>/…                   # --scratch-dir (node-local, EPHEMERAL)
                                       #   only in-flight binned/prepared;
                                       #   purged as it goes and at nibble end
```

Durable footprint for all of Run 1b is ~hundreds of MB (results + PSDs +
ledger) instead of the ~0.2–2 TB of prepared files the naive approach keeps.

**Knobs governing this:**
- `--psd-sample M` (default 300): each nibble PSD is stacked from M scans
  spread across its window, held only transiently. `--psd-sample 0` uses every
  scan (only advisable with `--keep-prepared`). It's the same single stacked
  PSD the original code made, just estimated from fewer realizations — validate
  once (M=300 vs all on one nibble) before trusting wholesale.
- `--keep-prepared`: revert to persisting every `*_prepared.h5` under
  `--work-root` (legacy), e.g. for debugging.
- `--scratch-dir`: node-local temp for the ephemeral files (default: system
  temp). Keep it on local disk, **not** `/pnfs`.

Per scan the MF stage stores `snr_per_h0sq` and `ts_utc` in the results (and the
ledger), so the combination is exact and — via `combine.sidereal_grouping` —
ready to extend to a directional (α,δ) limit.

---

## Notes on faithfulness

- The matched-filter stage (`orchestration/stages.run_matched_filter_nibble`) is
  a direct port of the notebook's Section-2 superradiant loop (same estimators,
  same Berlin/paper `h0`), made two-pass so the false-alarm threshold and `h0`
  are computed from the nibble-wide statistics consistently. (The notebook
  reused a single-scan threshold variable; the intent was always the corrected
  nibble threshold, which is what's applied here.)
- `config_file_handling.py` keeps the original single-day
  `load_parameter_df(nibble, "2018_05_19")` behavior intact; passing
  `param_date=None` is what enables multi-day loading. The record parser was
  also hardened against the trailing tab in the record files (12 named columns,
  13 physical fields), which otherwise shifts every column under recent pandas.
