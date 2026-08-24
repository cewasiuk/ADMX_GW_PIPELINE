from __future__ import annotations

import gc
import os
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Scans per batch: run_prepare_mf_streaming processes tasks in batches of
# this size, each batch getting its own short-lived process pool that is
# cleanly torn down before the next batch starts. This resets worker memory
# between batches (preventing the seg_len=1 heap-fragmentation throughput
# decay) WITHOUT using ProcessPoolExecutor(max_tasks_per_child=...), which
# forks a replacement worker in-place and deadlocks on fork-unsafe
# pyfftw/pycbc state (observed: all workers vanish at the first recycle
# boundary, ~200 tasks/worker, no traceback, no OOM). See
# run_prepare_mf_streaming and SERVER_SETUP_AND_RUN.txt sec. 8.
RECYCLE_WORKER_EVERY = 200



def _scan_duration_s(path) -> "float | None":

    import json
    import struct
    try:
        with open(path, "rb") as fh:
            header_size = struct.unpack("q", fh.read(8))[0]
            fh.read(header_size)
            h1_size = struct.unpack("q", fh.read(8))[0]
            h1 = json.loads(fh.read(h1_size))
            delta_t = float(h1["x_spacing"]) * 1e-6      # us -> s
            npts = struct.unpack("Q", fh.read(8))[0]
        return npts * delta_t
    except Exception:
        return None

log = logging.getLogger("orchestration.stages")

_SEG_LEN_AUTO = ("auto", "sqrt", "sqrtn", "")


def peek_npts(dat_path: str | Path) -> int:

    import struct
    with open(dat_path, "rb") as fh:
        header_size = struct.unpack("q", fh.read(8))[0]
        fh.seek(header_size, 1)
        h1_size = struct.unpack("q", fh.read(8))[0]
        fh.seek(h1_size, 1)
        npts = struct.unpack("Q", fh.read(8))[0]
    return int(npts)


def auto_seg_len(npts: int) -> int:

    import math
    if npts < 4:
        return 2
    target = math.sqrt(npts)
    lo = 2 ** int(math.floor(math.log2(target)))
    hi = lo * 2
    best = lo if (target - lo) < (hi - target) else hi
    return max(2, int(best))


def resolve_seg_len(seg_len, dat_files: list, sample: int = 5) -> int:

    if isinstance(seg_len, int) and seg_len > 0:
        return seg_len
    if isinstance(seg_len, str) and seg_len.lower() not in _SEG_LEN_AUTO:
        raise ValueError(
            f"seg_len must be a positive int or one of {_SEG_LEN_AUTO}, "
            f"got {seg_len!r}")
    if not dat_files:
        raise ValueError("cannot auto-resolve seg_len with no data files")

    picks = dat_files[:: max(1, len(dat_files) // max(1, sample))][:sample]
    counts = []
    for p in picks:
        try:
            counts.append(peek_npts(p))
        except Exception as exc:
            log.warning("seg_len auto: could not read header of %s (%s)", p, exc)
    if not counts:
        raise RuntimeError(
            "seg_len auto: could not read the sample count from any raw file")

    npts = int(np.median(counts))
    sl = auto_seg_len(npts)
    log.info("seg_len auto: npts~%d (median of %d files) -> seg_len=%d "
             "(%d bins, %d segments averaged)",
             npts, len(counts), sl, sl // 2 + 1, npts // sl)
    return sl

# Physical constants (identical to notebook Section 2 / Berlin et al.)
MU0 = 4.0 * np.pi * 1e-7
C_LIGHT = 299_792_458.0
kB = 1.38e-23
C_GW_AVG = 0.10          # representative sky-averaged TM010 cross-pol coupling
G_ANT = 1.0              # critical coupling


# ===========================================================================
# Stage A+B : streaming binned -> prepared (one worker call per .dat file)
# ===========================================================================
def _worker_init(env: dict) -> None:
    """Pool initializer: pin BLAS/FFT threads BEFORE heavy libs load (spawn)."""
    for k, v in env.items():
        os.environ[k] = v


def _raw_data_fingerprint(dat_path: Path) -> tuple:
    """(size, mtime) of a raw .dat file -- used to assert it is never modified."""
    st = dat_path.stat()
    return (st.st_size, st.st_mtime_ns)


def _assert_raw_data_untouched(dat_path: Path, before: tuple, tag: str) -> None:

    after = _raw_data_fingerprint(dat_path)
    if after != before:
        raise RuntimeError(
            f"RAW DATA INTEGRITY VIOLATION for {tag}: {dat_path} changed "
            f"during processing (size/mtime {before} -> {after}). This "
            "should be impossible -- the pipeline only ever opens raw .dat "
            "files read-only. Stopping immediately; do not trust this run's "
            "outputs and investigate before re-running."
        )


def binned_prepared_one(task: dict) -> dict:

    tag = task["tag"]
    dat_path = Path(task["dat_path"])
    binned_dir = Path(task["binned_dir"])
    prepared_dir = Path(task["prepared_dir"])
    binned_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    prepared_path = prepared_dir / f"{dat_path.stem}_prepared.h5"
    binned_path = binned_dir / f"{dat_path.stem}_binned.h5"

    status = {"tag": tag, "ok": False, "stage": "none",
              "cut_reason": "", "f0_hz": None, "error": ""}

    # Resume: if prepared already exists and not overwriting, we're done.
    if prepared_path.exists() and not task["overwrite"]:
        status.update(ok=True, stage="prepared")
        return status

    raw_fingerprint = _raw_data_fingerprint(dat_path)
    try:
        # length cut BEFORE the expensive read+FFT: same file the next line
        # opens anyway, so this costs one small header read, not an extra
        # pass. Cuts non-~100s acquisitions (e.g. short diagnostic scans)
        # that would otherwise land on an incompatible frequency grid.
        exp_s = task.get("expected_scan_seconds")
        if exp_s is not None:
            dur = _scan_duration_s(dat_path)
            tol_s = task.get("scan_seconds_tol", 10.0)
            if dur is None:
                status["error"] = "could not read header for length check"
                return status
            if abs(dur - exp_s) > tol_s:
                status["cut_reason"] = f"scan-length {dur:.1f}s != {exp_s:.0f}s"
                status.update(ok=True, stage="prepared")
                return status

        # deferred: only imported once a scan has passed the length cut, so
        # length-cut scans never pull in pycbc/binned4 at all.
        from binned4 import process_scan
        from hr_raw_prep import process_binned_h5, save_prepared_scan
        from admx_db_datatypes import ScanParameters

        # one-row param frame so process_scan's internal lookup is unchanged
        param_df = pd.DataFrame([task["param_row"]])

        result = process_scan(
            path=dat_path,
            param_df=param_df,
            b_field_tesla=task["b_field"],
            seg_len=task["seg_len"],
            crop_seconds=task["crop_seconds"],
            window=task["window"],
            output_dir=binned_dir,
            overwrite=True,
        )
        if result is None:
            status["error"] = "process_scan returned None (param/read failure)"
            return status

        sp = ScanParameters.from_dataframe_row(task["param_row"], task["b_field"])
        status["f0_hz"] = float(sp.f0_hz)

        prep = process_binned_h5(
            binned_h5_path=binned_path,
            scan_params=sp,
            max_stdev_ratio=task["max_stdev_ratio"],
            psd_seg_len_factor=task["psd_seg_len_factor"],
        )
        if prep is None:
            status["error"] = "process_binned_h5 returned None"
            return status

        # save prepared (cut scans are still saved, flagged — original behavior)
        save_prepared_scan(prep, prepared_path)
        status["cut_reason"] = prep.get("cut_reason", "") or ""
        status.update(ok=True, stage="prepared")
        _assert_raw_data_untouched(dat_path, raw_fingerprint, tag)

    except Exception as exc:  # fault isolation: one bad file never kills the run
        status["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if not task["keep_binned"] and binned_path.exists():
            try:
                binned_path.unlink()
            except OSError:
                pass
        gc.collect()

    return status


def run_binned_prepared(tasks: list[dict], n_workers: int, env: dict,
                        recycle_every: int = RECYCLE_WORKER_EVERY):

    if n_workers <= 1:
        for t in tasks:
            _worker_init(env)
            yield binned_prepared_one(t)
        return

    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_worker_init,
                             initargs=(env,)) as ex:
        for status in ex.map(binned_prepared_one, tasks, chunksize=1):
            yield status


# ===========================================================================
# Stage C : cross-scan PSD stacking (unchanged call into psd_computation)
# ===========================================================================
def run_psd(run_definition: str, nibble: str, prepared_dir: str,
            psd_out_h5: str, stack_method: str,
            f_low_hz: float, f_high_hz: Optional[float]):
    """Stack the per-nibble noise PSD from all (non-cut) prepared scans."""
    from psd_computation import run_psd_computation
    Path(psd_out_h5).unlink(missing_ok=True)
    psd_fd, f_bb, f_abs = run_psd_computation(
        run_definition_path=run_definition,
        nibble_name=nibble,
        prepared_dir=str(prepared_dir),
        output_path=str(psd_out_h5),
        stack_method=stack_method,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        validate=True,
        plot=False,
    )
    return psd_fd


# ===========================================================================
# Stage D+E : superradiant matched filter over a nibble
# Faithful port of notebook Section 2, cell 40 — same estimators, same h0.
# Made two-pass so the FA threshold and h0 are internally consistent (the
# notebook reused a stale single-scan threshold; the intent was always the
# corrected, nibble-wide threshold applied here).
# ===========================================================================

# module globals populated by the MF worker initializer
_MF = {"psd_fd": None, "prepared_dir": None, "f_low": None, "f_high": None}

# Fixed |SNR| histogram bin edges, shared by every scan so per-scan counts can
# be summed into one per-nibble histogram. 240 bins of width 0.05 over [0, 12]
# sigma: fine enough to overlay against the theoretical Rayleigh/Gumbel curve,
# tiny enough (~2 KB/scan) to keep instead of the multi-GB raw SNR series.
SNR_HIST_EDGES = np.linspace(0.0, 12.0, 241)
SNR_HIST_NBINS = len(SNR_HIST_EDGES) - 1


def _mf_worker_init(env: dict, psd_h5: str, prepared_dir: str,
                    f_low: float, f_high):
    for k, v in env.items():
        os.environ[k] = v
    from psd_computation import load_psd_h5
    psd_fd, _f_bb, _f_abs, _meta = load_psd_h5(psd_h5)
    _MF["psd_fd"] = psd_fd
    _MF["df_psd"] = float(psd_fd.delta_f)
    _MF["prepared_dir"] = prepared_dir
    _MF["f_low"] = f_low
    _MF["f_high"] = f_high


def _mf_core(scan: dict, tag: str) -> dict:

    from pycbc.types import FrequencySeries
    from pycbc.filter import matched_filter as pycbc_mf
    from create_waveform_template import build_superradiant_template

    out = {"tag": tag, "ok": False, "cut": False, "error": "",
           "peak_snr": None, "rayleigh_sigma": None, "f0_hz": None,
           "snr_per_h0sq": None, "n_samp": None, "ts_utc": None,
           # extended per-scan metrics for paper analysis:
           "template_sigma": None, "t_peak_sec": None, "q_factor": None,
           "coupling": None, "tsys_kelvin": None, "integration_s": None,
           "snr_hist": None}
    try:
        sp = scan["scan_params"]
        f_bb = scan["f_baseband"]
        df_j = float(scan["delta_f_hz"])
        data_fd = FrequencySeries(scan["V_flat"].astype(np.complex128), delta_f=df_j)

        tmpl = build_superradiant_template(
            scan_params=sp, f_baseband_hz=f_bb,
            delta_f_hz=_MF["df_psd"], f_signal_offset_hz=0.0,
        )
        if tmpl is None:
            out["error"] = "template build failed"
            return out

        snr_ts = pycbc_mf(
            tmpl["pycbc_template_normed"], data_fd, psd=_MF["psd_fd"],
            low_frequency_cutoff=_MF["f_low"], high_frequency_cutoff=_MF["f_high"],
        )
        snr_arr = np.abs(snr_ts.numpy())
        i_peak = int(np.argmax(snr_arr))
        out["peak_snr"] = float(snr_arr[i_peak])
        out["rayleigh_sigma"] = float(np.sqrt(np.mean(snr_arr**2) / 2.0))
        out["n_samp"] = int(len(snr_arr))
        out["t_peak_sec"] = float(i_peak * float(snr_ts.delta_t))
        out["f0_hz"] = float(sp.f0_hz)

        # coarse |SNR| histogram (summed into a per-nibble total by the driver)
        out["snr_hist"] = np.histogram(snr_arr, bins=SNR_HIST_EDGES)[0].astype(np.int64)

        # template optimal-SNR normalisation (detector reach, noise-independent)
        try:
            from pycbc.filter import sigma as _pycbc_sigma
            out["template_sigma"] = float(_pycbc_sigma(
                tmpl["pycbc_template_normed"], psd=_MF["psd_fd"],
                low_frequency_cutoff=_MF["f_low"],
                high_frequency_cutoff=_MF["f_high"]))
        except Exception:
            out["template_sigma"] = None  # non-fatal; leave unset

        # per-scan physical parameters that shape sensitivity across the band
        out["q_factor"] = float(sp.quality_factor)
        try:
            out["coupling"] = float(sp.coupling)
        except Exception:
            out["coupling"] = None
        out["tsys_kelvin"] = float(sp.tsys_kelvin)
        out["integration_s"] = float(sp.integration_time_s)

        omega = 2.0 * np.pi * sp.f0_hz
        delta_nu = sp.f0_hz / sp.quality_factor
        P_per_h0sq = ((G_ANT / (1 + G_ANT)) * (omega / (2 * MU0))
                      * sp.b_field_tesla**2 * sp.quality_factor
                      * C_GW_AVG * sp.volume_m3)
        P_noise = kB * sp.tsys_kelvin * delta_nu
        out["snr_per_h0sq"] = float((P_per_h0sq / P_noise) * sp.integration_time_s)
        out["ok"] = True

        del snr_ts, snr_arr, data_fd
        gc.collect()
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def mf_one(tag: str) -> dict:

    from hr_raw_prep import load_prepared_scan
    prep_path = Path(_MF["prepared_dir"]) / f"{tag}_prepared.h5"
    scan = load_prepared_scan(prep_path)
    if scan is None:                       # cut scans return None
        return {"tag": tag, "ok": False, "cut": True, "error": "",
                "peak_snr": None, "rayleigh_sigma": None, "f0_hz": None,
                "snr_per_h0sq": None, "n_samp": None, "ts_utc": None,
                "template_sigma": None, "t_peak_sec": None, "q_factor": None,
                "coupling": None, "tsys_kelvin": None, "integration_s": None,
                "snr_hist": None}
    return _mf_core(scan, tag)


# ---------------------------------------------------------------------------
# Streaming, disk-free path: build prepared in node-local scratch, matched
# filter it immediately, delete it.  Nothing prepared ever persists.
# ---------------------------------------------------------------------------
def prepare_then_mf_one(task: dict) -> dict:

    from hr_raw_prep import load_prepared_scan

    tag = task["tag"]
    prepared_dir = Path(task["prepared_dir"])
    prepared_path = prepared_dir / f"{Path(task['dat_path']).stem}_prepared.h5"

    # binned_prepared_one writes prepared into scratch and deletes binned.
    st = binned_prepared_one({**task, "keep_binned": False, "overwrite": True})

    res = {"tag": tag, "ok": False, "cut": False, "error": st.get("error", ""),
           "peak_snr": None, "rayleigh_sigma": None, "f0_hz": st.get("f0_hz"),
           "snr_per_h0sq": None, "n_samp": None, "ts_utc": None,
           "template_sigma": None, "t_peak_sec": None, "q_factor": None,
           "coupling": None, "tsys_kelvin": None, "integration_s": None,
           "snr_hist": None}
    try:
        if st.get("error"):
            return res
        if st.get("cut_reason"):
            res["cut"] = True
            res["cut_reason"] = st["cut_reason"]
            return res
        scan = load_prepared_scan(prepared_path)
        if scan is None:                    # σ-cut discovered at prep time
            res["cut"] = True
            return res
        res = _mf_core(scan, tag)
        del scan
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if prepared_path.exists():
                prepared_path.unlink()
        except OSError:
            pass
        gc.collect()
    return res


def _mf_stream_init(env: dict, psd_h5: str, f_low: float, f_high) -> None:
    """Pool init for streaming MF: pin threads, load the shared nibble PSD."""
    for k, v in env.items():
        os.environ[k] = v
    from psd_computation import load_psd_h5
    psd_fd, _f_bb, _f_abs, _meta = load_psd_h5(psd_h5)
    _MF["psd_fd"] = psd_fd
    _MF["df_psd"] = float(psd_fd.delta_f)
    _MF["f_low"] = f_low
    _MF["f_high"] = f_high


def run_prepare_mf_streaming(tasks, psd_h5, f_low, f_high,
                             n_workers, env,
                             recycle_every: int = RECYCLE_WORKER_EVERY):

    if n_workers <= 1:
        _mf_stream_init(env, psd_h5, f_low, f_high)
        for t in tasks:
            yield prepare_then_mf_one(t)
        return

    batch = max(1, int(recycle_every))
    for start in range(0, len(tasks), batch):
        chunk = tasks[start:start + batch]
        # Fresh pool per batch. No max_tasks_per_child -> no in-place
        # fork-respawn -> no pyfftw/pycbc fork deadlock. Clean teardown at
        # the end of this `with` resets all worker memory before the next
        # batch's pool starts.
        with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_mf_stream_init,
                initargs=(env, psd_h5, f_low, f_high)) as ex:
            for r in ex.map(prepare_then_mf_one, chunk, chunksize=1):
                yield r


def finalize_mf_results(nibble_cfg, metrics, target_false_alarms,
                        provenance, out_h5, snr_hist=None, snr_hist_edges=None):

    import h5py
    from matched_filter_core import compute_snr_threshold
    from .provenance import stamp_h5_attrs

    # "good" = scans that completed the matched filter (have a real peak_snr /
    # rayleigh_sigma). Previously filtered on snr_per_h0sq, but that's the
    # placeholder h0-physics term we no longer write; peak_snr is the actual
    # matched-filter result and the correct completion signal.
    good = [m for m in metrics
            if m.get("peak_snr") is not None and m.get("rayleigh_sigma")]
    if not good:
        return {"n_used": 0, "rho_thresh": None, "out_h5": None}

    sigmas = np.array([m["rayleigh_sigma"] for m in good])
    sigma_eff = float(np.median(sigmas))
    n_samp = int(np.median([m.get("n_samp") or 1 for m in good]))
    n_total_samples = len(good) * max(1, n_samp)
    rho_thresh = sigma_eff * compute_snr_threshold(
        n_independent_samples=n_total_samples,
        target_false_alarms=target_false_alarms)

    peak = np.array([m["peak_snr"] for m in good])
    f0 = np.array([m["f0_hz"] for m in good])
    # h0 (strain limit) is deliberately NOT computed here. The true h0
    # depends on the cavity coupling / GW form-factor constants and the final
    # limit formula, which are provided downstream, off-server. Computing a
    # placeholder h0 here would produce an authoritative-looking but wrong
    # number that could be plotted or trusted by mistake. Instead we ship every
    # per-scan ingredient needed to compute h0 later (peak_snr, rayleigh_sigma,
    # snr_threshold, template_sigma, q_factor, coupling, tsys_kelvin,
    # integration_s, f0_hz, n_samp). Candidate flagging below is threshold-only
    # (peak_snr > rho_thresh) and does NOT depend on h0, so it stays.
    is_cand = (peak > rho_thresh).astype(int)
    labels = np.array([m["filename_tag"] for m in good], dtype=h5py.string_dtype())
    ts_utc = np.array([m.get("ts_utc") or "" for m in good],
                      dtype=h5py.string_dtype())

    # extended per-scan metrics (NaN where a scan didn't record one)
    def col(key):
        return np.array([m.get(key) if m.get(key) is not None else np.nan
                         for m in good], dtype=float)
    rayleigh_sigma = col("rayleigh_sigma")
    n_samp_arr = col("n_samp")
    template_sigma = col("template_sigma")
    t_peak_sec = col("t_peak_sec")
    q_factor = col("q_factor")
    coupling = col("coupling")
    tsys_kelvin = col("tsys_kelvin")
    integration_s = col("integration_s")

    Path(out_h5).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("peak_snrs", data=peak)
        hf.create_dataset("f0_hz", data=f0)
        hf.create_dataset("is_candidate", data=is_cand)
        hf.create_dataset("scan_labels", data=labels)
        hf.create_dataset("ts_utc", data=ts_utc)
        # extended per-scan metrics -- these are the ingredients for the
        # off-server h0 computation (no h0 or snr_per_h0sq written here)
        hf.create_dataset("rayleigh_sigma", data=rayleigh_sigma)
        hf.create_dataset("n_samp", data=n_samp_arr)
        hf.create_dataset("template_sigma", data=template_sigma)
        hf.create_dataset("t_peak_sec", data=t_peak_sec)
        hf.create_dataset("q_factor", data=q_factor)
        hf.create_dataset("coupling", data=coupling)
        hf.create_dataset("tsys_kelvin", data=tsys_kelvin)
        hf.create_dataset("integration_s", data=integration_s)
        # coarse |SNR| histogram for Gaussianity / tail-excess validation
        if snr_hist is not None and snr_hist_edges is not None:
            hf.create_dataset("snr_hist_counts", data=np.asarray(snr_hist))
            hf.create_dataset("snr_hist_edges", data=np.asarray(snr_hist_edges))
        hf.attrs["nibble"] = nibble_cfg.get("file_prefix", "")
        hf.attrs["signal_type"] = "superradiant_boson_annihilation"
        hf.attrs["snr_threshold"] = rho_thresh
        hf.attrs["sigma_eff"] = sigma_eff
        hf.attrs["n_scans"] = len(good)
        hf.attrs["n_candidates"] = int(is_cand.sum())
        hf.attrs["n_samp_median"] = n_samp
        hf.attrs["n_total_samples"] = n_total_samples
        hf.attrs["total_exposure_s"] = float(np.nansum(integration_s))
        hf.attrs["target_false_alarms"] = target_false_alarms
        stamp_h5_attrs(hf, provenance)

    return {"n_used": len(good), "rho_thresh": rho_thresh,
            "sigma_eff": sigma_eff, "n_candidates": int(is_cand.sum()),
            "out_h5": str(out_h5)}



def run_matched_filter_nibble(nibble_cfg: dict, tags: list[str], psd_h5: str,
                              prepared_dir: str, f_low: float, f_high,
                              target_false_alarms: float, n_workers: int,
                              env: dict, provenance: dict, out_h5: str,
                              recycle_every: int = RECYCLE_WORKER_EVERY) -> dict:

    import h5py
    from matched_filter_core import compute_snr_threshold
    from config_file_handling import parse_filename_timestamp
    from .provenance import stamp_h5_attrs

    # ---- Pass 1 ----
    results = []
    if n_workers <= 1:
        _mf_worker_init(env, psd_h5, prepared_dir, f_low, f_high)
        for t in tags:
            results.append(mf_one(t))
    else:
        with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_mf_worker_init,
                initargs=(env, psd_h5, prepared_dir, f_low, f_high)) as ex:
            for r in ex.map(mf_one, tags, chunksize=1):
                results.append(r)

    good = [r for r in results if r["ok"]]
    if not good:
        return {"scan_status": results, "n_used": 0, "rho_thresh": None,
                "out_h5": None}

    sigmas = np.array([r["rayleigh_sigma"] for r in good])
    sigma_eff = float(np.median(sigmas))
    n_samp = int(np.median([r.get("n_samp", 1) for r in good]))
    n_total_samples = len(good) * max(1, n_samp)

    rho_unit = compute_snr_threshold(
        n_independent_samples=n_total_samples,
        target_false_alarms=target_false_alarms,
    )
    rho_thresh = sigma_eff * rho_unit

    # ---- Pass 2 : h0 + candidates ----
    for r in good:
        snr_ph0 = r["snr_per_h0sq"]
        r["h0_limit"] = float(rho_thresh / np.sqrt(snr_ph0)) if snr_ph0 > 0 else np.inf
        r["is_candidate"] = bool(r["peak_snr"] > rho_thresh)
        ts = parse_filename_timestamp(r["tag"])
        r["ts_utc"] = ts.isoformat() if ts is not None else ""

    # ---- Save nibble MF results ----
    Path(out_h5).parent.mkdir(parents=True, exist_ok=True)
    peak = np.array([r["peak_snr"] for r in good])
    h0 = np.array([r["h0_limit"] for r in good])
    f0 = np.array([r["f0_hz"] for r in good])
    snr_ph0 = np.array([r["snr_per_h0sq"] for r in good])
    is_cand = np.array([r["is_candidate"] for r in good], dtype=int)
    labels = np.array([r["tag"] for r in good], dtype=h5py.string_dtype())
    ts_utc = np.array([r["ts_utc"] for r in good], dtype=h5py.string_dtype())

    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("peak_snrs", data=peak)
        hf.create_dataset("h0_limits", data=h0)
        hf.create_dataset("f0_hz", data=f0)
        hf.create_dataset("snr_per_h0sq", data=snr_ph0)
        hf.create_dataset("is_candidate", data=is_cand)
        hf.create_dataset("scan_labels", data=labels)
        hf.create_dataset("ts_utc", data=ts_utc)
        hf.attrs["nibble"] = nibble_cfg.get("file_prefix", "")
        hf.attrs["signal_type"] = "superradiant_boson_annihilation"
        hf.attrs["snr_threshold"] = rho_thresh
        hf.attrs["sigma_eff"] = sigma_eff
        hf.attrs["n_scans"] = len(good)
        hf.attrs["n_candidates"] = int(is_cand.sum())
        hf.attrs["target_false_alarms"] = target_false_alarms
        stamp_h5_attrs(hf, provenance)

    return {"scan_status": results, "n_used": len(good),
            "rho_thresh": rho_thresh, "sigma_eff": sigma_eff, "out_h5": out_h5}
