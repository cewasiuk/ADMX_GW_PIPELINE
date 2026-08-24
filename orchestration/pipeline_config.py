from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

try:
    import psutil
except Exception:  # psutil is optional; fall back to conservative defaults
    psutil = None


# ---------------------------------------------------------------------------
# Rough peak-memory-per-worker as a function of seg_len (empirical envelope).
# seg_len halves the sample count each doubling; native (1) is the worst case.
# ---------------------------------------------------------------------------
def _per_worker_gb(seg_len) -> float:
    # seg_len may still be "auto" when workers are sized (it is resolved
    # per-nibble, later). Auto resolves to ~sqrt(N), i.e. a large seg_len /
    # small per-scan footprint, so use the light envelope for it.
    if not isinstance(seg_len, int):
        return 0.3
    if seg_len <= 1:
        return 1.5
    if seg_len <= 8:
        return 0.9
    if seg_len <= 64:
        return 0.5
    return 0.3


@dataclass
class PipelineConfig:
    # ---- inputs --------------------------------------------------------
    run_definition: str = "run1b_definitions.yaml"
    hr_root: str = "hr_data"                 # root holding raw *.dat (recursive)
    param_dir: Optional[str] = None          # where record_*.txt live; None => hr_root
    hfet_noise_table: Optional[str] = None   # run1b_combined_hfet_noise.yml path;
                                             #   required if records are the reduced
                                             #   9-column format (no Thfet/Attenuation)

    # ---- outputs / workspace ------------------------------------------
    work_root: str = "pipeline_out"          # everything the driver writes
    ledger_path: Optional[str] = None        # None => <work_root>/ledger.sqlite

    # ---- signal / band (unchanged physics knobs, surfaced for the driver)
    channel: int = 1
    # seg_len: positive int, or "auto" (= sqrt(N) snapped to a power of two,
    # resolved once per nibble from the raw sample count -- see
    # orchestration.stages.resolve_seg_len). "auto" is the default because
    # binned4.polyphase_fft produces only seg_len//2+1 frequency bins, so a
    # small fixed seg_len silently collapses each scan to a handful of bins
    # and leaves the matched filter nothing to search.
    seg_len: "int | str" = "auto"
    crop_seconds: float = 2.0
    window: str = "hann"
    # ---- scan-length cut (reject non-science acquisitions) -------------
    # Run 1b science scans are ~100 s (npts ~ 9.75e6 at dt=10.24 us). Some
    # days contain short ~2 s diagnostic acquisitions (npts ~ 1.95e5) that
    # must NOT enter the PSD or matched filter: at seg_len=1 they land on a
    # different frequency grid and, physically, carry ~50x less integration.
    # A header-only npts check at registration cuts anything whose duration
    # is not within expected_scan_seconds +/- tol. Set expected_scan_seconds
    # to None to disable the cut entirely (accept all lengths).
    expected_scan_seconds: Optional[float] = 100.0
    scan_seconds_tol: float = 10.0           # accept [expected-tol, expected+tol]
    f_low_hz: float = 50.0
    f_high_hz: Optional[float] = None
    max_stdev_ratio: float = 3.0             # σ-cut threshold (existing cut)
    psd_seg_len_factor: int = 4
    stack_method: str = "median"
    target_false_alarms: float = 1.0

    # ---- scaling / performance ----------------------------------------
    n_workers: Optional[int] = None          # None => auto from RAM
    mem_budget_gb: Optional[float] = None     # None => 0.7 * available RAM
    keep_binned: bool = False                # False => stream+delete (disk-safe)
    keep_prepared: bool = False              # False => prepared files are
                                             #   ephemeral: built in scratch,
                                             #   matched-filtered, then deleted.
                                             #   Only PSD + results persist.
    scratch_dir: Optional[str] = None        # node-local temp for ephemeral
                                             #   binned/prepared. None => system
                                             #   temp (NOT work_root / pnfs).
    psd_sample: int = 300                    # scans used to stack each nibble
                                             #   PSD (0/negative => use all;
                                             #   only sane with keep_prepared).
    overwrite: bool = False                  # re-run stages even if outputs exist
    blas_threads_per_worker: int = 1
    # Kill and replace a pool worker after this many scans. Long-lived
    # workers at seg_len=1 accumulate heap fragmentation over thousands of
    # large (~150-900MB) per-scan allocations, causing throughput to decay
    # over a run even with CPU still reading ~100% busy. 200 is a
    # conservative default (process-restart overhead is small relative to
    # per-scan cost); lower it if you still see decay, raise it if restart
    # overhead becomes noticeable in short/fast runs.
    recycle_worker_every: int = 200

    # ---- derived (filled in __post_init__) ----------------------------
    binned_dir: str = field(default="", init=False)
    prepared_dir: str = field(default="", init=False)
    psd_dir: str = field(default="", init=False)
    results_dir: str = field(default="", init=False)

    def __post_init__(self) -> None:
        wr = Path(self.work_root)
        self.binned_dir = str(wr / "binned")
        self.prepared_dir = str(wr / "prepared")
        self.psd_dir = str(wr / "psd")
        self.results_dir = str(wr / "results")
        if self.ledger_path is None:
            self.ledger_path = str(wr / "ledger.sqlite")
        if self.param_dir is None:
            self.param_dir = self.hr_root
        if self.scratch_dir is None:
            import tempfile
            # node-local scratch; deliberately NOT under work_root (which may
            # be /pnfs) so we don't write many tiny temp files to dCache.
            self.scratch_dir = str(Path(tempfile.gettempdir()) / "admxgw_scratch")

    def scratch_dir_for(self, file_prefix: str) -> Path:
        """Per-nibble node-local scratch for ephemeral binned/prepared files."""
        return Path(self.scratch_dir) / file_prefix

    # ---- resource decisions -------------------------------------------
    def available_gb(self) -> float:
        if psutil is not None:
            return psutil.virtual_memory().available / 1e9
        return 8.0  # conservative guess

    def resolved_mem_budget_gb(self) -> float:
        if self.mem_budget_gb is not None:
            return self.mem_budget_gb
        return 0.70 * self.available_gb()

    def resolved_workers(self) -> int:
        """Workers = min(cores, RAM budget / per-worker footprint), >=1."""
        if self.n_workers is not None:
            return max(1, self.n_workers)
        cores = os.cpu_count() or 4
        # On M1 prefer the performance cores; cap at 6 to leave headroom.
        core_cap = min(cores, 6)
        mem_cap = max(1, int(self.resolved_mem_budget_gb() // _per_worker_gb(self.seg_len)))
        return max(1, min(core_cap, mem_cap))

    def worker_env(self) -> dict:
        """Env vars each worker sets so BLAS/FFT stay single-threaded."""
        n = str(self.blas_threads_per_worker)
        return {
            "OMP_NUM_THREADS": n,
            "OPENBLAS_NUM_THREADS": n,
            "MKL_NUM_THREADS": n,
            "VECLIB_MAXIMUM_THREADS": n,   # Apple Accelerate / veclib
            "NUMEXPR_NUM_THREADS": n,
        }

    def make_dirs(self) -> None:
        for d in (self.work_root, self.binned_dir, self.prepared_dir,
                  self.psd_dir, self.results_dir):
            Path(d).mkdir(parents=True, exist_ok=True)

    def psd_h5(self, file_prefix: str) -> Path:
        return Path(self.psd_dir) / f"{file_prefix}_psd.h5"

    def mf_h5(self, file_prefix: str) -> Path:
        return Path(self.results_dir) / f"{file_prefix}_mf_results.h5"

    def prepared_dir_for(self, file_prefix: str) -> Path:
        """Per-nibble prepared subfolder (keeps PSD stacking scoped per nibble)."""
        return Path(self.prepared_dir) / file_prefix

    def binned_dir_for(self, file_prefix: str) -> Path:
        return Path(self.binned_dir) / file_prefix

    def as_dict(self) -> dict:
        d = asdict(self)
        d["resolved_workers"] = self.resolved_workers()
        d["resolved_mem_budget_gb"] = round(self.resolved_mem_budget_gb(), 2)
        return d
