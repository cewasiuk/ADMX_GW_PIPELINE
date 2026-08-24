from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from config_file_handling import (
    RunConfig, parse_filename_timestamp, find_parameter_row,
)
from .pipeline_config import PipelineConfig
from .ledger import Ledger
from . import provenance as prov

log = logging.getLogger("orchestration.driver")


def _evenly_spaced(seq: list, m: int) -> list:

    import numpy as np
    if m >= len(seq):
        return list(seq)
    idx = sorted(set(int(round(x)) for x in np.linspace(0, len(seq) - 1, m)))
    return [seq[i] for i in idx]


class Driver:
    def __init__(self, pcfg: PipelineConfig):
        self.pcfg = pcfg
        pcfg.make_dirs()
        self.cfg = RunConfig.from_yaml(pcfg.run_definition)
        self.ledger = Ledger(pcfg.ledger_path)
        self.hfet_table = None
        if pcfg.hfet_noise_table:
            from hfet_noise import load_hfet_noise_table
            self.hfet_table = load_hfet_noise_table(pcfg.hfet_noise_table)
            log.info("Loaded HFET noise table: %s (%.1f-%.1f MHz)",
                     pcfg.hfet_noise_table, self.hfet_table.f_min,
                     self.hfet_table.f_max)
        self.provenance = prov.build_provenance(
            pcfg.run_definition, pcfg.as_dict(),
            repo_dir=str(Path(pcfg.run_definition).resolve().parent),
        )
        self.run_id = self.ledger.start_run(self.provenance, note="scale-driver")
        log.info("Run %d  git=%s  cfg=%s  workers=%d  mem_budget=%.1fGB",
                 self.run_id, self.provenance["git_hash"],
                 self.provenance["config_hash"], pcfg.resolved_workers(),
                 pcfg.resolved_mem_budget_gb())

    # ---- registration + cuts ------------------------------------------
    def register_nibble(self, nibble: str) -> dict:
        """Discover .dat files, register them, apply timestamp/freq cuts."""
        cfg, pcfg = self.cfg, self.pcfg
        dat_files = cfg.dat_files(nibble, hr_root=pcfg.hr_root, channel=pcfg.channel)
        rows, n_cut = [], 0
        for f in dat_files:
            ts = parse_filename_timestamp(f.name)
            rows.append({
                "filename_tag": f.stem, "nibble": nibble,
                "channel": pcfg.channel,
                "ts_utc": ts.isoformat() if ts else None,
                "day": (f"{ts.astimezone().strftime('%Y_%m_%d')}" if ts else None),
            })
        self.ledger.register_scans(rows)

        # apply the EXISTING batch cuts (timestamp + frequency) -> ledger
        for f in dat_files:
            ts = parse_filename_timestamp(f.name)
            if ts is None:
                self.ledger.mark_error(f.stem, "unparseable timestamp")
                continue
            cut, reason = cfg.is_scan_cut(nibble, ts)
            if cut:
                self.ledger.mark_cut(f.stem, reason)
                n_cut += 1
        log.info("[%s] registered %d files, %d timestamp/freq-cut",
                 nibble, len(dat_files), n_cut)
        return {"dat_files": dat_files, "n_registered": len(dat_files), "n_cut": n_cut}

    # ---- stage A+B ----------------------------------------------------
    def stage_prepared(self, nibble: str, dat_files: list) -> None:
        from .stages import run_binned_prepared
        from config_file_handling import build_parameter_index, lookup_parameter_row
        cfg, pcfg = self.cfg, self.pcfg
        prefix = cfg.nibble(nibble)["file_prefix"]
        b_field = cfg.b_field(nibble)

        # multi-day parameters for the WHOLE nibble window (the key fix)
        param_df = cfg.load_parameter_df(nibble, param_date=None,
                                         param_dir=pcfg.param_dir,
                                         hfet_table=self.hfet_table)
        index = build_parameter_index(param_df)

        pending = set(self.ledger.pending(nibble, up_to_stage="prepared"))
        by_tag = {f.stem: f for f in dat_files}

        tasks = []
        misses = []
        for tag in pending:
            f = by_tag.get(tag)
            if f is None:
                continue
            row = lookup_parameter_row(param_df, index, f.name)
            if row is None:
                misses.append(tag)
                continue
            tasks.append({
                "tag": tag, "dat_path": str(f), "param_row": row.to_dict(),
                "b_field": b_field, "seg_len": pcfg.seg_len,
                "crop_seconds": pcfg.crop_seconds, "window": pcfg.window,
                "binned_dir": str(pcfg.binned_dir_for(prefix)),
                "prepared_dir": str(pcfg.prepared_dir_for(prefix)),
                "max_stdev_ratio": pcfg.max_stdev_ratio,
                "psd_seg_len_factor": pcfg.psd_seg_len_factor,
                "expected_scan_seconds": pcfg.expected_scan_seconds,
                "scan_seconds_tol": pcfg.scan_seconds_tol,
                "keep_binned": pcfg.keep_binned, "overwrite": pcfg.overwrite,
            })
        if misses:
            self.ledger.mark_error_many(misses, "no parameter row in record files")

        if not tasks:
            log.info("[%s] prepared: nothing pending", nibble)
            return

        n_workers = pcfg.resolved_workers()
        log.info("[%s] prepared: %d scans on %d workers (seg_len=%d)",
                 nibble, len(tasks), n_workers, pcfg.seg_len)
        t0, done = time.time(), 0
        for st in run_binned_prepared(tasks, n_workers, pcfg.worker_env(),
                                      pcfg.recycle_worker_every):
            done += 1
            if st["error"]:
                self.ledger.mark_error(st["tag"], st["error"])
            elif st["cut_reason"]:
                self.ledger.advance(st["tag"], "prepared", f0_hz=st["f0_hz"])
                self.ledger.mark_cut(st["tag"], st["cut_reason"])
            elif st["ok"]:
                self.ledger.advance(st["tag"], "prepared", f0_hz=st["f0_hz"])
            if done % 50 == 0:
                rate = done / (time.time() - t0 + 1e-9)
                log.info("[%s]   %d/%d  (%.1f scans/s)", nibble, done, len(tasks), rate)

    # ---- stage C ------------------------------------------------------
    def stage_psd(self, nibble: str) -> Optional[str]:
        from .stages import run_psd
        cfg, pcfg = self.cfg, self.pcfg
        prefix = cfg.nibble(nibble)["file_prefix"]
        prepared_dir = pcfg.prepared_dir_for(prefix)
        psd_h5 = pcfg.psd_h5(prefix)
        if psd_h5.exists() and not pcfg.overwrite:
            log.info("[%s] psd: exists, skipping", nibble)
            return str(psd_h5)
        log.info("[%s] psd: stacking from %s", nibble, prepared_dir)
        run_psd(pcfg.run_definition, nibble, str(prepared_dir), str(psd_h5),
                pcfg.stack_method, pcfg.f_low_hz, pcfg.f_high_hz)
        return str(psd_h5)

    # ---- stage D+E ----------------------------------------------------
    def stage_matched_filter(self, nibble: str) -> Optional[dict]:
        from .stages import run_matched_filter_nibble
        cfg, pcfg = self.cfg, self.pcfg
        nib_cfg = cfg.nibble(nibble)
        prefix = nib_cfg["file_prefix"]
        prepared_dir = pcfg.prepared_dir_for(prefix)
        psd_h5 = pcfg.psd_h5(prefix)
        out_h5 = pcfg.mf_h5(prefix)

        if out_h5.exists() and not pcfg.overwrite:
            log.info("[%s] mf: results exist, skipping", nibble)
            return {"out_h5": str(out_h5)}

        tags = self.ledger.tags_at_least(nibble, "prepared")
        if not tags:
            log.warning("[%s] mf: no prepared scans", nibble)
            return None

        log.info("[%s] mf: %d prepared scans", nibble, len(tags))
        res = run_matched_filter_nibble(
            nibble_cfg=nib_cfg, tags=tags, psd_h5=str(psd_h5),
            prepared_dir=str(prepared_dir), f_low=pcfg.f_low_hz,
            f_high=pcfg.f_high_hz, target_false_alarms=pcfg.target_false_alarms,
            n_workers=pcfg.resolved_workers(), env=pcfg.worker_env(),
            provenance=self.provenance, out_h5=str(out_h5),
        )
        for st in res["scan_status"]:
            if st.get("error"):
                self.ledger.mark_error(st["tag"], st["error"])
            elif st.get("cut"):
                pass  # already cut upstream
            elif st.get("ok"):
                self.ledger.advance(
                    st["tag"], "done",
                    peak_snr=st["peak_snr"], rayleigh_sigma=st["rayleigh_sigma"],
                    f0_hz=st["f0_hz"])
        log.info("[%s] mf: used %d scans  rho_thresh=%.3f",
                 nibble, res["n_used"], res.get("rho_thresh") or float("nan"))
        return res

    # ---- per-nibble orchestration -------------------------------------
    # ---- shared task builder ------------------------------------------
    def _scan_tasks(self, nibble, dat_files, binned_dir, prepared_dir):

        from config_file_handling import build_parameter_index, lookup_parameter_row
        cfg, pcfg = self.cfg, self.pcfg
        b_field = cfg.b_field(nibble)
        param_df = cfg.load_parameter_df(nibble, param_date=None,
                                         param_dir=pcfg.param_dir,
                                         hfet_table=self.hfet_table)
        log.info("[%s] building parameter index (%d records)...",
                 nibble, len(param_df))
        t0 = time.time()
        index = build_parameter_index(param_df)
        log.info("[%s] index built in %.1fs", nibble, time.time() - t0)

        by_tag = {f.stem: f for f in dat_files}
        tasks = []
        misses = []
        t0, n_done = time.time(), 0
        for tag in sorted(by_tag):                       # time order
            f = by_tag[tag]
            row = lookup_parameter_row(param_df, index, f.name)
            n_done += 1
            if row is None:
                misses.append(tag)
                continue
            tasks.append({
                "tag": tag, "dat_path": str(f), "param_row": row.to_dict(),
                "b_field": b_field, "seg_len": pcfg.seg_len,
                "crop_seconds": pcfg.crop_seconds, "window": pcfg.window,
                "binned_dir": str(binned_dir), "prepared_dir": str(prepared_dir),
                "max_stdev_ratio": pcfg.max_stdev_ratio,
                "psd_seg_len_factor": pcfg.psd_seg_len_factor,
                "expected_scan_seconds": pcfg.expected_scan_seconds,
                "scan_seconds_tol": pcfg.scan_seconds_tol,
                "keep_binned": pcfg.keep_binned, "overwrite": pcfg.overwrite,
            })
            if n_done % 10000 == 0:
                log.info("[%s] matched %d/%d files (%.0f files/s)",
                         nibble, n_done, len(by_tag),
                         n_done / (time.time() - t0 + 1e-9))

        if misses:
            self.ledger.mark_error_many(misses, "no parameter row in record files")
        log.info("[%s] matched %d tasks, %d with no parameter row "
                 "(e.g. other channel / missing record day) in %.1fs",
                 nibble, len(tasks), len(misses), time.time() - t0)
        return tasks

    def _purge_scratch(self, prefix: str) -> None:
        import shutil
        scratch = self.pcfg.scratch_dir_for(prefix)
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)

    # ---- streaming (disk-free) per-nibble path ------------------------
    def stage_nibble_streaming(self, nibble: str, dat_files: list) -> Optional[dict]:

        from .stages import (run_binned_prepared, run_psd,
                              run_prepare_mf_streaming, finalize_mf_results)
        cfg, pcfg = self.cfg, self.pcfg
        nib_cfg = cfg.nibble(nibble)
        prefix = nib_cfg["file_prefix"]
        out_h5 = pcfg.mf_h5(prefix)
        psd_h5 = pcfg.psd_h5(prefix)

        if out_h5.exists() and not pcfg.overwrite:
            log.info("[%s] streaming: results exist, skipping", nibble)
            return {"out_h5": str(out_h5)}

        scratch = pcfg.scratch_dir_for(prefix)
        tasks = self._scan_tasks(nibble, dat_files, binned_dir=scratch,
                                 prepared_dir=scratch)
        if not tasks:
            log.warning("[%s] streaming: no scans with parameters", nibble)
            return None

        # ---- PSD phase: prepare a subset into scratch, stack, purge ----
        if not (psd_h5.exists() and not pcfg.overwrite):
            m = pcfg.psd_sample
            subset = (tasks if (m is None or m <= 0 or m >= len(tasks))
                      else _evenly_spaced(tasks, m))
            log.info("[%s] PSD: stacking from %d/%d scans (psd_sample=%s)",
                     nibble, len(subset), len(tasks),
                     "all" if subset is tasks else m)
            n_workers = pcfg.resolved_workers()
            for st in run_binned_prepared(
                    [{**t, "overwrite": True} for t in subset],
                    n_workers, pcfg.worker_env(), pcfg.recycle_worker_every):
                if st.get("error"):
                    self.ledger.mark_error(st["tag"], st["error"])
            run_psd(pcfg.run_definition, nibble, str(scratch), str(psd_h5),
                    pcfg.stack_method, pcfg.f_low_hz, pcfg.f_high_hz)
            self._purge_scratch(prefix)      # subset prepared no longer needed

        # ---- MF phase: fused prepare+filter+delete, skip done scans ----
        # Skip anything already resolved in a prior run — both finished
        # ('done') and cut scans. Cut verdicts are permanent, so re-opening
        # a cut file on resume would just re-pay a /pnfs round-trip to
        # re-cut it (this is why a cluster of ~2 s scans reappeared at the
        # start of every restart before this fix).
        done = self.ledger.resolved_tags(nibble)
        todo = [t for t in tasks if t["tag"] not in done]
        n_workers = pcfg.resolved_workers()
        log.info("[%s] streaming MF: %d scans (%d already done) on %d workers",
                 nibble, len(todo), len(done), n_workers)
        t0, n, n_done, n_cut, n_err = time.time(), 0, 0, 0, 0
        from orchestration.stages import SNR_HIST_NBINS, SNR_HIST_EDGES
        snr_hist_total = np.zeros(SNR_HIST_NBINS, dtype=np.int64)
        for r in run_prepare_mf_streaming(todo, str(psd_h5), pcfg.f_low_hz,
                                          pcfg.f_high_hz, n_workers,
                                          pcfg.worker_env(),
                                          pcfg.recycle_worker_every):
            n += 1
            if r.get("error"):
                n_err += 1
                self.ledger.mark_error(r["tag"], r["error"])
            elif r.get("cut"):
                n_cut += 1
                self.ledger.mark_cut(r["tag"], r.get("cut_reason", "sigma-cut"))
            elif r.get("ok"):
                n_done += 1
                if r.get("snr_hist") is not None:
                    snr_hist_total += np.asarray(r["snr_hist"], dtype=np.int64)
                self.ledger.advance(
                    r["tag"], "done", peak_snr=r["peak_snr"],
                    rayleigh_sigma=r["rayleigh_sigma"],
                    snr_per_h0sq=r["snr_per_h0sq"], f0_hz=r["f0_hz"],
                    n_samp=r.get("n_samp"),
                    template_sigma=r.get("template_sigma"),
                    t_peak_sec=r.get("t_peak_sec"),
                    q_factor=r.get("q_factor"),
                    coupling=r.get("coupling"),
                    tsys_kelvin=r.get("tsys_kelvin"),
                    integration_s=r.get("integration_s"))
            if n % 50 == 0:
                dt = time.time() - t0 + 1e-9
                log.info("[%s]   MF %d/%d total (%.1f/s all) | "
                         "done=%d cut=%d err=%d | done-rate=%.1f/s",
                         nibble, n, len(todo), n / dt,
                         n_done, n_cut, n_err, n_done / dt)

        # ---- finalize the nibble limit from the ledger ----
        metrics = self.ledger.done_metrics(nibble)
        res = finalize_mf_results(nib_cfg, metrics, pcfg.target_false_alarms,
                                  self.provenance, str(out_h5),
                                  snr_hist=snr_hist_total,
                                  snr_hist_edges=SNR_HIST_EDGES)
        self._purge_scratch(prefix)
        log.info("[%s] streaming done: %d scans used, rho_thresh=%.3f -> %s",
                 nibble, res["n_used"], res.get("rho_thresh") or float("nan"),
                 out_h5)
        return res

    # ---- per-nibble orchestration -------------------------------------
    def run_nibble(self, nibble: str, stages: set[str]) -> None:
        reg = self.register_nibble(nibble)
        if self.pcfg.keep_prepared:
            # legacy path: prepared files persist under work_root
            if "prepared" in stages:
                self.stage_prepared(nibble, reg["dat_files"])
            if "psd" in stages:
                self.stage_psd(nibble)
            if "mf" in stages:
                self.stage_matched_filter(nibble)
        else:
            # default: disk-free streaming (prepared never persists)
            if stages & {"prepared", "psd", "mf"}:
                self.stage_nibble_streaming(nibble, reg["dat_files"])

    # ---- full run -----------------------------------------------------
    def run(self, nibbles: Optional[list[str]] = None,
            stages: Optional[set[str]] = None, do_combine: bool = True) -> None:
        nibbles = nibbles or self.cfg.active_nibbles
        stages = stages or {"prepared", "psd", "mf"}
        for nb in nibbles:
            t0 = time.time()
            log.info("==== nibble %s ====", nb)
            try:
                self.run_nibble(nb, stages)
            except Exception as exc:
                log.exception("[%s] nibble failed: %s", nb, exc)
            log.info("[%s] done in %.1fs", nb, time.time() - t0)

        self.ledger.print_summary(nibbles)
        if do_combine and "mf" in stages:
            self.combine(nibbles)

    # ---- combination --------------------------------------------------
    def combine(self, nibbles: Optional[list[str]] = None) -> Optional[dict]:
        from .combine import combine_run, write_combined
        cfg, pcfg = self.cfg, self.pcfg
        nibbles = nibbles or cfg.active_nibbles
        paths = []
        for nb in nibbles:
            p = pcfg.mf_h5(cfg.nibble(nb)["file_prefix"])
            if p.exists():
                paths.append(p)
        if not paths:
            log.warning("combine: no MF result files found")
            return None
        log.info("combine: folding %d nibbles into Run-1b limit", len(paths))
        result = combine_run(
            paths, target_false_alarms=pcfg.target_false_alarms)
        out = write_combined(result, pcfg.results_dir, self.provenance)
        log.info("combine: best h0=%.3e at %.1f MHz  (%d scans, %d candidates held out)",
                 result["best_h0"], result["best_freq_hz"] / 1e6,
                 result["total_scans"], result["n_candidates_held_out"])
        log.info("combine: wrote %s", out["csv"])
        return {"result": result, "paths": out}
