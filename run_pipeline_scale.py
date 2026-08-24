#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys

from orchestration import PipelineConfig, Driver, Ledger


def _add_common(p):
    p.add_argument("--run-definition", default="run1b_definitions.yaml")
    p.add_argument("--hr-root", default="hr_data",
                   help="root holding raw admx_data_*.dat (searched recursively)")
    p.add_argument("--param-dir", default=None,
                   help="dir with record_YYYY_MM_DD.txt (default: hr-root)")
    p.add_argument("--hfet-noise-table", default=None,
                   help="path to run1b_combined_hfet_noise.yml. Required if "
                        "records are the reduced 9-column format (no Thfet/"
                        "Attenuation columns) -- used to reconstruct them via "
                        "frequency interpolation, exactly reproducing the "
                        "original 12-column records.")
    p.add_argument("--work-root", default="pipeline_out")
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--seg-len", type=int, default=1)
    p.add_argument("--f-low", type=float, default=50.0)
    p.add_argument("--f-high", type=float, default=None)
    p.add_argument("--workers", type=int, default=None,
                   help="override auto worker count (default: from free RAM)")
    p.add_argument("--mem-budget-gb", type=float, default=None)
    p.add_argument("--keep-binned", action="store_true",
                   help="do NOT delete intermediate binned files (uses more disk)")
    p.add_argument("--keep-prepared", action="store_true",
                   help="persist prepared files under work-root (legacy). "
                        "Default is disk-free streaming: prepared files are "
                        "built in scratch, matched-filtered, then deleted.")
    p.add_argument("--scratch-dir", default=None,
                   help="node-local dir for ephemeral binned/prepared "
                        "(default: system temp; do NOT point at /pnfs)")
    p.add_argument("--psd-sample", type=int, default=300,
                   help="scans used to stack each nibble PSD (0 = all; "
                        "all only advisable with --keep-prepared)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--expected-scan-seconds", type=float, default=100.0,
                   help="expected science-scan duration in seconds; scans "
                        "outside +/- --scan-seconds-tol are cut (science "
                        "scans are ~100 s). Use --no-length-cut to disable.")
    p.add_argument("--scan-seconds-tol", type=float, default=10.0,
                   help="tolerance in seconds around --expected-scan-seconds")
    p.add_argument("--no-length-cut", action="store_true",
                   help="disable the scan-length cut (accept all lengths)")
    p.add_argument("--recycle-every", type=int, default=200,
                   help="scans per batch: the streaming MF pool is torn "
                        "down and rebuilt fresh every this-many scans, "
                        "resetting worker memory to prevent throughput "
                        "decay from heap fragmentation at seg_len=1, "
                        "without the fork-unsafe in-place worker respawn "
                        "that deadlocks pyfftw/pycbc (default 200)")
    p.add_argument("--nibbles", nargs="*", default=None,
                   help="subset of nibbles (default: active_nibbles from YAML)")


def _pcfg(args) -> PipelineConfig:
    return PipelineConfig(
        run_definition=args.run_definition, hr_root=args.hr_root,
        param_dir=args.param_dir, work_root=args.work_root,
        hfet_noise_table=args.hfet_noise_table,
        channel=args.channel, seg_len=args.seg_len,
        f_low_hz=args.f_low, f_high_hz=args.f_high,
        n_workers=args.workers, mem_budget_gb=args.mem_budget_gb,
        keep_binned=args.keep_binned, keep_prepared=args.keep_prepared,
        scratch_dir=args.scratch_dir, psd_sample=args.psd_sample,
        expected_scan_seconds=(None if args.no_length_cut
                               else args.expected_scan_seconds),
        scan_seconds_tol=args.scan_seconds_tol,
        recycle_worker_every=args.recycle_every,
        overwrite=args.overwrite,
    )


def cmd_plan(args):
    pcfg = _pcfg(args)
    drv = Driver(pcfg)
    nibbles = args.nibbles or drv.cfg.active_nibbles
    print(f"\nPlan (workers={pcfg.resolved_workers()}, "
          f"mem_budget={pcfg.resolved_mem_budget_gb():.1f}GB, seg_len={pcfg.seg_len}):\n")
    grand = 0
    for nb in nibbles:
        n_dat = len(drv.cfg.dat_files(nb, hr_root=pcfg.hr_root, channel=pcfg.channel))
        n_rec = len(drv.cfg.record_files(nb, param_dir=pcfg.param_dir))
        grand += n_dat
        print(f"  {nb:>16}: {n_dat:>6} .dat files, {n_rec:>3} record days")
    print(f"\n  {'TOTAL':>16}: {grand:>6} scans across {len(nibbles)} nibbles\n")


def cmd_run(args):
    pcfg = _pcfg(args)
    drv = Driver(pcfg)
    drv.run(nibbles=args.nibbles)


def cmd_combine(args):
    pcfg = _pcfg(args)
    drv = Driver(pcfg)
    drv.combine(nibbles=args.nibbles)


def cmd_status(args):
    pcfg = _pcfg(args)
    led = Ledger(pcfg.ledger_path)
    led.print_summary(args.nibbles)


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn in [("plan", cmd_plan), ("run", cmd_run),
                     ("combine", cmd_combine), ("status", cmd_status)]:
        sp = sub.add_parser(name)
        _add_common(sp)
        sp.set_defaults(func=fn)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
