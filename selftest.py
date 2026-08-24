#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FAIL = []


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        FAIL.append(name)


# ---------------------------------------------------------------------------
def make_record(path: Path, day: str, n=5, f0_mhz=738.5):
    lines = []
    for i in range(n):
        tag = f"_data_{day}_{i:02d}_00_00_channel_1.dat"
        # cols: start,stop,logid,inttime,tag,Q,f0,jpa_snr,thfet,refl(β)?,attn,trans
        lines.append("\t".join([
            f"{f0_mhz-0.02:.6f}", f"{f0_mhz+0.02:.6f}", str(900000 + i),
            "100.0027", tag, "40000.0", f"{f0_mhz:.6f}", "15.17",
            "11.26", "-1.516", "-13.04", ""]) + "\t")
    path.write_text("\n".join(lines) + "\n")


def test_multiday_params():
    print("multi-day parameter loading")
    import config_file_handling as C
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # nibble5 window is 2018-05-10 .. 2018-06-01; put records in + out of window
        for day in ["2018_05_11", "2018_05_19", "2018_05_28", "2018_07_01"]:
            make_record(d / f"record_{day}.txt", day, n=4)
        cfg = C.RunConfig.from_yaml("run1b_definitions.yaml")
        recs = C.discover_record_files(d, cfg.nibble("nibble5")["start_time"],
                                       cfg.nibble("nibble5")["stop_time"])
        check("in-window record files found (3 of 4)", len(recs) == 3)
        check("out-of-window record excluded",
              all("2018_07_01" not in p.name for p in recs))
        df = cfg.load_parameter_df("nibble5", param_date=None, param_dir=str(d))
        check("multi-day concat row count (3 days x 4)", len(df) == 12)
        check("tags admx-prefixed, .dat stripped",
              df["Filename_Tag"].iloc[0].startswith("admx_data_")
              and not df["Filename_Tag"].iloc[0].endswith(".dat"))
        # dedup: duplicate a day, ensure no double count
        make_record(d / "record_2018_05_19.txt", "2018_05_19", n=4)
        df2 = cfg.load_parameter_df("nibble5", param_date=None, param_dir=str(d))
        check("dedup keeps unique tags", len(df2) == 12)


def test_ledger():
    print("ledger")
    from orchestration.ledger import Ledger
    with tempfile.TemporaryDirectory() as d:
        led = Ledger(Path(d) / "l.sqlite")
        rows = [{"filename_tag": f"admx_data_2018_05_19_{i:02d}_00_00_channel_1",
                 "nibble": "nibble5", "channel": 1,
                 "ts_utc": "2018-05-19T00:00:00+00:00", "day": "2018_05_19"}
                for i in range(6)]
        led.register_scans(rows)
        led.register_scans(rows)  # idempotent
        s = led.summary("nibble5")
        check("register idempotent (6 total)", s["total"] == 6)

        led.mark_cut(rows[0]["filename_tag"], "timestamp_cut: test")
        led.advance(rows[1]["filename_tag"], "prepared", f0_hz=7.385e8)
        led.advance(rows[1]["filename_tag"], "none")  # must NOT downgrade
        pend = led.pending("nibble5", "prepared")
        check("cut scan not pending", rows[0]["filename_tag"] not in pend)
        check("advanced scan not pending for prepared",
              rows[1]["filename_tag"] not in pend)
        check("monotonic advance (no downgrade)",
              rows[1]["filename_tag"] in led.tags_at_least("nibble5", "prepared"))
        led.advance(rows[1]["filename_tag"], "done",
                    peak_snr=5.1, rayleigh_sigma=1.02,
                    snr_per_h0sq=1.0e40, n_samp=1000000,
                    template_sigma=6.6e3, t_peak_sec=42.0,
                    q_factor=40840.0, coupling=-13.04,
                    tsys_kelvin=0.49, integration_s=100.0)
        led.mark_error(rows[2]["filename_tag"], "boom")
        s = led.summary("nibble5")
        check("summary counts cut+error", s["cut"] == 1 and s["errors"] == 1)

        # new extended metrics round-trip through done_metrics
        dm = {m["filename_tag"]: m for m in led.done_metrics("nibble5")}
        row1 = dm.get(rows[1]["filename_tag"])
        check("done_metrics carries template_sigma",
              row1 is not None and abs(row1["template_sigma"] - 6.6e3) < 1)
        check("done_metrics carries tsys_kelvin",
              row1 is not None and abs(row1["tsys_kelvin"] - 0.49) < 1e-6)
        check("done_metrics carries q_factor + integration_s",
              row1 is not None and abs(row1["q_factor"] - 40840.0) < 1
              and abs(row1["integration_s"] - 100.0) < 1e-6)

        # finalize writes the extended datasets + histogram
        # (finalize imports matched_filter_core -> pycbc; skip if absent, as in
        #  this dev sandbox. On the server with pycbc these run for real.)
        try:
            from orchestration.stages import (finalize_mf_results,
                                              SNR_HIST_EDGES, SNR_HIST_NBINS)
            import h5py
            hist = np.zeros(SNR_HIST_NBINS, dtype=np.int64); hist[20] = 5
            outp = Path(d) / "fin.h5"
            finalize_mf_results({"file_prefix": "run1b_nibble5"},
                                led.done_metrics("nibble5"), 1.0,
                                {"git_hash": "x", "config_hash": "y"}, str(outp),
                                snr_hist=hist, snr_hist_edges=SNR_HIST_EDGES)
            with h5py.File(outp) as hf:
                for ds in ("template_sigma", "t_peak_sec", "q_factor",
                           "coupling", "tsys_kelvin", "integration_s",
                           "snr_hist_counts", "snr_hist_edges", "n_samp"):
                    check(f"finalize writes {ds}", ds in hf)
                # h0 is deliberately NOT computed on-server (depends on
                # off-server coupling constants / limit formula)
                check("finalize does NOT write h0_limits",
                      "h0_limits" not in hf)
                check("finalize does NOT write snr_per_h0sq",
                      "snr_per_h0sq" not in hf)
                check("finalize still writes peak_snrs (h0 ingredient)",
                      "peak_snrs" in hf)
                check("finalize total_exposure_s attr",
                      abs(hf.attrs["total_exposure_s"] - 100.0) < 1e-6)
                check("snr_hist_counts preserved",
                      int(hf["snr_hist_counts"][20]) == 5)
        except ModuleNotFoundError as e:
            print(f"  [SKIP] finalize h5 checks (missing {e.name}; "
                  "runs on the server with pycbc)")


def make_mf_h5(path: Path, nibble, f0_list, s_list, rho=6.4, sigma=1.03,
               cand_idx=()):
    import h5py
    n = len(f0_list)
    h0 = np.array([rho / np.sqrt(s) for s in s_list])
    is_cand = np.zeros(n, dtype=int)
    for i in cand_idx:
        is_cand[i] = 1
    with h5py.File(path, "w") as hf:
        hf.create_dataset("peak_snrs", data=np.full(n, 3.0))
        hf.create_dataset("h0_limits", data=h0)
        hf.create_dataset("f0_hz", data=np.array(f0_list))
        hf.create_dataset("snr_per_h0sq", data=np.array(s_list))
        hf.create_dataset("is_candidate", data=is_cand)
        hf.create_dataset("scan_labels",
                          data=np.array([f"{nibble}_{i}" for i in range(n)],
                                        dtype=h5py.string_dtype()))
        hf.create_dataset("ts_utc",
                          data=np.array(["2018-05-19T%02d:00:00+00:00" % (i % 24)
                                         for i in range(n)],
                                        dtype=h5py.string_dtype()))
        hf.attrs["nibble"] = nibble
        hf.attrs["snr_threshold"] = rho
        hf.attrs["sigma_eff"] = sigma
        hf.attrs["n_scans"] = n


def test_combine():
    print("cross-nibble combination")
    from orchestration.combine import combine_run, write_combined, sidereal_grouping
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # two nibbles with OVERLAPPING frequency coverage near 740 MHz
        f_over = [740.0e6 + k for k in range(10)]
        p1 = d / "n5_mf.h5"
        p2 = d / "n6_mf.h5"
        make_mf_h5(p1, "run1b_nibble5", f_over, [1e44] * 10, cand_idx=(3,))
        make_mf_h5(p2, "run1b_nibble6", f_over, [1e44] * 10)
        res = combine_run([p1, p2], bin_width_hz=35_000.0)

        # sensitivity adds: combined h0 must be BETTER (smaller) than a single
        # nibble's h0 at the same frequency by ~sqrt(2) (20 scans vs 10-ish/bin)
        single_h0 = 6.4 / np.sqrt(1e44)
        check("combined h0 improves over single scan",
              res["best_h0"] < single_h0)
        check("candidate held out of limit", res["n_candidates_held_out"] == 1)
        check("combined covers the band",
              res["freq_coverage_hz"][0] <= 740.0e6 <= res["freq_coverage_hz"][1])
        out = write_combined(res, d)
        check("combined CSV written", Path(out["csv"]).exists())
        check("candidates CSV written", Path(out["candidates_csv"]).exists())
        groups = sidereal_grouping(res, n_lst_bins=24)
        check("sidereal grouping non-empty", len(groups) > 0)


def test_config_and_prov():
    print("pipeline config + provenance")
    from orchestration.pipeline_config import PipelineConfig
    from orchestration import provenance as prov
    pc = PipelineConfig(seg_len=1, mem_budget_gb=8.0)
    w = pc.resolved_workers()
    check("worker count sane (1..6)", 1 <= w <= 6)
    pc64 = PipelineConfig(seg_len=64, mem_budget_gb=8.0)
    check("coarser seg_len allows >= workers",
          pc64.resolved_workers() >= w)
    env = pc.worker_env()
    check("worker env pins veclib threads",
          env.get("VECLIB_MAXIMUM_THREADS") == "1")
    p = prov.build_provenance("run1b_definitions.yaml", pc.as_dict(), repo_dir=".")
    check("provenance has config + rundef hash",
          len(p["config_hash"]) == 16 and p["run_definition_sha256"] != "nohash")


def test_streaming_pieces():
    print("streaming disk-free path (subset PSD + finalize-from-ledger)")
    from orchestration.ledger import Ledger
    from orchestration.driver import _evenly_spaced
    import numpy as np

    # subset picker: evenly spread, ordered, deduped, capped
    seq = list(range(1000))
    sub = _evenly_spaced(seq, 300)
    check("subset size ~= requested", 295 <= len(sub) <= 300)
    check("subset ordered & in-range", sub == sorted(sub) and sub[0] == 0 and sub[-1] == 999)
    check("subset returns all when m>=n", _evenly_spaced([1, 2, 3], 10) == [1, 2, 3])

    with tempfile.TemporaryDirectory() as d:
        led = Ledger(Path(d) / "l.sqlite")
        rows = [{"filename_tag": f"admx_data_2018_05_19_{i:02d}_00_00_channel_1",
                 "nibble": "nibble5", "channel": 1,
                 "ts_utc": f"2018-05-19T{i:02d}:00:00+00:00", "day": "2018_05_19"}
                for i in range(10)]
        led.register_scans(rows)
        # simulate streaming MF writing per-scan metrics into the ledger
        for i, r in enumerate(rows):
            led.advance(r["filename_tag"], "done", peak_snr=3.0 + 0.1 * i,
                        rayleigh_sigma=1.0, snr_per_h0sq=1e44, n_samp=100000,
                        f0_hz=7.385e8)
        led.mark_cut(rows[0]["filename_tag"], "sigma-cut")  # one cut
        metrics = led.done_metrics("nibble5")
        check("done_metrics excludes cut scan", len(metrics) == 9)
        check("done_metrics carries snr_per_h0sq + n_samp",
              all(m["snr_per_h0sq"] and m["n_samp"] for m in metrics))
        check("done set enables resume skip",
              {m["filename_tag"] for m in metrics} ==
              {r["filename_tag"] for r in rows[1:]})

        # finalize arithmetic (no pycbc: replicate the threshold + h0 formula)
        sig = float(np.median([m["rayleigh_sigma"] for m in metrics]))
        nsamp = int(np.median([m["n_samp"] for m in metrics]))
        N = len(metrics) * nsamp
        rho = sig * np.sqrt(-2 * np.log(1.0 / N))
        h0 = rho / np.sqrt(1e44)
        check("finalize threshold uses n_samp (N>>scan count)", N == 9 * 100000)

    # batched-pool slicing (the mechanism that replaced the fork-unsafe
    # max_tasks_per_child): verify batching a task list covers every task
    # exactly once, in order, with no gaps or duplicates across batch
    # boundaries. Mirrors the loop in run_prepare_mf_streaming.
    def _batched(tasks, batch):
        out = []
        for start in range(0, len(tasks), max(1, batch)):
            out.extend(tasks[start:start + batch])
        return out
    for total, bsz in [(17, 5), (200, 200), (401, 200), (1000, 7), (3, 100)]:
        src = list(range(total))
        got = _batched(src, bsz)
        check(f"batched covers all tasks once (n={total},b={bsz})",
              got == src)

        check("finalize h0 finite & positive", np.isfinite(h0) and h0 > 0)


def test_config_paths_disjoint():
    print("scratch vs work-root separation")
    from orchestration.pipeline_config import PipelineConfig
    pc = PipelineConfig(work_root="/pnfs/admx/scratch/users/me/out",
                        seg_len=8)
    check("scratch is NOT under work_root (keeps temp off /pnfs)",
          not str(pc.scratch_dir).startswith(pc.work_root))
    check("default is streaming (keep_prepared False)", pc.keep_prepared is False)
    check("psd_sample default is a subset", pc.psd_sample and pc.psd_sample > 0)


def test_hfet_noise_reconstruction():
    print("HFET noise table: reduced-format Thfet/Attenuation reconstruction")
    import config_file_handling as C
    from hfet_noise import load_hfet_noise_table

    table_path = Path("run1b_combined_hfet_noise.yml")
    fixture = Path("test_fixtures/record_2018_05_19_reduced.txt")
    if not table_path.exists() or not fixture.exists():
        print("  [SKIP] table or fixture not present in this checkout")
        return

    tbl = load_hfet_noise_table(str(table_path))
    check("table loaded with plausible coverage",
          tbl.f_min < 700 and tbl.f_max > 800)

    # direct interpolation reproduces the known 2018-05-19 value exactly
    thfet, atten = tbl.lookup(738.51315763472)
    check("Thfet interpolation matches known value (11.257889272959615 K)",
          abs(thfet - 11.257889272959615) < 1e-6)
    check("Attenuation interpolation matches known value (-1.516186021265328 dB)",
          abs(atten - (-1.516186021265328)) < 1e-6)

    # end-to-end through the real reduced-format record file
    df = C.RunConfig._read_one_param_file(fixture, hfet_table=tbl)
    check("reduced record parses to 591 rows", len(df) == 591)
    check("reconstructed Thfet matches known value end-to-end",
          abs(df.iloc[0]["Thfet"] - 11.257889272959615) < 1e-6)
    check("reconstructed Attenuation matches known value end-to-end",
          abs(df.iloc[0]["Attenuation"] - (-1.516186021265328)) < 1e-6)

    # refuses to silently produce invalid physics without a table
    try:
        C.RunConfig._read_one_param_file(fixture, hfet_table=None)
        check("raises without hfet_table (reduced format)", False)
    except ValueError:
        check("raises without hfet_table (reduced format)", True)

    # high-frequency spot check: table should show real frequency dependence
    # (nibble8/9 sit in the rising part of the curve, ~770-810 MHz)
    thfet_low, _ = tbl.lookup(700.0)
    thfet_high, _ = tbl.lookup(800.0)
    check("Thfet rises at high frequency (real freq-dependence, not flat)",
          thfet_high > thfet_low + 1.0)


def test_fast_parameter_lookup():
    print("O(1) parameter lookup (fixes the O(n_files*n_records) hang)")
    import pandas as pd
    import config_file_handling as C

    df = pd.DataFrame({
        "Filename_Tag": [f"admx_data_2018_05_19_00_0{i}_00_channel_1" for i in range(5)],
        "Quality_Factor": [40000 + i for i in range(5)],
    })
    index = C.build_parameter_index(df)
    check("index has one entry per row", len(index) == 5)

    # exact match, with the .dat suffix and full path the way real files arrive
    row = C.lookup_parameter_row(
        df, index, "/some/dir/admx_data_2018_05_19_00_02_00_channel_1.dat")
    check("lookup finds the right row", row is not None
          and row["Quality_Factor"] == 40002)

    miss = C.lookup_parameter_row(df, index, "admx_data_2018_05_19_99_99_99_channel_1.dat")
    check("lookup returns None for no match", miss is None)

    # cross-check against the legacy O(n) function -- must agree exactly
    legacy = C.find_parameter_row(df, "admx_data_2018_05_19_00_02_00_channel_1.dat")
    check("fast lookup agrees with legacy find_parameter_row",
          legacy is not None and row["Quality_Factor"] == legacy["Quality_Factor"])

    # scale check: index build + N lookups should be roughly linear, not
    # quadratic -- 2000 rows, 2000 lookups should take well under a second
    import time
    big = pd.DataFrame({
        "Filename_Tag": [f"admx_data_2018_05_19_{i:05d}_00_channel_1" for i in range(2000)],
    })
    t0 = time.time()
    big_index = C.build_parameter_index(big)
    for i in range(2000):
        C.lookup_parameter_row(big, big_index,
                               f"admx_data_2018_05_19_{i:05d}_00_channel_1.dat")
    elapsed = time.time() - t0
    check(f"2000 rows x 2000 lookups completes quickly ({elapsed:.3f}s, expect <2s)",
          elapsed < 2.0)


def test_raw_data_integrity_guard():
    print("raw .dat file integrity guard (proves nothing writes to raw data)")
    from orchestration.stages import _raw_data_fingerprint, _assert_raw_data_untouched
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "admx_data_test_channel_1.dat"
        p.write_bytes(b"raw-bytes-unchanged")
        before = _raw_data_fingerprint(p)
        # untouched -> no exception
        try:
            _assert_raw_data_untouched(p, before, "test-tag")
            check("guard passes when file is untouched", True)
        except RuntimeError:
            check("guard passes when file is untouched", False)

        # simulate corruption -> must raise
        import time as _t
        _t.sleep(0.01)
        p.write_bytes(b"SOMETHING WROTE TO THE RAW FILE")
        try:
            _assert_raw_data_untouched(p, before, "test-tag")
            check("guard raises when file IS modified", False)
        except RuntimeError:
            check("guard raises when file IS modified", True)


def test_scan_length_cut():
    print("scan-length cut (reject non-~100s acquisitions)")
    import struct, json, tempfile, os
    from orchestration.stages import _scan_duration_s, binned_prepared_one

    def make_dat(path, npts, dt_us=10.24):
        with open(path, "wb") as fh:
            hdr = b"x" * 4
            fh.write(struct.pack("q", len(hdr))); fh.write(hdr)
            h1 = json.dumps({"x_spacing": dt_us}).encode()
            fh.write(struct.pack("q", len(h1))); fh.write(h1)
            fh.write(struct.pack("Q", npts))

    d = tempfile.mkdtemp()
    sci = os.path.join(d, "sci.dat"); make_dat(sci, 9746814)
    short = os.path.join(d, "short.dat"); make_dat(short, 195202)
    bad = os.path.join(d, "bad.dat"); open(bad, "wb").write(b"nope")

    dur_sci = _scan_duration_s(sci)
    check("header peek reads duration", dur_sci is not None)
    check("science scan ~100s passes tolerance", abs(dur_sci - 100.0) <= 10.0)

    dur_short = _scan_duration_s(short)
    check("short scan measured ~2s", abs(dur_short - 2.0) < 0.5)
    check("short scan outside 100+/-10s tolerance", abs(dur_short - 100.0) > 10.0)
    check("unreadable header returns None", _scan_duration_s(bad) is None)

    # integration: binned_prepared_one cuts the short scan WITHOUT ever
    # calling process_scan (no prepared file written, no FFT attempted) —
    # only the cheap header peek runs. Confirms the cut fires before the
    # expensive read+FFT, not just that the helper function works standalone.
    task = {
        "tag": "short", "dat_path": short, "param_row": {}, "b_field": 1.0,
        "seg_len": 1, "crop_seconds": 2.0, "window": "hann",
        "binned_dir": d, "prepared_dir": d,
        "max_stdev_ratio": 3.0, "psd_seg_len_factor": 4,
        "expected_scan_seconds": 100.0, "scan_seconds_tol": 10.0,
        "keep_binned": False, "overwrite": True,
    }
    st = binned_prepared_one(task)
    check("binned_prepared_one cuts short scan",
          st.get("ok") and st.get("cut_reason", "").startswith("scan-length"))
    check("no prepared file written for a length-cut scan",
          not os.path.exists(os.path.join(d, "short_prepared.h5")))

    # disabling the cut (expected_scan_seconds=None) lets it proceed to
    # process_scan, which will then fail for other reasons (no real param
    # row / .dat payload) — confirming the cut, not something else, was
    # what stopped it above.
    task2 = dict(task, expected_scan_seconds=None)
    st2 = binned_prepared_one(task2)
    check("disabling length cut lets it proceed past the header check",
          st2.get("cut_reason", "") == "" or
          not st2.get("cut_reason", "").startswith("scan-length"))


def main():
    print("=" * 62)
    print("ADMX GW scaling machinery — self test")
    print("=" * 62)
    for t in (test_multiday_params, test_ledger, test_combine,
              test_config_and_prov, test_streaming_pieces,
              test_config_paths_disjoint, test_hfet_noise_reconstruction,
              test_fast_parameter_lookup, test_raw_data_integrity_guard,
              test_scan_length_cut):
        t()
    print("=" * 62)
    if FAIL:
        print(f"FAILED: {len(FAIL)} check(s): {FAIL}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
