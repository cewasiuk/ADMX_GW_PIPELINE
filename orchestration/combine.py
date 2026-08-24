from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("orchestration.combine")


def _rho_threshold(n_independent_samples: int, target_false_alarms: float,
                   sigma_eff: float) -> float:

    p_fa = target_false_alarms / max(1, n_independent_samples)
    p_fa = min(max(p_fa, 1e-300), 0.5)
    return float(sigma_eff * np.sqrt(-2.0 * np.log(p_fa)))


def load_nibble_results(mf_h5: str | Path) -> dict:

    import h5py
    with h5py.File(mf_h5, "r") as hf:
        d = {
            "peak_snrs": hf["peak_snrs"][:],
            "h0_limits": hf["h0_limits"][:],
            "f0_hz": hf["f0_hz"][:],
            "is_candidate": hf["is_candidate"][:].astype(bool),
            "scan_labels": [s.decode() if isinstance(s, bytes) else s
                            for s in hf["scan_labels"][:]],
            "nibble": hf.attrs.get("nibble", str(Path(mf_h5).stem)),
            "sigma_eff": float(hf.attrs.get("sigma_eff", 1.0)),
            "rho_thresh": float(hf.attrs.get("snr_threshold", np.nan)),
        }
        d["snr_per_h0sq"] = (hf["snr_per_h0sq"][:] if "snr_per_h0sq" in hf
                             else (d["rho_thresh"] / d["h0_limits"])**2)
        d["ts_utc"] = ([s.decode() if isinstance(s, bytes) else s
                        for s in hf["ts_utc"][:]] if "ts_utc" in hf
                       else ["" for _ in d["f0_hz"]])
        d["n_samp"] = int(hf.attrs.get("n_scans", len(d["f0_hz"])))
    return d


def combine_run(mf_h5_paths: list[str | Path],
                bin_width_hz: float = 35_000.0,
                target_false_alarms: float = 1.0,
                include_candidates: bool = False) -> dict:

    all_f0, all_s, all_cand, all_lbl, all_ts = [], [], [], [], []
    sigmas, n_scan_total, n_samp_est = [], 0, []
    per_nibble = []

    for p in mf_h5_paths:
        d = load_nibble_results(p)
        per_nibble.append({"nibble": d["nibble"], "n": len(d["f0_hz"]),
                           "rho_thresh": d["rho_thresh"],
                           "sigma_eff": d["sigma_eff"],
                           "n_candidates": int(d["is_candidate"].sum())})
        sigmas.append(d["sigma_eff"])
        n_scan_total += len(d["f0_hz"])
        # estimate independent samples in this nibble from stored count
        n_samp_est.append(d["n_samp"])
        for i in range(len(d["f0_hz"])):
            if d["is_candidate"][i] and not include_candidates:
                all_cand.append((d["scan_labels"][i], float(d["f0_hz"][i]),
                                 float(d["peak_snrs"][i]), d["nibble"]))
                continue
            all_f0.append(float(d["f0_hz"][i]))
            all_s.append(float(d["snr_per_h0sq"][i]))
            all_lbl.append(d["scan_labels"][i])
            all_ts.append(d["ts_utc"][i])

    if not all_f0:
        raise RuntimeError("No non-candidate scans to combine.")

    all_f0 = np.array(all_f0)
    all_s = np.array(all_s)
    sigma_eff = float(np.median(sigmas)) if sigmas else 1.0

    # global combined threshold 
    total_independent = int(sum(n_samp_est)) or n_scan_total
    rho_c = _rho_threshold(total_independent, target_false_alarms, sigma_eff)

    # ---- frequency binning + inverse-sensitivity combination ----
    f_lo, f_hi = all_f0.min(), all_f0.max()
    n_bins = max(1, int(np.ceil((f_hi - f_lo) / bin_width_hz)))
    edges = f_lo + bin_width_hz * np.arange(n_bins + 1)
    which = np.clip(np.digitize(all_f0, edges) - 1, 0, n_bins - 1)

    centers = 0.5 * (edges[:-1] + edges[1:])
    S_b = np.zeros(n_bins)
    n_b = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = which == b
        n_b[b] = int(m.sum())
        S_b[b] = all_s[m].sum()

    with np.errstate(divide="ignore"):
        h0_b = np.where(S_b > 0, rho_c / np.sqrt(S_b), np.nan)

    populated = n_b > 0
    best_i = int(np.nanargmin(np.where(populated, h0_b, np.inf)))

    return {
        "bin_center_hz": centers,
        "bin_edges_hz": edges,
        "n_scans_per_bin": n_b,
        "h0_limit": h0_b,
        "populated": populated,
        "rho_combined": rho_c,
        "sigma_eff": sigma_eff,
        "total_scans": int(len(all_f0)),
        "total_independent_samples": total_independent,
        "n_candidates_held_out": len(all_cand),
        "candidates": all_cand,
        "per_nibble": per_nibble,
        "best_h0": float(h0_b[best_i]),
        "best_freq_hz": float(centers[best_i]),
        "freq_coverage_hz": (float(f_lo), float(f_hi)),
        # sidereal hook payload (see sidereal_grouping)
        "_scan_f0": all_f0, "_scan_ts": all_ts, "_scan_s": all_s,
    }


def write_combined(result: dict, out_dir: str | Path,
                   provenance: Optional[dict] = None) -> dict:
    """Write combined_limit.csv (+ .h5) and a candidates.csv. Returns paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "run1b_combined_limit.csv"
    cand_path = out_dir / "run1b_candidates.csv"
    h5_path = out_dir / "run1b_combined_limit.h5"

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["freq_center_MHz", "n_scans", "h0_limit", "populated"])
        for c, n, h0, pop in zip(result["bin_center_hz"],
                                 result["n_scans_per_bin"],
                                 result["h0_limit"], result["populated"]):
            w.writerow([f"{c/1e6:.6f}", int(n),
                        (f"{h0:.6e}" if np.isfinite(h0) else ""), int(pop)])

    with open(cand_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scan_label", "f0_MHz", "peak_snr", "nibble"])
        for lbl, f0, snr, nib in result["candidates"]:
            w.writerow([lbl, f"{f0/1e6:.6f}", f"{snr:.3f}", nib])

    try:
        import h5py
        with h5py.File(h5_path, "w") as hf:
            hf.create_dataset("bin_center_hz", data=result["bin_center_hz"])
            hf.create_dataset("h0_limit", data=result["h0_limit"])
            hf.create_dataset("n_scans_per_bin", data=result["n_scans_per_bin"])
            hf.attrs["rho_combined"] = result["rho_combined"]
            hf.attrs["sigma_eff"] = result["sigma_eff"]
            hf.attrs["best_h0"] = result["best_h0"]
            hf.attrs["best_freq_hz"] = result["best_freq_hz"]
            hf.attrs["total_scans"] = result["total_scans"]
            hf.attrs["n_candidates_held_out"] = result["n_candidates_held_out"]
            if provenance:
                from .provenance import stamp_h5_attrs
                stamp_h5_attrs(hf, provenance)
    except Exception as exc:
        log.warning("combined h5 write skipped: %s", exc)
        h5_path = None

    return {"csv": str(csv_path), "candidates_csv": str(cand_path),
            "h5": (str(h5_path) if h5_path else None)}



def sidereal_grouping(result: dict, n_lst_bins: int = 24) -> dict:

    from datetime import datetime, timezone
    ts = result.get("_scan_ts", [])
    s = result.get("_scan_s", [])
    # approximate Greenwich sidereal time fraction of day (good to ~minutes)
    groups: dict[int, dict] = {}
    for t_iso, s_j in zip(ts, s):
        if not t_iso:
            continue
        try:
            dt = datetime.fromisoformat(t_iso).astimezone(timezone.utc)
        except Exception:
            continue
        # crude LST proxy: sidereal day = 23.9345 h; phase from UTC seconds
        secs = dt.hour * 3600 + dt.minute * 60 + dt.second
        lst_frac = ((secs / 86400.0) * (86400.0 / 86164.0)) % 1.0
        b = int(lst_frac * n_lst_bins) % n_lst_bins
        g = groups.setdefault(b, {"n": 0, "sum_s": 0.0})
        g["n"] += 1
        g["sum_s"] += float(s_j)
    return groups
