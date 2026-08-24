
# Loads the ADMX ``run1b_combined_hfet_noise.yml`` table and reproduces the
# exact per-scan frequency interpolation the original record-generation script
# (``writeMetaData``, HiRes-Run1B) used when it baked ``Thfet`` and
# ``Attenuation`` into the 12-column parameter files:

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

log = logging.getLogger("hfet_noise")


class HfetNoiseTable:


    def __init__(self, freqs_mhz: np.ndarray, hfet_noise_k: np.ndarray,
                 cavity_jpa_loss_db: np.ndarray, source_path: str):
        self.freqs_mhz = freqs_mhz
        self.hfet_noise_k = hfet_noise_k
        self.cavity_jpa_loss_db = cavity_jpa_loss_db
        self.source_path = source_path
        self.f_min = float(freqs_mhz.min())
        self.f_max = float(freqs_mhz.max())

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HfetNoiseTable":
        path = str(path)
        with open(path, "r") as fh:
            data = yaml.safe_load(fh)

        hfet_noise = data["hfet_noise"]
        cavity_jpa_loss = data["cavity_jpa_loss"]
        if set(hfet_noise.keys()) != set(cavity_jpa_loss.keys()):
            raise ValueError(
                f"{path}: hfet_noise and cavity_jpa_loss have different "
                "frequency keys -- table is malformed."
            )

        freqs = np.array(sorted(hfet_noise.keys()), dtype=float)
        hn = np.array([hfet_noise[f][0] for f in freqs])
        cjl = np.array([cavity_jpa_loss[f][0] for f in freqs])
        log.info("Loaded HFET noise table %s: %d points, %.1f-%.1f MHz",
                 path, len(freqs), freqs.min(), freqs.max())
        return cls(freqs, hn, cjl, source_path=path)

    def lookup(self, f0_mhz: float) -> tuple[float, float]:

        thfet = float(np.interp(f0_mhz, self.freqs_mhz, self.hfet_noise_k))
        atten = float(np.interp(f0_mhz, self.freqs_mhz, self.cavity_jpa_loss_db))
        return thfet, atten

    def lookup_array(self, f0_mhz_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised lookup for a whole column of frequencies at once."""
        thfet = np.interp(f0_mhz_array, self.freqs_mhz, self.hfet_noise_k)
        atten = np.interp(f0_mhz_array, self.freqs_mhz, self.cavity_jpa_loss_db)
        return thfet, atten

    def out_of_range_count(self, f0_mhz_array: np.ndarray) -> int:
        """How many frequencies fall outside the table (clamped, not interpolated)."""
        arr = np.asarray(f0_mhz_array, dtype=float)
        return int(np.sum((arr < self.f_min) | (arr > self.f_max)))


@lru_cache(maxsize=4)
def _load_cached(path: str) -> HfetNoiseTable:
    return HfetNoiseTable.from_yaml(path)


def load_hfet_noise_table(path: str | Path) -> HfetNoiseTable:
    """Load (and cache) an HFET noise table by path. Safe to call per-file."""
    return _load_cached(str(path))
