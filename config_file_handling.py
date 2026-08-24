from __future__ import annotations

import os
import re
import glob
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import pytz
import yaml

from hfet_noise import HfetNoiseTable, load_hfet_noise_table

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Filename pattern
# ---------------------------------------------------------------------------
# Matches: admx_data_2018_05_19_23_24_49_channel_1.dat
#          admx_data_2018_05_19_23_24_49_channel_1_binned.h5   (processed)
_FILENAME_RE = re.compile(
    r"admx_data_"
    r"(?P<year>\d{4})_(?P<month>\d{2})_(?P<day>\d{2})_"
    r"(?P<hour>\d{2})_(?P<min>\d{2})_(?P<sec>\d{2})"
    r"_channel_(?P<channel>\d+)"
)

# UTC offset assumed for ADMX Run 1B filenames (US/Pacific)
_PACIFIC_TZ = pytz.timezone("US/Pacific")


# ---------------------------------------------------------------------------
# parse_filename_timestamp (UTC time convention)
# ---------------------------------------------------------------------------
def parse_filename_timestamp(filename: str) -> Optional[datetime]:

    stem = Path(filename).stem
    m = _FILENAME_RE.search(stem)
    if not m:
        log.warning("Could not parse timestamp from filename: %s", filename)
        return None

    naive_dt = datetime(
        int(m.group("year")), int(m.group("month")), int(m.group("day")),
        int(m.group("hour")), int(m.group("min")), int(m.group("sec")),
    )
    # Localise to Pacific then convert to UTC
    # May need to change depending on where run from
    local_dt = _PACIFIC_TZ.localize(naive_dt)
    return local_dt.astimezone(timezone.utc)


def parse_filename_channel(filename: str) -> Optional[int]:

    m = _FILENAME_RE.search(Path(filename).stem)
    return int(m.group("channel")) if m else None


# ---------------------------------------------------------------------------
# find_parameter_row  (fixes str.contains substring-match bug)
# ---------------------------------------------------------------------------
def _normalise_tag(s: str) -> str:

    s = Path(s).name                     # basename only
    for ext in (".dat", ".h5"):
        if s.endswith(ext):
            s = s[: -len(ext)]
    for suffix in ("_binned", "_prepared"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def build_parameter_index(df: pd.DataFrame) -> dict:
    norm = df["Filename_Tag"].astype(str).map(_normalise_tag)
    # keep the FIRST match if a tag somehow repeats, mirroring the old
    # find_parameter_row behaviour of using matches.iloc[0]
    index: dict = {}
    for pos, tag in enumerate(norm):
        if tag not in index:
            index[tag] = pos
    return index


def lookup_parameter_row(df: pd.DataFrame, index: dict,
                         filename: str) -> Optional[pd.Series]:
    query_tag = _normalise_tag(filename)
    pos = index.get(query_tag)
    if pos is None:
        log.debug("No parameter row for tag '%s' (normalised from '%s')",
                  query_tag, filename)
        return None
    return df.iloc[pos]


def find_parameter_row(df: pd.DataFrame, filename: str) -> Optional[pd.Series]:

    query_tag = _normalise_tag(filename)
    df_tags_norm = df["Filename_Tag"].astype(str).map(_normalise_tag)

    matches = df[df_tags_norm == query_tag]
    if len(matches) == 0:
        log.debug("No parameter row for tag '%s' (normalised from '%s')",
                  query_tag, filename)
        return None
    if len(matches) > 1:
        log.warning(
            "Multiple parameter rows matched tag '%s'; using first.", query_tag
        )
    return matches.iloc[0]


# ---------------------------------------------------------------------------
# Cut functions
# ---------------------------------------------------------------------------
def _ensure_aware(dt: datetime, tz=_PACIFIC_TZ) -> datetime:
    """Make a datetime timezone-aware if it is not already."""
    if dt.tzinfo is None:
        return tz.localize(dt)
    return dt


def is_timestamp_cut(
    timestamp_cut_yaml: list, target_time: datetime
) -> tuple[bool, str]:

    target = _ensure_aware(target_time)
    for cut in timestamp_cut_yaml:
        start = _ensure_aware(cut["start_time"])
        stop = _ensure_aware(cut["stop_time"])
        if start < target < stop:
            return True, f"timestamp_cut: {cut['why']}"
    return False, ""


def is_frequency_cut(
    frequency_cut_yaml,
    target_time: datetime,
    target_frequency_hz: float,
) -> tuple[bool, str]:

    # YAML frequency_cuts may be an empty dict when no cuts defined
    if not frequency_cut_yaml or not isinstance(frequency_cut_yaml, list):
        return False, ""

    target = _ensure_aware(target_time)
    for cut in frequency_cut_yaml:
        start = _ensure_aware(cut["start_time"])
        stop = _ensure_aware(cut["stop_time"])
        f_start = float(cut["start_frequency"]) * 1e6  # MHz → Hz
        f_stop = float(cut["stop_frequency"]) * 1e6
        if start < target < stop and f_start < target_frequency_hz < f_stop:
            return True, f"frequency_cut: {cut['why']}"
    return False, ""


# ---------------------------------------------------------------------------
# get_output_path  (replaces get_intermediate_data_file_name)
# ---------------------------------------------------------------------------
def get_output_path(nibble_config: dict, label: str) -> Path:

    data_dir = Path(os.path.expandvars(nibble_config["data_directory"]))
    prefix = nibble_config["file_prefix"]
    return data_dir / f"{prefix}_{label}"


# ---------------------------------------------------------------------------
# glob_hr_dat_files  (new – enables full automation)
# ---------------------------------------------------------------------------
def glob_hr_dat_files(
    hr_root: str | Path,
    nibble_config: Optional[dict] = None,
    channel: int = 1,
) -> list[Path]:

    # When a nibble window is given AND hr_root is laid out as YYYY_MM_DD day
    # folders (the real /pnfs layout), enumerate ONLY the in-window day folders.

    if nibble_config is not None:
        day_scoped = glob_hr_dat_files_by_day(hr_root, nibble_config, channel)
        if day_scoped is not None:
            return day_scoped

    pattern = str(Path(hr_root) / "**" / f"admx_data_*_channel_{channel}.dat")
    all_files = sorted(Path(p) for p in glob.glob(pattern, recursive=True))

    if nibble_config is None:
        return all_files

    t_start = _ensure_aware(nibble_config["start_time"])
    t_stop = _ensure_aware(nibble_config["stop_time"])

    filtered = []
    for f in all_files:
        ts = parse_filename_timestamp(f.name)
        if ts is None:
            continue
        if t_start <= ts <= t_stop:
            filtered.append(f)

    log.info(
        "glob_hr_dat_files: %d / %d files in nibble window [%s, %s]",
        len(filtered), len(all_files), t_start.isoformat(), t_stop.isoformat(),
    )
    return filtered


# ---------------------------------------------------------------------------
# glob_hr_dat_files_by_day  (new – pnfs/dCache-friendly discovery)
# ---------------------------------------------------------------------------
def _days_in_window(start_time: datetime, stop_time: datetime) -> list:

    from datetime import timedelta
    d0 = _ensure_aware(start_time).astimezone(_PACIFIC_TZ).date()
    d1 = _ensure_aware(stop_time).astimezone(_PACIFIC_TZ).date()
    out, d = [], d0
    while d <= d1:
        out.append(d)
        d += timedelta(days=1)
    return out


def glob_hr_dat_files_by_day(
    hr_root: str | Path,
    nibble_config: dict,
    channel: int = 1,
):
    """
    Discover .dat files by visiting ONLY the ``YYYY_MM_DD`` day folders that
    fall inside the nibble window, globbing (non-recursively) inside each.

    This is the discovery path used on ``/pnfs`` where a recursive walk of the
    whole tree is prohibitively slow.  Returns ``None`` (so the caller can fall
    back to a recursive glob) if *hr_root* has no day folders matching the
    window at all — e.g. a flat test directory.
    """
    hr_root = Path(os.path.expandvars(str(hr_root)))
    t_start = _ensure_aware(nibble_config["start_time"])
    t_stop = _ensure_aware(nibble_config["stop_time"])

    found_any_day = False
    out: list[Path] = []
    for d in _days_in_window(t_start, t_stop):
        day_dir = hr_root / d.strftime("%Y_%m_%d")
        if not day_dir.is_dir():
            continue
        found_any_day = True
        for p in sorted(day_dir.glob(f"admx_data_*_channel_{channel}.dat")):
            ts = parse_filename_timestamp(p.name)
            if ts is not None and t_start <= ts <= t_stop:
                out.append(p)

    if not found_any_day:
        return None  # not a day-folder layout; caller falls back to recursive
    log.info("glob_hr_dat_files_by_day: %d files across %d in-window days",
             len(out), len(_days_in_window(t_start, t_stop)))
    return out


# ---------------------------------------------------------------------------
# discover_record_files  (new – enables multi-day parameter loading)
# ---------------------------------------------------------------------------
_RECORD_RE = re.compile(r"record_(?P<year>\d{4})_(?P<month>\d{2})_(?P<day>\d{2})\.txt$")


def discover_record_files(
    param_dir: str | Path,
    start_time: datetime,
    stop_time: datetime,
) -> list[Path]:

    param_dir = Path(os.path.expandvars(str(param_dir)))
    if not param_dir.exists():
        return []

    start_day = _ensure_aware(start_time).astimezone(_PACIFIC_TZ).date()
    stop_day = _ensure_aware(stop_time).astimezone(_PACIFIC_TZ).date()

    # Fast path: records are named canonically, so try the exact path for each

    direct = []
    for d in _days_in_window(start_time, stop_time):
        cand = param_dir / f"record_{d.strftime('%Y_%m_%d')}.txt"
        if cand.is_file():
            direct.append(cand)
    if direct:
        return direct

    # Fallback: recursively search (records nested in sub-folders, odd names).
    hits: list[tuple] = []
    for p in param_dir.rglob("record_*.txt"):
        m = _RECORD_RE.search(p.name)
        if not m:
            continue
        d = datetime(
            int(m.group("year")), int(m.group("month")), int(m.group("day"))
        ).date()
        if start_day <= d <= stop_day:
            hits.append((d, p))

    hits.sort(key=lambda t: t[0])
    return [p for _, p in hits]


# ---------------------------------------------------------------------------
# RunConfig  –  parsed, validated YAML wrapper
# ---------------------------------------------------------------------------

#: Columns expected in every ADMX parameter text file.
PARAMETER_COLUMNS = [
    "Start_Frequency",          # MHz
    "Stop_Frequency",           # MHz
    "Digitizer_Log_ID",
    "Integration_Time",         # seconds
    "Filename_Tag",
    "Quality_Factor",
    "Cavity_Resonant_Frequency", # MHz
    "JPA_SNR",                  # dB
    "Thfet",                    # K
    "Attenuation",              # dB
    "Reflection",               # β (coupling)
    "Transmission",
]

#: Columns in the reduced 9-column record format currently produced at
#: Fermilab (/exp/admx/data/Records). Missing Thfet/Attenuation/Transmission
#: relative to PARAMETER_COLUMNS -- Thfet and Attenuation are restored via
#: HfetNoiseTable interpolation in _read_one_param_file; Transmission is not
#: used by ScanParameters.from_dataframe_row so it's left as NaN.
PARAMETER_COLUMNS_REDUCED = [
    "Start_Frequency",          # MHz
    "Stop_Frequency",           # MHz
    "Digitizer_Log_ID",
    "Integration_Time",         # seconds
    "Filename_Tag",
    "Quality_Factor",
    "Cavity_Resonant_Frequency", # MHz
    "JPA_SNR",                  # dB  (called jpa_mean in the ADMX generator)
    "Reflection",               # β (coupling)
]


@dataclass
class RunConfig:


    yaml_path: Path
    _raw: dict = field(repr=False)

    # ---- construction ---------------------------------------------------
    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "RunConfig":

        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Run definition not found: {yaml_path}")
        with open(yaml_path, "r") as fh:
            raw = yaml.load(fh, Loader=yaml.Loader)
        return cls(yaml_path=yaml_path, _raw=raw)

    # ---- nibble access --------------------------------------------------
    @property
    def nibble_names(self) -> list[str]:

        return sorted(self._raw.get("nibbles", {}).keys())

    def nibble(self, name: str) -> dict:

        nibbles = self._raw.get("nibbles", {})
        if name not in nibbles:
            raise KeyError(
                f"Nibble '{name}' not found. Available: {list(nibbles.keys())}"
            )
        return nibbles[name]

    @property
    def active_nibbles(self) -> list[str]:

        act = self._raw.get("active_nibbles")
        return list(act) if act else self.nibble_names

    def record_files(
        self,
        nibble_name: str,
        param_dir: Optional[str | Path] = None,
    ) -> list[Path]:
        cfg = self.nibble(nibble_name)
        if param_dir is None:
            param_dir = cfg["data_directory"]
        return discover_record_files(param_dir, cfg["start_time"], cfg["stop_time"])

    # ---- global cuts ----------------------------------------------------
    @property
    def timestamp_cuts(self) -> list:
        return self._raw.get("timestamp_cuts", [])

    @property
    def frequency_cuts(self):
        return self._raw.get("frequency_cuts", {})

    @property
    def parameter_cuts(self) -> dict:
        return self._raw.get("parameter_cuts", {})

    # ---- helpers --------------------------------------------------------
    def b_field(self, nibble_name: str) -> float:

        return float(self.nibble(nibble_name)["Bfield"])

    def dat_files(
        self,
        nibble_name: str,
        hr_root: str | Path,
        channel: int = 1,
    ) -> list[Path]:

        return glob_hr_dat_files(
            hr_root,
            nibble_config=self.nibble(nibble_name),
            channel=channel,
        )

    def load_parameter_df(
        self,
        nibble_name: str,
        param_date: Optional[str] = None,
        param_dir: Optional[str | Path] = None,
        hfet_table: Optional[HfetNoiseTable] = None,
    ) -> pd.DataFrame:

        nibble_cfg = self.nibble(nibble_name)

        # ---- multi-day (scaling) mode ------------------------------------
        if param_date is None:
            if param_dir is None:
                param_dir = os.path.expandvars(nibble_cfg["data_directory"])
            record_paths = discover_record_files(
                param_dir,
                start_time=nibble_cfg["start_time"],
                stop_time=nibble_cfg["stop_time"],
            )
            if not record_paths:
                raise FileNotFoundError(
                    f"No record_YYYY_MM_DD.txt files found under '{param_dir}' "
                    f"in nibble '{nibble_name}' window "
                    f"[{nibble_cfg['start_time']} .. {nibble_cfg['stop_time']}]."
                )
            frames = [self._read_one_param_file(p, hfet_table=hfet_table)
                     for p in record_paths]
            df = pd.concat(frames, ignore_index=True)
            log.info(
                "load_parameter_df[%s]: %d record files -> %d scan rows",
                nibble_name, len(record_paths), len(df),
            )
            # Two record files could in principle list the same scan; keep the
            # first occurrence so downstream find_parameter_row stays 1:1.
            df = df.drop_duplicates(subset="Filename_Tag", keep="first")
            return df.reset_index(drop=True)

        # ---- single-day (legacy) mode ------------------------------------
        param_path = get_output_path(nibble_cfg, param_date + ".txt")
        if not param_path.exists():
            raise FileNotFoundError(f"Parameter file not found: {param_path}")
        return self._read_one_param_file(param_path, hfet_table=hfet_table)

    @staticmethod
    def _read_one_param_file(param_path: str | Path,
                             hfet_table: "HfetNoiseTable | None" = None) -> pd.DataFrame:

        # Records are tab-delimited and may carry a TRAILING tab (13 or 10
        # physical fields for 12 or 9 named columns). Reading with fixed
        # names would make pandas steal the first field as an index and
        # silently shift every column. Read positionally, drop any trailing
        # empty column, then name what's actually present.
        raw = pd.read_csv(param_path, delimiter="\t", header=None, index_col=False)
        # drop a fully-empty trailing column (the trailing-tab artifact)
        if raw.shape[1] > 0 and raw.iloc[:, -1].isna().all():
            raw = raw.iloc[:, :-1]
        n_cols = raw.shape[1]

        if n_cols == len(PARAMETER_COLUMNS):
            df = raw.copy()
            df.columns = PARAMETER_COLUMNS
        elif n_cols == len(PARAMETER_COLUMNS_REDUCED):
            if hfet_table is None:
                raise ValueError(
                    f"{param_path}: reduced 9-column record format detected "
                    "(no Thfet/Attenuation columns), but no HFET noise table "
                    "was provided. Pass hfet_table= (see "
                    "config_file_handling.HFET_NOISE_TABLE_PATH / "
                    "--hfet-noise-table) so T_sys can be computed correctly "
                    "-- refusing to silently produce invalid noise values."
                )
            df = raw.copy()
            df.columns = PARAMETER_COLUMNS_REDUCED
            f0 = df["Cavity_Resonant_Frequency"].astype(float).to_numpy()
            thfet, atten = hfet_table.lookup_array(f0)
            n_oor = hfet_table.out_of_range_count(f0)
            if n_oor:
                log.warning(
                    "%s: %d/%d scans have f0 outside the HFET table range "
                    "[%.1f, %.1f] MHz; clamped to nearest edge value.",
                    param_path, n_oor, len(f0), hfet_table.f_min, hfet_table.f_max,
                )
            df["Thfet"] = thfet
            df["Attenuation"] = atten
            df["Transmission"] = np.nan  # not present/needed in this format
            df = df[PARAMETER_COLUMNS]  # reorder to the canonical column set
        else:
            raise ValueError(
                f"{param_path}: unexpected column count {n_cols} "
                f"(expected {len(PARAMETER_COLUMNS_REDUCED)} or "
                f"{len(PARAMETER_COLUMNS)}). Record format may have changed; "
                "inspect the file before proceeding."
            )

        # Records store tags like  _data_2018_05_19_00_02_05_channel_1.dat
        # Prepend 'admx' and strip .dat so tags match on-disk filename stems:
        #   admx_data_2018_05_19_00_02_05_channel_1
        raw_tags = "admx" + df["Filename_Tag"].astype(str)
        df["Filename_Tag"] = raw_tags.str.replace(r"\.dat$", "", regex=True)
        return df

    def is_scan_cut(
        self,
        nibble_name: str,
        timestamp: datetime,
        frequency_hz: Optional[float] = None,
    ) -> tuple[bool, str]:

        cut, reason = is_timestamp_cut(self.timestamp_cuts, timestamp)
        if cut:
            return cut, reason
        if frequency_hz is not None:
            cut, reason = is_frequency_cut(
                self.frequency_cuts, timestamp, frequency_hz
            )
        return cut, reason

    def output_path(self, nibble_name: str, label: str) -> Path:
        """Build an output path for the given nibble and label."""
        return get_output_path(self.nibble(nibble_name), label)

    def __repr__(self) -> str:
        return (
            f"RunConfig(yaml='{self.yaml_path.name}', "
            f"nibbles={self.nibble_names})"
        )