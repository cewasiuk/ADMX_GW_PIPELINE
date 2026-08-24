from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Optional

STAGES = ["none", "binned", "prepared", "mf", "done"]
_STAGE_RANK = {s: i for i, s in enumerate(STAGES)}


_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    filename_tag   TEXT PRIMARY KEY,   -- admx_data_..._channel_N (bare stem)
    nibble         TEXT,
    channel        INTEGER,
    ts_utc         TEXT,               -- ISO8601 UTC from filename
    day            TEXT,               -- YYYY_MM_DD
    stage          TEXT DEFAULT 'none',
    cut            INTEGER DEFAULT 0,  -- 1 if excluded by any cut
    cut_reason     TEXT DEFAULT '',
    peak_snr       REAL,
    rayleigh_sigma REAL,
    snr_per_h0sq   REAL,
    n_samp         INTEGER,
    h0_limit       REAL,
    f0_hz          REAL,
    sigma_eff      REAL,
    -- extended per-scan metrics for paper analysis (added schema v2):
    template_sigma REAL,               -- pycbc optimal-SNR template norm
    t_peak_sec     REAL,               -- time of peak |SNR| within the scan
    q_factor       REAL,               -- cavity Q for this scan
    coupling       REAL,               -- reflection/beta coupling
    tsys_kelvin    REAL,               -- reconstructed system noise temperature
    integration_s  REAL,               -- scan integration time (exposure)
    error          TEXT DEFAULT '',
    updated_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_scans_nibble ON scans(nibble);
CREATE INDEX IF NOT EXISTS idx_scans_stage  ON scans(stage);

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL,
    git_hash    TEXT,
    config_hash TEXT,
    rundef_sha  TEXT,
    note        TEXT
);
"""


#: extended metric columns added after v1; migrated into old ledgers on open.
_EXTRA_COLUMNS = {
    "template_sigma": "REAL",
    "t_peak_sec": "REAL",
    "q_factor": "REAL",
    "coupling": "REAL",
    "tsys_kelvin": "REAL",
    "integration_s": "REAL",
}


class Ledger:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(_SCHEMA)
            # Migrate older ledgers: CREATE TABLE IF NOT EXISTS won't add new
            # columns to a table that already exists, so add any missing ones.
            existing = {r["name"] for r in con.execute("PRAGMA table_info(scans)")}
            for col, coltype in _EXTRA_COLUMNS.items():
                if col not in existing:
                    con.execute(f"ALTER TABLE scans ADD COLUMN {col} {coltype}")

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=30.0)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            yield con
            con.commit()
        finally:
            con.close()

    # ---- run bookkeeping ----------------------------------------------
    def start_run(self, provenance: dict, note: str = "") -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO runs(started_at, git_hash, config_hash, rundef_sha, note)"
                " VALUES (?,?,?,?,?)",
                (time.time(), provenance.get("git_hash", ""),
                 provenance.get("config_hash", ""),
                 provenance.get("run_definition_sha256", ""), note),
            )
            return int(cur.lastrowid)

    # ---- registration --------------------------------------------------
    def register_scans(self, rows: Iterable[dict]) -> int:

        now = time.time()
        n = 0
        with self._connect() as con:
            for r in rows:
                con.execute(
                    "INSERT OR IGNORE INTO scans"
                    "(filename_tag,nibble,channel,ts_utc,day,stage,updated_at)"
                    " VALUES (?,?,?,?,?, 'none', ?)",
                    (r["filename_tag"], r["nibble"], r.get("channel"),
                     r.get("ts_utc"), r.get("day"), now),
                )
                n += 1
        return n

    # ---- queries -------------------------------------------------------
    def pending(self, nibble: str, up_to_stage: str) -> list[str]:

        rank = _STAGE_RANK[up_to_stage]
        with self._connect() as con:
            cur = con.execute(
                "SELECT filename_tag FROM scans WHERE nibble=? AND cut=0 "
                "AND (error='' OR error IS NULL) ORDER BY ts_utc", (nibble,),
            )
            tags = []
            for row in cur.fetchall():
                # re-check stage rank per row (SQLite can't rank text easily)
                s = con.execute(
                    "SELECT stage FROM scans WHERE filename_tag=?",
                    (row["filename_tag"],)).fetchone()["stage"]
                if _STAGE_RANK.get(s, 0) < rank:
                    tags.append(row["filename_tag"])
            return tags

    def tags_at_least(self, nibble: str, stage: str) -> list[str]:

        rank = _STAGE_RANK[stage]
        with self._connect() as con:
            cur = con.execute(
                "SELECT filename_tag, stage FROM scans WHERE nibble=? AND cut=0",
                (nibble,))
            return [r["filename_tag"] for r in cur.fetchall()
                    if _STAGE_RANK.get(r["stage"], 0) >= rank]

    # ---- writes (main process only) -----------------------------------
    def advance(self, tag: str, stage: str, **fields) -> None:

        with self._connect() as con:
            cur = con.execute("SELECT stage FROM scans WHERE filename_tag=?", (tag,))
            row = cur.fetchone()
            new_rank = _STAGE_RANK[stage]
            cur_rank = _STAGE_RANK.get(row["stage"], 0) if row else 0
            final_stage = stage if new_rank >= cur_rank else row["stage"]
            sets = ["stage=?", "updated_at=?"]
            vals = [final_stage, time.time()]
            for k in ("peak_snr", "rayleigh_sigma", "snr_per_h0sq",
                      "n_samp", "h0_limit", "f0_hz", "sigma_eff",
                      "template_sigma", "t_peak_sec", "q_factor",
                      "coupling", "tsys_kelvin", "integration_s"):
                if k in fields and fields[k] is not None:
                    sets.append(f"{k}=?")
                    vals.append(float(fields[k]))
            vals.append(tag)
            con.execute(f"UPDATE scans SET {', '.join(sets)} WHERE filename_tag=?", vals)

    def done_metrics(self, nibble: str) -> list[dict]:

        with self._connect() as con:
            cur = con.execute(
                "SELECT filename_tag, peak_snr, rayleigh_sigma, snr_per_h0sq, "
                "n_samp, f0_hz, ts_utc, template_sigma, t_peak_sec, q_factor, "
                "coupling, tsys_kelvin, integration_s "
                "FROM scans WHERE nibble=? AND stage='done' "
                "AND cut=0 AND peak_snr IS NOT NULL", (nibble,))
            return [dict(r) for r in cur.fetchall()]

    def resolved_tags(self, nibble: str) -> set:

        with self._connect() as con:
            cur = con.execute(
                "SELECT filename_tag FROM scans "
                "WHERE nibble=? AND (stage='done' OR cut=1)", (nibble,))
            return {r["filename_tag"] for r in cur.fetchall()}

    def mark_cut(self, tag: str, reason: str) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE scans SET cut=1, cut_reason=?, updated_at=? WHERE filename_tag=?",
                (reason, time.time(), tag))

    def mark_error(self, tag: str, msg: str) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE scans SET error=?, updated_at=? WHERE filename_tag=?",
                (str(msg)[:500], time.time(), tag))

    def mark_error_many(self, tags: Iterable[str], msg: str) -> int:

        now = time.time()
        tags = list(tags)
        with self._connect() as con:
            con.executemany(
                "UPDATE scans SET error=?, updated_at=? WHERE filename_tag=?",
                [(str(msg)[:500], now, t) for t in tags])
        return len(tags)

    def clear_error(self, tag: str) -> None:
        with self._connect() as con:
            con.execute("UPDATE scans SET error='' WHERE filename_tag=?", (tag,))

    # ---- reporting -----------------------------------------------------
    def summary(self, nibble: Optional[str] = None) -> dict:
        where = "WHERE nibble=?" if nibble else ""
        args = (nibble,) if nibble else ()
        with self._connect() as con:
            total = con.execute(f"SELECT COUNT(*) c FROM scans {where}", args).fetchone()["c"]
            cut = con.execute(
                f"SELECT COUNT(*) c FROM scans {where}{' AND' if where else 'WHERE'} cut=1",
                args).fetchone()["c"]
            err = con.execute(
                f"SELECT COUNT(*) c FROM scans {where}{' AND' if where else 'WHERE'} "
                f"error!='' AND error IS NOT NULL", args).fetchone()["c"]
            by_stage = {}
            cur = con.execute(
                f"SELECT stage, COUNT(*) c FROM scans {where} GROUP BY stage", args)
            for r in cur.fetchall():
                by_stage[r["stage"]] = r["c"]
        return {"nibble": nibble or "ALL", "total": total, "cut": cut,
                "errors": err, "by_stage": by_stage}

    def print_summary(self, nibbles: Optional[list[str]] = None) -> None:
        targets = nibbles or [None]
        for nb in targets:
            s = self.summary(nb)
            stages = "  ".join(f"{k}={v}" for k, v in sorted(
                s["by_stage"].items(), key=lambda kv: _STAGE_RANK.get(kv[0], 99)))
            print(f"[{s['nibble']:>16}] total={s['total']:>6}  cut={s['cut']:>5}  "
                  f"err={s['errors']:>4}  | {stages}")
