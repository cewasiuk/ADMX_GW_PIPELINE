from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def _safe(fn, default=""):
    try:
        return fn()
    except Exception:
        return default


def git_hash(repo_dir: str | Path = ".") -> str:
    def _run():
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir), stderr=subprocess.DEVNULL,
        )
        dirty = subprocess.call(
            ["git", "diff", "--quiet"], cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
        )
        tag = out.decode().strip()
        return tag + ("-dirty" if dirty else "")
    return _safe(_run, "nogit")


def file_sha256(path: str | Path) -> str:
    def _run():
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    return _safe(_run, "nohash")


def dict_sha256(d: dict) -> str:
    blob = json.dumps(d, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def package_versions() -> dict:
    vers = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "h5py", "scipy", "pycbc"):
        try:
            mod = __import__(name)
            vers[name] = getattr(mod, "__version__", "?")
        except Exception:
            vers[name] = "absent"
    return vers


def build_provenance(run_definition: str, config_dict: dict,
                     repo_dir: str | Path = ".") -> dict:
    """Assemble the full provenance record for a run."""
    return {
        "git_hash": git_hash(repo_dir),
        "config_hash": dict_sha256(config_dict),
        "run_definition": str(run_definition),
        "run_definition_sha256": file_sha256(run_definition),
        "packages": package_versions(),
    }


def stamp_h5_attrs(h5_group, provenance: dict) -> None:
    """Write flat provenance keys onto an open h5py group/file's .attrs."""
    h5_group.attrs["prov_git_hash"] = provenance.get("git_hash", "")
    h5_group.attrs["prov_config_hash"] = provenance.get("config_hash", "")
    h5_group.attrs["prov_rundef_sha256"] = provenance.get("run_definition_sha256", "")
    h5_group.attrs["prov_packages"] = json.dumps(provenance.get("packages", {}))
