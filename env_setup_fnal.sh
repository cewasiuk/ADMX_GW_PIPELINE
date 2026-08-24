#!/usr/bin/env bash
# ===========================================================================
# env_setup_fnal.sh  —  build the ADMX GW pipeline Python environment
#
# SAFE TO `source`: it never uses `set -e`, so a failure prints a message and
# returns instead of closing your SSH session.
#
# Usage:
#   export ADMX_ENV_PREFIX=/some/writable/dir/with/space/admxgw   # REQUIRED
#   source env_setup_fnal.sh
#
# Pick ADMX_ENV_PREFIX somewhere you can WRITE and that has a few GB free.
# Candidates (check first with `df -h <dir>` and try `touch <dir>/x`):
#   - your nashome home (only if `quota -s` shows several GB free)
#   - a project/app/data area you've been given
#   - /pnfs/admx/scratch/users/$USER  (only if it exists AND is writable)
# ===========================================================================

# ---- pick / validate the target prefix ------------------------------------
ENV_PREFIX="${ADMX_ENV_PREFIX:-}"
if [ -z "$ENV_PREFIX" ]; then
  echo "!! Set ADMX_ENV_PREFIX first, e.g.:"
  echo "     export ADMX_ENV_PREFIX=\$HOME/admxgw_env"
  echo "   then:  source env_setup_fnal.sh"
  return 2 2>/dev/null || exit 2
fi

PARENT="$(dirname "$ENV_PREFIX")"
echo ">>> Target conda env prefix: $ENV_PREFIX"
mkdir -p "$PARENT" 2>/dev/null
if [ ! -w "$PARENT" ]; then
  echo "!! Cannot write to '$PARENT' (permission denied or missing)."
  echo "   Choose a writable ADMX_ENV_PREFIX and re-source. To find space:"
  echo "     quota -s ; df -h \"$PARENT\" ; touch \"$PARENT/.wtest\" && echo OK && rm -f \"$PARENT/.wtest\""
  return 3 2>/dev/null || exit 3
fi

# ---- locate or install conda ----------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
  echo ">>> No conda on PATH. Installing Miniforge under $PARENT/miniforge ..."
  MF_DIR="$PARENT/miniforge"
  if [ ! -d "$MF_DIR" ]; then
    if command -v curl >/dev/null 2>&1; then
      curl -L -o /tmp/miniforge_$USER.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
      || { echo "!! Miniforge download failed (node may block outbound net)."; \
           echo "   Check for a shared conda:  which conda ; ls /cvmfs"; \
           return 4 2>/dev/null || exit 4; }
    else
      echo "!! No curl available to fetch Miniforge."; return 4 2>/dev/null || exit 4
    fi
    bash /tmp/miniforge_$USER.sh -b -p "$MF_DIR" || { echo "!! Miniforge install failed."; return 4 2>/dev/null || exit 4; }
  fi
  # shellcheck disable=SC1091
  source "$MF_DIR/etc/profile.d/conda.sh"
fi

# ---- create the env (conda-forge has pycbc prebuilt) ----------------------
if [ ! -d "$ENV_PREFIX" ]; then
  echo ">>> Creating env (pulls pycbc + deps; a few minutes)..."
  conda create -y -p "$ENV_PREFIX" -c conda-forge \
    python=3.11 numpy scipy pandas h5py pytz pyyaml psutil pycbc \
  || { echo "!! conda create failed."; return 5 2>/dev/null || exit 5; }
else
  echo ">>> Env already exists at $ENV_PREFIX, skipping create."
fi

conda activate "$ENV_PREFIX" || { echo "!! conda activate failed."; return 6 2>/dev/null || exit 6; }

# ---- sanity --------------------------------------------------------------
python - <<'PY'
mods = ["numpy","pandas","scipy","h5py","yaml","pytz","psutil"]
missing = []
for m in mods:
    try: __import__(m)
    except Exception as e: missing.append((m, str(e)))
print("core deps:", "OK" if not missing else f"MISSING {missing}")
try:
    import pycbc; print("pycbc OK:", pycbc.__version__)
except Exception as e:
    print("pycbc MISSING:", e, "\n -> compute stages won't run; plan/status/combine/selftest still work")
PY

echo ""
echo ">>> Done. Activate in future sessions with:"
echo "      conda activate $ENV_PREFIX"
