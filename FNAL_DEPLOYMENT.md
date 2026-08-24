# Running the pipeline on `admxgpvm01.fnal.gov`

This is the practical, Fermilab-specific companion to the main `README.md`.
It assumes your layout:

- **you:** `cewasiuk`, home `/nashome/c/cewasiuk`
- **raw data:** `/pnfs/admx/persistent/digitizer_timeseries/YYYY_MM_DD/admx_data_*_channel_{1,2}.dat`
- **run from:** your own directory (code lives in nashome; outputs must NOT)

Read the three "gotchas" first — they'll save you a wasted run.

---

## Gotcha 1 — do NOT write outputs into `/nashome`

`/nashome` home directories have a small quota (a few GB). One nibble of
`*_prepared.h5` will blow it. Put the code in nashome, but point `--work-root`
at a disk with real space (a project/data area, or
`/pnfs/admx/scratch/users/$USER/...` if you can write there). Check what you
have:

```bash
quota -s            # your nashome quota
df -h /pnfs/admx/scratch/users/$USER 2>/dev/null || echo "check with ADMX admins"
```

The ledger, prepared files, PSDs, and results all go under `--work-root`. Keep
the code and the outputs separate.

## Gotcha 2 — `/pnfs` is dCache; don't scan the whole tree

`/pnfs` is tape-backed network storage where every `stat` hits a namespace
server. The pipeline is already built for this: it visits **only the
`YYYY_MM_DD` day folders inside each nibble's time window** (via
`glob_hr_dat_files_by_day`) instead of walking 2013–2018. Two rules:

- Keep your `record_YYYY_MM_DD.txt` files in a **local** dir (nashome or your
  data area), not on `/pnfs`. The loader looks them up by exact name per day,
  so no scanning is needed.
- If a `.dat` read ever stalls, the file may be staged from tape; persistent
  dCache is usually disk-resident, so this should be rare.

## Gotcha 3 — the GPVM is shared; pilot before you scale

`admxgpvm01` is a shared interactive node. Don't launch a 30-worker job across
all 14 nibbles at once. The ledger makes everything resumable, so work
nibble-by-nibble with a modest worker count, watch memory, then scale. For the
full Run-1b pass the "right" venue is the FNAL batch system (jobsub); the
per-nibble CLI here is exactly the unit you'd submit.

---

## One-time setup

```bash
# 0. from your Mac: get a ticket and log in (your notes)
kinit -A cewasiuk@FNAL.GOV
cd ~/Desktop/Fermilab && ./FNALConnect.sh

# 1. copy the pipeline folder up to nashome (run this on your MAC, not the node)
#    (from the directory that contains admx_gw_pipeline/)
scp -r admx_gw_pipeline cewasiuk@admxgpvm01.fnal.gov:/nashome/c/cewasiuk/

# 2. on the node: build the conda env on a DATA disk (edit ENV_PREFIX inside)
cd /nashome/c/cewasiuk/admx_gw_pipeline
# edit env_setup_fnal.sh -> set ENV_PREFIX to somewhere with space, then:
source env_setup_fnal.sh
```

The env script installs `pycbc` from conda-forge (prebuilt — much easier than
pip on a shared node) into a prefix you choose, and activates it.

---

## Every session

```bash
# on your Mac
kinit -A cewasiuk@FNAL.GOV && cd ~/Desktop/Fermilab && ./FNALConnect.sh

# on the node
conda activate /pnfs/admx/scratch/users/$USER/conda/admxgw   # your ENV_PREFIX
cd /nashome/c/cewasiuk/admx_gw_pipeline
```

---

## Recommended first run

```bash
DATA=/pnfs/admx/persistent/digitizer_timeseries
WORK=/pnfs/admx/scratch/users/$USER/admxgw_out     # <-- a disk with space
RECS=/nashome/c/cewasiuk/records                   # where your record_*.txt live

# 0. verify the machinery (no data touched)
python selftest.py

# 1. dry-run: how many scans/records per nibble? (cheap, read-only)
python run_pipeline_scale.py plan \
    --hr-root "$DATA" --param-dir "$RECS" --work-root "$WORK"

# 2. PILOT: one nibble, few workers, coarse resolution — watch it
python run_pipeline_scale.py run \
    --hr-root "$DATA" --param-dir "$RECS" --work-root "$WORK" \
    --nibbles nibble5 --seg-len 8 --workers 4 --mem-budget-gb 12

# 3. watch progress from a second shell (read-only, safe)
python run_pipeline_scale.py status --work-root "$WORK" --nibbles nibble5

# 4. happy? let the rest run (still resumable; rerun the same line after any stop)
python run_pipeline_scale.py run \
    --hr-root "$DATA" --param-dir "$RECS" --work-root "$WORK" \
    --workers 4 --mem-budget-gb 12

# 5. fold nibbles into the Run-1b limit
python run_pipeline_scale.py combine --work-root "$WORK"
```

Notes:
- `--workers` / `--mem-budget-gb` override the auto-sizer, which is important
  on a shared node — set them explicitly and courteously.
- `--seg-len 8` (or higher) makes files smaller and runs faster; do a quick
  `seg_len` 1-vs-8 check on one nibble to confirm no sensitivity is lost before
  committing the whole run (see README).
- Every `run` is resumable: if the node reboots or you `Ctrl-C`, rerun the same
  command and the ledger skips finished scans.

---

## Where your `record_*.txt` files go

You said each day will get a `record_YYYY_MM_DD.txt` in the format of the
sample. Put them all in one folder (e.g. `/nashome/c/cewasiuk/records/`) and
pass it as `--param-dir`. The loader picks the ones inside each nibble's window
by exact filename, so you can drop new days in as they're produced and just
re-run. If they instead live next to the data as
`.../digitizer_timeseries/YYYY_MM_DD/record_YYYY_MM_DD.txt`, point `--param-dir`
at `$DATA` and the recursive fallback will still find them (a little slower on
pnfs).

---

## If `pycbc` won't install

conda-forge is the reliable path. If your node already has LIGO/PyCBC on CVMFS,
you can use that instead of building the env. Everything except the two compute
stages (streaming binned+prepared, matched filter) runs without pycbc, so
`plan`, `status`, `combine`, and `selftest` work regardless — you can validate
the whole orchestration before the heavy deps are in place.
