#!/usr/bin/env bash
# Runs docker/dtt_reduced.py and prints one result line.
# PASS = all stages ran and every evaluated model scored a finite mIoU (smoke run), or, for the
# reduced experiment (DTT_ITERS >= 1000), the DTT 3-model vote beats the supervised-only baseline.
set -euo pipefail
OUT=${DTT_OUT:-/out}
if [ ! -f "${DTT_DATA:-/data/pascal_voc}/val.txt" ]; then
    echo "[demo] missing data: mount the prepared VOC folder at ${DTT_DATA:-/data/pascal_voc} (docker/fetch_voc.sh)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi
python docker/dtt_reduced.py
python - "$OUT/results.json" "${DTT_ITERS:-20}" <<'PY'
import json, math, sys
r = json.load(open(sys.argv[1]))
mi = {k: v['mIoU'] for k, v in r.items() if 'mIoU' in v}
print('[demo] mIoU (%):', ', '.join('%s=%.2f' % kv for kv in mi.items()))
need = ['supervised', 'cps_branch1', 'dtt2_vote3', 'dtt3_vote3']
ok = all(k in mi and math.isfinite(mi[k]) for k in need)
if ok and int(sys.argv[2]) >= 1000:
    ok = mi['dtt3_vote3'] > mi['supervised']
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
PY
