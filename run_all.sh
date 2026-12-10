#!/usr/bin/env bash
# One command for everything: download -> train -> explain -> analyse -> statistics -> results.tar.gz
# Start it on RunPod with:
#     nohup bash run_all.sh > run_all.log 2>&1 &
# Safe to start again after a stop: finished pieces are skipped.
# SKIP_SYNAPSE=1  leaves out the 125 GB synapse download.
# CF_SMOKE=1 CF_ROOT=/some/other/folder  quick test with tiny settings, kept apart from the real run.
set -u
cd "$(dirname "$0")"                      # the code folder
export CF_ROOT="${CF_ROOT:-$(pwd)}"       # where data/, results/, logs/ go
L="$CF_ROOT/logs"
mkdir -p "$L" "$CF_ROOT/data" "$CF_ROOT/results"
echo "== code: $(pwd)   output: $CF_ROOT   smoke: ${CF_SMOKE:-0}"

echo "== $(date) installing packages"
pip install -q -r requirements.txt --break-system-packages 2>/dev/null || pip install -q -r requirements.txt
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - check the pod')"

echo "== $(date) downloading apoptosis and BBBC048"
[ -f "$CF_ROOT/data/apoptosis/meta.json" ] || python -m cf.download apoptosis
[ -f "$CF_ROOT/data/bbbc048/meta.json" ]   || python -m cf.download bbbc048

SYN_PID=""
if [ "${SKIP_SYNAPSE:-0}" != "1" ] && [ ! -f "$CF_ROOT/data/synapse/meta.json" ]; then
  echo "== $(date) synapse download started in the background (see $L/synapse_download.log)"
  nohup python -m cf.download synapse > "$L/synapse_download.log" 2>&1 &
  SYN_PID=$!
fi

echo "== $(date) main experiments: apoptosis, BBBC048"
python -m cf.run --datasets apoptosis bbbc048 2>&1 | tee -a "$L/run_main.log"

echo "== $(date) planted-channel experiments"
python -m cf.run --planted 2>&1 | tee -a "$L/run_planted.log"

if [ -n "$SYN_PID" ]; then
  echo "== $(date) waiting for the synapse download to finish"
  wait "$SYN_PID" || echo "synapse download failed: see $L/synapse_download.log (rerun this script to resume)"
fi
if [ -f "$CF_ROOT/data/synapse/meta.json" ]; then
  echo "== $(date) main experiments: synapse"
  python -m cf.run --datasets synapse 2>&1 | tee -a "$L/run_synapse.log"
fi

echo "== $(date) follow-up checks: IG/DeepLift baselines, aggregation (ResNet18)"
python -m cf.followup 2>&1 | tee -a "$L/followup.log"

echo "== $(date) analysis"
python -m cf.analyze 2>&1 | tee -a "$L/analyze.log"
echo "== $(date) statistics and paper figures"
python -m cf.stats 2>&1 | tee -a "$L/stats.log"

cp -r "$L" "$CF_ROOT/results/" 2>/dev/null
for d in "$CF_ROOT"/data/*/; do
  [ -f "$d/meta.json" ] && mkdir -p "$CF_ROOT/results/data/$(basename "$d")" && cp "$d/meta.json" "$CF_ROOT/results/data/$(basename "$d")/"
done
tar czf "$CF_ROOT/results.tar.gz" -C "$CF_ROOT" --exclude='results/models' results
echo "== $(date) FINISHED. Download $CF_ROOT/results.tar.gz (model weights stay in results/models)."
