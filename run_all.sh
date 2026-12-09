#!/usr/bin/env bash
# One command for everything: download -> train -> explain -> analyse -> results.tar.gz
# Start it on RunPod (in the folder on your network volume) with:
#     nohup bash run_all.sh > run_all.log 2>&1 &
# Safe to start again after a stop: finished pieces are skipped.
# SKIP_SYNAPSE=1 bash run_all.sh   leaves out the 125 GB synapse download.
set -u
cd "$(dirname "$0")"
export CF_ROOT="$(pwd)"
mkdir -p logs data results

echo "== $(date) installing packages"
pip install -q -r requirements.txt

echo "== $(date) downloading apoptosis and BBBC048"
[ -f data/apoptosis/meta.json ] || python -m cf.download apoptosis
[ -f data/bbbc048/meta.json ]   || python -m cf.download bbbc048

SYN_PID=""
if [ "${SKIP_SYNAPSE:-0}" != "1" ] && [ ! -f data/synapse/meta.json ]; then
  echo "== $(date) synapse download started in the background (see logs/synapse_download.log)"
  nohup python -m cf.download synapse > logs/synapse_download.log 2>&1 &
  SYN_PID=$!
fi

echo "== $(date) main experiments: apoptosis, BBBC048"
python -m cf.run --datasets apoptosis bbbc048 2>&1 | tee -a logs/run_main.log

echo "== $(date) planted-channel experiments"
python -m cf.run --planted 2>&1 | tee -a logs/run_planted.log

if [ -n "$SYN_PID" ]; then
  echo "== $(date) waiting for the synapse download to finish"
  wait "$SYN_PID" || echo "synapse download failed: see logs/synapse_download.log (rerun this script to resume)"
fi
if [ -f data/synapse/meta.json ]; then
  echo "== $(date) main experiments: synapse"
  python -m cf.run --datasets synapse 2>&1 | tee -a logs/run_synapse.log
fi

echo "== $(date) analysis"
python -m cf.analyze 2>&1 | tee -a logs/analyze.log
echo "== $(date) statistics and paper figures"
python -m cf.stats 2>&1 | tee -a logs/stats.log
cp -r logs results/ 2>/dev/null
cp data/*/meta.json results/ --parents 2>/dev/null
tar czf results.tar.gz --exclude='results/models' results
echo "== $(date) FINISHED. Download results.tar.gz (model weights stay in results/models)."
