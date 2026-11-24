#!/bin/zsh
# Make the 1M TGLF campaign's inputs (once) and run TGLF on them in the background.
#   zsh src/tglf/run_tglf1m.sh --max-runs 400    a pilot; then: python src/tglf/run_tglf1m.py --status
#   zsh src/tglf/run_tglf1m.sh                   every run, 80% of the cores, at low priority
#   zsh src/tglf/run_tglf1m.sh --out <folder>    results in another folder (e.g. a synced Google Drive folder)
# Arguments are passed on to run_tglf1m.py. Progress: tail -f data/tglf1m/run.log
# Stop: pkill -f run_tglf1m.py (finished runs are kept; run this script again to resume)
set -e
cd "${0:A:h:h:h}"  # q1_final/
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gacode
source ~/github/gacode.setup
if pgrep -f "src/tglf/run_tglf1m.py" > /dev/null; then
    echo "already running; progress: tail -f data/tglf1m/run.log"
    exit 1
fi
python src/tglf/make_tglf1m.py
nohup nice -n 10 caffeinate -i -s python -u src/tglf/run_tglf1m.py "$@" >> data/tglf1m/run.log 2>&1 &
echo "started (pid $!); progress: tail -f data/tglf1m/run.log"
