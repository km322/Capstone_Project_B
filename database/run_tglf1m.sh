#!/bin/zsh
# Make the 1M TGLF campaign's inputs (once) and run TGLF on them in the background.
#   zsh database/run_tglf1m.sh --max-runs 400    a pilot; then: python database/run_tglf1m.py --status
#   zsh database/run_tglf1m.sh                   every run, 80% of the cores, at low priority
#   zsh database/run_tglf1m.sh --out <folder>    results in another folder (e.g. a synced Google Drive folder)
# Arguments are passed on to run_tglf1m.py. Progress: tail -f database/tglf1m/run.log
# Stop: pkill -f run_tglf1m.py (finished runs are kept; run this script again to resume)
set -e
cd "${0:A:h:h}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gacode
source ~/github/gacode.setup
if pgrep -f "database/run_tglf1m.py" > /dev/null; then
    echo "already running; progress: tail -f database/tglf1m/run.log"
    exit 1
fi
python database/make_tglf1m.py
nohup nice -n 10 caffeinate -i -s python -u database/run_tglf1m.py "$@" >> database/tglf1m/run.log 2>&1 &
echo "started (pid $!); progress: tail -f database/tglf1m/run.log"
