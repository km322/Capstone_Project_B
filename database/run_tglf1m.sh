#!/bin/zsh
# Make the 1M TGLF campaign's inputs (once) and run TGLF on them in the background.
#   zsh database/run_tglf1m.sh --max-runs 400    a pilot; then: python database/run_tglf1m.py --status
#   zsh database/run_tglf1m.sh                   chunks 0 - 99, the gap chunks 200 - 219, then validation 100 - 124 and test 125 - 149,
#                                                80% of the cores, low priority
#   zsh database/run_tglf1m.sh --first-chunk 100 only the 500,000 validation and test runs (plan chunks 100 - 149)
#   zsh database/run_tglf1m.sh --first-chunk 200 only the 200,000 gap runs (plan chunks 200 - 219)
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
zparseopts -D -E -first-chunk:=first
python database/make_tglf1m.py "${first[@]}"
(( ${#first} )) || { python database/make_tglf1m.py --first-chunk 200; python database/make_tglf1m.py --first-chunk 100; }
nohup nice -n 10 caffeinate -i -s python -u database/run_tglf1m.py "${first[@]}" "$@" >> database/tglf1m/run.log 2>&1 &
echo "started (pid $!); progress: tail -f database/tglf1m/run.log"
