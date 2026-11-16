#!/bin/zsh
# Start (or resume) the overnight Mac mini TGLF run in the background.
#   zsh task4/ketan/run_mac_mini.sh            80% of the cores (also the maximum), at low priority (nice 10)
#   zsh task4/ketan/run_mac_mini.sh -nproc 8   8 at once
# caffeinate keeps the Mac awake until the run ends; nohup keeps it going if the terminal closes.
# Progress: tail -f task4/ketan/d3d_macmini_200184100/run.log
set -e
REPO=${0:A:h:h:h}
DB=$REPO/task4/ketan/d3d_macmini_200184100
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gacode
source ~/github/gacode.setup
if pgrep -f "task4/ketan/run_mac_mini.py" > /dev/null; then
    echo "already running; progress: tail -f $DB/run.log"
    exit 1
fi
cd "$REPO"
python task4/ketan/make_mac_mini_cases.py
nohup nice -n 10 caffeinate -i -s python -u task4/ketan/run_mac_mini.py "$@" >> "$DB/run.log" 2>&1 &
echo "started (pid $!); progress: tail -f $DB/run.log"
