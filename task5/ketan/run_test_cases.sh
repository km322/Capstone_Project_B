#!/bin/zsh
# Make the Tasks 5-7 test cases and run TGLF on all of them in the background (about 9 hours at 8 at a time).
#   zsh task5/ketan/run_test_cases.sh                  every set, 80% of the cores, at low priority
#   zsh task5/ketan/run_test_cases.sh second -nproc 4  arguments are passed on to run_tglf.py
# Progress: tail -f task5/ketan/mac_mini_tests/run.log
# Stop: pkill -f run_tglf.py (finished cases are kept; run this script again to resume)
set -e
cd "${0:A:h:h:h}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gacode
source ~/github/gacode.setup
if pgrep -f "task5/ketan/run_tglf.py" > /dev/null; then
    echo "already running; progress: tail -f task5/ketan/mac_mini_tests/run.log"
    exit 1
fi
python task5/ketan/make_test_cases.py
nohup nice -n 10 caffeinate -i -s python -u task5/ketan/run_tglf.py "$@" >> task5/ketan/mac_mini_tests/run.log 2>&1 &
echo "started (pid $!); progress: tail -f task5/ketan/mac_mini_tests/run.log"
