#!/bin/zsh
# Make (or check) the Tasks 5-7 test cases and run them on the Mac mini in the background, one set after another.
#   zsh task5/ketan/run_test_cases.sh            80% of the cores (also the maximum), at low priority (nice 10)
#   zsh task5/ketan/run_test_cases.sh -nproc 8   8 at once
# Order: second (13), test_varied (1200), second_varied (520), nbasis_check (780), wide (5200), wide_qs (7800).
# About 9 hours at 8 at a time. Rerunning resumes; finished cases are kept. Stop: pkill -f run_mac_mini.py; pkill -x tglf
# Progress: tail -f task5/ketan/mac_mini_tests/run.log
set -e
REPO=${0:A:h:h:h}
TESTS=$REPO/task5/ketan/mac_mini_tests
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gacode
source ~/github/gacode.setup
if pgrep -f "task4/ketan/run_mac_mini.py" > /dev/null; then
    echo "already running; progress: tail -f $TESTS/run.log"
    exit 1
fi
cd "$REPO"
python task5/ketan/make_test_cases.py
EXTRA=${(j: :)${(q)@}}
nohup nice -n 10 caffeinate -i -s zsh -c "
    for s in second test_varied second_varied nbasis_check wide wide_qs; do
        python -u task4/ketan/run_mac_mini.py --db $TESTS/\$s $EXTRA || exit 1
    done
" >> "$TESTS/run.log" 2>&1 &
echo "started (pid $!); progress: tail -f $TESTS/run.log"
