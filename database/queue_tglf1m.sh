#!/bin/zsh
# Start run_tglf1m.sh as soon as the TGLF run going now finishes, so no time is lost between runs.
#   nohup zsh database/queue_tglf1m.sh > /dev/null 2>&1 &     queue the next run (all chunks still to do, in order)
#   pkill -f database/queue_tglf1m.sh                         cancel it
# It starts the next run only if the current one ended cleanly ("done for now" in run.log), not after a crash or a stop.
cd "${0:A:h:h}"
log=database/tglf1m/run.log
while pgrep -f "database/run_tglf1m.py" > /dev/null; do
    sleep 30
done
if tail -1 "$log" | grep -q "done for now"; then
    echo "$(date '+%Y-%m-%d %H:%M:%S')  queue_tglf1m: the run before finished; starting the next one" >> "$log"
    zsh database/run_tglf1m.sh
else
    echo "$(date '+%Y-%m-%d %H:%M:%S')  queue_tglf1m: the run before did not finish cleanly; not starting the next one" >> "$log"
fi
