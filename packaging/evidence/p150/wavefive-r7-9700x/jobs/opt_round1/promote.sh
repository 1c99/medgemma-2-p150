# promote.sh <tag>: a kept lever's staged evidence into the repo evidence folder (home paths scrubbed), its decode bench
# reps under perf/opt_round1/<tag>/, and the round's job scripts under jobs/opt_round1/
TAG=$1; O=~/val/medgemma2/opt1; R=~/ports/medgemma-2-p150; E=$R/packaging/evidence/p150/wavefive-r7-9700x
rsync -a --exclude "logs/dt.*" $O/$TAG/ev/ $E/
mkdir -p $E/perf/opt_round1/$TAG $E/jobs/opt_round1
[ -d $O/$TAG/bench ] && cp $O/$TAG/bench/*.json $E/perf/opt_round1/$TAG/
[ -d $O/$TAG/ev/logs ] && cp $O/$TAG/ev/logs/dt.*.log $E/perf/opt_round1/$TAG/ 2>/dev/null
cp $O/common.sh $O/bench.sh $O/contract.sh $O/serve_one.sh $O/verdict.py $O/promote.sh $E/jobs/opt_round1/
grep -rIl "$HOME" $E | xargs -r sed -i "s#$HOME#~#g"
grep -rIl "$(hostname)" $E | xargs -r sed -i "s#$(hostname)#<host>#g"
