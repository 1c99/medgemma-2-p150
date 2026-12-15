# promote3.sh <tag>: promote.sh plus the verdict, the round-3 microbenchmarks and the round-3 job scripts
TAG=$1; O=~/val/medgemma2/opt3; R=~/ports/medgemma-2-p150; E=$R/packaging/evidence/p150/wavefive-r7-9700x
bash $O/promote.sh $TAG
[ -f $O/$TAG/verdict.txt ] && cp $O/$TAG/verdict.txt $E/perf/opt_round3/$TAG/
cp $O/micro/*.json $E/perf/opt_round3/ 2>/dev/null
cp $O/*.sh $O/layer_probe.py $E/jobs/opt_round3/
for f in $O/*/probe.*.log; do t=$(basename $(dirname $f)); grep -v "^ ---" $f | grep "^{" > $E/perf/opt_round3/$t/layer_probe.$(basename $f .log | cut -d. -f2-).json 2>/dev/null; done
grep -rIl "$HOME" $E | xargs -r sed -i "s#$HOME#~#g"
grep -rIl "$(hostname)" $E | xargs -r sed -i "s#$(hostname)#<host>#g"
