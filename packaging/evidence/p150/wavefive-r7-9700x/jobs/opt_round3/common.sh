# common.sh <tag>: environment of the optimization round 3 contract runs; evidence staged under ~/val/medgemma2/opt3/<tag>/ev
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1
export TT_DISPATCH_CORE_TYPE=worker PYTHONPATH=code
export MEDGEMMA2_DATA=~/data/medgemma-2-p150 MEDGEMMA2_SOURCE=medgemma2
export MEDGEMMA2_WEIGHTS_DIR=$MEDGEMMA2_DATA/hf/medgemma2/7b3cfd24a9016d61812993108993b225c840f38e
export MEDGEMMA2_CACHE=$MEDGEMMA2_DATA/tt_cache/medgemma2
R=~/ports/medgemma-2-p150; O=~/val/medgemma2/opt3; T=$O/$TAG; EV=$T/ev; L=$EV/logs
mkdir -p $EV/fast $EV/e2e $EV/eval $EV/serve $L; cd $R
step() { echo "=== $(date +%FT%T%z) $*"; }
job() { local n=$1; shift; step start $n; bash code/scripts/p150_run.sh $L/$n.log "$@"; local rc=$?; echo $rc > $L/$n.log.exit; step end $n exit $rc; }
