# micro.sh <src>: expert_slots_bench on both weight dtypes from a staged source tree
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker
S=$1; cd $S; export PYTHONPATH=$S/code:$TT_METAL_HOME
mkdir -p $S/../micro
for d in bfp8 bfp4; do
  bash code/scripts/p150_run.sh $S/../micro/expert_slots.$d.log python code/scripts/expert_slots_bench.py --dtype $d --out $S/../micro/expert_slots.$d.json; echo "exit $d $?"
done
echo MICRO DONE
