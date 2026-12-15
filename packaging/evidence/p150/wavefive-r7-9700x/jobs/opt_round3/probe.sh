# probe.sh <src> <profile>: layer_probe.py (upstream vs package decoder layer call) under the card lock
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker
export MEDGEMMA2_DATA=~/data/medgemma-2-p150 MEDGEMMA2_SOURCE=medgemma2
cd $1; bash code/scripts/p150_run.sh $1/../probe.$2.${3:-layer}.log python ~/val/medgemma2/opt3/layer_probe.py $2 ${3:-layer}; echo "probe exit $?"
