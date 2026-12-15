source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker
cd ~/val/medgemma2/opt2/L7; export PYTHONPATH=$PWD/code
for d in bfp8 bfp4; do bash ~/ports/medgemma-2-p150/code/scripts/p150_run.sh post.$d.log python code/scripts/expert_post_grid.py --dtype $d --out expert_post_grid.$d.json; echo post $d $?; done
echo MICRO DONE
