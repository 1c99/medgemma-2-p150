source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker
M=~/val/medgemma2/opt2/micro2; cd ~/ports/medgemma-2-p150; export PYTHONPATH=code
bash code/scripts/p150_run.sh $M/router.log python $M/dense_gemv_grid.py --router --out $M/router_grid.json; echo router $?
echo MICRO DONE
