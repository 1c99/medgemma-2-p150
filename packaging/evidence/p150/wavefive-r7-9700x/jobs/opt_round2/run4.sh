source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker
M=~/val/medgemma2/opt2/micro2; cd ~/ports/medgemma-2-p150; export PYTHONPATH=code
for d in bfp8 bfp4; do bash code/scripts/p150_run.sh $M/sparse.$d.log python $M/sparse_matmul_grid.py --dtype $d --compute hifi2_fp32 --out $M/sparse_matmul_grid.$d.hifi2_fp32.json; echo sparse $d $?; done
echo MICRO DONE
