source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1 TT_DISPATCH_CORE_TYPE=worker PYTHONPATH=code
cd ~/ports/medgemma-2-p150
bash code/scripts/p150_run.sh ~/val/medgemma2/opt2/micro/dense.log python code/scripts/dense_gemv_grid.py --out ~/val/medgemma2/opt2/micro/dense_gemv_grid.bfp8.json; echo dense $?
bash code/scripts/p150_run.sh ~/val/medgemma2/opt2/micro/sparse.log python code/scripts/sparse_matmul_grid.py --out ~/val/medgemma2/opt2/micro/sparse_matmul_grid.bfp8.json; echo sparse $?
bash code/scripts/p150_run.sh ~/val/medgemma2/opt2/micro/sparse4.log python code/scripts/sparse_matmul_grid.py --dtype bfp4 --out ~/val/medgemma2/opt2/micro/sparse_matmul_grid.bfp4.json; echo sparse4 $?
echo MICRO DONE
