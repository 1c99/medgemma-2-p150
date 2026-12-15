source ~/val/medgemma2/opt2/common.sh > /dev/null
M=~/val/medgemma2/opt2/micro
bash code/scripts/p150_run.sh $M/dense3.log python code/scripts/dense_gemv_grid.py --out $M/dense_gemv_grid.bfp8.json; echo dense $?
echo MICRO DONE
