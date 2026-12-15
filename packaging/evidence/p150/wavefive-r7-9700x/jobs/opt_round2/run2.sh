source ~/val/medgemma2/opt2/common.sh > /dev/null
M=~/val/medgemma2/opt2/micro
bash code/scripts/p150_run.sh $M/dense2.log python code/scripts/dense_gemv_grid.py --out $M/dense_gemv_grid.bfp8.json; echo dense $?
for c in hifi2_fp32 lofi_fp32 hifi2; do for d in bfp8 bfp4; do
bash code/scripts/p150_run.sh $M/sparse.$d.$c.log python code/scripts/sparse_matmul_grid.py --dtype $d --compute $c --out $M/sparse_matmul_grid.$d.$c.json; echo sparse $d $c $?
done; done
echo MICRO DONE
