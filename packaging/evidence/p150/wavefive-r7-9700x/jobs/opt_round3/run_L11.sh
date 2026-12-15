# lever L11 (router decode: top k of the fp32 scores with a softmax over the k, router norm on the sharded residual)
# on top of the committed L10: full contract, decode bench
O=~/val/medgemma2/opt3; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
for f in tt/layer_decode.py tt/router.py tests/test_layer_decode_host.py tests/test_router_host.py; do cp $O/L11/src/code/tt_medgemma2/$f $R/code/tt_medgemma2/$f; done
cp $O/L11/src/code/scripts/router_tail_bench.py $R/code/scripts/
git status --short
bash $O/contract.sh L11 > $O/L11/contract.log 2>&1
bash $O/bench.sh L11 2
echo RUN_L11 DONE
