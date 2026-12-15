# lever L10 (residual kept width-sharded between the decode norms) on top of the committed L9: full contract, decode bench
O=~/val/medgemma2/opt3; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
for f in tt/layer_decode.py tt/model.py tests/test_layer_decode_host.py; do cp $O/L10/src/code/tt_medgemma2/$f $R/code/tt_medgemma2/$f; done
git status --short
bash $O/contract.sh L10 > $O/L10/contract.log 2>&1
bash $O/bench.sh L10 2
echo RUN_L10 DONE
