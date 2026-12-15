# lever L8 applied on top of the committed L6, full contract, decode bench
O=~/val/medgemma2/opt2; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
cp $O/L8/src/tt/*.py $R/code/tt_medgemma2/tt/; cp $O/L8/src/tests/*.py $R/code/tt_medgemma2/tests/
bash $O/contract.sh L8 > $O/L8/contract.log 2>&1
bash $O/bench.sh L8 2
echo RUN_L8 DONE
