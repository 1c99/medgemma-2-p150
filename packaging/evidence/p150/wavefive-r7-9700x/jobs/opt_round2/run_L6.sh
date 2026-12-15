# lever L6 applied on top of the committed L5, full contract, decode bench
O=~/val/medgemma2/opt2; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
cp $O/L6/src/tt/*.py $R/code/tt_medgemma2/tt/; cp $O/L6/src/tests/*.py $R/code/tt_medgemma2/tests/
bash $O/contract.sh L6 > $O/L6/contract.log 2>&1
bash $O/bench.sh L6 2
echo RUN_L6 DONE
