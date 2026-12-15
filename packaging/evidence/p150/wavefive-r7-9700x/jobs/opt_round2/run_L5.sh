# base decode bench (round-1 HEAD) then lever L5 applied, full contract, decode bench
O=~/val/medgemma2/opt2; R=~/ports/medgemma-2-p150
cd $R; git status --short
bash $O/bench.sh base 2
cp $O/L5/src/tt/*.py $R/code/tt_medgemma2/tt/; cp $O/L5/src/tests/*.py $R/code/tt_medgemma2/tests/
bash $O/contract.sh L5 > $O/L5/contract.log 2>&1
bash $O/bench.sh L5 2
echo RUN_L5 DONE
