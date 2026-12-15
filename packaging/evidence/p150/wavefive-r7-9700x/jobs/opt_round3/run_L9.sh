# base decode bench (round-2 HEAD) then lever L9 (routed expert decode) applied, full contract, decode bench
O=~/val/medgemma2/opt3; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
bash $O/bench.sh base 2
rsync -a --exclude __pycache__ $O/L9/src/code/ $R/code/
git status --short
bash $O/contract.sh L9 > $O/L9/contract.log 2>&1
bash $O/bench.sh L9 2
echo RUN_L9 DONE
