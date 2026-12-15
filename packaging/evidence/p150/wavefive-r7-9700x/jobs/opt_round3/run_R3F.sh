# round-3 review fixes (router-norm layout check, intermediates deallocated) on top of f5e4bda: full contract, decode bench
O=~/val/medgemma2/opt3; R=~/ports/medgemma-2-p150
cd $R; git status --short; git log --oneline -1
bash $O/contract.sh R3F > $O/R3F/contract.log 2>&1
bash $O/bench.sh R3F 2
echo RUN_R3F DONE
