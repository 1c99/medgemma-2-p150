# contract.sh <tag>: the full accuracy contract and speed rows into ~/val/medgemma2/opt3/<tag>/ev (same commands as the WAVEFIVE run)
TAG=$1; source ~/val/medgemma2/opt3/common.sh
step contract $TAG repo $(git rev-parse --short HEAD) dirty: $(git status --short | grep -v "^??" | tr "\n" " ")
python -m pytest -q -p no:cacheprovider -m "not device" code/tt_medgemma2/tests > $L/host_tests.log 2>&1; echo "exit $?" >> $L/host_tests.log; tail -n 2 $L/host_tests.log
ts() { local p=$1 s=$2 c=${3:-none} d=$EV; [ $p = bfp4-experts ] && d=$EV/fast
  local stem=text_stages.medgemma2.$p.$s; [ $c != none ] && stem=$stem.$c
  job $stem python code/scripts/run_text_stages.py --source medgemma2 --sample $s --profile $p --control $c --out $d/$stem.json; }
job vision_stages.medgemma2.vqa_rad_test_0000 python code/scripts/run_vision_stages.py --source medgemma2 --sample vqa_rad_test_0000 --out $EV/vision_stages.medgemma2.vqa_rad_test_0000.json
job vision_stages.medgemma2.vqa_rad_test_0000.zero_pos python code/scripts/run_vision_stages.py --source medgemma2 --sample vqa_rad_test_0000 --control zero_pos --out $EV/vision_stages.medgemma2.vqa_rad_test_0000.zero_pos.json
for p in bfp8 bfp4-experts; do for s in text_question vqa_rad_test_0000 text_long cxr_describe; do ts $p $s; done
  ts $p text_question router_shift; ts $p text_question experts_next_layer
  ts $p vqa_rad_test_0000 causal_image; ts $p vqa_rad_test_0000 zero_soft_tokens; done
for p in accurate fast; do
  job e2e.check.$p env MEDGEMMA2_PROFILE=$p MEDGEMMA2_FREEZE=0 MEDGEMMA2_E2E_OUT=$EV/e2e/e2e.$p.json python -m pytest -q -p no:cacheprovider -m device code/tt_medgemma2/tests/test_e2e_device.py
done
for p in bfp8 bfp4-experts; do d=$EV; [ $p = bfp4-experts ] && d=$EV/fast
  for s in text_question vqa_rad_test_0000; do
    job decode_trace.medgemma2.$p.$s python code/scripts/run_decode_trace.py --source medgemma2 --sample $s --profile $p --out $d/decode_trace.medgemma2.$p.$s.json
  done; done
for p in fast accurate; do
  job bench.$p.image_first_token python code/scripts/bench.py --backend tt --profile $p --sample image --max-new-tokens 1 --iters 5 --out $EV/serve/bench.$p.image_first_token.json
  job bench.$p.text_long_32 python code/scripts/bench.py --backend tt --profile $p --sample text_long --max-new-tokens 32 --iters 5 --out $EV/serve/bench.$p.text_long_32.json
done
for p in bfp8 bfp4-experts; do for t in medqa vqa_rad; do for c in 1 2; do
  job eval.$p.$t.$c python code/scripts/eval.py run --backend tt --profile $p --source medgemma2 --task $t --split gate --limit 50 --out $EV/eval
done; done; done
for p in accurate fast; do job serve.$p bash $O/serve_one.sh $TAG $p; done
step verdict; python $O/verdict.py $EV | tee $T/verdict.txt
step contract done
