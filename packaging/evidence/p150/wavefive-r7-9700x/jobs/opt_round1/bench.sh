# bench.sh <tag> <reps>: decode bench only (run_decode_trace, 64 new tokens, both profiles, both gate samples), reps times
TAG=$1; source ~/val/medgemma2/opt1/common.sh
for r in $(seq 1 $2); do for p in bfp8 bfp4-experts; do for s in text_question vqa_rad_test_0000; do
  job dt.$p.$s.r$r python code/scripts/run_decode_trace.py --source medgemma2 --sample $s --profile $p --out $T/bench/dt.$p.$s.r$r.json
done; done; done
step bench done
