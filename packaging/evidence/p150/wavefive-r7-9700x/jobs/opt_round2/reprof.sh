# reprof.sh: the round-end decode profile of the committed code (host split, then one profiled replay per profile)
TAG=prof; source ~/val/medgemma2/opt2/common.sh
P=$T/out; mkdir -p $P
for p in bfp8 bfp4-experts; do
  job host.$p python code/scripts/decode_profile.py --profile $p --out $P/decode_host_split.$p.json
done
for p in bfp8 bfp4-experts; do
  rm -rf $T/tracy_$p
  job dev.$p env TT_METAL_DEVICE_PROFILER=1 python -m tracy -p -r -v --no-web-server --op-support-count 20000 -o $T/tracy_$p code/scripts/decode_profile.py --device-ops --profile $p --out $T/ops_run.$p.json
  csv=$(ls $T/tracy_$p/reports/*/ops_perf_results_*.csv | head -1)
  python code/scripts/profile_summary.py --csv $csv --between start stop --json $P/decode_device_ops.$p.json --step-csv $P/decode_device_ops.$p.csv --out $T/summary.$p.txt > /dev/null
done
step reprof done
mkdir -p $T/repeat
job repeat.text_stages.medgemma2.bfp8.vqa_rad_test_0000 python code/scripts/run_text_stages.py --source medgemma2 --sample vqa_rad_test_0000 --profile bfp8 --out $T/repeat/text_stages.medgemma2.bfp8.vqa_rad_test_0000.json
step repeat done
