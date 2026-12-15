# serve_one.sh <profile>: run under the card lock by phase2.sh. Starts the package's FastAPI app, smoke-tests three
# samples over HTTP, then stops it with SIGTERM.
TAG=$1; source ~/val/medgemma2/opt3/common.sh
p=$2; port=20000
MEDGEMMA2_BACKEND=tt MEDGEMMA2_PROFILE=$p MEDGEMMA2_WARMUP=text python -m uvicorn tt_medgemma2.server.app:app --app-dir code --host 127.0.0.1 --port $port > $L/serve.$p.server.log 2>&1 &
srv=$!
rc=0
for s in text image cxr; do
  python code/tt_medgemma2/server/smoke_test.py --url http://127.0.0.1:$port --sample $s --profile $p --expect-backend tt --wait 900 --out $EV/serve/smoke.$p.$s.json > $L/serve.$p.$s.smoke.log 2>&1
  r=$?; echo "smoke $p $s exit $r"; [ $r -ne 0 ] && rc=$r
done
kill -TERM $srv; wait $srv; echo "server exit $?"
exit $rc
