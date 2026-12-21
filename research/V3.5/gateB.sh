set -eu
sha256sum -c --quiet B.sha256
test ! -f B.passed || exit 0
exec >>logs/gateB 2>&1
p=.venv/bin/python
for ARM in S R R0 late;do ARM=$ARM $p -B Bsrc/test35.py --cuda;done
t=$(mktemp -d gate.XXXXXXXX)
trial(){
 script=$1
 folder=$2
 shift 2
 $p -Bu "$script" --data A/data --out "$t/$folder" --seed 3791 --tokens 205000 --pilot --precision amp --interval 205000 "$@"
}
trial Bsrc/train35.py straight
trial Bsrc/train35.py replay --stop-after 23
trial Bsrc/train35.py replay --resume
trial LateBind-Coder-V3/train34.py control
$p -B Bsrc/accept.py "$t/straight" "$t/replay" "$t/control"
touch B.passed
