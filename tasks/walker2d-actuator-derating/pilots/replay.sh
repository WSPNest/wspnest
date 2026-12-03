#!/bin/sh
set -eu

pilot_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    native)   solver=native-replay.sh ; command='sh /solution/native-replay.sh' ;;
    one-shot) solver=one_shot_solver.py ; command='python /solution/one_shot_solver.py' ;;
    *) printf 'Usage: %s native|one-shot\n' "$0" >&2; exit 2 ;;
esac

cd "$pilot_dir/../../.."
work=$(mktemp -d)
printf 'Task and job output: %s\n' "$work"
python -m wspnest generate walker2d-actuator-derating --opt limit=1 --out "$work/tasks"
solution="$work/tasks/walker2d-actuator-derating-1/solution"
cp "$pilot_dir/$solver" "$solution/"
printf '#!/bin/sh\nset -eu\ncd /app\nexec %s\n' "$command" > "$solution/solve.sh"
harbor run -p "$work/tasks" -o "$work/jobs" -a oracle
