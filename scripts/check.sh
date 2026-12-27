#!/bin/sh
# Run every lint, type and test check in parallel. Requires: conda activate balletlab
root=$(cd "$(dirname "$0")/.." && pwd)
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT

run() { # name, directory, command...
  name=$1; dir=$2; shift 2
  (cd "$root/$dir" && "$@") >"$logs/$name.log" 2>&1
  echo $? >"$logs/$name.exit"
}

run ruff-lint backend python -m ruff check . &
run ruff-format backend python -m ruff format --check . &
run mypy backend python -m mypy &
# The two files that load real models are slow, so each runs separately.
run pytest-estimators backend python -m pytest tests/test_pose_estimators.py &
run pytest-benchmark backend python -m pytest tests/test_benchmark_pose.py &
run pytest-rest backend python -m pytest --ignore tests/test_pose_estimators.py \
  --ignore tests/test_benchmark_pose.py &
run oxlint frontend npm run lint &
run vitest frontend npm test &
run build frontend npm run build & # includes the TypeScript check
wait

failed=0
for name in ruff-lint ruff-format mypy pytest-estimators pytest-benchmark pytest-rest oxlint vitest build; do
  code=$(cat "$logs/$name.exit" 2>/dev/null || echo missing)
  echo "=== $name (exit $code)"
  cat "$logs/$name.log"
  [ "$code" = 0 ] || failed=1
done
exit $failed
