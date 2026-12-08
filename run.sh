#!/bin/sh
# 로터 빈 피킹 시뮬레이션. 옵션은 sim.py 맨 위에 있다. 예: ./run.sh --headless --no-eye --picks 10
cd "$(dirname "$0")" && exec "$HOME/isaacsim62_env/bin/python" sim.py "$@"
