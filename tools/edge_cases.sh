#!/bin/sh
# 엣지케이스만 일부러 만들어 찍고 logs/video/edge_cases.mp4 하나로 잇는다.
# 실행: tools/edge_cases.sh [장면 번호 ...]      (번호를 안 주면 전부. 장면마다 Isaac Sim을 한 번씩 띄워서 모두 약 8분)
# 시드와 겨눌 자리(--near, 상자 좌표 mm)는 layout.nest()가 그 시드에서 로터를 놓는 자리로 미리 계산한 값이다.
cd "$(dirname "$0")/.." || exit 1
OUT=logs/video/edge
mkdir -p $OUT
want=" ${*:-1 2 3 4 5 6} "
shoot() { # shoot 번호_이름 "화면 제목" sim.py 옵션...
    name=$1 title=$2
    shift 2
    case "$want" in *" ${name%%_*} "*) ;; *) return ;; esac
    ./run.sh --headless --close --video $OUT/$name.mp4 --title "$title" "$@" > $OUT/$name.log 2>&1
    [ -f logs/picks.csv ] && mv logs/picks.csv $OUT/$name.csv
    grep '집기 [0-9]\|건너뛴다\|집을 것이 없다\|오류로 멈춤\|SIM\] 멈춤' $OUT/$name.log | cut -c1-200 | sed "s/^/[$name] /"
}
# 1. 모서리(짧은 벽에서 23mm, 긴 벽에서 29mm): 조를 어느 쪽으로 돌려도 벽에 걸려서 툴을 기울여 들어간다
shoot 1_corner_lean "1. 모서리 로터: 조를 어느 쪽으로 돌려도 벽에 걸린다. 툴을 12도 기울여 집는다" --layers 1 --seed 4 --near=-154,-85 --picks 2
# 2. 두 벽에 거의 붙은 모서리(21mm, 24mm): 18도 기울여도 손끝 몸통의 여유가 0.4mm뿐이다
shoot 2_corner_stuck "2. 두 벽에 바짝 붙은 모서리 로터 (벽까지 21, 24 mm)" --layers 1 --seed 0 --near=-156,-89 --picks 2
# 3. 위에 떨어뜨린 5개 중 하나가 모로 선다(상자 좌표 약 +41, -41)
shoot 3_standing "3. 세워진 로터: 구멍이 위를 보지 않는다" --mess 5 --seed 0 --near=41,-41 --picks 4
# 4. 상자를 12mm 밀어 놓는다. 프로그램은 벽이 12mm 더 멀다고 믿고 조를 벽 쪽으로 벌린다
shoot 4_crate_shifted "4. 상자가 12 mm 밀려 있는데 프로그램은 모른다" --layers 2 --seed 2 --crate-off=-12 --near=-21,72 --picks 4
# 5. 위층에서 30개를 뺀다. 아래층 로터(+57, +13)의 세 방향에 위층 로터가 39~42mm 거리로 남아 있다
shoot 5_upper_neighbor "5. 위층에 로터가 남아 있다: 집을 아래층 로터 옆에 14 mm 솟아 있다" --layers 2 --seed 2 --gone 30 --near=57,13 --picks 2
# 6. 카메라 위치를 6mm 틀리게 안다(옆으로 약 4mm). 4.5mm까지는 로터가 밀리면서 들어갔다
shoot 6_calibration "6. 카메라 위치를 6 mm 틀리게 안다 (옆으로 약 4 mm)" --err-mm 6 --picks 3

ls $OUT/[1-9]_*.mp4 | sed "s|^|file '$PWD/|; s|$|'|" > $OUT/list.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i $OUT/list.txt -c copy logs/video/edge_cases.mp4 && echo "logs/video/edge_cases.mp4 ($(wc -l < $OUT/list.txt)개 장면)"
