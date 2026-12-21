#!/bin/bash
# 배포 가중치 학습에 쓴 표본 (align_frames.py 다음에 실행). 평가 전용: s76 s90 pb76 pa90 ov76 ov90
cd "$(dirname "$0")"; C=${BIND_CLI:-bind_cli}; P=${PROFILE:?set PROFILE}; S="lumaNR=54 chromaNR=88 detail=46"
for c in 70 84 98 104 76 90; do python3 gen_samples.py $C $P s$c $c 4 0 0 $S; done
for c in 66 100; do python3 gen_samples.py $C $P z$c $c 0 0 0 $S; done
python3 gen_samples.py $C $P pa66 66 4 3 1 $S; python3 gen_samples.py $C $P pa80 80 4 3 1 $S; python3 gen_samples.py $C $P pa100 100 4 3 1 $S
python3 gen_samples.py $C $P pb64 64 4 12 4 $S; python3 gen_samples.py $C $P pb94 94 4 12 4 $S
python3 gen_samples.py $C $P pc72 72 4 6 -2 $S; python3 gen_samples.py $C $P pd86 86 4 -8 3 $S; python3 gen_samples.py $C $P pb76 76 4 12 4 $S; python3 gen_samples.py $C $P pa90 90 4 3 1 $S
# 움직이는 물체 (가림)
python3 gen_obj.py $C $P o1 70 4 0 0 1 $S; python3 gen_obj.py $C $P o2 84 4 0 0 2 $S; python3 gen_obj.py $C $P o3 98 4 3 1 3 $S
python3 gen_obj.py $C $P o4 66 4 -6 2 4 $S; python3 gen_obj.py $C $P o5 102 2 0 0 5 $S; python3 gen_obj.py $C $P o6 92 8 0 0 6 lumaNR=75 chromaNR=88 detail=46
python3 gen_obj.py $C $P ov76 76 4 0 0 11 $S; python3 gen_obj.py $C $P ov90 90 4 2 -1 12 $S
