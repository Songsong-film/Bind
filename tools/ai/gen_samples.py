#!/usr/bin/env python3
"""학습/평가 표본 하나: 4K 프레임(삼각대 고정 촬영)에서 센터 c, 이웃 K, 패닝 (vx, vy) 로 엔진을 돌려 (노이즈 센터, 엔진 결과, 정답) 을 float16 npz 로 저장.
정답 = 창(c +-(K+2)) 밖 모든 프레임의 정렬 평균(align_frames.py 의 합). 패닝은 정답을 옮긴 장면 + 원본 프레임의 실제 노이즈(static_eval.py --pan 과 같은 합성).
  python tools/ai/gen_samples.py BIND_CLI PROFILE NAME c K vx vy [설정...]
경로: 프레임 /tmp/ai/v/full/fNNNN.rimg (extract_video_crops.py full=0,0,W,H), 정렬 /tmp/ai/al, 이동량 /tmp/st/sh.json, 출력 /tmp/ai/ds"""
import sys, os, json, subprocess, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import static_eval as se
from convert import read_rimg, write_rimg
cli, prof, name, c, K, vx, vy = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]); sets = sys.argv[8:]
sh = np.array(json.load(open('/tmp/st/sh.json'))); M = 2
excl = set(range(c - K - M, c + K + M + 1)); outs = [i for i in range(56, 112) if i not in excl]
S = np.load('/tmp/ai/al/sum.npy')
for i in excl:
    if 56 <= i <= 111: S = S - np.load('/tmp/ai/al/a%04d.npy' % i).astype(np.float32)
gt_al = S / len(outs); dc = sh[c - 56]
gt = se.shift_img(gt_al, dc[0], dc[1])
win = list(range(c - K, c + K + 1)); paths = []
if vx == 0 and vy == 0:
    paths = ['/tmp/ai/v/full/f%04d.rimg' % i for i in win]
else:
    for i in win:
        nz = se.shift_img(read_rimg('/tmp/ai/v/full/f%04d.rimg' % i), dc[0] - sh[i - 56][0], dc[1] - sh[i - 56][1]) - gt
        fr = se.shift_img(gt, (i - c) * vx, (i - c) * vy) + nz
        p = '/tmp/ai/tmp/%s_%d.rimg' % (name, i); write_rimg(p, np.clip(fr, 0, 1).astype(np.float32)); paths.append(p)
out = '/tmp/ai/tmp/%s_o.rimg' % name
r = subprocess.run([cli, '--frames', ','.join(paths), '--center-index', str(K), '--out', out, '--profile', prof, 'gamma=0', 'temporal=%d' % K] + sets, capture_output=True, text=True)
if r.returncode: print(r.stderr[-500:]); sys.exit(1)
o = read_rimg(out); x = read_rimg(paths[K])
np.savez('/tmp/ai/ds/%s.npz' % name, x=x.astype(np.float16), o=o.astype(np.float16), gt=gt.astype(np.float16), n=len(outs))
for p in paths:
    if p.startswith('/tmp/ai/tmp/'): os.remove(p)
os.remove(out); print(name, 'ok')
