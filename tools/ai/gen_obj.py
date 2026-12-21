#!/usr/bin/env python3
"""움직이는 물체(가림) 표본: 정지 또는 패닝 배경 위로 질감 있는 사각형 40개가 각자 속도로 움직이는 장면 + 원본 프레임의 실제 노이즈.
엔진 결과와 정답(물체를 그린 장면)을 gen_samples.py 와 같은 형식의 npz 로 저장. 물체가 없으면 가림 영역에서 CNN 이 엔진의 잔상을 키운다.
  python tools/ai/gen_obj.py BIND_CLI PROFILE NAME c K vx vy seed [설정...]
경로는 gen_samples.py 와 같다."""
import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import static_eval as se
from convert import read_rimg, write_rimg
cli, prof, name, c, K, vx, vy, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]); sets = sys.argv[9:]
rng = np.random.default_rng(seed); sh = np.array(json.load(open('/tmp/st/sh.json'))); M = 2
excl = set(range(c - K - M, c + K + M + 1)); outs = [i for i in range(56, 112) if i not in excl]
S = np.load('/tmp/ai/al/sum.npy')
for i in excl:
    if 56 <= i <= 111: S = S - np.load('/tmp/ai/al/a%04d.npy' % i).astype(np.float32)
dc = sh[c - 56]; gt0 = se.shift_img(S / len(outs), dc[0], dc[1]); H, W = gt0.shape[:2]
objs = []
for _ in range(40):
    s = int(rng.integers(96, 224)); sx, sy = int(rng.integers(0, W - s)), int(rng.integers(0, H - s))
    tex = gt0[sy:sy + s, sx:sx + s][::-1, ::-1] * float(rng.uniform(0.6, 1.3))
    px, py = float(rng.uniform(40, W - s - 40)), float(rng.uniform(40, H - s - 40)); sp = float(rng.uniform(1, 7)); an = float(rng.uniform(0, 2 * np.pi))
    objs.append((tex, px, py, sp * np.cos(an), sp * np.sin(an)))
def scene(dt):
    img = se.shift_img(gt0, dt * vx, dt * vy) if (vx or vy) else gt0.copy()
    for tex, px, py, ox, oy in objs:
        s = tex.shape[0]; X, Y = px + dt * ox, py + dt * oy; x0, y0 = int(np.floor(X)) - 4, int(np.floor(Y)) - 4; fx, fy = X - x0, Y - y0; n = s + 8
        if x0 < 0 or y0 < 0 or x0 + n > W or y0 + n > H: continue
        m = np.float32([[1, 0, fx], [0, 1, fy]])
        t = np.stack([cv2.warpAffine(np.ascontiguousarray(tex[..., k]), m, (n, n), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT) for k in range(3)], -1)
        mk = cv2.warpAffine(np.ones((s, s), np.float32), m, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - mk) + t * mk
    return img
win = list(range(c - K, c + K + 1)); paths = []
for i in win:
    nz = se.shift_img(read_rimg('/tmp/ai/v/full/f%04d.rimg' % i), dc[0] - sh[i - 56][0], dc[1] - sh[i - 56][1]) - gt0
    p = '/tmp/ai/tmp/%s_%d.rimg' % (name, i); write_rimg(p, np.clip(scene(i - c) + nz, 0, 1).astype(np.float32)); paths.append(p)
out = '/tmp/ai/tmp/%s_o.rimg' % name
r = subprocess.run([cli, '--frames', ','.join(paths), '--center-index', str(K), '--out', out, '--profile', prof, 'gamma=0', 'temporal=%d' % K] + sets, capture_output=True, text=True)
if r.returncode: print(r.stderr[-500:]); sys.exit(1)
o = read_rimg(out); x = read_rimg(paths[K]); gt = scene(0)
np.savez('/tmp/ai/ds/%s.npz' % name, x=x.astype(np.float16), o=o.astype(np.float16), gt=gt.astype(np.float16), n=len(outs))
for p in paths: os.remove(p)
os.remove(out); print(name, 'ok')
