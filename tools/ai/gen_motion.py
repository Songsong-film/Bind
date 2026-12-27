#!/usr/bin/env python3
"""움직이는 장면의 학습/평가 표본 (정답 있음). 다른 노이즈 제거 프로그램으로 정리한 영상을 1/2 이하로 줄여 깨끗한 장면으로 삼고, 고정 촬영한 평평한 곳에서 뽑은 실제 노이즈를 얹는다.
gen_handheld.py 는 정렬할 수 있는 곳만 정답이 되므로, 빠르게 움직이는 인물이나 가려지는 곳은 이 표본으로만 배울 수 있다.
  python tools/ai/gen_motion.py clean VIDEO OUT.npy W:H x,y,w,h [몇 프레임마다]      정리된 영상을 W x H 로 줄여 크롭
  python tools/ai/gen_motion.py noise VIDEO OUT.npy 시작프레임 x,y,w,h                 고정 촬영의 (프레임 - 평균). 움직이지 않는 구역이어야 한다
  python tools/ai/gen_motion.py sample BIND_CLI CLEAN.npy NOISE.npy NAME t K 세기 p 색배율
sample 의 노이즈 = 세기 x (0.5 / (밝기 + 0.2))^p x 실제 노이즈, 색차는 색배율을 더 곱한다. 노이즈의 시작 프레임과 뒤집기는 t 와 이름으로 정해져 다시 만들어도 같다.
프로파일은 흐린 정지 장면에 같은 노이즈를 얹어 잰다(움직이는 장면에서 재면 색 노이즈를 크게 잡는다). 강도는 자동값. 출력 /tmp/ai/ds/NAME.npz, 이름은 h 로 시작하게 짓는다(train.py 의 카메라 묶음)."""
import sys, os, subprocess, zlib, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import *; from convert import write_rimg

def decode(video, vf, w, h):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video, '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'], stdout=subprocess.PIPE); F = []
    while len(q := p.stdout.read(w * h * 6)) == w * h * 6: F.append(np.frombuffer(q, np.uint16).reshape(h, w, 3))
    if p.wait() or not F: sys.exit('ffmpeg: no frames from ' + video)
    return np.stack(F)

def clean(video, out, size, crop, every='1'):
    x, y, w, h = (int(v) for v in crop.split(',')); a = decode(video, "select='not(mod(n,%s))',scale=%s:flags=area:in_color_matrix=bt709,crop=%d:%d:%d:%d" % (every, size, w, h, x, y), w, h); np.save(out, a); print(out, a.shape)

def noise(video, out, start, crop):
    x, y, w, h = (int(v) for v in crop.split(',')); a = decode(video, "select='gte(n,%s)',scale=in_color_matrix=bt709,crop=%d:%d:%d:%d" % (start, w, h, x, y), w, h); n = len(a); m = np.zeros(a.shape[1:], np.float32)
    for f in a: m += f
    m /= n; d = np.empty(a.shape, np.float16)
    for i, f in enumerate(a): e = (f - m) / 65535 * np.sqrt(n / (n - 1)); d[i] = e - e.mean((0, 1))   # 평균에 들어간 자기 노이즈만큼 키우고, 프레임 밝기 깜빡임은 뺀다
    np.save(out, d); print(out, d.shape, 'std', d[::10].astype(np.float32).std((0, 1, 2)))

def sample(cli, fclean, fnoise, name, t, K, k, p, cs):
    t, K, k, p, cs = int(t), int(K), float(k), float(p), float(cs); G, N = np.load(fclean, mmap_mode='r'), np.load(fnoise, mmap_mode='r'); n, nn_ = len(G), len(N); assert G.shape[1:] == N.shape[1:], 'clean and noise crops must have the same size'
    rng = np.random.default_rng(zlib.crc32(name.encode()) + t); sh = int(rng.integers(nn_)); fl = rng.random(2) < 0.5; d = '/tmp/ai/tmp/' + name; os.makedirs(d, exist_ok=True); os.makedirs('/tmp/ai/ds', exist_ok=True); os.makedirs('/tmp/ai/prof', exist_ok=True)
    gt = lambda i: G[i].astype(np.float32) / 65535
    def noisy(g, i):
        z = N[(i + sh) % nn_].astype(np.float32); z = z[:, ::-1] if (i // nn_) % 2 else z; z = z[::-1] if fl[0] else z; z = z[:, ::-1] if fl[1] else z
        y = rgb2ycc(z); y[..., 1:] *= cs; L = cv2.GaussianBlur(g.mean(-1), (0, 0), 1)[..., None]; return (g + ycc2rgb(y) * k * np.minimum(3, 0.5 / (L + 0.2)) ** p).astype(np.float32)
    def put(tag, a): q = '%s/%s.rimg' % (d, tag); write_rimg(q, a); return q
    win = [i for i in range(t - K, t + K + 1) if 0 <= i < n]; c = win.index(t); paths = [put(i, noisy(gt(i), i)) for i in win]
    b = cv2.GaussianBlur(gt(n // 2), (0, 0), 12); still = [put('s%d' % i, noisy(b, i + 20)) for i in range(9)]; prof = '/tmp/ai/prof/%s.prof' % name; out = d + '/o.rimg'
    r = subprocess.run([cli, '--frames', ','.join(still), '--center-index', '4', '--out', out, '--profile', 'auto-t', '--auto-tune', '--save-profile', prof, 'gamma=0', 'temporal=0', 'lumaNR=0', 'chromaNR=0', 'quality=0'], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr[-500:])
    sets = [v for v in r.stdout.split() if v.startswith(('lumaNR=', 'chromaNR=', 'detail='))]
    o = run_cli(cli, prof, paths, c, out, sets)[..., :3]; tm = run_cli(cli, prof, paths, c, out, sets + ['view=8']); nb = run_nb(cli, prof, paths, c, out, sets); x = read_rimg(paths[c])
    valid = np.zeros(x.shape[:2], bool); valid[12:-12, 12:-12] = True; f16 = lambda q: q.astype(np.float16)
    np.savez('/tmp/ai/ds/%s.npz' % name, x=f16(x), o=f16(o), t=f16(tm), nb=f16(nb), gt=f16(gt(t)), n=1000.0, valid=valid, prof=np.array(prof), hold=np.zeros((0, 4), int))
    for q in paths + still: os.remove(q)
    os.rmdir(d); print(name, *sets)

if __name__ == '__main__': {'clean': clean, 'noise': noise, 'sample': sample}[sys.argv[1]](*sys.argv[2:])
