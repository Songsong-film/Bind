#!/usr/bin/env python3
"""CPU/GPU 일치 검사용 합성 프레임(rimg) 생성. numpy 만 필요. 정지 장면 + 프레임마다 독립 노이즈.
  python make_parity_frames.py OUT_DIR [--size 320x180] [--frames 5] [--blocks]
--blocks: 인트라 코덱처럼 16x8 블록(위상 5,3)마다 프레임별 색차 오프셋을 더한다 (압축 블록 디블로킹 커널 경로 검사용)
출력: OUT_DIR/f0.rimg ... f{N-1}.rimg"""
import os, struct, sys
import numpy as np

def main():
    out = sys.argv[1]; size = '320x180'; n = 5; blocks = '--blocks' in sys.argv
    for i, a in enumerate(sys.argv):
        if a == '--size': size = sys.argv[i + 1]
        if a == '--frames': n = int(sys.argv[i + 1])
    w, h = [int(v) for v in size.split('x')]
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]; y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    # 평탄 + 그라디언트 + 격자(에지) + 미세 주름 패턴: 모든 커널 경로(NLM/웨이블릿/구조 게이트)가 쓰이도록
    base = 0.2 + 0.5 * x + 0.1 * y
    base = base + 0.04 * np.sin(x * 120) * np.sin(y * 40)
    base[h // 3: h // 2, :] += 0.12 * (((np.arange(w) // 8)[None, :] + (np.arange(h // 2 - h // 3) // 8)[:, None]) % 2)
    clean = np.clip(np.stack([base * .95, base, base * 1.05], axis=2), 0, 1).astype(np.float32)
    os.makedirs(out, exist_ok=True)
    for k in range(n):
        sig = 0.02 * np.sqrt(0.3 + clean.mean(axis=2, keepdims=True) * 2.0)
        noisy = clean + rng.standard_normal(clean.shape).astype(np.float32) * sig
        if blocks:   # 블록마다 루마를 바꾸지 않는 색차 오프셋 (R-B, R-2G+B 방향)
            bx = (np.arange(w) - 5 + 32) // 16; by = (np.arange(h) - 3 + 16) // 8
            o = rng.standard_normal((by.max() + 1, bx.max() + 1, 2)).astype(np.float32) * 0.012
            c1 = o[by][:, bx, 0]; c2 = o[by][:, bx, 1]
            noisy = noisy + np.stack([c1 * 0.7071 + c2 * 0.4082, -c2 * 0.8165, -c1 * 0.7071 + c2 * 0.4082], axis=2)
        noisy = np.clip(noisy, 0, 1)
        rgba = np.concatenate([noisy, np.ones((h, w, 1), np.float32)], axis=2).astype(np.float16)
        with open(os.path.join(out, 'f%d.rimg' % k), 'wb') as f:
            f.write(struct.pack('<4sIIIII', b'RIMG', 1, w, h, 1, 1)); f.write(rgba.tobytes())
    print('wrote', n, 'frames', size, 'to', out)

if __name__ == '__main__':
    main()
