#!/usr/bin/env python3
"""크로마키 배경지처럼 진한 색의 매끈한 면을 담은 장면을 만든다. gen_camera.py 의 SCENE 으로 쓴다.
  gen_backdrop.py OUT.npy SEED FG.npy     ->  gen_camera.py BIND_CLI OUT.npy:0:0,0,1920,1280:0-18 u 4000 4022 NOISE.npy RAWNOISE.npz,...
한 장을 960x640 네 칸으로 나눠 칸마다 다른 색(초록, 파랑, 빨강 등), 조명 떨어짐, 옅은 주름을 주고 FG.npy(S-Log3 uint16 프레임들, 1280x680 이상)의 조각을 전경으로 붙인다. OUT: S-Log3 uint16 [18,1280,1920,3].
이 표본이 없으면, 움직임이 없고 노이즈가 거의 지워진 진한 색 면에서 AI 가 엔진에 남은 아주 약한 줄무늬를 결로 보고 키운다(초록 배경지의 고주파 오차가 약 2배)."""
import sys, numpy as np, cv2
L10 = np.log10
def slog3(x): return np.where(x >= .01125, (420 + L10((np.maximum(x, -.005) + .01) / .19) * 261.5) / 1023, (x * (171.2102946929 - 95) / .01125 + 95) / 1023)
def inv(y): return np.where(y >= 171.2102946929 / 1023, 10 ** ((y * 1023 - 420) / 261.5) * .19 - .01, (y * 1023 - 95) * .01125 / (171.2102946929 - 95))
BASE = [(.05, .35, .06), (.03, .07, .35), (.30, .03, .03), (.04, .12, .03), (.08, .5, .15), (.02, .2, .25)]   # 선형 빛
def main(out, seed, fg):
    R = np.random.default_rng(int(seed)); U = R.uniform; F = np.load(fg, mmap_mode='r'); F = np.maximum(inv(F[R.integers(len(F))].astype('f4') / 65535), 0)[20:660, 150:1110]
    o = np.zeros((1280, 1920, 3), np.float32); yy, xx = np.mgrid[0:640, 0:960].astype('f4')
    for k, i in enumerate(R.permutation(len(BASE))[:4]):
        c = np.float32(BASE[i]) * np.exp(R.normal(size=3) * .15) * U(.5, 1.6); light = np.exp(-((xx - U(0, 960)) ** 2 + (yy - U(0, 640)) ** 2) / (2 * U(400, 900) ** 2)); w = cv2.GaussianBlur(R.normal(size=(640, 960)).astype('f4'), (0, 0), 40); t = c * (light * (1 + U(0, .06) * w / w.std()))[..., None]
        p = np.int32([[480 + r * np.cos(a), 500 + r * np.sin(a)] for a, r in zip(np.linspace(0, 6.28, 9, endpoint=False), U(90, 240, 9))]); m = np.zeros((640, 960), np.float32); cv2.fillPoly(m, [p], 1.0); m = cv2.GaussianBlur(m, (0, 0), 1)[..., None]
        y, x = k // 2 * 640, k % 2 * 960; o[y:y + 640, x:x + 960] = t * (1 - m) + F * m
    a = np.uint16(np.clip(slog3(o), 0, 1) * 65535); np.save(out, np.broadcast_to(a, (18,) + a.shape))
if __name__ == '__main__': main(*sys.argv[1:4]) if len(sys.argv) == 4 else sys.exit(__doc__)
