#!/usr/bin/env python3
"""AI 보정 U-Net 학습 (엔진 결과 + 잔차, 망은 ai_common.Net). gen_samples.py / gen_handheld.py 가 만든 표본(--ds 의 NAME.npz)에서 평가 크롭 밖의 패치로 학습하고
평가 크롭에서 루마/색차 dB 를 낸다. 화면이 바뀌는 영역은 패치 단위 (입력-정답)/노이즈 비가 중앙값 3배 이상이면 뺀다.
디테일 유지율 제어(--keepw, --keepf): MSE 만으로 학습하면 불확실한 미세 디테일을 줄여(위너 수축) keep 이 엔진보다 낮아진다. 카메라 묶음·윤곽/약한 질감·대역마다
유지율의 이동 평균을 재고, 목표(--keepe, --keept, --tf)보다 낮은 동안만 그 항의 세기를 올린다(라그랑주 승수, 상한 keepw/keepf). 배치마다 relu 로 벌점을 주던 이전 방식은
배치 잡음이 한쪽으로만 밀어 목표를 넘겼고, 그만큼 노이즈를 덜 지웠다. 움직이는 물체 표본(o*)에는 적용하지 않는다(물체 질감이 정답보다 날카로워짐).
순전파는 channels_last 로, AMX 가 있는 CPU 에서는 bf16 자동 변환까지 써서 돈다(약 7배 빠르다). AMX 가 없으면 float32 로 돈다.
배포 가중치(src/nr_ai_weights.h) 를 만든 순서 (4코어 CPU). 1~11 은 특징 14개까지, 12~15 는 특징 20개(앞뒤 4장 표본만), 16~20 은 2장 표본, 21~23 은 DJI, 24~28 은 처음 보는 카메라, 29~31 은 밝은 낮 영상, 32~41 이 지금 것이다. F = 기본 --train 목록, Y = y12,y24,y30,y40,y70,y98 (SONY), X = x22,x88,x110 (ALEXA 35), M = m12,m28,m42,m70,m98 (ALEXA MINI), R = r12,r24,r58,r78 (RED DRAGON, gen_handheld.py --track 3,9,128,0.5).
공통: --prof PROFILE --val m56,y56,x70,s76. --cams 의 순서는 카메라 글자의 이름순(f, m, r, x, y)이다. 1~7 은 특징 10개, 네 카메라(PR #31), 8 부터는 시간 필터 결과를 더한 특징 14개, 다섯 카메라다.
  1) Kaiming 초기화에서 4000회 (F,Y,X), 이어서 약 9000회 (F,Y,X,M), --keepw 20 --keepf 40 --keept 0.8 --keepe 0.97                      # 이 스크립트의 이전 판 (배치마다 relu 벌점)
  2) 1 에서 --it 10000 --keepw 20 --keepf 20 --keept 0.8 --keepe 0.98 --out p1.pt
  3) p1 에서 약 2250회, 1 과 같은 이전 판, --keepf 40 --keepe 0.97 --ps 96 --bs 24  -> p3.pt
  4) p3 에서 약 3000회 --keepw 100 --keepf 40 --keept 0.8 --keepe 0.985 --tf m:0.6 --out p4.pt
  5) p4 에서 약 3000회 --keepw 100 --keepf 100 --keept 0.8 --keepe 0.99 --tf m:0.65,x:0.95,y:0.8,f:0.9 --out p5.pt
  6) p3 과 p5 의 가중치 평균에서 --it 10000 --lr 4e-4 --keepw 100 --keepf 100 --keept 0.8 --keepe 0.99 --tf m:0.55,x:0.95,y:0.8,f:0.88 --gauge 0.4 --ljit 0.35 --ema 0.9995 --out p6.pt
  7) (p6 x 2 + p4) / 3 -> u.pt     # 같은 줄기에서 갈라진 모델이라 평균할 수 있다. PR #31 은 이것을 --scale 0.8 로 내보냈다
8~10 공통: --lr 4e-4 --ps 96 --bs 24 --mg 8 --clip 1 --ema 0.9995 --gauge 0.4 --ljit 0.35, --train F,Y,X,M,R
  8) --init u.pt --it 10000 중 약 3300회 --keepw 200 --keepf 200 --keept 0.8 --keepe 0.99 --tf m:0.5,x:0.95,y:0.85,f:0.9,r:0.95 --cams 0.22,0.17,0.14,0.15,0.32 --out t1.pt   # 과하게 선명해져 멈춤
  9) --init t1.pt --it 6000 --keepw 100 --keepf 50 --keepe 0.98 --te y:0.95,x:0.96,r:0.96 --tf m:0.5,x:0.85,y:0.8,f:0.88,r:0.8 --cams (8 과 같음) --out t2.pt
  10) t2 와 u 의 평균에서 --it 9000 --keepw 100 --keepf 50 --keepe 0.985 --te y:0.98,x:0.98,r:0 --tf m:0.58,x:0.9,y:0.8,f:0.92,r:0 --cams 0.2,0.15,0.07,0.15,0.43 --out t3.pt
  11) export_weights.py t3.pt,t3.pt,t2.pt src/nr_ai_weights.h --scale 0.65
3, 4, 5, 8 은 도중에 멈춘 점을 썼다. 정확히 같은 가중치를 다시 만드는 순서가 아니라 과정의 기록이다. 새로 학습할 때는 6 의 설정으로 처음부터 길게 돌리는 것부터 해 볼 것.
12~15 (위치를 맞춘 앞뒤 프레임을 더한 특징 20개, 움직이는 장면 표본 H = gen_motion.py 로 만든 h* 21개: ALEXA 35 7, ALEXA MINI 4, SONY 4, RED 6). V = 11 의 가중치, F 는 s70,s84,z66,pa66,pb64,o1,o3 만.
공통: --ps 96 --bs 24 --mg 8 --clip 1 --ema 0.9995 --gauge 0.4 --ljit 0.35 --keepw 100 --keepf 50 --keepe 0.985 --train F,Y,X,M,R,H. --cams 순서는 f, h, m, r, x, y
  12) --init V.pt --it 9000 --lr 5e-4 --te y:0.98,x:0.98,r:0,h:0.98 --tf m:0.58,x:0.9,y:0.8,f:0.92,r:0,h:0.65 --cams 0.15,0.3,0.09,0.13,0.13,0.2 --out a1.pt   # 움직임은 좋아지고 정지 장면은 V 보다 나빠졌다(후지 -0.9 dB)
  13) --init a1.pt --it 7000 --lr 4e-4 --te y:0.9,x:0.98,r:0,h:0.98 --tf m:0.56,x:0.85,y:0.3,f:0.84,r:0,h:0.5 --cams 0.2,0.27,0.14,0.08,0.12,0.19 --teach V.pt:0.65:1:fmxy --out a2.pt   # 3000회 때와 7000회 때의 평균을 다음에 썼다
  14) --init (a2 의 3000회와 7000회 평균) --it 3500 --lr 2.5e-4 --te y:0.95,x:0.98,r:0,h:0.98 --tf m:0.56,x:0.85,y:0.3,f:0.72,r:0,h:0.5 --cams (13 과 같음) --teach V.pt:0.65:2:fmrxy --out a3.pt
  15) export_weights.py a3.pt src/nr_ai_weights.h --scale 0.85
16~20 (앞뒤 2장이 기본이 되어, 2장으로 만든 표본을 더했다). NAME_2 = 같은 센터를 앞뒤 2장(K = 2)으로 다시 만든 표본. 12~15 의 표본에서 _2 를 두 번, 4장 표본(H 전부, F 와 Y, X, M, R 의 일부)을 한 번씩 --train 에 넣는다. R 은 4장 표본만 있다.
공통: 12~15 의 공통 설정 + --te y:0.95,x:0.98,r:0,h:0.98 --cams 0.17,0.33,0.14,0.08,0.11,0.17 --teach a3.pt:0.85:2:fmrxy
  16) --init a3.pt, 움직임 표본(H)의 _2 만으로 짧게 -> p.pt. a3 와 p 의 가중치 평균 -> b0.pt   # p 만 쓰면 처음 보는 카메라(DJI)에서 크게 나빴다(루마 14.4 -> 11.1 dB)
  17) --init b0.pt --it 7000 (--lr 은 기록이 남지 않았다) --tf m:0.56,x:0.85,y:0.3,f:0.72,r:0,h:0.5 --teachx _2 --out b1.pt   # 3000, 4000, 5000, 7000회의 평균을 다음에 썼다. ALEXA MINI 소파 천이 나빠짐(2장 11.1 -> 9.6 dB)
  18) --init (17 의 평균) --it 2800 --lr 2.5e-4 --tf m:0.5,x:0.85,y:0.3,f:0.72,r:0,h:0.5 --teachx _2:fxy --out b2.pt   # MINI 는 2장 표본도 a3 에 묶고 약한 질감 목표를 낮춤
  19) (a3 + (18 의 1000회와 2800회 평균)) / 2 -> c.pt   # 18 만 쓰면 이미 깨끗한 평평한 면에 노이즈를 되살려 nr_ai_test 가 실패한다
  20) export_weights.py c.pt src/nr_ai_weights.h --scale 0.85
21~23 (DJI Inspire 3 표본 d* 8개와 그 _2 를 더했다. gen_handheld.py, 평가 구역과 겹치지 않는 구역). 표본 구성은 16~20 과 같고 d 를 더한다. --cams 순서는 d, f, h, m, r, x, y
공통: 12~15 의 공통 설정 + --cams 0.25,0.13,0.25,0.11,0.05,0.09,0.12 --teach c.pt:0.85:2:fhmrxy (2장 표본도 묶는다)
  21) --init c.pt --it 4000 --lr 3e-4 --te d:0.98,y:0.95,x:0.98,r:0,h:0.98 --tf d:0.8,m:0.5,x:0.85,y:0.3,f:0.72,r:0,h:0.5 --out d1.pt   # 1000회 때의 것을 다음에 썼다. 그 뒤로는 DJI 결을 과하게 살린다
  22) --init (21 의 1000회) --it 2000 --lr 2e-4 --te d:0.96,(나머지 21 과 같음) --tf d:0.62,(나머지 21 과 같음) --out d2.pt
  23) export_weights.py (22 의 1000회와 2000회 평균) src/nr_ai_weights.h --scale 0.85
24~28 (처음 보는 카메라에서 손해를 줄이도록, 카메라 과정을 흉내 낸 표본 U = u0..u637 을 더했다. gen_camera.py). c.pt = 19, d.pt = 22 의 평균(23 이 내보낸 것). 표본은 21~23 과 같고 U 를 더한다. --cams 순서는 d, f, h, m, r, u, x, y
공통: --ps 96 --bs 24 --mg 8 --clip 1 --ema 0.9995 --gauge 0.3 --ljit 0.25 --keepw 40 --keepf 20 --lf 10
  24) DJI 를 빼고 --init c.pt 에서 1000회(--lf 0), 이어서 2000회(--lf 10) -> e.pt   # --lf 가 없으면 U 로 배워도 처음 보는 카메라에서 넓은 면의 밝기를 옮긴다. DJI 를 안 배우고도 DJI 가 d.pt 와 거의 같았다
  25) --init e.pt --it 14000 --lr 5e-4 --cams 0.08,0.1,0.15,0.09,0.05,0.37,0.08,0.08 --te d:0.95,f:0.98,y:0.9,x:0.98,h:0.98,u:0.98,r:0,m:0.985 --tf d:0.6,f:0.75,m:0.6,x:0.8,y:0.1,h:0.5,u:0.7,r:0 --out f.pt   # 8000회에서 멈춤. 모든 카메라에 --lf 를 걸어 아는 카메라의 색이 0.3 dB 나빠졌다
  26) --init (f x 0.75 + d x 0.25) --it 14000 --lr 4e-4 --lfc uhm --cams 0.09,0.1,0.15,0.1,0.05,0.34,0.08,0.09 --te d:0.96,f:0.98,y:0.93,x:0.98,h:0.98,u:0.99,r:0,m:0.99 --tf d:0.65,f:0.75,m:0.65,x:0.8,y:0.1,h:0.5,u:0.75,r:0 --teach d.pt:0.85:1:frxy --out g.pt   # 12000, 13000, 14000회의 평균을 다음에 썼다. m:0.65 가 높아 ALEXA MINI 쿠션에 노이즈를 되살렸다
  27) --init (26 의 평균) --it 4000 --lr 2.5e-4 --lfc uh --cams 0.09,0.1,0.15,0.12,0.05,0.33,0.07,0.09 --te d:0.96,f:0.98,y:0.85,x:0.98,h:0.98,u:0.99,r:0,m:0.98 --tf d:0.65,f:0.68,m:0.5,x:0.8,y:0.1,h:0.5,u:0.75,r:0 --teach d.pt:0.85:1:fmrxy --out i.pt
  28) export_weights.py (27 의 2000, 3000, 4000회 평균) src/nr_ai_weights.h --scale 0.85
29~31 (밝은 DJI 낮 영상). j.pt = 28 에서 내보낸 평균. 낮 영상을 1/2 로 줄인 프레임을 gen_camera.py 의 장면으로 써서 K = k6000..k6079 (DJI 를 흉내 낸 카메라), U2 = u2000..u2059 (낮 영상), u2100..u2209 (정리된 ALEXA 35, MINI, SONY, RED 영상)를 만들었다. 24~28 의 공통 설정, 표본에 K, U2 를 더한다
  29) --init j.pt --it 12000 --lr 3e-4 --lfc uhk --cams 0.09,0.09,0.13,0.14,0.11,0.05,0.24,0.07,0.08 --te d:0.96,f:0.98,k:0.98,y:0.85,x:0.98,h:0.98,u:0.99,r:0,m:0.98 --tf d:0.65,f:0.68,k:0.75,m:0.5,x:0.8,y:0.1,h:0.5,u:0.75,r:0 --teach j.pt:0.85:1:dfmrxy --out l.pt   # 10000, 11000, 12000회의 평균 l 을 다음에 썼다. 노이즈가 아주 큰 장면에서 노이즈를 되살렸다
  30) 노이즈가 큰 표본 N = n0..n76 을 더해 --init (l x 0.6 + j x 0.4) --it 8000 --lr 3e-4 --lfc uhkn --cams 0.09,0.09,0.13,0.10,0.10,0.11,0.05,0.20,0.06,0.07 --te (29 와 같고 n:0.95) --tf d:0.65,f:0.68,k:0.72,m:0.5,x:0.75,y:0.1,h:0.5,u:0.72,r:0,n:0.3 --teach j.pt:0.85:1:dfmrxy --out o.pt
  31) export_weights.py (30 의 6000, 7000, 8000회 평균) src/nr_ai_weights.h --scale 0.85
32~41 (공개 자료). 지금 배포 가중치. F1a.pt = 31 에서 내보낸 평균. J = 공개 4K 영상으로 만든 j* (gen_handheld.py): Sony F65 1곳(Tears of Steel 촬영 원본, Blender Foundation, CC BY 3.0), Sony F55 6곳(Sparks), 얼굴, 식탁, 어두운 무대, 하늘, 차량, 조형물 6곳(Chimera, 이상 Netflix Open Content, CC BY 4.0). 선형이나 PQ 를 S-Log3 4:2:2 10비트로 바꿔 썼다
U = u0..u299 (사진), u3000..u3149 (F65 15개 장면을 1/2 로 줄인 것), u2000..u2039, u2100..u2155, N = n0..n59, K = k6000..k6059. U 와 N 의 센서 노이즈는 raw_noise.py 로 뽑은 실제 RAW 노이즈(Sony A7C, Canon 6D, 7D, D60). M, Y, X 는 프레임 둘씩, D 는 다섯, R 은 둘(34 부터 넷)로 줄였다
24~28 의 공통 설정 + --te d:0.96,f:0.98,h:0.98,j:0.98,k:0.98,m:0.98,n:0.95,r:0,u:0.99,x:0.98,y:0.85 --tf d:0.65,f:0.68,h:0.5,j:0.6,k:0.72,m:0.5,n:0.3,r:0,u:0.72,x:0.75,y:0.1
  32) J 를 빼고 --init F1a.pt --it 2500 --lr 3e-4 --lfc uhkn --teach F1a.pt:0.85:1:dfmrxy --cams (33 에서 j 를 뺀 것) --out p0.pt
  33) J(F65, F55) 를 더해 --init p0.pt --it 9000 --lr 3e-4 --lfc uhkn --teach F1a.pt:0.85:1:dfmrxy --cams 0.07,0.07,0.13,0.10,0.08,0.08,0.11,0.04,0.22,0.05,0.05 --out p1.pt   # 6000회에서 멈춤. 어두운 무대와 초록 배경지에서 노이즈를 되살리고 RED DRAGON 이 0.4 dB 나빠졌다
  34) J 에 Chimera 를 더해 --init p1.pt --it 8000 --lr 2.5e-4 --lfc uhknj --teach F1a.pt:0.85:2:dfmrxy --cams 0.09,0.10,0.11,0.11,0.07,0.08,0.09,0.09,0.16,0.05,0.05 --out p2.pt   # 4000회에서 멈춤. 초록 배경지는 그대로였다
  35) 진한 색 배경지 u4000..u4043, n4000..n4023 (두 번씩), k4000..k4007 (gen_backdrop.py) 을 더해 --init p2.pt --it 8000 (나머지는 34 와 같음) --out p3.pt
  36) uw0..uw59 (gen_camera.py 의 uw, 밝은 곳의 노이즈를 적게 잰 프로파일. 두 번씩) 을 더해 --init (35 의 6000, 7000, 8000회 평균) --it 4000 --lr 2e-4 (나머지는 34 와 같음) --out p4.pt   # 35 는 분석값보다 노이즈가 큰 밝은 옷에서 노이즈를 남겼다
  37) v = ((35 의 평균) + (36 의 2000, 3000, 4000회 평균)) / 2   # 36 만 쓰면 초록 배경지와 SONY 가 0.1~0.2 dB 나쁘다. 이 판은 빠르게 움직이는 옷의 흐린 로고를 이전 AI 보다 더 지웠고(4 화소 무늬 유지율 0.63 -> 0.53), 2장에서 초록 배경지에 가로줄 조각을 남겼다
  38) --init ((v + F1a) / 2) --it 4000 --lr 2.5e-4 --keepf 40 --te (34 와 같고 j:0.99,k:0.99) --tf (34 와 같고 j:0.88,k:0.82,u:0.80) --out q1.pt   # 1200회에서 멈추고 1000회를 썼다. 목표만 올리면 가로줄은 없어지지만 로고는 돌아오지 않는다
  39) kf0..kf63 (gen_camera.py 의 kf, 빠르게 지나가는 옷의 흐린 글자와 주름. 두 번씩) 을 더하고 U 는 짝수 번호, K 는 5 의 배수만 남겨 --init (38 의 1000회) --it 4000 --lr 3e-4 --keepf 40 --cams 0.08,0.09,0.10,0.10,0.16,0.07,0.08,0.07,0.15,0.05,0.05 --te (38 과 같음) --tf (34 와 같고 j:0.75,k:0.92,u:0.76) --out q2.pt   # 로고는 돌아왔지만 RED 와 초록 배경지에 노이즈가 더 남았다
  40) kf 는 한 번씩, 배경지 표본은 한 번 더 넣어 --init ((39 의 2000, 3000, 4000회 평균 + v) / 2) --it 3000 --lr 2e-4 --keepf 20 --tf (34 와 같고 j:0.65,k:0.82,u:0.70) (나머지는 39 와 같음) --out q3.pt
  41) ((40 의 1000, 2000, 3000회 평균) + F1a) / 2 -> export_weights.py src/nr_ai_weights.h --scale 0.85
함정: RED DRAGON 에 유지율 목표를 주면(9) 얼굴이 과하게 선명해졌다(정답이 약간 흐리고 쓸 수 있는 패치가 적다). 10 에서는 목표를 끄고(r:0) 비율도 줄였다.
함정: ALEXA MINI 의 약한 질감 목표를 높이면(0.65 이상) 평평한 면에 고주파 노이즈를 되살렸다. 삼각대 정답에 남은 고정 패턴 노이즈 탓으로 추정한다."""
import sys, os, time, copy, queue, threading, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import *
ap = argparse.ArgumentParser(); ap.add_argument('--it', type=int, default=6000); ap.add_argument('--np', default='/tmp/ai/np', help='표본을 풀어 두는 폴더 (mmap 으로 읽어 메모리를 아낀다)')
ap.add_argument('--ps', type=int, default=64); ap.add_argument('--bs', type=int, default=24); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--out', default='m.pt'); ap.add_argument('--prof', required=True); ap.add_argument('--ds', default='/tmp/ai/ds')
ap.add_argument('--cams', default='', help='카메라 묶음(이름순)마다 뽑는 비율, 예: 0.5,0.5 (비우면 표본마다 같은 확률)'); ap.add_argument('--init', default=''); ap.add_argument('--keepw', type=float, default=0.0); ap.add_argument('--keepf', type=float, default=0.0, help='약한 질감 항의 최대 세기 (--keepw 는 윤곽)'); ap.add_argument('--keept', type=float, default=0.85, help='약한 질감 유지율 목표'); ap.add_argument('--keepe', type=float, default=1.0, help='윤곽 유지율 목표'); ap.add_argument('--faint', default='0.25,1'); ap.add_argument('--kb2', type=float, default=0.5)
ap.add_argument('--gauge', type=float, default=0.0, help='특징 흔들기: 프로파일 기준값(특징 0-2, 6-8)에 exp(U(-g, g)) 를 곱한다'); ap.add_argument('--ljit', type=float, default=0.0, help='밝기 특징에 U(-v, v) 를 더한다')
ap.add_argument('--teach', default='', help='기준 모델:배율:세기:카메라글자들, 예: V.pt:0.65:0.5:fmxy. 그 카메라의 패치에서는 기준 모델의 출력에서 멀어지는 것도 손실로 센다(이미 잘하던 장면 지키기)'); ap.add_argument('--teachx', default='', help='이름이 이것으로 끝나는 표본은 --teach 에서 뺀다 (예: _2 = 앞뒤 2장으로 만든 표본). 뒤에 :카메라글자들 을 붙이면 그 카메라만 뺀다'); ap.add_argument('--nbdrop', type=float, default=0.05, help='앞 / 뒤 프레임 특징을 지우는 확률 (각각)'); ap.add_argument('--tf', default='', help='카메라별 약한 질감 목표, 예: m:0.6,f:0.8 (없으면 --keept)'); ap.add_argument('--te', default='', help='카메라별 윤곽 목표 (없으면 --keepe)'); ap.add_argument('--lf', type=float, default=0.0, help='보정의 저주파(루마 32, 색 64 화소 평균, 노이즈 단위)를 0 으로 당기는 세기. 없으면 처음 보는 카메라에서 넓은 면의 밝기와 색을 옮긴다'); ap.add_argument('--lfc', default='dfhkmnruxy', help='--lf 를 적용할 카메라 글자들'); ap.add_argument('--eta', type=float, default=0.1, help='세기를 조절하는 속도'); ap.add_argument('--mg', type=int, default=0, help='손실에서 빼는 패치 가장자리 화소'); ap.add_argument('--ema', type=float, default=0.0, help='가중치 이동 평균 (저장·평가에 쓴다)'); ap.add_argument('--clip', type=float, default=0.0, help='기울기 크기 상한')
ap.add_argument('--train', default='s70,s84,s98,s104,z66,z100,pa66,pa80,pa100,pb64,pb94,pc72,pd86,o1,o2,o3,o4,o5,o6'); ap.add_argument('--val', default='s76,s90,pb76,ov76,ov90')
a = ap.parse_args(); torch.manual_seed(0)
prof = read_prof(a.prof)
def cam(n): return n.rstrip('0123456789')[:1] if n[0] in 'yxmrhduknj' else 'f'   # 카메라 묶음: y* = SONY, x* = ALEXA 35, m* = ALEXA MINI, r* = RED DRAGON, d* = DJI Inspire 3, j* = 공개 4K 영상 (Sony F65, F55, Chimera) (모두 gen_handheld.py), h* = 정답 있는 움직임 표본 (gen_motion.py), u* = 카메라 과정을 흉내 낸 표본, k* = DJI 를 흉내 낸 낮 표본, n* = 노이즈가 아주 큰 표본 (모두 gen_camera.py), 나머지 = DSCF3615
def load(n):
    # x, o, t, nb, gt 는 float16 그대로 두고 특징은 패치마다 계산한다 (4K 표본 하나에 약 150 MB). prof/valid/hold 는 표본에 들어 있으면 그것을 쓴다
    src = os.path.join(a.ds, '%s.npz' % n); z = np.load(src); d = dict(n=float(z['n']))
    for q, k in (('x', 'x'), ('o', 'o'), ('t', 't'), ('nb', 'nb'), ('g', 'gt')):
        p = os.path.join(a.np, '%s_%s.npy' % (n, k))
        if k in z and (not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(src)): os.makedirs(a.np, exist_ok=True); t = '%s.%d.npy' % (p, os.getpid()); np.save(t, z[k]); os.replace(t, p)
        d[q] = np.load(p, mmap_mode='r')
    d['prof'] = read_prof(str(z['prof'])) if 'prof' in z else prof
    d['valid'] = z['valid'] if 'valid' in z else None; d['hold'] = [tuple(int(v) for v in r) for r in z['hold']] if 'hold' in z else HOLD
    d['hm'] = float(z['hold_margin']) if 'hold_margin' in z else 48
    d['w'] = float((prof[0][0] / d['prof'][0][0]) ** 2)   # 손실을 기준 프로파일의 노이즈 단위로 맞춘다
    return d
def cut(d, y, x, h, w):   # 특징(5x5 평균)이 화면 전체에서 계산한 값과 같도록 2화소 넓게 자른 뒤 잘라낸다
    H, W = d['x'].shape[:2]; y0, x0, y1, x1 = max(0, y - 2), max(0, x - 2), min(H, y + h + 2), min(W, x + w + 2); s = (slice(y0, y1), slice(x0, x1)); t = (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w))
    f, sm, oo, xo = features(d['x'][s].astype(np.float32), d['o'][s].astype(np.float32), d['prof'], d['t'][s].astype(np.float32), d['nb'][s].astype(np.float32)); return f[t], sm[t], oo[t], xo[t], rgb2ycc(d['g'][s].astype(np.float32))[t]
names = sorted(set(a.train.split(',') + a.val.split(','))); D = {}
t0 = time.time()
for n in names: D[n] = load(n)
print('loaded %d samples %.0fs' % (len(D), time.time() - t0), flush=True)
AMP = 'amx_bf16' in (open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else '')   # AMX 가 없는 CPU 에서 bf16 은 float32 보다 약 4배 느리다
ps = a.ps; tr = a.train.split(','); keep = {}
def boxsum(m): c = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.float64); c[1:, 1:] = m.astype(np.float64).cumsum(0).cumsum(1); return c
for n in tr:   # 평가 크롭 밖의 패치. 화면이 바뀌는 곳(입력-정답 오차가 중앙값의 3배 이상)과 정답이 유효하지 않은 곳은 뺀다
    d = D[n]; H, W = d['x'].shape[:2]; yy, xx = [v.ravel() for v in np.mgrid[0:H - ps:16, 0:W - ps:16]]; A = lambda m: (lambda c: c[yy + ps, xx + ps] - c[yy, xx + ps] - c[yy + ps, xx] + c[yy, xx])(boxsum(m))
    ok = A(hold_mask(H, W, int(d['hm']), d['hold'])) == 0
    if d['valid'] is not None: ok &= A(~d['valid']) == 0
    lum = lambda q: (q[..., 0].astype(np.float32) + q[..., 1] + q[..., 2]) / S3
    g = lum(d['g']); s = d['prof'][0][0] * curve(d['prof'][1], lum(d['o']) / S3); e = A((lum(d['x']) - g) ** 2) / A(s ** 2); ok &= e < np.median(e[ok]) * 3
    act = A((g - cv2.blur(g, (9, 9))) ** 2) if d['valid'] is not None else None   # 대부분 빈 화면인 표본은 절반을 질감이 큰 위쪽 20% 에서 뽑는다
    c = np.stack([yy, xx], 1); keep[n] = (c[ok], c[ok & (act >= np.percentile(act[ok], 80))] if act is not None else c[ok])
print('kept', {n: len(v[0]) for n, v in keep.items()}, flush=True)
def load_net(p):
    q = Net(); sd = torch.load(p); w = sd['e0.0.weight']; sd['e0.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], NF - w.shape[1], 3, 3)], 1); q.load_state_dict(sd); return q   # 특징이 적던 가중치에서 시작하면 새 특징의 가중치는 0
net = load_net(a.init) if a.init else Net()
if a.teach: _p, _s, _w, TCAM = a.teach.split(':'); TNET, TS, TW = load_net(_p).to(memory_format=torch.channels_last), float(_s), float(_w)
_K1 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16   # static_eval.py 의 대역과 같은 B3 스플라인 a trous
def _blur(y, st):
    k = torch.zeros(4 * st + 1); k[::st] = _K1; n = len(k)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (n // 2, n // 2, 0, 0), mode='replicate'), k.view(1, 1, 1, n))
    return torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, n // 2, n // 2), mode='replicate'), k.view(1, 1, n, 1))
TF, TE = ({v.split(':')[0]: float(v.split(':')[1]) for v in s.split(',') if v} for s in (a.tf, a.te))
KS = {}; LA = {}   # (묶음, 부분, 대역) 별 유지율의 분자·분모 이동합, 지금 세기
def keep_pen(z, g, x, sm, sel, w8, tag=''):
    # 디테일 유지 항 (루마, 대역 1 과 2, 가중 1 / kb2): -세기 x (결과 x 정답) / 화소 수. 세기는 유지율이 목표보다 낮으면 오르고 넘으면 내린다. 정답 신호의 크기는 (입력 x 정답)으로 잰다: 입력의 노이즈는 정답과 무관하므로 정답에 남은 노이즈나 정렬 흐려짐에 치우치지 않는다 (static_eval 의 keep 과 같은 정의).
    # keepf > 0 이면 약한 질감(정답의 국소 대비가 노이즈의 --faint 범위: 피부결 등. 그보다 약하면 빈 화면으로 보고 뺀다)을 따로 모은다. 한데 모으면 윤곽의 신호가 커서 약한 질감이 지워져도 벌점에 보이지 않는다
    zy, gy, xy, s = z[sel, :1], g[sel, :1], x[sel, :1], sm[sel, :1]; w8 = w8[sel]; p = 0.0; mm = max(8, a.mg); m = (slice(None), slice(None), slice(mm, -mm), slice(mm, -mm)); T = []
    for j, w in enumerate((1.0, a.kb2)):
        bz, bg, bx = [q - _blur(q, 1 << j) for q in (zy, gy, xy)]; zy, gy, xy = zy - bz, gy - bg, xy - bx
        T.append((w, bx * bg * w8, bz * bg * w8))
    if a.keepf <= 0: parts = [(a.keepw, a.keepe, 1.0)]
    else:
        b3 = gy - _blur(gy, 4); lo, hi = [float(v) for v in a.faint.split(',')]; r = _blur((g[sel, :1] - gy + b3) ** 2, 4) / s ** 2; e_ = (r >= hi * hi).float(); f = (r >= lo * lo).float() - e_   # 대역 1..3 의 국소 에너지
        parts = [(a.keepw, a.keepe, e_), (a.keepf, a.keept, f)]
    for name, (kw, tgt, mk) in zip(('edge', 'faint'), parts):
        tgt = (TF if name == 'faint' else TE).get(tag, tgt)
        for j, (w, e, c) in enumerate(T):
            k = (tag, name, j + 1); u = KS.setdefault(k, [0.0, 1e-20]); u[0] = 0.99 * u[0] + float((c.detach() * mk)[m].sum()); u[1] = 0.99 * u[1] + float((e * mk)[m].sum())
            LA[k] = min(kw, max(0.0, LA.get(k, 0.0) + a.eta * kw * (tgt - max(-1.0, min(2.0, u[0] / u[1])))))
            p = p - LA[k] * w * (c * mk)[m].sum() / (a.bs * e[m][0].numel())
    return p
CP = [float(v) for v in a.cams.split(',')] if a.cams else None; CG = {}
for n in tr: CG.setdefault(cam(n), []).append(n)
CK = sorted(CG); print('cameras', CG, flush=True)
opt = torch.optim.Adam(net.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.it)
def batch(rng):
    P = [[] for _ in range(5)]; V = []; TC = []; CM = []   # TC: 기준 모델을 쓰는 원소.  CM: 배치 원소마다 카메라 묶음, 유지율 제어에서 빼는 표본(움직이는 물체 o*)은 None
    for _ in range(a.bs):
        n = tr[rng.integers(len(tr))] if CP is None else (lambda L: L[rng.integers(len(L))])(CG[CK[rng.choice(len(CK), p=np.array(CP) / sum(CP))]])
        L = keep[n][int(rng.random() < 0.5)]; y, x = L[rng.integers(len(L))]; CM.append(None if n.startswith('o') else cam(n)); V.append(D[n]['w']); TC.append(bool(a.teach) and CM[-1] is not None and CM[-1] in TCAM and not (a.teachx and n.endswith(a.teachx.split(':')[0]) and cam(n) in (a.teachx + ':dfhkmnruxy').split(':')[1]))
        C = list(cut(D[n], y, x, ps, ps))
        if a.gauge > 0 or a.ljit > 0:   # 같은 노이즈라도 기준값(곡선이 1 인 밝기)은 카메라마다 다르다. 처음 보는 카메라에서 특징이 학습 범위를 벗어나지 않게 흔든다
            C[0] = C[0].copy(); C[0][..., [0, 1, 2, 6, 7, 8]] *= np.float32(np.exp(rng.uniform(-a.gauge, a.gauge))); C[0][..., 9] += np.float32(rng.uniform(-a.ljit, a.ljit))
        for k in range(2):   # 클립의 처음과 끝에는 앞이나 뒤 프레임이 없다
            if rng.random() < a.nbdrop: C[0] = C[0].copy(); C[0][..., 14 + 3 * k:17 + 3 * k] = 0
        for q, v in zip(P, C): q.append(v)
    P = [torch.from_numpy(np.stack(q).astype(np.float32)).permute(0, 3, 1, 2) for q in P]
    for k in (3, 2):
        if rng.random() < 0.5: P = [z.flip(k) for z in P]
    if rng.random() < 0.5: P = [z.transpose(2, 3) for z in P]
    return P + [torch.tensor(V, dtype=torch.float32).view(-1, 1, 1, 1), CM, TC]
def evaluate(net):
    res = {}
    with torch.no_grad():
        for n in a.val.split(','):
            d = D[n]; ein = eo = ea = ci = co = ca = 0; nn_ = d['n']; H, W = d['x'].shape[:2]; m = 24
            for x0, y0, cw, ch in d['hold'] or [(0, 0, W, H)]:   # 평가 구역이 없는 표본(u*)은 화면 전체
                Y0, X0 = max(0, y0 - 16) // 4 * 4, max(0, x0 - 16) // 4 * 4   # 망의 입력 크기는 4의 배수
                Y1, X1 = Y0 + (min(H, y0 + ch + 16) - Y0) // 4 * 4, X0 + (min(W, x0 + cw + 16) - X0) // 4 * 4; f, sm, oy, xy, g = cut(d, Y0, X0, Y1 - Y0, X1 - X0); t = lambda q: torch.from_numpy(q).permute(2, 0, 1)[None]
                ay = oy + net(t(f), t(sm))[0].permute(1, 2, 0).numpy(); s = (slice(y0 - Y0 + m, y0 - Y0 + ch - m), slice(x0 - X0 + m, x0 - X0 + cw - m)); v = d['valid'][y0 + m:y0 + ch - m, x0 + m:x0 + cw - m] if d['valid'] is not None else np.ones((ch - 2 * m, cw - 2 * m), bool)
                if not v.any(): continue
                e = lambda z, k: float(np.sum((z[s][..., k] - g[s][..., k])[v] ** 2)) / (1 if d['valid'] is not None else v.size)
                ei = e(xy, 0); ein += ei * (1 - 1 / nn_); eo += e(oy, 0) - ei / nn_; ea += e(ay, 0) - ei / nn_
                cin = e(xy, 1) + e(xy, 2); ci += cin; co += e(oy, 1) + e(oy, 2) - cin / nn_; ca += e(ay, 1) + e(ay, 2) - cin / nn_
            res[n] = (10 * np.log10(ein / eo), 10 * np.log10(ein / ea), 10 * np.log10(ci / co), 10 * np.log10(ci / ca))
    return res
def show(res): return ' '.join('%s Y %.2f->%.2f C %.2f->%.2f' % (n, *v) for n, v in res.items())
print('init', show(evaluate(net)), flush=True)
Q = queue.Queue(12); cv2.setNumThreads(1)
def feeder(seed):
    r = np.random.default_rng(seed)
    while True: Q.put(batch(r))
for k in range(3): threading.Thread(target=feeder, args=(100 + k,), daemon=True).start()
net = net.to(memory_format=torch.channels_last); avg = copy.deepcopy(net); one = torch.ones(1); mg = (slice(None), slice(None)) + (slice(a.mg, ps - a.mg),) * 2
t0 = time.time(); run = 0
for it in range(1, a.it + 1):
    F, SM, O, X, G, W8, CM, TC = Q.get()
    with torch.autocast('cpu', torch.bfloat16, enabled=AMP): r = net(F.contiguous(memory_format=torch.channels_last), one)
    r = r.float() * SM; mse = ((O + r - G) ** 2 * W8)[mg].mean()
    if a.teach:
        sel = torch.tensor(TC)
        if sel.any():
            with torch.no_grad(), torch.autocast('cpu', torch.bfloat16, enabled=AMP): t = TNET(F[sel].contiguous(memory_format=torch.channels_last), one)
            mse = mse + TW * ((r[sel] - TS * t.float() * SM[sel]) ** 2 * W8[sel])[mg].mean() * float(sel.float().mean())
    # 유지율 제어가 있을 때만 MSE 를 화소당 세 채널 합(x3)으로 써서 단위를 맞춘다. 카메라 묶음마다 따로 모아, 한 카메라의 이득이 다른 카메라의 손실을 가리지 않게 한다
    loss = mse if a.keepw <= 0 else mse * 3 + sum(keep_pen(O + r, G, X, SM, torch.tensor([c == k for c in CM]), W8, k) for k in CK if k in CM)
    if a.lf > 0 and any(c in a.lfc for c in CM if c):
        q = (r / SM)[torch.tensor([bool(c) and c in a.lfc for c in CM])][mg]; pool = torch.nn.functional.avg_pool2d
        loss = loss + a.lf * prof[0][0] ** 2 * ((pool(q[:, :1], 32, 16) ** 2).mean() + 2 * (pool(q[:, 1:], 64, 16) ** 2).mean()) * (len(q) / a.bs)
    opt.zero_grad(); loss.backward()
    if a.clip > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
    opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item(); e = min(a.ema, it / (it + 10))
    with torch.no_grad():
        for p, q in zip(avg.parameters(), net.parameters()): p.lerp_(q, 1 - e)
    if it % 200 == 0: print('it %d loss %.3e  %.0fs  keep %s' % (it, run, time.time() - t0, ' '.join('%s-%s%d %.2f/%.0f' % (*k, u[0] / u[1], LA[k]) for k, u in sorted(KS.items()))), flush=True)
    if it % 1000 == 0 or it == a.it: print('val', show(evaluate(avg)), flush=True); torch.save(avg.state_dict(), a.out)
