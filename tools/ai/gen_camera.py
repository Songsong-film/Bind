#!/usr/bin/env python3
"""카메라 과정을 흉내 낸 학습/평가 표본 (정답 있음). 실제 카메라 몇 대로만 학습하면 처음 보는 카메라에서 AI 가 넓은 면의 밝기와 색을 옮기고 노이즈를 되살린다. 그래서 표본마다 다른 가상 카메라를 뽑는다.
  python tools/ai/gen_camera.py BIND_CLI PHOTOS.zip KIND N0 N1 [NOISE.npy] [RAWNOISE.npz,...]      표본 KIND<N0> .. KIND<N1-1>, 출력 /tmp/ai/ds/NAME.npz
깨끗한 사진(PNG 를 담은 zip, 짧은 변 1000 화소 이상; CLIC 2020 professional 을 썼다)에 카메라 움직임, 물체, 흔들림 번짐을 준 뒤 선형 빛 -> 베이어 모자이크 -> 샷/읽기 노이즈 -> 디모자이크(4가지) -> 화이트밸런스와 색 행렬 -> 로그 곡선(6가지)
-> 카메라 안의 노이즈 제거와 샤프닝 -> 4:2:2 -> 압축 순서로 만든다. NOISE.npy(gen_motion.py noise 의 출력)를 주면 표본의 30 % 는 실제 노이즈의 결을 바꿔 쓴다.
RAWNOISE(raw_noise.py 의 출력)를 주면 나머지 표본의 70 % 는 합성 노이즈 대신 실제 카메라 RAW 에서 잰 센서 노이즈(줄무늬, 꼬리 포함)와 그 카메라의 읽기/샷 비율을 쓴다.
사진 대신 PHOTOS 자리에 SCENE.npy:곡선:x,y,w,h:t0-t1 을 주면 노이즈가 적은 실제 영상(uint16 프레임들, 1/2 로 줄인 것)의 그 구역과 구간을 장면으로 써서 실제 움직임을 넣는다. 곡선은 CV 의 번호이고 선형 빛으로 되돌리는 데 쓴다.
KIND 가 k 나 q 로 시작하면 DJI 를 흉내 낸 카메라(D-Log, 4:2:2, 낮은 노이즈 위주)만 쓴다(q 는 평가용).
KIND 가 n 으로 시작하면 노이즈가 아주 큰 표본만 만든다(고감도).
KIND 의 둘째 글자가 w 이면(uw, vw) 밝은 곳의 노이즈를 실제보다 적게 잰 프로파일로 만든다. 이 표본이 없으면 그런 영상에서 AI 가 노이즈를 결로 보고 남긴다.
KIND 의 둘째 글자가 f 이면(kf, vf) 빠르게(프레임당 25~80 화소) 지나가는 옷을 얹는다. 옷에는 노이즈보다 흐린 글자, 주름, 짜임 무늬가 있다. 시간 필터가 쓸 수 없는 곳의 흐린 무늬를 AI 가 지우지 않도록 배운다.
KIND 는 u(학습) 또는 v(평가). 사진 열두 장 가운데 한 장은 v 에만 쓴다. 이름이 같으면 같은 표본이 나온다.
정답은 노이즈 없는 화면이 아니라 노이즈 있는 화면 12장의 평균에 맞춘다. 로그 곡선은 어두운 곳의 노이즈 평균을 옮기는데, 노이즈 없는 화면을 정답으로 쓰면 AI 가 밝기를 옮기도록 배운다."""
import sys, os, io, struct, zipfile, zlib, shutil, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import *; from convert import write_rimg
cv2.setNumThreads(1); CLI = Z = NZ = SC = None; RB = []
def names():
    L = []
    for i in Z.infolist():
        if i.filename.lower().endswith('.png') and 'MACOSX' not in i.filename and '/._' not in i.filename:
            w, h = struct.unpack('>II', Z.open(i).read(24)[16:24])
            if min(w, h) >= 1000 and max(w, h) >= 1400: L.append(i.filename)
    return sorted(L)
def auto(paths, ci, prof):
    r = subprocess.run([CLI, '--frames', ','.join(paths), '--center-index', str(ci), '--out', prof + '.rimg', '--profile', 'auto-t', '--auto-tune', '--save-profile', prof, 'gamma=0', 'temporal=0', 'lumaNR=0', 'chromaNR=0', 'quality=0'], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr[-500:])
    os.remove(prof + '.rimg'); return [v for v in r.stdout.split() if v.startswith(('lumaNR=', 'chromaNR=', 'detail='))]
KS={'bil':(np.float32([[0,1,0],[1,4,1],[0,1,0]])/4,np.float32([[1,2,1],[2,4,2],[1,2,1]])/4)}
MG=np.float32([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],[0,0,2,0,0],[0,0,-1,0,0]])/8
def mosaic(x):
    m=x[...,1].copy(); m[0::2,1::2]=x[0::2,1::2,0]; m[1::2,0::2]=x[1::2,0::2,2]; return m   # GRBG
def demosaic(r,kind):
    H,W=r.shape; mr=np.zeros((H,W),np.float32); mb=mr.copy(); mr[0::2,1::2]=1; mb[1::2,0::2]=1; mg=1-mr-mb; f=lambda a,k: cv2.filter2D(a,-1,k,borderType=cv2.BORDER_REFLECT_101); kg,kc=KS['bil']
    if kind==0: return np.stack([f(r*mr,kc),f(r*mg,kg),f(r*mb,kc)],-1)
    if kind==1: G=f(r*mg,kg)
    elif kind==2: G=np.where(mg>0,r,f(r,MG))
    else:   # edge directed green
        gh=cv2.filter2D(r,-1,np.float32([[-1,2,2,2,-1]])/4,borderType=cv2.BORDER_REFLECT_101); gv=cv2.filter2D(r,-1,np.float32([[-1,2,2,2,-1]]).T/4,borderType=cv2.BORDER_REFLECT_101)
        dh=cv2.blur(np.abs(cv2.filter2D(r,-1,np.float32([[1,0,-2,0,1]]),borderType=cv2.BORDER_REFLECT_101)),(3,3)); dv=cv2.blur(np.abs(cv2.filter2D(r,-1,np.float32([[1,0,-2,0,1]]).T,borderType=cv2.BORDER_REFLECT_101)),(3,3)); G=np.where(mg>0,r,(gh*dv+gv*dh)/(dh+dv+1e-9))
    return np.stack([G+f((r-G)*mr,kc),G,G+f((r-G)*mb,kc)],-1)
L10=lambda x:np.log10(np.maximum(x,1e-7))
def slog3(x): return np.where(x>=.01125,(420+L10((x+.01)/.19)*261.5)/1023,(x*(171.2102946929-95)/.01125+95)/1023)
def logc3(x): return np.where(x>.010591,.247190*L10(5.555556*x+.052272)+.385537,5.367655*x+.092809)
def flog2(x): return np.where(x>=.000889,.245281*L10(5.555556*x+.064829)+.384316,8.799461*x+.092864)
def dlog(x): return np.where(x<=.0078,6.025*x+.0929,L10(x*.9892+.0108)*.256663+.584555)
def rl3g10(x): y=x+.01; return np.where(y<0,y*15.1927,.224282*L10(np.maximum(y,0)*155.975327+1))
def g709(x): return np.where(x<.018,4.5*x,1.099*np.power(np.maximum(x,1e-7),.45)-.099)
CV=[slog3,logc3,flog2,dlog,rl3g10,g709]
def cv_f(f,X): return np.maximum.accumulate(f(X))
DM=np.float32([[np.sqrt((1 if k==0 else 2)/8)*np.cos((2*n+1)*k*np.pi/16) for n in range(8)] for k in range(8)])
def codec(p,q,wt):   # 8x8 DCT quantiser, step in 10-bit codes growing with frequency
    H,W=p.shape; B=p[:H//8*8,:W//8*8].reshape(H//8,8,W//8,8).transpose(0,2,1,3); C=DM@B@DM.T; u=np.add.outer(np.arange(8),np.arange(8)); s=np.float32(q*(1+wt*u))/1023; C=np.round(C/s)*s; o=p.copy(); o[:H//8*8,:W//8*8]=(DM.T@C@DM).transpose(0,2,1,3).reshape(H//8*8,W//8*8); return o
def ycc(x): Y=x@np.float32([.2126,.7152,.0722]); return Y,(x[...,2]-Y)/1.8556,(x[...,0]-Y)/1.5748
def rgb(Y,u,v): r=Y+1.5748*v; b=Y+1.8556*u; return np.stack([r,(Y-.2126*r-.0722*b)/.7152,b],-1)
def c422(u): H,W=u.shape; return cv2.resize(cv2.resize(u,(W//2,H),interpolation=cv2.INTER_AREA),(W,H),interpolation=cv2.INTER_LINEAR)
def main(kind,i):
    name=f'{kind}{i}'; fast=kind[1:]=='f'; dji=kind[0] in 'kq' and not fast; R=np.random.default_rng(zlib.crc32(name.encode())); U=R.uniform; N=NAMES; val=kind[0] in 'vq'; pool=N[::12] if val else [n for k,n in enumerate(N) if k%12]
    im=lambda: cv2.cvtColor(cv2.imdecode(np.frombuffer(Z.read(pool[R.integers(len(pool))]),np.uint8),1),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    W,H=(960,640) if SC is None else (min(960,SC[2][2]//4*4),min(640,SC[2][3]//4*4)); K=int(R.choice([0,1,2,3,4],p=[.05,.05,.6,.05,.25])) if not val else 2; nF=2*max(K,2)+1; c=nF//2
    osf=float(R.choice([1,1,1,1.5,2])); w,h=int(W*osf)//4*4,int(H*osf)//4*4
    lin=lambda q: np.where(q<=.04045,q/12.92,((q+.055)/1.055)**2.4).astype(np.float32)
    A=lin(im()) if SC is None else np.zeros((1200,1600,3),np.float32); s0=min(A.shape[1]/w,A.shape[0]/h); sc=float(U(min(.75,s0*.8),min(2.0,s0*.95))) if s0>.6 else s0*.95
    if sc>1: A=cv2.GaussianBlur(A,(0,0),.42*sc)
    mt=R.choice(4,p=[.3,.3,.25,.15]) if K else 0; sp=[0.1,2.5,9,24][mt]*osf; an=U(0,6.28); v=np.array([np.cos(an),np.sin(an)])*U(.3,1)*sp; acc=R.normal(size=2)*sp*.08; rot=R.normal()*(.002*(mt>0)); zm=R.normal()*(.003*(mt>0)); jit=R.normal(size=(nF,2))*(U(0,.4) if mt else U(0,.15))*osf
    cx,cy=A.shape[1]/2+U(-1,1)*max(0,A.shape[1]-w*sc)/2,A.shape[0]/2+U(-1,1)*max(0,A.shape[0]-h*sc)/2; th0=R.normal()*.05
    objs=[]
    if K and R.random()<.5 and SC is None:
        B=lin(im()); B=B*float(U(.4,1.6))
        for _ in range(R.integers(1,5)):
            r=U(50,190)*osf; m=np.zeros((int(2*r)+8,)*2,np.float32); pts=np.float32([[r+4+r*U(.55,1)*np.cos(t),r+4+r*U(.55,1)*np.sin(t)] for t in np.linspace(0,6.28,int(R.integers(5,14)),endpoint=False)]); cv2.fillPoly(m,[pts.astype(np.int32)],1.0); m=cv2.GaussianBlur(m,(0,0),U(.5,1.5)*osf); q=m.shape[0]
            if min(B.shape[:2])<=q: continue
            y0,x0=R.integers(B.shape[0]-q),R.integers(B.shape[1]-q); a2=U(0,6.28); objs.append((B[y0:y0+q,x0:x0+q],m,U(0,w-q),U(0,h-q),np.array([np.cos(a2),np.sin(a2)])*U(.5,14)*osf,R.normal()*.01))
    lens=U(0,.9)*osf; shut=U(.3,1) if mt>=2 and R.random()<.6 else 0
    def scene(t):
        def at(t):
            d=v*t+acc*t*t/2+jit[int(np.clip(round(t)+c,0,nF-1))]; th=th0+rot*t; z=sc*(1+zm*t); M=np.float32([[z*np.cos(th),-z*np.sin(th),0],[z*np.sin(th),z*np.cos(th),0]]); M[:,2]=np.float32([cx,cy])+d*sc-M[:,:2]@np.float32([w/2,h/2])
            o=cv2.warpAffine(A,M,(w,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
            for T,m,x,y,vo,ro in objs:
                q=m.shape[0]; X,Y=x+vo[0]*t,y+vo[1]*t; M2=cv2.getRotationMatrix2D((q/2,q/2),float(ro*t*57.3),1); M2[:,2]+=(X,Y); x0,y0=int(max(0,X-q*.3)),int(max(0,Y-q*.3)); x1,y1=int(min(w,X+q*1.3)),int(min(h,Y+q*1.3))
                if x1-x0<8 or y1-y0<8: continue
                M2[:,2]-=(x0,y0); k=cv2.warpAffine(m,M2,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR)[...,None]; o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-k)+cv2.warpAffine(T,M2,(x1-x0,y1-y0),flags=cv2.INTER_CUBIC)*k
            return o
        o=np.mean([at(t+e*shut) for e in np.linspace(-.5,.5,7)],0) if shut else at(t); o=np.maximum(o,0)
        return (cv2.GaussianBlur(o,(0,0),lens) if lens>.25 else o).astype(np.float32)
    if SC is not None:   # 실제 영상. 거꾸로 재생하거나 한 프레임씩 건너뛰어 움직임을 늘린다
        a,cv,(bx,by,bw,bh),(t0,t1)=SC; st=int(R.choice([1,1,2]))*int(R.choice([-1,1])); m=abs(st)*c; tc=int(R.integers(t0+m,t1-m)); x0,y0=bx+int(R.integers(bw-W+1)),by+int(R.integers(bh-H+1)); fl=R.random()<.5
        X=np.linspace(0,1.4,8192) if cv==5 else np.concatenate([[-.02],np.geomspace(1e-5,60,8192)]); Yc=cv_f(CV[cv],X)
        def scene(t):
            f=np.interp(a[tc+st*int(t),y0:y0+H,x0:x0+W]/65535.,Yc,X).astype(np.float32); f=np.maximum(f[:,::-1] if fl else f,0); return np.maximum(cv2.resize(f,(w,h),interpolation=cv2.INTER_CUBIC),0) if osf>1 else np.ascontiguousarray(f)
    if fast:
        base=scene; qz=int(R.integers(560,900)*osf); pt=np.zeros((qz,qz),np.float32); mw=max(1,int(round(osf)))
        for _ in range(int(R.integers(4,9))):   # 글자 줄 (외곽선이 있는 것과 없는 것)
            tx=''.join(chr(int(k)) for k in R.integers(65,91,int(R.integers(3,10)))); fs=U(1.5,6)*osf; th=int(U(2,14)*osf)+1; l=np.zeros((qz,qz),np.uint8); cv2.putText(l,tx,(int(U(-.1,.3)*qz),int(U(.15,.95)*qz)),int(R.integers(0,5)),fs,255,th,16); l=l.astype(np.float32)/255
            l=l-cv2.erode(l,np.ones((2*mw+1,)*2)) if R.random()<.5 else l; l=cv2.warpAffine(l,cv2.getRotationMatrix2D((qz/2,qz/2),float(U(-25,25)),1),(qz,qz)); pt+=l*R.choice([-1,1])*U(.4,1)
        for _ in range(int(R.integers(8,24))):   # 주름과 솔기
            p0=U(0,qz,2); an2=U(0,6.28); P_=np.int32([p0+np.array([np.cos(an2),np.sin(an2)])*t_*qz/6+R.normal(size=2)*qz*.03*t_ for t_ in range(7)]); l=np.zeros((qz,qz),np.uint8); cv2.polylines(l,[P_],False,255,int(U(1,10)*osf)+1,16); pt+=cv2.GaussianBlur(l.astype(np.float32)/255,(0,0),U(.6,6)*osf)*R.choice([-1,1])*U(.4,1.5)
        we=cv2.GaussianBlur(R.normal(size=(qz,qz)).astype(np.float32),(0,0),U(.6,1.6)*osf); pt+=we/we.std()*U(.05,.25); fold=cv2.GaussianBlur(R.normal(size=(qz,qz)).astype(np.float32),(0,0),U(25,70)*osf); fold/=fold.std()
        cl_=np.float32(U(.12,1,3)); con2=np.exp(U(np.log(.07),np.log(.35))); r_=qz/2-6*osf; m_=np.zeros((qz,qz),np.float32); cv2.fillPoly(m_,[np.int32([[qz/2+r_*k_*np.cos(t_),qz/2+r_*k_*np.sin(t_)] for t_,k_ in zip(np.linspace(0,6.28,9,endpoint=False),U(.75,1,9))])],1.0); m_=cv2.GaussianBlur(m_,(0,0),U(.8,3)*osf)[...,None]
        lv=max(float(np.percentile(base(0),60)),1e-3)*U(.5,2); T_=(cl_*lv*(np.exp(con2*pt)*np.exp(.3*fold))[...,None]).astype(np.float32); an3=U(0,6.28); vf=np.array([np.cos(an3),np.sin(an3)])*U(25,80)*osf; c0=np.array([w,h])*U(.35,.65,2); af=R.normal(size=2)*4*osf; rf=R.normal()*.01; sh=U(.01,.12)
        def scene(t):
            o=base(t); A_=np.zeros((h,w,4),np.float32)
            for e in np.linspace(-.5,.5,9):
                k_=t+e*sh; M2=cv2.getRotationMatrix2D((qz/2,qz/2),float(rf*k_*57.3),1); M2[:,2]+=c0+vf*k_+af*k_*k_/2-qz/2; A_+=cv2.warpAffine(np.dstack([T_*m_,m_]),M2,(w,h),flags=cv2.INTER_CUBIC)/9
            return np.maximum(o*(1-A_[...,3:])+A_[...,:3],0).astype(np.float32)
    # camera
    con=U(.8,1.6); ev=10**U(np.log10(.03),np.log10(.35)); sat=U(.5,1.1); tint=np.exp(R.normal(size=3)*.15); s1=scene(0); g=max(np.median(s1.mean(-1)),s1.mean()*.4)+1e-4; clip=U(1,6); look=lambda q: (lambda e:np.clip(e.mean(-1,keepdims=True)*(1-sat)+e*sat,0,clip))(ev*np.power(q/g,con)*tint).astype(np.float32)
    a_=U(0,.55); M=np.eye(3)*(1+2*a_); off=-a_*(np.ones((3,3))-np.eye(3)); jm=1+R.normal(size=(3,3))*.4; M=M+off*jm; M=np.float32(M/M.sum(1,keepdims=True)); Mi=np.linalg.inv(M).astype(np.float32); wb=np.float32([U(1.1,2.6),1,U(1.1,3.0)]); dk=int(R.integers(4)); cf=CV[R.choice(6,p=[.2,.2,.18,.17,.17,.08])]
    cnr=U(.6,2.2)*osf if R.random()<.35 else 0; lnr=U(.35,.65) if R.random()<.25 else 0; shp=U(.2,.8) if R.random()<.2 else 0; sub=R.random()<.75; floor=-U(.002,.01); q=U(.8,5) if R.random()<.6 else 0; wt=U(0,.5); real=NZ is not None and R.random()<.3
    if dji: cf=dlog; sub=True; con=U(.85,1.2); sat=U(.8,1.1); ev=10**U(np.log10(.06),np.log10(.4)); shp=0; cnr=cnr if R.random()<.5 else 0; q=U(.8,4); look=lambda q_: (lambda e:np.clip(e.mean(-1,keepdims=True)*(1-sat)+e*sat,0,clip))(ev*np.power(np.maximum(q_,0)/g,con)*tint).astype(np.float32)
    if fast: cf=slog3 if R.random()<.6 else cf; sub=True; shp=0; ev=10**U(np.log10(.02),np.log10(.15)); con=U(.9,1.2); cnr=max(cnr,U(.6,2)*osf)
    def cam(e,nz=None,out=False):
        r=mosaic((e@Mi.T)/wb)
        if nz is not None: r=nz(r)
        o=np.maximum((demosaic(r,dk)*wb)@M.T,floor); o=cf(o).astype(np.float32)
        if cnr or lnr or shp:
            Y,u_,v_=ycc(o)
            if cnr: u_,v_=cv2.GaussianBlur(u_,(0,0),cnr),cv2.GaussianBlur(v_,(0,0),cnr)
            if lnr: Y=cv2.GaussianBlur(Y,(0,0),lnr)
            if shp: Y=Y+shp*(Y-cv2.GaussianBlur(Y,(0,0),1))
            o=rgb(Y,u_,v_)
        if osf>1: o=cv2.resize(o,(W,H),interpolation=cv2.INTER_AREA)
        return o
    def fin(o,n):
        Y,u_,v_=ycc(o)
        if sub: u_,v_=c422(u_),c422(v_)
        if n:
            if q: Y=codec(Y,q,wt); u_,v_=[codec(k_,q*1.4,wt) for k_ in (u_,v_)] if not sub else [cv2.resize(codec(k_[:,::2]*.5+k_[:,1::2]*.5,q*1.4,wt),(W,H),interpolation=cv2.INTER_LINEAR) for k_ in (u_,v_)]
            Y,u_,v_=[np.round(k_*876)/876 for k_ in (Y,u_,v_)]
        return rgb(np.clip(Y,-.068,1.09),np.clip(u_,-.57,.57),np.clip(v_,-.57,.57)).astype(np.float32)
    E=[look(scene(t-c)) for t in range(nF)]; cl=[cam(e) for e in E]; gt=fin(cl[c],0)
    tgt=np.exp(U(np.log(.03),np.log(.12))) if kind[0]=='n' else np.exp(U(np.log(.004),np.log(.055 if not dji else .02)))   # luma noise std of the log image
    if fast: tgt=np.exp(U(np.log(.006),np.log(.022)))
    if real:   # measured noise with a new spectrum, brightness law and colour share
        n0=int(R.integers(len(NZ)-nF)); bg=np.exp(U(-.6,.6,(2,4))); p=U(-.3,1.2); cs=np.exp(U(-.5,.9)); rs=U(.75,1.5) if R.random()<.5 else 1; fl=R.random(2)<.5
        def rn(k):
            z=NZ[n0+k].astype(np.float32); z=z[::-1] if fl[0] else z; z=z[:,::-1] if fl[1] else z
            z=z[:int(H/rs)+2,:int(W/rs)+2] if rs>1 else z[:min(z.shape[0],int(H/rs)),:min(z.shape[1],int(W/rs))]; z=cv2.resize(z,(W,H),interpolation=cv2.INTER_CUBIC if rs>1 else cv2.INTER_AREA) if rs!=1 else z[:H,:W]
            y=rgb2ycc(np.ascontiguousarray(z)); o=np.zeros_like(y)
            for b in range(4): l=cv2.GaussianBlur(y,(0,0),.8*2**b) if b<3 else 0*y; o+=(y-l)*np.float32([bg[0,b],bg[1,b]*cs,bg[1,b]*cs]); y=l
            return o
        Zs=[rn(k) for k in range(nF)]; k_=tgt/Zs[c][...,0].std()*S3; gn=lambda o:k_*np.minimum(3,.5/(np.maximum(cv2.GaussianBlur(o.mean(-1),(0,0),1),0)+.2))[...,None]**p
        F=[fin(o+ycc2rgb(z)*gn(o)/S3,1) for o,z in zip(cl,Zs)]
    else:
        bank=RB[R.integers(len(RB))] if RB and (val or R.random()<.7) else None
        ro=U(0,1.5)*(R.random()<.7); row=U(0,.25)*(R.random()<.3); ba=float(bank[1].mean())*np.exp(U(-.4,.4)) if bank else 0
        def rawz(h,w):   # 실제 센서 노이즈 (평균 0, 표준편차 1): 프레임마다 다른 자리를 잘라 쓴다. 베이어 네 평면의 자리는 그대로 둔다
            z=bank[0]; y,x=int(R.integers(z.shape[1]-h//2+1)),int(R.integers(z.shape[2]-w//2+1)); q=z[:,y:y+h//2,x:x+w//2].astype(np.float32)/1000; q=q[:,::-1] if R.random()<.5 else q; q=q[:,:,::-1] if R.random()<.5 else q
            o=np.empty((h,w),np.float32); o[0::2,0::2],o[0::2,1::2],o[1::2,0::2],o[1::2,1::2]=q; return o
        def nzf(a):   # shot variance a*x, read noise std equal to the shot noise at x = .003*ro
            if bank: return lambda r: (r+rawz(*r.shape)*np.sqrt(np.maximum(r,0)*a+a*ba)).astype(np.float32)
            rs_=np.sqrt(a*.004)*ro
            def f(r): n=R.normal(size=r.shape).astype(np.float32)*np.sqrt(np.maximum(r,0)*a+rs_**2); return (r+n+(R.normal(size=(r.shape[0],1)).astype(np.float32)*row*np.sqrt(a*.004) if row else 0)).astype(np.float32)
            return f
        a=1e-3
        for _ in range(3): e=(fin(cam(E[c],nzf(a)),0)-gt).mean(-1); a=float(np.clip(a*(tgt/e.std())**2,1e-7,.5))
        F=[fin(cam(e,nzf(a)),1) for e in E]
        # the target is the mean of noisy recordings, not the noise-free one: a log curve moves the mean of dark noisy pixels, and the AI must not learn to shift brightness. The shift is smooth, so blur its estimate
        b=np.mean([fin(cam(E[c],nzf(a)),0) for _ in range(12)],0)-gt; gt=(gt+cv2.GaussianBlur(b,(0,0),3)).astype(np.float32)
    d=f'/tmp/ai/tmp/{name}_f'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); P=[]
    for k,f in enumerate(F): write_rimg(f'{d}/{k}.rimg',f); P.append(f'{d}/{k}.rimg')
    prof=f'/tmp/ai/prof/{name}.prof'; I=[k for k in range(c-min(2,c),c+3)]; S=auto([P[k] for k in I],I.index(c),prof)
    if kind[1:]=='w':   # 밝은 곳의 노이즈를 실제보다 적게 잰 프로파일 (곡선의 상한이나 분석 못 한 밝기 때문에 생긴다)
        T=open(prof).read().split('\n'); n0,f=U(0,3.5),U(.25,.7)
        for i,l in enumerate(T):
            if l.startswith('curve'): k,v=l.split('='); T[i]=k+'='+' '.join('%.7g'%(float(q)*(1-(1-f)*np.clip((j-n0)/1.5,0,1))) for j,q in enumerate(v.split()))
        open(prof,'w').write('\n'.join(T))
    if K==4: S=[f'temporal={K}']+S
    J=list(range(c-K,c+K+1)); vm=np.zeros((H,W),bool); vm[12:-12,12:-12]=1
    P=[P[k] for k in J]; o=run_cli(CLI,prof,P,K,d+'/o',S)[...,:3]; tm=run_cli(CLI,prof,P,K,d+'/o',S+['view=8']); nb=run_nb(CLI,prof,P,K,d+'/o',S); x=read_rimg(P[K])[...,:3]; f16=lambda a:np.asarray(a).astype(np.float16)
    np.savez(f'/tmp/ai/ds/{name}.npz',x=f16(x),o=f16(o),t=f16(tm),nb=f16(nb),gt=f16(gt),n=1000.,valid=vm,prof=np.array(prof),hold=np.zeros((0,4),int)); shutil.rmtree(d)
    print('  ',name,'K%d mt%d os%.1f sc%.2f dk%d cf%d real%d std%.4f'%(K,mt,osf,sc,dk,CV.index(cf),real,tgt),flush=True)
if __name__ == '__main__':
    CLI = sys.argv[1]; NZ = np.load(sys.argv[6], mmap_mode='r') if len(sys.argv) > 6 else None; NAMES = []
    RB = [(z['z'], z['ba']) for z in map(np.load, sys.argv[7].split(','))] if len(sys.argv) > 7 else []
    if sys.argv[2].endswith('.zip'): Z = zipfile.ZipFile(sys.argv[2]); NAMES = names()
    else: f, cv, box, tt = sys.argv[2].split(':'); SC = (np.load(f, mmap_mode='r'), int(cv), [int(v) for v in box.split(',')], [int(v) for v in tt.split('-')])
    for q in ('ds', 'prof', 'tmp'): os.makedirs('/tmp/ai/' + q, exist_ok=True)
    for i in range(int(sys.argv[4]), int(sys.argv[5])):
        if not os.path.exists(f'/tmp/ai/ds/{sys.argv[3]}{i}.npz'): main(sys.argv[3], i)
