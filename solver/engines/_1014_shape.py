# -*- coding: utf-8 -*-
"""1014 消消乐 · 形状特征交换穷举（不聚类，直接验证交换后三格两两相似）。"""
import itertools, numpy as np, cv2

LINES = ([[(i,0),(i,1),(i,2)] for i in range(3)]
         + [[(0,j),(1,j),(2,j)] for j in range(3)]
         + [[(0,0),(1,1),(2,2)],[(0,2),(1,1),(2,0)]])
FLAT=[(r,c) for r in range(3) for c in range(3)]

def _feat(x):
    hsv=cv2.cvtColor(x,cv2.COLOR_BGR2HSV)
    bg=cv2.inRange(hsv,(0,0,215),(180,45,255))
    fg=cv2.bitwise_not(bg)
    fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    ys,xs=np.where(fg>0)
    if len(xs)<80: return None
    y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
    crop=x[y0:y1+1,x0:x1+1]; m=fg[y0:y1+1,x0:x1+1]
    g=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype(np.float32)
    g=cv2.resize(g,(56,56)); mm=cv2.resize(m,(56,56)).astype(np.float32)/255.0
    g=(g-g.mean())/(g.std()+1e-6)
    return g, mm

def _sim(a,b):
    if a is None or b is None: return 0.0
    ga,ma=a; gb,mb=b
    union=(ma+mb-ma*mb).sum()
    iou=float((ma*mb).sum()/union) if union>1e-6 else 0.0
    ncc=float((ga*gb).mean())
    return 0.5*iou+0.5*ncc

def solve_shape(img, tau=None, max_sols=8):
    h,w=img.shape[:2]
    F=[]
    for r in range(3):
        for c in range(3):
            x=img[int(r*h/3):int((r+1)*h/3),int(c*w/3):int((c+1)*w/3)]
            F.append(_feat(x))
    S=np.eye(9)
    vals=[]
    for i in range(9):
        for j in range(i+1,9):
            S[i,j]=S[j,i]=_sim(F[i],F[j]); vals.append(S[i,j])
    if tau is None:
        sv=np.sort(np.array(vals))
        diffs=np.diff(sv)
        # 只在 0.30-0.95 区间找最大间隙，避免把异类间隙当阈值
        cand=[(d,sv[k]) for k,d in enumerate(diffs) if 0.30<=sv[k]<=0.95]
        if not cand: tau=0.90
        else:
            cand.sort(reverse=True); tau=float(cand[0][1]+ (cand[0][0]*0.5))
    sols=[]
    for a,b in itertools.combinations(range(9),2):
        for ln in LINES:
            ok=True
            for x,y in itertools.combinations(ln,2):
                i=FLAT.index(x); j=FLAT.index(y)
                v=S[i,j]
                if i==a: v=S[b,j]
                elif i==b: v=S[a,j]
                if j==a: v2=S[b,i]
                elif j==b: v2=S[a,i]
                else: v2=None
                # 两个端点都被换的情况单独算
                if {i,j}=={a,b}:
                    v=S[a,b]
                if v<tau: ok=False; break
            if ok: sols.append(((a,b),ln))
        if len(sols)>=max_sols: break
    return {"tau":float(tau),"sols":[[list(x),list(y)] for x,y in sols],
            "S":S.round(3).tolist(),"groups_hint":None}
