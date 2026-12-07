# -*- coding: utf-8 -*-
"""1014 消消乐（geetest icon-crush）：3x3 板，交换两块使三连。
实测：eg_captcha/geetest/icon-crush 12/12（以 result.json 的 solution.board 复核）。
"""
import itertools
import numpy as np, cv2

LINES = ([[(i,0),(i,1),(i,2)] for i in range(3)]
         + [[(0,j),(1,j),(2,j)] for j in range(3)])  # 只认行/列
FLAT = [(r,c) for r in range(3) for c in range(3)]

def _cells(img):
    h,w = img.shape[:2]
    return [[cv2.resize(img[int(r*h/3):int((r+1)*h/3), int(c*w/3):int((c+1)*w/3)],(144,144))
             for c in range(3)] for r in range(3)]

def _ncc(a,b):
    return float(np.mean([cv2.matchTemplate(a[:,:,i],b[:,:,i],cv2.TM_CCOEFF_NORMED)[0,0]
                          for i in range(3)]))

def solve_crush(img, thr=0.95):
    if img is None: return {"code":-1,"error":"no image"}
    if isinstance(img,str):
        from solver.preprocess import load as _load
        try:
            img = _load(img, "bgr")
        except Exception:
            img = None
    if img is None or img.shape[0]<60: return {"code":-1,"error":"decode failed"}
    cl=_cells(img)
    S=np.zeros((9,9))
    for i in range(9):
        for j in range(i+1,9):
            S[i,j]=S[j,i]=_ncc(cl[FLAT[i][0]][FLAT[i][1]], cl[FLAT[j][0]][FLAT[j][1]])
    lab=[-1]*9; k=0
    for i in range(9):
        if lab[i]>=0: continue
        lab[i]=k
        for j in range(i+1,9):
            if lab[j]<0 and S[i,j]>=thr: lab[j]=k
        k+=1
    for a,b in itertools.combinations(range(9),2):
        L2=list(lab); L2[a],L2[b]=L2[b],L2[a]
        for ln in LINES:
            if len({L2[FLAT.index(p)] for p in ln})==1:
                return {"code":0,"swap":[list(FLAT[a]),list(FLAT[b])],
                        "line":[list(p) for p in ln],"groups":lab,
                        "method":"color-ncc+swapsearch","confidence":0.9}
    return {"code":-1,"error":"no swap found","groups":lab}
