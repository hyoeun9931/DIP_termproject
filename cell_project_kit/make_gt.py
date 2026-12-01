#!/usr/bin/env python3
"""확인된 x,y 형식의 좌표를 마스크로 변환하는 출발점; 반드시 수동 오버레이 검토."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(description='동일 이미지의 x,y 좌표를 마스크와 오버레이로 저장')
    p.add_argument('--image',required=True);p.add_argument('--points',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    image=cv2.imread(a.image,cv2.IMREAD_COLOR)
    if image is None:p.error('원본을 읽을 수 없습니다.')
    try:
        pts=np.loadtxt(a.points,delimiter=',',ndmin=2)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3 or not np.isfinite(pts).all(): raise ValueError('x,y 형식의 유한 좌표가 3개 이상 필요합니다.')
        pts=np.rint(pts).astype(np.int32);h,w=image.shape[:2]
        if (pts[:,0]<0).any() or (pts[:,0]>=w).any() or (pts[:,1]<0).any() or (pts[:,1]>=h).any(): raise ValueError('좌표 범위가 이미지 밖입니다. 이미지 짝과 원점을 확인하세요.')
        out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    except (ValueError, OSError) as e:p.error(str(e))
    contour=pts.reshape(-1,1,2);mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[contour],255)
    overlay=image.copy();cv2.polylines(overlay,[contour],True,(0,255,255),2)
    for name,im in [('gt_mask.png',mask),('gt_overlay.png',overlay)]:
        if not cv2.imwrite(str(out/name),im):raise IOError(f'저장 실패: {name}')
    print('생성 완료. 노란 경계의 이미지 짝, 정렬, 좌표 원점·반올림을 반드시 수동 확인하세요:',out)
if __name__=='__main__':main()
