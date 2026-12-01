#!/usr/bin/env python3
"""Nuclear.ipynb의 처리 흐름을 바탕으로 한 핵 분할 ablation 출발점."""
import argparse, csv, hashlib, json, platform
from pathlib import Path
import cv2
import numpy as np

PARAMS = {'nlm_h':6, 'nlm_hColor':6, 'nlm_template':7, 'nlm_search':21,
          'smooth_kernel':5, 'smooth_sigma':1.2, 'unsharp_sigma':8,
          'unsharp_weights':[1.5,-0.5], 'clahe_clip':2.0, 'clahe_grid':8,
          'blackhat_kernel':41, 'gray_blur_kernel':5, 'dark_percentile':4,
          'blackhat_threshold':40, 'open_kernel':5, 'close_kernel':9,
          'area_min':150, 'area_max':6000, 'circularity_min':0.6}
VARIANTS = ('full', 'no_smooth_blur', 'no_mask_morph', 'no_area_filter')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_gray_binary(path):
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None: raise ValueError(f'마스크를 읽을 수 없습니다: {path}')
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError('GT는 단일 채널 8비트, 배경 0/전경 255 마스크여야 합니다 (경계선 컬러 이미지는 불가).')
    if not set(np.unique(arr)).issubset({0,255}):
        raise ValueError('GT에 0 또는 255 이외의 값이 있습니다. 이진 마스크를 확인하세요.')
    if not np.any(arr): raise ValueError('GT가 비어 있습니다. 단일 핵이 들어있는 정답을 사용하세요.')
    return arr > 0

def segment(image, variant):
    den = cv2.fastNlMeansDenoisingColored(image, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21)
    smooth = den if variant == 'no_smooth_blur' else cv2.GaussianBlur(den, (5,5), 1.2)
    broad = cv2.GaussianBlur(smooth, (0,0), sigmaX=8)
    sharp = cv2.addWeighted(smooth, 1.5, broad, -0.5, 0)
    lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    blackhat = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
    g = cv2.GaussianBlur(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), (5,5), 0)
    dark = float(np.percentile(g,4))
    raw = ((g <= dark) & (blackhat > 40)).astype(np.uint8)*255
    post = raw.copy()
    if variant != 'no_mask_morph':
        post = cv2.morphologyEx(post, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        post = cv2.morphologyEx(post, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    contours,_ = cv2.findContours(post, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final = np.zeros(post.shape, dtype=np.uint8)
    chosen=[]
    for c in contours:
        area = cv2.contourArea(c)
        if variant != 'no_area_filter' and (area < 150 or area > 6000): continue
        perimeter = cv2.arcLength(c, True)
        circ = 4*np.pi*area/(perimeter**2+1e-6)
        if circ < 0.6: continue
        chosen.append(c)
        cv2.drawContours(final,[c],-1,255,cv2.FILLED)
    return raw, post, final, contours, chosen, dark

def score(gt, pred):
    intersection = int(np.logical_and(gt,pred).sum())
    union = int(np.logical_or(gt,pred).sum())
    denom = int(gt.sum())+int(pred.sum())
    return intersection/union if union else None, 2*intersection/denom if denom else None

def save_image(path, im):
    if not cv2.imwrite(str(path),im): raise IOError(f'이미지 저장 실패: {path}')

def main():
    ap=argparse.ArgumentParser(description='단일 세포 이미지 한 장에 네 가지 핵 분할 조건을 적용합니다.')
    ap.add_argument('--image', required=True, help='원본 이미지')
    ap.add_argument('--gt', help='검토된 단일 채널 핵 GT 마스크 (없으면 분할만 수행)')
    ap.add_argument('--out', required=True, help='새로 만들 출력 폴더 (기존 폴더 덮어쓰기 방지)')
    ap.add_argument('--code-version', default='미기록', help='팀 기준 코드 버전/커밋')
    args=ap.parse_args()
    image=cv2.imread(args.image,cv2.IMREAD_COLOR)
    if image is None: ap.error('원본 이미지를 읽을 수 없습니다.')
    try:
        gt=read_gray_binary(args.gt) if args.gt else None
        if gt is not None and gt.shape != image.shape[:2]: raise ValueError('GT와 원본의 크기가 다릅니다. 파일 짝과 좌표계를 확인하세요.')
        out=Path(args.out); out.mkdir(parents=True, exist_ok=False)
    except (ValueError, FileExistsError) as exc: ap.error(str(exc))
    rows=[]
    for variant in VARIANTS:
        raw,post,final,contours,chosen,dark=segment(image,variant)
        d=out/variant; d.mkdir()
        save_image(d/'01_threshold.png',raw); save_image(d/'02_post_morph.png',post); save_image(d/'03_filtered_filled.png',final)
        overlay=image.copy(); cv2.drawContours(overlay,chosen,-1,(0,255,0),2)
        if gt is not None:
            gt_cs,_=cv2.findContours((gt*255).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,gt_cs,-1,(0,255,255),1)
        save_image(d/'04_overlay.png',overlay)
        iou,dice=score(gt,final>0) if gt is not None else (None,None)
        rows.append({'image':Path(args.image).name,'variant':variant,'raw_contours':len(cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]),'pre_filter_contours':len(contours),'selected_contours':len(chosen),'dark_threshold':dark,'iou':iou,'dice':dice})
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    meta={'source_notebook':'Nuclear.ipynb on main, inspected commit 36de92adc5a64655398ecac1a5f591db8398d046',
          'source_adaptation':'same core steps; additionally saves filled selected contours and ablation variants',
          'image':args.image,'image_sha256':sha(args.image),'gt':args.gt,'gt_sha256':sha(args.gt) if args.gt else None,
          'team_code_version':args.code_version,'python':platform.python_version(),'opencv':cv2.__version__, 'numpy':np.__version__,
          'script_sha256':sha(__file__),'params':PARAMS,'variants':list(VARIANTS),
          'notes':'no_smooth_blur removes only initial smoothing, not later unsharp/gray Gaussian; no_mask_morph removes opening and closing as one combined postprocessing stage; no_area_filter retains circularity filter. No detection matching or P/R/F1 is calculated.'}
    (out/'config.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'완료: {out} | GT: {"사용" if gt is not None else "없음 — IoU/Dice 비어 있음"}')
    for row in rows: print(row['variant'], '필터 전:',row['pre_filter_contours'],'선택:',row['selected_contours'],'IoU:',row['iou'],'Dice:',row['dice'])
if __name__=='__main__': main()
