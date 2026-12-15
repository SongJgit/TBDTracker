import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


# ====================== 完全复制你的 oracle_scr，一行不改！ ======================
def oracle_scr(img, x, y, w, h, expand_ratio=4.0):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    H, W = gray.shape

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(W, int(x + w))
    y2 = min(H, int(y + h))

    pad_w = w * (expand_ratio - 1) / 2
    pad_h = h * (expand_ratio - 1) / 2
    bx1 = max(0, int(x - pad_w))
    by1 = max(0, int(y - pad_h))
    bx2 = min(W, int(x + w + pad_w))
    by2 = min(H, int(y + h + pad_h))

    target = gray[y1:y2, x1:x2]
    bg_mask = np.zeros_like(gray, dtype=np.uint8)
    bg_mask[by1:by2, bx1:bx2] = 1
    bg_mask[y1:y2, x1:x2] = 0

    bg_region = gray[bg_mask == 1]
    if target.size < 10 or bg_region.size < 20:
        return None

    mu_t = np.mean(target)
    mu_b = np.mean(bg_region)
    sigma_b = np.std(bg_region)

    if sigma_b < 1e-6:
        return 0.0
    return (mu_t - mu_b) / sigma_b


# ====================== 单任务处理（索引+结果，保证顺序） ======================
def process_box(index, box, img_dir):
    frame, x, y, w, h = box
    img_p = img_dir / f'{frame:05d}.jpg'

    if not img_p.exists():
        return index, None
    img = cv2.imread(str(img_p))
    if img is None:
        return index, None

    scr = oracle_scr(img, x, y, w, h)
    return index, scr


# ====================== 单序列多线程处理 ======================
def process_one_sequence(seq_root, max_workers=16):
    img_dir = seq_root / 'img1'
    gt_path = seq_root / 'gt' / 'gt.txt'

    if not img_dir.exists() or not gt_path.exists():
        return None

    # 读取box（和你完全一样）
    boxes = []
    with open(gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            frame = int(parts[0])
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            boxes.append((frame, x, y, w, h))

    # 多线程 + 严格保持顺序
    results = [None] * len(boxes)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_box, i, b, img_dir) for i, b in enumerate(boxes)]
        for f in futures:
            idx, scr = f.result()
            results[idx] = scr

    # 和你完全一样的过滤逻辑
    scr_list = [s for s in results if s is not None]
    return scr_list if scr_list else None


# ====================== 主函数（和你完全一样） ======================
def main():
    dataset_root = Path('/data/MOT_Datasets/MMUAV-50/train')  # 只改这里
    all_total_scr = []
    seq_result = {}

    for seq in sorted(dataset_root.iterdir()):
        if not seq.is_dir():
            continue
        print(f'处理序列: {seq.name}')
        scr_list = process_one_sequence(seq)

        if scr_list is None:
            print('  无有效目标，跳过\n')
            continue

        mean_s = np.mean(scr_list)
        var_s = np.var(scr_list)
        seq_result[seq.name] = {'mean': mean_s, 'var': var_s, 'num': len(scr_list)}
        all_total_scr.extend(scr_list)
        print(f'  目标数: {len(scr_list)} | Oracle均值: {mean_s:.4f} | 方差: {var_s:.4f}\n')

    # 全局汇总
    total_mean = np.mean(all_total_scr)
    total_var = np.var(all_total_scr)

    print('=' * 60)
    print('【Oracle Analysis 全局汇总】')
    print(f'全部有效目标总数: {len(all_total_scr)}')
    print(f'数据集全局Oracle-SCR均值: {total_mean:.4f}')
    print(f'数据集全局Oracle-SCR方差: {total_var:.4f}')
    print('=' * 60)

    # 保存结果
    with open('Oracle_Analysis_MT.txt', 'w', encoding='utf-8') as f:
        f.write('===== Oracle Analysis Result =====\n')
        for name, res in seq_result.items():
            f.write(f"{name} | 目标数:{res['num']} | 均值:{res['mean']:.4f} | 方差:{res['var']:.4f}\n")
        f.write('\n----- 全局汇总 -----\n')
        f.write(f'总目标数: {len(all_total_scr)}\n')
        f.write(f'全局均值: {total_mean:.4f}\n')
        f.write(f'全局方差: {total_var:.4f}\n')


if __name__ == '__main__':
    main()
"""
FuMOT
==================================================
           数据集最终汇总结果
==================================================
总目标数量：89174
整体平均 SCR：2.4521
整体 SCR 方差：1.1668
==================================================

MMUAV-train

==================================================
           数据集最终汇总结果
==================================================
总目标数量：109444
整体平均 SCR：1.3790
整体 SCR 方差：0.7547
==================================================

test
==================================================
           数据集最终汇总结果
==================================================
总目标数量：36556
整体平均 SCR：1.5186
整体 SCR 方差：0.9079
==================================================


val

==================================================
           数据集最终汇总结果
==================================================
总目标数量：34987
整体平均 SCR：1.3671
整体 SCR 方差：0.6381
==================================================s



"""
