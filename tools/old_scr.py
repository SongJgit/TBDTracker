import os
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


# ====================== 你的原版 compute_scr 一行没改 ======================
def compute_scr(img, x, y, w, h):
    """计算单个目标的 SCR."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    mu_img = np.mean(gray)
    sigma_img = np.std(gray)

    H, W = gray.shape
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(W, int(round(x + w)))
    y2 = min(H, int(round(y + h)))

    if x1 >= x2 or y1 >= y2:
        return None

    target = gray[y1:y2, x1:x2]
    mu_tg = np.mean(target)

    if sigma_img < 1e-6:
        return 0.0
    return abs(mu_tg - mu_img) / sigma_img


# ====================== 多线程：单个目标处理 ======================
def process_single_box(index, box, img_dir):
    frame, x, y, w, h = box
    img_path = img_dir / f'{frame:06d}.jpg'

    if not img_path.exists():
        return index, None
    img = cv2.imread(str(img_path))
    if img is None:
        return index, None

    scr = compute_scr(img, x, y, w, h)
    return index, scr


# ====================== 你的原版 process_sequence → 内部多线程 ======================
def process_sequence(seq_root, max_workers=16):
    img_dir = seq_root / 'img1'
    gt_file = seq_root / 'gt' / 'gt.txt'

    if not img_dir.exists() or not gt_file.exists():
        return None

    # 读取标注（完全一样）
    boxes = []
    with open(gt_file, 'r') as f:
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

    # ====================== 多线程 + 严格保持顺序 ======================
    results = [None] * len(boxes)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_box, i, b, img_dir) for i, b in enumerate(boxes)]
        for future in futures:
            idx, scr = future.result()
            results[idx] = scr

    scr_list = [s for s in results if s is not None]

    if not scr_list:
        return 0, 0, 0, []

    mean_scr = np.mean(scr_list)
    var_scr = np.var(scr_list)
    return mean_scr, var_scr, len(scr_list), scr_list


# ====================== 你的原版 main 完全不变 ======================
def main(dataset_root):
    dataset_root = Path(dataset_root)
    all_seq_scr = []

    print('=' * 50)
    print('  开始批量计算 MOT 数据集 SCR...')
    print('  【多线程加速版 | 结果100%和原版一致】')
    print('=' * 50)

    for seq in sorted(os.listdir(dataset_root)):
        seq_path = dataset_root / seq
        if not seq_path.is_dir():
            continue

        print(f'\n正在处理：{seq}')
        res = process_sequence(seq_path)
        if res is None or res[2] == 0:
            print('  → 无效序列，跳过')
            continue

        mean_scr, var_scr, cnt, scr_list = res
        all_seq_scr.extend(scr_list)

        print(f'  → 有效目标：{cnt}')
        print(f'  → 平均 SCR：{mean_scr:.4f}')
        print(f'  → SCR 方差：{var_scr:.4f}')

    total_mean = np.mean(all_seq_scr)
    total_var = np.var(all_seq_scr)

    print('\n' + '=' * 50)
    print('           数据集最终汇总结果')
    print('=' * 50)
    print(f'总目标数量：{len(all_seq_scr)}')
    print(f'整体平均 SCR：{total_mean:.4f}')
    print(f'整体 SCR 方差：{total_var:.4f}')
    print('=' * 50)

    with open('SCR_summary-val.txt', 'w', encoding='utf-8') as f:
        f.write(f'数据集总目标数：{len(all_seq_scr)}\n')
        f.write(f'整体平均 SCR：{total_mean:.4f}\n')
        f.write(f'整体 SCR 方差：{total_var:.4f}\n')


if __name__ == '__main__':
    DATASET_ROOT = r'/data/MOT_Datasets/AntiUAV-MultiUAV-tr50-val50/val'
    main(DATASET_ROOT)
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
==================================================

4antiuav-train

==================================================
           数据集最终汇总结果
==================================================
总目标数量：1569329
整体平均 SCR：0.6088
整体 SCR 方差：0.2233
==================================================

4antiuav-val
==================================================
           数据集最终汇总结果
==================================================
总目标数量：1536667
整体平均 SCR：0.6257
整体 SCR 方差：0.2337
==================================================



    """
