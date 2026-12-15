#!/usr/bin/env python3
"""将 MOT 跟踪结果转换为每帧质心格式。

输入 MOT 格式 (每行, 标准 MOT Challenge, 列数可多可少):
    frame, id, bb_left, bb_top, bb_width, bb_height, conf, ...

输出格式 (每行):
    frame, 当前帧目标数, id1, cx1, cy1, id2, cx2, cy2, ...
    无检测的帧输出: frame 0

质心按标准 MOT 约定计算 (bb_left/bb_top 为左上角):
    cx = bb_left + bb_width / 2
    cy = bb_top + bb_height / 2

如果原始 x,y 已经是中心点坐标, 加 --xy-is-center 跳过半宽半高补偿。
"""

import argparse
import glob
import os


def count_frames(img_seq_dir):
    """统计序列 img1 目录下的图片数量, 作为该序列的总帧数。"""
    img1 = os.path.join(img_seq_dir, 'img1')
    if not os.path.isdir(img1):
        return 0
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    return len([n for n in os.listdir(img1) if n.lower().endswith(exts)])


def convert_file(src_path, dst_path, xy_is_center=False, num_frames=None):
    frame_objs = {}
    with open(src_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split(',')
            frame = int(float(p[0]))
            tid = int(float(p[1]))
            x = float(p[2])
            y = float(p[3])
            w = float(p[4])
            h = float(p[5])
            if xy_is_center:
                cx, cy = x, y
            else:
                cx, cy = x + w / 2.0, y + h / 2.0
            frame_objs.setdefault(frame, []).append((tid, cx, cy))

    # 没给帧数时退回到"只输出有检测的帧"
    frames = range(1, num_frames + 1) if num_frames is not None else sorted(frame_objs.keys())
    lines = []
    for frame in frames:
        objs = frame_objs.get(frame, [])
        if not objs:
            # 该帧没有任何检测结果
            lines.append(f'{frame:05d} 0')
            continue
        objs = sorted(objs, key=lambda o: o[0])  # 按 id 稳定排序
        row = [f'{frame:05d}', str(len(objs))]
        for tid, cx, cy in objs:
            row.extend([f'{tid}', f'{cx:.2f}', f'{cy:.2f}'])
        lines.append(' '.join(row))
    # 用单个换行连接, 末尾不额外加空行
    with open(dst_path, 'w') as f:
        f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='MOT 跟踪结果 -> 每帧质心格式')
    parser.add_argument('--src', required=True, help='输入目录 (含 per-sequence 的 .txt)')
    parser.add_argument('--dst', required=True, help='输出目录')
    parser.add_argument(
        '--img-root',
        default=None,
        help='序列根目录 (含 <序列名>/img1), 用于确定每序列总帧数; 不传则只输出有检测的帧',
    )
    parser.add_argument(
        '--xy-is-center',
        action='store_true',
        help='若原始 x,y 已是中心点坐标, 加此参数跳过半宽半高补偿',
    )
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, '*.txt')))
    if not files:
        print(f'在 {args.src} 下未找到任何 .txt 文件')
        return
    for fp in files:
        name = os.path.basename(fp)
        seq_name = os.path.splitext(name)[0]
        num_frames = None
        if args.img_root:
            num_frames = count_frames(os.path.join(args.img_root, seq_name))
        convert_file(fp, os.path.join(args.dst, name), args.xy_is_center, num_frames)
        print(f'converted {name} (frames={num_frames})')


if __name__ == '__main__':
    main()
