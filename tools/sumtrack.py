import os
from pathlib import Path


def count_tracks_in_sequence(seq_path):
    """统计单个 MOT 序列的轨迹数量 & 轨迹长度 返回：轨迹数量，轨迹长度字典 {id: 帧数}"""
    gt_file = Path(seq_path) / 'gt' / 'gt.txt'
    if not gt_file.exists():
        return 0, {}

    track_frames = {}
    with open(gt_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            tid = int(parts[1])  # 轨迹ID
            if tid not in track_frames:
                track_frames[tid] = 0
            track_frames[tid] += 1

    return len(track_frames), track_frames


def count_all_tracks(dataset_root, mode):
    """批量统计整个数据集所有轨迹."""

    dataset_root = Path(dataset_root)
    train_dir = dataset_root / mode
    if not train_dir.exists():
        print('❌ 未找到 train 目录，请检查路径')
        return

    total_sequences = 0
    total_tracks = 0
    all_track_lengths = []

    print('=' * 60)
    print('            MOT 数据集轨迹数量统计')
    print('=' * 60)

    # 遍历每个序列
    for seq in sorted(os.listdir(train_dir)):
        seq_path = train_dir / seq
        if not seq_path.is_dir():
            continue

        track_num, track_len_dict = count_tracks_in_sequence(seq_path)
        if track_num == 0:
            continue

        total_sequences += 1
        total_tracks += track_num
        all_track_lengths.extend(track_len_dict.values())

        print(f'📽️  {seq}')
        print(f'    轨迹数量：{track_num} 条')
        print(f'    轨迹长度：{sorted(list(track_len_dict.values()))}\n')

    # 全局统计
    if all_track_lengths:
        avg_len = sum(all_track_lengths) / len(all_track_lengths)
    else:
        avg_len = 0

    print('=' * 60)
    print('                    全局汇总')
    print('=' * 60)
    print(f'✅ 总序列数：{total_sequences}')
    print(f'✅ 总轨迹数：{total_tracks}')
    print(f'✅ 平均每条轨迹长度：{avg_len:.1f} 帧')
    print('=' * 60)

    # 保存到文件
    with open(dataset_root / f'track_count_summary{mode}.txt', 'w', encoding='utf-8') as f:
        f.write('MOT 数据集轨迹统计\n')
        f.write(f'总序列数：{total_sequences}\n')
        f.write(f'总轨迹数：{total_tracks}\n')
        f.write(f'平均轨迹长度：{avg_len:.1f} 帧\n')

    print(f'\n📄 统计结果已保存：track_count_summary{mode}.txt')


if __name__ == '__main__':
    # ============ 只改这里：你的 MOT 数据集根目录 ============
    # DATASET_ROOT = "/data/MOT_Datasets/AntiUAV-MultiUAV-tr50-val50"
    # DATASET_ROOT = "/data/MOT_Datasets/MMUAV-50"
    DATASET_ROOT = '/data/MOT_Datasets/AntiUAV-MultiUAV'
    mode = 'train'

    # ======================================================
    count_all_tracks(DATASET_ROOT, mode)
