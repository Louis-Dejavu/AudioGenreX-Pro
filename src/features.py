import librosa
import numpy as np
import os
import csv
import warnings

try:
    from .config import *
except ImportError:
    from config import *

warnings.filterwarnings("ignore")

EMOTION_DATASET_PATH = os.path.join("data", "emotions_original")
EMOTION_CSV_PATH = os.path.join("data", "processed_emotion.csv")

# 增加一个自定义流派的数据路径
CUSTOM_GENRE_PATH = os.path.join("data", "custom_genres")  # 建议把你的 chinese-classic 放在这


def extract_features(y, sr):
    # ... (保持原样的特征提取代码，不需要改) ...
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_var = np.var(mfcc, axis=1)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    cent_mean = np.mean(cent)
    cent_var = np.var(cent)
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)
    zcr_var = np.var(zcr)
    return np.concatenate([mfcc_mean, mfcc_var, [cent_mean, cent_var, zcr_mean, zcr_var]])


def process_dataset_folder(input_root, output_csv, task_name="通用", max_duration=30, target_total_slices=None):
    """
    input_root: 数据集路径
    output_csv: 输出 CSV
    max_duration: 读取音频的最大时长 (默认为 30s)。
    target_total_slices: 每个分类的目标切片总数。
                         如果设置此项 (如 1000)，程序会自动忽略 max_duration，
                         根据该文件夹下的文件数量，动态计算每首歌需要读取的时长，
                         以确保最终生成的切片数量接近该目标值。
    """
    if not os.path.exists(input_root):
        print(f"⚠️  跳过 {task_name}: 未找到目录 {input_root}")
        return

    labels = [d for d in os.listdir(input_root) if os.path.isdir(os.path.join(input_root, d))]
    labels.sort()

    print(f"\n🚀 开始处理 [{task_name}]...")

    header = [f'mfcc_mean_{i}' for i in range(20)] + \
             [f'mfcc_var_{i}' for i in range(20)] + \
             ['cent_mean', 'cent_var', 'zcr_mean', 'zcr_var', 'label']

    # mode='a' 表示追加模式 (append)，这样我们可以分批次往同一个 CSV 写数据
    write_header = not os.path.exists(output_csv)  # 只有文件不存在时才写表头

    with open(output_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)

        for label in labels:
            label_dir = os.path.join(input_root, label)

            # 先获取所有有效音频文件，用于计数
            all_files = [f for f in os.listdir(label_dir) if f.lower().endswith(('.wav', '.mp3', '.au', '.flac'))]
            num_files = len(all_files)

            current_max_duration = max_duration

            # --- 核心修改：动态计算时长逻辑 ---
            if target_total_slices is not None and num_files > 0:
                # 1. 计算平均每首歌需要贡献多少个切片
                slices_per_file = int(target_total_slices / num_files) + 1  # +1 确保总数只多不少

                # 2. 将切片数转换为秒数 (SLICE_DURATION 默认为 3秒，来自 config)
                current_max_duration = slices_per_file * SLICE_DURATION

                print(
                    f"   ℹ️ [{label}] 动态调整: 共 {num_files} 首歌曲, 每首读取约 {current_max_duration} 秒 (目标: ~{target_total_slices} 切片)")

            # 统计一下这个分类切了多少片，防止数据不平衡
            slice_count = 0

            for filename in all_files:
                file_path = os.path.join(label_dir, filename)

                try:
                    # 使用计算出的 current_max_duration
                    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=current_max_duration)

                    total_samples = len(y)
                    num_slices = int(total_samples / SAMPLES_PER_SLICE)

                    for i in range(num_slices):
                        start = i * SAMPLES_PER_SLICE
                        end = start + SAMPLES_PER_SLICE
                        y_slice = y[start:end]

                        if len(y_slice) == SAMPLES_PER_SLICE:
                            features = extract_features(y_slice, sr)
                            writer.writerow(np.append(features, label))
                            slice_count += 1

                except Exception as e:
                    pass  # 忽略错误

            print(f"   👉 {label}: 处理了 {num_files} 个文件 -> 生成了 {slice_count} 个切片样本")


def prepare_dataset():
    # 1. 先清空/初始化 CSV 文件 (避免重复运行导致数据堆积)
    if os.path.exists(CSV_PATH): os.remove(CSV_PATH)
    if os.path.exists(EMOTION_CSV_PATH): os.remove(EMOTION_CSV_PATH)

    # 2. 处理 GTZAN (流派) - 限制 30秒
    # 因为 GTZAN 每个流派有 100 首歌，足够多了，不需要读全长
    process_dataset_folder(DATASET_PATH, CSV_PATH, task_name="GTZAN 标准集", max_duration=30)

    # 3. 处理 自定义流派 (Chinese-Classic) - 动态计算时长
    # 目标：每个分类凑够 1000 个切片 (与 GTZAN 保持平衡)
    process_dataset_folder(os.path.join("data", "custom_genres"), CSV_PATH, task_name="自定义长歌集",
                           target_total_slices=1000)

    # 4. 处理 情感数据集 - 全长读取
    # 情感音频通常比较短且数量不一，全长读取比较稳妥，或者你也可以设 target_total_slices
    process_dataset_folder(EMOTION_DATASET_PATH, EMOTION_CSV_PATH, task_name="情感数据集", target_total_slices=1000)

    print(f"\n✅ 所有特征提取完成！")


if __name__ == "__main__":
    if not os.path.exists(os.path.dirname(CSV_PATH)): os.makedirs(os.path.dirname(CSV_PATH))
    prepare_dataset()