# src/config.py
import os

# 路径配置
DATASET_PATH = os.path.join("data", "genres_original")
CSV_PATH = os.path.join("data", "processed_data.csv")
MODEL_PATH = os.path.join("models", "rf_model.joblib")
SCALER_PATH = os.path.join("models", "scaler.joblib")

# 音频处理参数
SAMPLE_RATE = 22050
DURATION = 30  # 原始音频长度
SLICE_DURATION = 3  # [借鉴点] 将30秒切成3秒的小段，数据量直接x10
SAMPLES_PER_SLICE = SAMPLE_RATE * SLICE_DURATION