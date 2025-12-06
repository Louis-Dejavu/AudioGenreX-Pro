import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import joblib
import time
import os
from collections import Counter
from src.features import extract_features
from src.config import *

# --- 1. 路径配置扩展 ---
# 我们假设你会有两个模型。如果没有训练情感模型，代码会自动降级处理。
GENRE_MODEL_PATH = os.path.join("models", "rf_model.joblib")
GENRE_SCALER_PATH = os.path.join("models", "scaler.joblib")

EMOTION_MODEL_PATH = os.path.join("models", "emotion_model.joblib")
EMOTION_SCALER_PATH = os.path.join("models", "emotion_scaler.joblib")

# --- 2. 页面配置与美化 CSS ---
st.set_page_config(
    page_title="AudioGenreX Pro - 双维音乐分析系统",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 注入自定义 CSS
st.markdown("""
    <style>
    /* 全局字体 */
    .stApp {
        font-family: 'Helvetica Neue', sans-serif;
    }

    /* 隐藏默认 Header */
    header {visibility: hidden;}

    /* 标题样式 */
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: -webkit-linear-gradient(45deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 30px;
    }

    /* 结果卡片容器 */
    .result-container {
        display: flex;
        gap: 20px;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    /* 流派卡片 (蓝色系) */
    .card-genre {
        flex: 1;
        background: linear-gradient(135deg, #e0f7fa 0%, #b2ebf2 100%);
        border-radius: 15px;
        padding: 20px;
        border-left: 6px solid #00bcd4;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }

    /* 情感卡片 (橙粉色系) */
    .card-emotion {
        flex: 1;
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-radius: 15px;
        padding: 20px;
        border-left: 6px solid #ff9800;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }

    .card-genre:hover, .card-emotion:hover {
        transform: translateY(-5px);
    }

    .card-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #555;
        font-weight: 600;
    }

    .card-value {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 10px 0;
    }

    .card-genre .card-value { color: #006064; }
    .card-emotion .card-value { color: #e65100; }

    .confidence-text {
        font-size: 0.85rem;
        color: #666;
    }
    </style>
""", unsafe_allow_html=True)


# --- 3. 模型加载逻辑 (增强鲁棒性) ---
@st.cache_resource
def load_all_models():
    models = {}

    # 加载流派模型
    try:
        models['genre'] = joblib.load(GENRE_MODEL_PATH)
        models['genre_scaler'] = joblib.load(GENRE_SCALER_PATH)
    except FileNotFoundError:
        st.error(f"❌ 严重错误: 找不到流派模型文件 ({GENRE_MODEL_PATH})。请先运行 train.py。")
        return None

    # 加载情感模型 (可选)
    try:
        models['emotion'] = joblib.load(EMOTION_MODEL_PATH)
        models['emotion_scaler'] = joblib.load(EMOTION_SCALER_PATH)
    except FileNotFoundError:
        models['emotion'] = None  # 标记为不可用

    return models


def get_emoji(label, type='genre'):
    """简单的 Emoji 映射器"""
    label = label.lower()
    if type == 'genre':
        map = {
            'rock': '🎸', 'jazz': '🎷', 'pop': '🎤', 'classical': '🎻',
            'hiphop': '🧢', 'metal': '🤘', 'reggae': '🏝️', 'blues': '🕶️',
            'country': '🤠', 'disco': '🪩', 'chinese-classic': '🎋'
        }
        return map.get(label, '🎵')
    else:
        map = {
            'happy': '😄', 'sad': '😔', 'angry': '😡', 'aggressive': '🔥',
            'calm': '🍃', 'relaxed': '☕', 'energetic': '⚡', 'tense': '😬'
        }
        return map.get(label, '❤️')


def plot_spectrogram(y, sr):
    fig, ax = plt.subplots(figsize=(10, 3))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax, cmap='magma')
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title('Mel-frequency Spectrogram')
    plt.close(fig)  # 防止直接显示，只返回对象
    return fig


# --- 4. 侧边栏 ---
with st.sidebar:
    # [修改] 更换为音乐符号图标
    st.image("https://cdn-icons-png.flaticon.com/512/651/651799.png", width=80)
    st.markdown("## 🎛️ 控制中心")
    st.markdown("---")

    uploaded_file = st.file_uploader("上传音频 (MP3/WAV)", type=["mp3", "wav"])

    st.markdown("### ⚙️ 模型状态")
    models = load_all_models()

    if models:
        st.success("✅ 流派模型: 就绪")
        if models.get('emotion'):
            st.success("✅ 情感模型: 就绪")
        else:
            st.warning("⚠️ 情感模型: 未加载 (仅显示流派)")

    st.markdown("---")
    st.info("💡 **提示**: 上传中国风音乐或情感明显的歌曲，体验双维度分析效果。")
    st.markdown("<div style='text-align:center; color:#999; font-size:0.8rem;'>© 2025 AudioGenreX Lab</div>",
                unsafe_allow_html=True)

# --- 5. 主界面 ---
st.markdown('<p class="main-title">AudioGenreX Pro</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">基于多维声学特征的智能音乐分析系统</p>', unsafe_allow_html=True)

if not models:
    st.stop()

if uploaded_file is None:
    # 空状态
    st.markdown("""
    <div style="background-color: #f8f9fa; padding: 40px; border-radius: 10px; text-align: center; border: 2px dashed #dee2e6;">
        <h3 style="color: #adb5bd;">👋 欢迎使用</h3>
        <p style="color: #6c757d;">请在左侧上传音频文件开始分析</p>
    </div>
    """, unsafe_allow_html=True)
else:
    # 加载与可视化区
    col1, col2 = st.columns([1, 2])

    # 音频预加载
    y, sr = librosa.load(uploaded_file, sr=SAMPLE_RATE, duration=30)

    with col1:
        st.markdown("### 🎧 播放器")
        st.audio(uploaded_file)
        st.markdown(f"**采样率:** {sr} Hz | **时长:** 30s (截取)")

    with col2:
        st.markdown("### 📊 实时声谱")
        tab1, tab2 = st.tabs(["🌊 波形", "🌈 声谱图"])
        with tab1:
            fig_wave, ax_wave = plt.subplots(figsize=(8, 2))
            librosa.display.waveshow(y, sr=sr, ax=ax_wave, color='#4facfe', alpha=0.6)
            ax_wave.set_axis_off()
            st.pyplot(fig_wave)
        with tab2:
            st.pyplot(plot_spectrogram(y, sr))

    st.markdown("---")

    # 居中分析按钮
    col_l, col_m, col_r = st.columns([1, 1, 1])
    with col_m:
        analyze_btn = st.button("🚀 启动 AI 全维分析", type="primary", use_container_width=True)

    if analyze_btn:
        progress_bar = st.progress(0)
        status = st.empty()

        # 1. 切片与特征提取
        status.text("🔍 正在进行切片与声学特征提取...")
        progress_bar.progress(25)

        chunks_features = []
        total_samples = len(y)
        num_slices = int(total_samples / SAMPLES_PER_SLICE)

        for i in range(num_slices):
            start = i * SAMPLES_PER_SLICE
            end = start + SAMPLES_PER_SLICE
            y_slice = y[start:end]
            if len(y_slice) == SAMPLES_PER_SLICE:
                feat = extract_features(y_slice, sr)
                chunks_features.append(feat)

        if len(chunks_features) > 0:
            X_new = np.array(chunks_features)

            # 2. 流派预测
            status.text("🧠 随机森林模型 (流派) 推断中...")
            progress_bar.progress(50)

            # 使用流派 Scaler 和 Model
            X_genre_scaled = models['genre_scaler'].transform(X_new)
            genre_preds = models['genre'].predict(X_genre_scaled)
            genre_counts = Counter(genre_preds)
            final_genre = genre_counts.most_common(1)[0][0]
            genre_conf = genre_counts.most_common(1)[0][1] / len(genre_preds)

            # 3. 情感预测 (如果模型存在)
            final_emotion = "N/A"
            emotion_conf = 0.0
            emotion_preds = []

            if models['emotion']:
                status.text("❤️ 情感识别模块运行中...")
                progress_bar.progress(75)

                # 使用情感 Scaler 和 Model
                # 注意：如果特征提取逻辑完全一致，X_new 可以复用，但必须用情感模型的 scaler 转换
                X_emotion_scaled = models['emotion_scaler'].transform(X_new)
                emotion_preds = models['emotion'].predict(X_emotion_scaled)
                emotion_counts = Counter(emotion_preds)
                final_emotion = emotion_counts.most_common(1)[0][0]
                emotion_conf = emotion_counts.most_common(1)[0][1] / len(emotion_preds)

            progress_bar.progress(100)
            time.sleep(0.3)
            status.empty()
            progress_bar.empty()

            # --- 结果展示区 (HTML/CSS 卡片) ---

            # 获取 Emoji
            genre_emoji = get_emoji(final_genre, 'genre')
            emotion_emoji = get_emoji(final_emotion, 'emotion') if models['emotion'] else "❓"
            emotion_display = final_emotion.upper() if models['emotion'] else "未加载模型"

            st.markdown(f"""
            <div class="result-container">
                <div class="card-genre">
                    <div class="card-label">🎵 MUSIC GENRE / 音乐流派</div>
                    <div class="card-value">{genre_emoji} {final_genre.upper()}</div>
                    <div class="confidence-text">AI 置信度: {genre_conf:.1%}</div>
                </div>
                <div class="card-emotion" style="opacity: {1 if models['emotion'] else 0.5};">
                    <div class="card-label">❤️ EMOTION / 音乐情绪</div>
                    <div class="card-value">{emotion_emoji} {emotion_display}</div>
                    <div class="confidence-text">AI 置信度: {emotion_conf:.1%}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # --- 详细数据图表 ---
            st.subheader("📊 详细预测分布")
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.caption("流派分布 (Top 5)")
                df_genre = pd.DataFrame.from_dict(genre_counts, orient='index', columns=['count'])
                df_genre['percentage'] = df_genre['count'] / len(genre_preds)
                st.bar_chart(df_genre['percentage'].sort_values(ascending=False).head(5), color="#00bcd4")

            with chart_col2:
                if models['emotion']:
                    st.caption("情感分布 (Top 5)")
                    df_emotion = pd.DataFrame.from_dict(emotion_counts, orient='index', columns=['count'])
                    df_emotion['percentage'] = df_emotion['count'] / len(emotion_preds)
                    st.bar_chart(df_emotion['percentage'].sort_values(ascending=False).head(5), color="#ff9800")
                else:
                    st.info("需要训练情感模型以查看此图表")

        else:
            st.error("音频太短，无法分析")