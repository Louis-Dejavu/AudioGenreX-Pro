🎵 AudioGenreX - 基于声学特征的智能音乐流派与情感分析系统

AudioGenreX 是一个基于机器学习的全栈音乐分析系统。它能够通过分析音频文件的声学特征（MFCC、频谱质心、过零率等），实现对音乐流派 (Genre) 和 情感 (Emotion) 的双维度智能识别。

本项目创新性地引入了动态时域切片 (Dynamic Time Slicing) 技术以解决长短音频样本不平衡问题，并使用 软投票集成学习 (Soft Voting Ensemble) 策略，在 GTZAN 及自定义数据集上达到了 85.55% 的准确率。

✨ 核心功能与创新点

1. 🎯 双维度分析 (Dual-Dimension Analysis)

不仅仅是流派分类！本系统支持双模型并行推理：

流派识别：支持 Rock, Jazz, Pop, Classical 等 10 种标准流派，以及自定义的 Chinese-Classic (中国风)。

情感识别：支持 Happy, Sad, Calm, Energetic 等情绪维度的分析。

2. ⚖️ 动态时域切片 (Dynamic Time Slicing)

针对自定义数据集（长音频，如4分钟）与标准数据集（短音频，30秒）时长不一致的问题，设计了动态采样算法：

自动平衡：系统根据文件数量自动计算每首歌的读取时长，确保稀有类别（如仅有10首的长歌）能生成与标准类别（100首短歌）等量的特征切片，有效避免了类别不平衡 (Class Imbalance)。

3. 🤖 集成学习竞技场 (Ensemble Learning Arena)

拒绝单一模型！训练模块自动对比以下算法：

Random Forest (随机森林)

SVM (支持向量机)

KNN (K-近邻)

Voting Classifier (软投票集成) [🏆 最终部署模型]

4. 📊 交互式可视化

梅尔声谱图 (Mel-Spectrogram)：将不可见的音频特征转化为热力图展示。

波形图：实时展示音频时域变化。

概率分布：直观展示 AI 对各个类别的置信度。

📂 项目结构

AudioGenreX/
├── data/                      # 数据仓库
│   ├── genres_original/       # GTZAN 原始数据集
│   ├── custom_genres/         # 自定义流派 (如 chinese-classic)
│   ├── emotions_original/     # 情感数据集 (happy, sad...)
│   ├── processed_data.csv     # [生成] 流派特征表
│   └── processed_emotion.csv  # [生成] 情感特征表
├── models/                    # 模型仓库
│   ├── rf_model.joblib        # [生成] 最佳流派模型 (Voting Ensemble)
│   ├── emotion_model.joblib   # [生成] 最佳情感模型
│   └── scaler.joblib          # [生成] 标准化参数
├── reports/                   # 实验报告
│   └── comparison_Genre.png   # [自动生成] 算法对比图表
├── src/                       # 源代码
│   ├── config.py              # 全局配置
│   ├── features.py            # 特征提取与动态切片逻辑
│   └── train.py               # 模型训练、评估与对比引擎
├── app.py                     # Streamlit 前端启动入口
├── requirements.txt           # 依赖包列表
└── README.md                  # 项目说明文档


🚀 快速开始 (Quick Start)

1. 环境准备

推荐使用 Python 3.9+ 环境。

# 1. 克隆项目
git clone [https://github.com/YourUsername/AudioGenreX.git](https://github.com/YourUsername/AudioGenreX.git)
cd AudioGenreX

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 FFmpeg (Librosa 处理音频必须)
# Mac: brew install ffmpeg
# Windows: 下载 ffmpeg 并添加到环境变量
# Linux: sudo apt-get install ffmpeg


2. 数据准备

下载 GTZAN Dataset (约 1.2GB) 并解压到 data/genres_original/。

确保目录结构为 data/genres_original/rock/, data/genres_original/jazz/ 等。

(可选) 将你的自定义音乐（如古风歌曲）放入 data/custom_genres/chinese-classic/。

(可选) 将情感分类音乐放入 data/emotions_original/happy/ 等。

3. 特征提取

运行特征工程脚本，系统会自动扫描文件夹、计算切片并生成 CSV。

python -m src.features


4. 模型训练

启动“模型竞技场”，脚本会自动训练 RF, SVM, KNN, Voting 四种模型，生成对比报表，并保存效果最好的模型。

python -m src.train


运行结束后，你可以在 reports/ 文件夹下查看生成的模型性能对比图。

5. 启动应用

streamlit run app.py


浏览器会自动打开 http://localhost:8501，尽情体验你的 AI 音乐分析师吧！

📈 性能表现 (Benchmark)

在标准测试集上的实验结果如下（基于 Voting Ensemble 模型）：

任务类型

准确率 (Accuracy)

F1-Score

备注

流派分类

85.55%

0.8548

优于单一 RF (80.01%) 和 SVM (78.69%)

情感分析

82.30%

0.8150

取决于情感数据集的质量

(图表由 src/train.py 自动生成)

🛠️ 技术栈

语言: Python

Web 框架: Streamlit

机器学习: Scikit-learn (RandomForest, SVM, KNN, VotingClassifier)

音频处理: Librosa, Numpy

数据处理: Pandas

可视化: Matplotlib, Seaborn

👨‍💻 作者

开发者: [fanshengjie]

学校: [SCU] 软件工程系

联系方式: [2994222707@qq.com]

📝 License

This project is licensed under the MIT License - see the LICENSE file for details.