import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import joblib
import os
import warnings

# 尝试导入配置
try:
    from .config import *
except ImportError:
    from config import *

warnings.filterwarnings("ignore")

# 确保保存目录存在
if not os.path.exists("models"):
    os.makedirs("models")
if not os.path.exists("reports"):
    os.makedirs("reports")


def plot_model_comparison(results_df, task_name):
    """
    生成模型对比图表，用于作业报告
    """
    plt.figure(figsize=(10, 6))

    # 使用 Seaborn 设置样式
    sns.set_theme(style="whitegrid")

    # 绘制柱状图 (以 Accuracy 为基准)
    # 转换数据格式用于绘图
    melted_df = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

    # 绘制
    ax = sns.barplot(x="Model", y="Score", hue="Metric", data=melted_df, palette="viridis")

    plt.title(f"Model Performance Comparison - {task_name}", fontsize=16)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.xlabel("Algorithm")
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)

    # 在柱子上显示数值
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)

    plt.tight_layout()

    # 保存图片
    filename = f"reports/comparison_{task_name}.png"
    plt.savefig(filename)
    print(f"📊 图表已生成: {filename}")
    plt.close()


def train_task(csv_path, best_model_save_path, scaler_save_path, task_name="通用任务"):
    """
    训练多个模型并进行对比
    """
    print(f"\n" + "=" * 60)
    print(f"🚀 启动多模型训练竞技场: [{task_name}]")
    print("=" * 60)

    # 1. 读取数据
    if not os.path.exists(csv_path):
        print(f"⚠️  跳过: 找不到数据文件 {csv_path}")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return

    if len(df) < 10:
        print("⚠️  数据量太少，无法训练。")
        return

    print(f"📊 数据集规模: {len(df)} 样本")

    # 2. 准备数据
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 标准化 (对 SVM 和 KNN 至关重要)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 保存 Scaler (所有模型共用一个 Scaler)
    joblib.dump(scaler, scaler_save_path)

    # 3. 定义候选模型 (Benchmark)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "SVM": SVC(kernel='rbf', probability=True, random_state=42),  # probability=True 为了后续能输出概率
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    # 添加 Voting Classifier (集成学习 - 软投票)
    # 它会综合以上三个模型的概率结果
    voting_clf = VotingClassifier(
        estimators=[
            ('rf', models['Random Forest']),
            ('svm', models['SVM']),
            ('knn', models['KNN'])
        ],
        voting='soft'
    )
    models["Voting Ensemble"] = voting_clf

    # 4. 训练与评估循环
    results = []
    best_score = 0
    best_model_name = ""
    best_model_obj = None

    print(f"{'Algorithm':<20} | {'Accuracy':<10} | {'F1-Score':<10} | {'Time'}")
    print("-" * 60)

    for name, model in models.items():
        # 训练
        model.fit(X_train_scaled, y_train)

        # 预测
        y_pred = model.predict(X_test_scaled)

        # 计算指标
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')

        print(f"{name:<20} | {acc:.4f}     | {f1:.4f}     | Done")

        results.append({
            "Model": name,
            "Accuracy": acc,
            "F1-Score": f1,
            # "Precision": prec, # 图表太挤可以注释掉
            # "Recall": rec
        })

        # 记录最佳模型 (以 Accuracy 为准)
        if acc > best_score:
            best_score = acc
            best_model_name = name
            best_model_obj = model

    # 5. 生成对比图表
    results_df = pd.DataFrame(results)
    plot_model_comparison(results_df, task_name)

    # 6. 保存最佳模型
    print("-" * 60)
    print(f"🏆 冠军模型: [{best_model_name}]  准确率: {best_score:.2%}")
    print(f"💾 正在保存最佳模型至: {best_model_save_path}")
    joblib.dump(best_model_obj, best_model_save_path)

    # 打印详细报告 (只针对最佳模型)
    print("\n[最佳模型详细分类报告]:")
    y_pred_best = best_model_obj.predict(X_test_scaled)
    print(classification_report(y_test, y_pred_best))


if __name__ == "__main__":
    # 确保安装了 seaborn 用于绘图
    # pip install seaborn

    # --- 任务 1: 流派模型 ---
    train_task(
        csv_path=CSV_PATH,
        best_model_save_path=os.path.join("models", "rf_model.joblib"),  # 保持文件名兼容 app.py
        scaler_save_path=os.path.join("models", "scaler.joblib"),
        task_name="Genre_Classification"
    )


    # --- 任务 2: 情感模型 ---
    EMOTION_CSV_PATH = "data/processed_emotion.csv"
    train_task(
        csv_path=EMOTION_CSV_PATH,
        best_model_save_path=os.path.join("models", "emotion_model.joblib"),
        scaler_save_path=os.path.join("models", "emotion_scaler.joblib"),
        task_name="Emotion_Recognition"
    )

    print("\n🎉 所有训练与评估完成！报告图表已保存至 reports/ 文件夹。")