# 基础函数库
import numpy as np
import pandas as pd

# 绘图函数库
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# 导入 LightGBM 模型和相关评估指标
from lightgbm import LGBMClassifier
from sklearn import metrics
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_score, recall_score, roc_curve, auc, confusion_matrix
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置全局字体为新罗马字体
rcParams['font.family'] = 'Times New Roman'  # 或 'Times'，视操作系统具体字体名称而定
rcParams['axes.unicode_minus'] = False  # 避免负号显示为方块

# 读取数据
data = pd.read_csv('OSAdata1.csv')

# 查看数据的整体信息
data.info()

# 划分特征和标签
data_target_part = data['OSA']
data_features_part = data[[x for x in data.columns if x != 'OSA']]

# 确保特征是数值型
data_features_part = pd.get_dummies(data_features_part)

# 划分训练集、测试集和验证集 (80% 训练，10% 验证，10% 测试)
x_train, x_temp, y_train, y_temp = train_test_split(data_features_part, data_target_part, test_size=0.2, random_state=2020)
x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=2020)

# 定义 LightGBM 模型
clf = LGBMClassifier(objective='binary', n_estimators=100, random_state=2020)

# 训练 LightGBM 模型，并监控训练集和验证集的损失
clf.fit(x_train, y_train, eval_set=[(x_train, y_train), (x_val, y_val)], eval_metric='logloss')

# 获取训练过程中记录的损失
results = clf.evals_result_

# 绘制训练和验证的损失曲线
epochs = len(results['training']['binary_logloss'])
x_axis = range(0, epochs)

plt.figure(figsize=(14, 6))
plt.plot(x_axis, results['training']['binary_logloss'], label='Train Loss')
plt.plot(x_axis, results['valid_1']['binary_logloss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Log Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()

# 在测试集上进行预测
y_pred_prob = clf.predict_proba(x_test)[:, 1]
y_pred = clf.predict(x_test)

# 计算准确率等指标
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print(f'Accuracy: {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')

# 绘制 ROC 曲线
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc='lower right')
plt.show()

# 绘制混淆矩阵
confusion_mtx = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_mtx, annot=True, fmt='d', cmap='Blues', xticklabels=['0', '1'], yticklabels=['0', '1'])
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()

# 查看关键特征
plt.rcParams['font.sans-serif']=['SimHei']
plt.figure(figsize=(8, 6))
sns.barplot(y=data_features_part.columns, x=clf.feature_importances_)
plt.show()

import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体为 SimHei（黑体）
rcParams['font.sans-serif'] = ['SimHei']  # 例如使用黑体 SimHei
rcParams['axes.unicode_minus'] = False  # 避免坐标轴负号显示为方块

# === SHAP 可视化代码（带灰色小矩形和白色间隙） ===
# 创建 SHAP 解释器
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(x_test)

# 图 A: 绘制 SHAP Summary Plot (灰色小矩形带间隙)
plt.figure(figsize=(10, 8))

# 手动绘制灰色小矩形带间隙
feature_names = x_test.columns
num_features = len(feature_names)
for i in range(num_features):
    plt.fill_betweenx(
        y=[i - 0.35, i + 0.35],  # 将矩形高度缩小，留下白色间隙
        x1=-2,                   # 灰色矩形的左边界
        x2=4,                    # 灰色矩形的右边界
        color='lightgray',
        alpha=0.3,               # 透明度
        zorder=1                 # 控制绘图顺序
    )

# 使用 shap.summary_plot 的 dot 图核心逻辑
shap.summary_plot(shap_values, x_test, plot_type="dot", show=False, color_bar=False)

# 调整 x 轴范围和背景灰色矩形的宽度
plt.xlim(-2, 4)  # 调整 X 轴范围
plt.title("Feature importance (Dot)", fontsize=16)
plt.xlabel("SHAP value (impact on model output)")
plt.ylabel("")  # 移除默认 Y 轴标签
plt.tight_layout()
plt.show()

# 图 B: 绘制 SHAP Bar Plot (灰色小矩形带间隙)
plt.figure(figsize=(10, 8))

# 手动绘制灰色小矩形带间隙
for i in range(num_features):
    plt.fill_betweenx(
        y=[i - 0.35, i + 0.35],  # 将矩形高度缩小，留下白色间隙
        x1=0,                    # 灰色矩形的左边界
        x2=0.5,                  # 灰色矩形的右边界（根据特征重要性值手动调整）
        color='lightgray',
        alpha=0.3,               # 透明度
        zorder=1                 # 控制绘图顺序
    )

# 绘制 SHAP 的柱状图
shap.summary_plot(shap_values, x_test, plot_type="bar", show=False)

# 调整 x 轴范围和添加标题
plt.xlim(0, 0.5)  # 调整 X 轴范围
plt.title("Feature importance (Bar)", fontsize=16)
plt.xlabel("Mean(|SHAP value|) (average impact on model output)")
plt.ylabel("")  # 移除默认 Y 轴标签
plt.tight_layout()
plt.show()