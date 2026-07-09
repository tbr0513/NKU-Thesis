import matplotlib.pyplot as plt
import numpy as np

# 1. 准备数据
# 指标名称 (横轴标签)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# 各模型的指标数值 (纵轴数值，全部标准化为 0-1 之间)
# 注意：Ours 的 F1-Score 原数据为 9167，这里修正为 0.9167 以便统一对比
ours_scores = [0.9209, 0.9144, 0.9209, 0.9167]
no_gcn_scores = [0.8812, 0.8817, 0.8812, 0.8815]
no_trans_scores = [0.8848, 0.8769, 0.8848, 0.8790]
supervised_scores = [0.9085, 0.9041, 0.9085, 0.9058]

# 2. 设置柱状图布局
x = np.arange(len(metrics))  # 指标标签的位置
width = 0.2  # 每个柱子的宽度

# 设置设置全局绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(12, 7))

# 3. 绘制柱子 (注意调整 X 轴偏移量以实现分组)
rects1 = ax.bar(x - width*1.5, ours_scores, width, label='模型原型 (Ours)', color='#4e79a7', edgecolor='black', alpha=0.9)
rects2 = ax.bar(x - width*0.5, no_gcn_scores, width, label='消融GCN (Lin+Trans+Fix)', color='#e15759', edgecolor='black', alpha=0.9)
rects3 = ax.bar(x + width*0.5, no_trans_scores, width, label='消融Transformer (GCN+Fix)', color='#f28e2b', edgecolor='black', alpha=0.9)
rects4 = ax.bar(x + width*1.5, supervised_scores, width, label='纯监督模型 (GCN+Trans)', color='#76b7b2', edgecolor='black', alpha=0.9)

# 4. 装饰图表 (标签、标题、刻度、图例)
# 为了配合中文标签，需要设置中文字体。如果报错，请注释掉此行或改为系统存在的字体
plt.rcParams['font.sans-serif'] = ['SimHei'] # Windows 常用中文字体
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

ax.set_ylabel('数值 (Scores)', fontsize=12, fontweight='bold')
ax.set_title('模型原型与消融实验结果对比', fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')
ax.set_ylim(0.80, 0.95) # 重点展示 0.8-0.95 的差异，如果想从0开始，改为 (0, 1.0)
ax.legend(loc='upper right', fontsize=10, frameon=True, shadow=True)

# 5. 添加数字标签 (在柱子上方显示具体数值)
def autolabel(rects):
    """在每个柱子上方附加一个文本标签，显示其高度"""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 垂直偏移 3 points
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)
autolabel(rects4)

# 6. 完成并保存
plt.tight_layout()
plt.savefig('ablation_study_results.png', dpi=300) # 保存高分辨率图片
plt.show()

print("消融实验对比柱状图已生成并保存为 'ablation_study_results.png'")