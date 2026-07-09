import math
from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================== 模型组件 ==================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.gc1 = nn.Linear(in_dim, hidden_dim)
        self.gc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, adj):
        B, N = adj.shape[:2]
        I = torch.eye(N, device=adj.device).unsqueeze(0).repeat(B, 1, 1)
        adj = adj + I
        deg = adj.sum(dim=-1, keepdim=True)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        norm_adj = deg_inv_sqrt * adj * deg_inv_sqrt.transpose(1, 2)
        h = torch.matmul(norm_adj, x)
        h = self.act(self.gc1(h))
        h = self.dropout(h)
        h = torch.matmul(norm_adj, h)
        h = self.act(self.gc2(h))
        h = self.dropout(h)
        return h


class TemporalEncoder(nn.Module):
    def __init__(self, d_model, nhead=4, num_layers=1, dim_feedforward=96, dropout=0.1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, x):
        x = self.pos_encoder(x)
        return self.transformer(x)


# ================== #模型现在输出每个节点的预测 ==================
class NodeLevelSpatiotemporalGraph(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gcn_hidden=48, trans_dim=48, num_heads=4, trans_layers=1):
        super().__init__()
        self.window_size = window_size
        self.gcn = GCN(feat_dim, gcn_hidden, trans_dim)
        self.temporal = TemporalEncoder(trans_dim, num_heads, trans_layers)

        # 最终分类头：对每个时间步（每个节点）独立分类
        self.classifier = nn.Linear(trans_dim, num_classes)

    def forward(self, x, adj):
        # x: (B, window_size, feat_dim)
        # adj: (B, window_size, window_size)

        h_g = self.gcn(x, adj)  # (B, N, trans_dim)
        h_t = self.temporal(h_g)  # (B, N, trans_dim)

        # 直接对每个节点做分类
        logits = self.classifier(h_t)  # (B, N, num_classes)

        return logits


# ================== 数据处理：窗口保留所有原始标签 ==================
def precompute_node_level_graphs(features, labels, window_size, step, k=3):
    data_list = []
    num_windows = (len(features) - window_size) // step + 1
    print(f"Precomputing {num_windows} windows with step={step}...")

    for i in range(0, len(features) - window_size + 1, step):
        start = i
        end = start + window_size

        node_feats = features[start:end]  # (window_size, feat_dim)
        win_labels = labels[start:end]  # (window_size,)

        # 构建邻接矩阵
        dist = torch.cdist(node_feats, node_feats)
        _, idx_top = torch.topk(dist, k + 1, dim=1, largest=False)
        adj = torch.zeros(window_size, window_size, dtype=torch.float32)
        for j in range(window_size):
            for m in idx_top[j, 1:]:
                adj[j, m] = 1.0
                adj[m, j] = 1.0

        data_list.append((node_feats, adj, win_labels))  # ！！！关键变化：保存所有标签

    return data_list


class NodeLevelGraphDataset(Dataset):
    def __init__(self, precomputed_data):
        self.data = precomputed_data

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)


def collate_node_level(batch):
    node_feats = torch.stack([item[0] for item in batch])  # (B, N, F)
    adjs = torch.stack([item[1] for item in batch])  # (B, N, N)
    labels = torch.stack([item[2] for item in batch])  # (B, N)  ← 每个窗口的每个节点都有标签
    return node_feats, adjs, labels


def load_node_level_dataloader(precomputed_data, batch_size, is_train=False):
    dataset = NodeLevelGraphDataset(precomputed_data)
    return DataLoader(dataset, batch_size, shuffle=is_train,
                      collate_fn=collate_node_level, num_workers=4)


# ================== 测试函数（按节点统计） ==================
def test_node_level_model(test_iter, model, model_name="Node-Level Model", class_names=None):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for node_x, adj, labels in test_iter:
            node_x = node_x.to(device)
            adj = adj.to(device)
            labels = labels.to(device)  # (B, N)

            logits = model(node_x, adj)  # (B, N, C)
            _, predicted = torch.max(logits, dim=-1)  # (B, N)

            all_preds.append(predicted.cpu())
            all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds).flatten().numpy()
    all_labels = torch.cat(all_labels).flatten().numpy()

    accuracy = 100 * (all_preds == all_labels).mean()
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    print(f"\n=== {model_name} 测试结果（节点级别） ===")
    print(f"总节点数: {len(all_labels):,}")
    print(f"Accuracy : {accuracy:.2f}%")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}\n")

    # 类别分布对比（节点级别 ≈ 原始分布）
    print("预测类别分布（节点级别）：")
    pred_counter = Counter(class_names[all_preds])
    for k, v in sorted(pred_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"{k:25s} : {v:8,d}")

    print("\n真实类别分布（节点级别）：")
    true_counter = Counter(class_names[all_labels])
    for k, v in sorted(true_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"{k:25s} : {v:8,d}")

    return accuracy, precision, recall, f1


# ================== 主程序 ==================
if __name__ == '__main__':
    print("================================== 节点级别测试模式启动 ==================================")

    # ================== 基本配置 ==================
    MODEL_PATH = './model/NodeLevelSpatiotemporalGraph_semi.pth'
    DATA_PATH = "./cic2017/cic2017_test.csv"
    BATCH_SIZE = 128
    WINDOW_SIZE = 32
    STEP = 16
    K = 3

    print("正在加载数据...")
    data_df = pd.read_csv(DATA_PATH)
    features_df = data_df.drop(columns=[' Label'])
    labels_str = data_df[' Label']

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels_str)
    class_names = label_encoder.classes_

    # 打印原始数据的类别分布
    print("\n原始数据（计算图之前）的类别分布：")
    original_counter = Counter(labels_str)
    total_samples = len(labels_str)
    for k, v in sorted(original_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"{k:35s} : {v:8,d} ({v / total_samples * 100:5.2f}%)")

    # 特征标准化
    features_scaled = features_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)
    test_features = torch.tensor(features_scaled.values, dtype=torch.float32)
    test_labels = torch.tensor(labels, dtype=torch.long)

    print("\n正在预计算节点级别图数据...")
    print(f"窗口大小: {WINDOW_SIZE}，步长: {STEP}，重叠比例: {STEP / WINDOW_SIZE * 100:.1f}%")
    test_data = precompute_node_level_graphs(test_features, test_labels, WINDOW_SIZE, STEP, k=K)

    # 统计所有窗口展开后的标签分布
    all_window_labels = []
    for _, _, win_labels in test_data:
        all_window_labels.extend(win_labels.tolist())

    print("\n所有窗口展开后（计算图之后/节点级别）的类别分布：")
    window_counter = Counter(label_encoder.inverse_transform(all_window_labels))
    total_nodes = len(all_window_labels)
    for k, v in sorted(window_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"{k:35s} : {v:8,d} ({v / total_nodes * 100:5.2f}%)")

    print(f"\n窗口数量: {len(test_data):,}")
    print(f"总节点数（窗口×窗口长度）: {total_nodes:,}")
    print(f"与原始数据相比的倍数: {total_nodes / total_samples:.3f} 倍\n")

    print("创建 DataLoader...")
    test_iter = load_node_level_dataloader(test_data, BATCH_SIZE, is_train=False)

    print("加载模型...")
    model = NodeLevelSpatiotemporalGraph(
        num_classes=len(class_names),
        feat_dim=test_features.shape[1],
        window_size=WINDOW_SIZE
    )

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("模型权重加载成功")
    except Exception as e:
        print("警告：模型权重加载失败！请确认路径和模型类型是否匹配")
        print(f"错误信息: {e}")

    model.to(device)
    model.eval()

    print("\n开始节点级别测试...\n")

    # 执行节点级别的测试并打印结果
    test_node_level_model(
        test_iter,
        model,
        model_name="节点级别时空图模型",
        class_names=class_names
    )

    print("\n测试完成！")