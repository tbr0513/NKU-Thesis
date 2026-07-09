import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.sparse  # 用于潜在的稀疏优化（可选）
from collections import Counter
from pylab import mpl
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss().to(device)

writer_train = SummaryWriter("class_loss_logs/runs/exp1/train_loss")
writer_valid = SummaryWriter("class_loss_logs/runs/exp1/valid_loss")


# ================== 辅助函数 ==================
def get_device():
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        print(f"CUDA Device {device_id}: {torch.cuda.get_device_name(device_id)}")
        print(f"Memory Allocated: {torch.cuda.memory_allocated(device_id) / (1024 ** 2):.2f} MB")
        print(f"Memory Cached: {torch.cuda.memory_reserved(device_id) / (1024 ** 2):.2f} MB")
    else:
        print("CUDA is not available. Using CPU.")


def load_dataSet(path):
    df = pd.read_csv(path, header=0)
    return df


def simple_preprocess(df):
    df = df.copy()
    label_encoder = LabelEncoder()
    df[' Label'] = label_encoder.fit_transform(df[' Label'])
    class_names = label_encoder.classes_
    X_df = df.drop(columns=[' Label'])
    y = df[' Label'].values
    X_scaled = X_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)
    return X_scaled, y, class_names, df


# ================== 预计算函数 ==================
def precompute_graphs(features, labels, window_size, step, k=3):
    """
    一次性预计算所有窗口的 node_feats, adj, g_label
    返回 list of (node_feats_tensor, adj_tensor, g_label_int)
    """
    data_list = []
    num_windows = (len(features) - window_size) // step + 1
    print(f"Precomputing {num_windows} windows with step={step}...")

    for i in range(0, len(features) - window_size + 1, step):
        start = i
        end = start + window_size
        node_feats = features[start:end]  # [W, D]
        win_labels = labels[start:end]

        # 动态边：k-NN (欧氏距离)
        dist = torch.cdist(node_feats, node_feats)
        _, idx_top = torch.topk(dist, k + 1, dim=1, largest=False)
        adj = torch.zeros(window_size, window_size, dtype=torch.float32)
        for j in range(window_size):
            for m in idx_top[j, 1:]:  # 排除自环
                adj[j, m] = 1.0
                adj[m, j] = 1.0

        # 窗口标签：多数投票
        unique, counts = torch.unique(win_labels, return_counts=True)
        g_label = int(unique[torch.argmax(counts)].item())

        data_list.append((node_feats, adj, g_label))

    # 可选：存盘以复用（如果数据集超大）
    # torch.save(data_list, 'precomputed_train.pt')  # 类似 valid/test
    return data_list


# ================== 预计算 Dataset ==================
class PrecomputedGraphDataset(Dataset):
    def __init__(self, precomputed_data):
        self.data = precomputed_data  # list of (node_feats, adj, label)

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)


def collate_graph(batch):
    node_feats = torch.stack([item[0] for item in batch])
    adjs = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
    return node_feats, adjs, labels


def load_graph_array(precomputed_data, batch_size, is_train=True):
    dataset = PrecomputedGraphDataset(precomputed_data)
    return DataLoader(dataset, batch_size, shuffle=is_train, collate_fn=collate_graph, num_workers=4)  # 多线程加载


# ================== 位置编码 ==================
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


# ================== GCN (2层，简化维度) ==================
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


# ================== 时序编码 (Transformer，减层/维度) ==================
class TemporalEncoder(nn.Module):
    def __init__(self, d_model, nhead=4, num_layers=1, dim_feedforward=96, dropout=0.1):  # 层数1，ffn降
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, x):
        x = self.pos_encoder(x)
        return self.transformer(x)


# ================== 动态时空图模型 (简化) ==================
class DynamicSpatiotemporalGraph(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gcn_hidden=48, trans_dim=48,  # 维度降
                 num_heads=4, trans_layers=1):
        super().__init__()
        self.gcn = GCN(feat_dim, gcn_hidden, trans_dim)
        self.temporal = TemporalEncoder(trans_dim, num_heads, trans_layers)
        self.fc1 = nn.Linear(trans_dim * 2, 96)  # 降维
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(96, num_classes)

    def forward(self, x, adj):
        h_g = self.gcn(x, adj)  # [B, W, trans_dim]
        h_t = self.temporal(h_g)  # [B, W, trans_dim]
        h_g_pool = h_g.mean(dim=1)
        h_t_pool = h_t.mean(dim=1)
        h_f = torch.cat([h_g_pool, h_t_pool], dim=1)
        h_f = F.relu(self.fc1(h_f))
        h_f = self.dropout(h_f)
        return self.fc2(h_f)


# ================== 训练/测试函数（微调循环效率） ==================
def train_model(net, train_iter, valid_iter, num_epochs, lr, wd, n_valid_size):
    net = net.to(device)
    trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []
    for epoch in range(num_epochs):
        net.train()
        total_train_loss = 0
        total_train_correct = 0
        total_train_samples = 0
        num_batches = 0
        for node_x, adj, labels in train_iter:
            node_x, adj, labels = node_x.to(device), adj.to(device), labels.to(device)
            trainer.zero_grad()
            outputs = net(node_x, adj)
            loss = loss_fn(outputs, labels)
            loss.backward()
            trainer.step()
            total_train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train_correct += (predicted == labels).sum().item()
            total_train_samples += labels.size(0)
            num_batches += 1
        avg_train_loss = total_train_loss / num_batches
        train_accuracy = 100 * total_train_correct / total_train_samples
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_accuracy)

        # validation (累加方式微调，避免小 batch 多次循环)
        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0
        with torch.no_grad():
            for node_x, adj, labels in valid_iter:
                node_x, adj, labels = node_x.to(device), adj.to(device), labels.to(device)
                outputs = net(node_x, adj)
                loss = loss_fn(outputs, labels)
                total_valid_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total_valid_correct += (predicted == labels).sum().item()
                num_valid_batches += 1
        avg_valid_loss = total_valid_loss / num_valid_batches if num_valid_batches > 0 else 0
        valid_accuracy = 100 * total_valid_correct / n_valid_size
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        print(f"Epoch {epoch + 1:2d} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:5.2f}% "
              f"| Val Loss: {avg_valid_loss:.4f} | Val Acc: {valid_accuracy:5.2f}%")
        writer_train.add_scalar('Loss', avg_train_loss, epoch)
        writer_train.add_scalar('Accuracy', train_accuracy, epoch)
        writer_valid.add_scalar('Loss', avg_valid_loss, epoch)
        writer_valid.add_scalar('Accuracy', valid_accuracy, epoch)

    if not os.path.exists('./model'):
        os.makedirs('./model')
    torch.save(net.state_dict(), './model/DynamicSpatiotemporalGraph_optimized.pth')
    metrics_df = pd.DataFrame({
        'Epoch': range(1, num_epochs + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv('./model/training_metrics_optimized.csv', index=False)
    print("训练记录已保存至 ./model/training_metrics_optimized.csv")


def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    return cm


def test_model(test_iter, model, model_name="Model", class_names=None):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for node_x, adj, labels in test_iter:
            node_x, adj, labels = node_x.to(device), adj.to(device), labels.to(device)
            outputs = model(node_x, adj)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = 100 * correct / total
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    print(f'\n{model_name} Test Results:')
    print(f'Accuracy : {accuracy:.2f}%')
    print(f'Precision: {precision:.4f}')
    print(f'Recall : {recall:.4f}')
    print(f'F1-Score : {f1:.4f}\n')
    if class_names is not None:
        plot_confusion_matrix(all_labels, all_preds, class_names, model_name)
    return accuracy, precision, recall, f1


# ================== 主程序 ==================
if __name__ == '__main__':
    print("================================== 获取设备信息 =====================================================")
    get_device()
    num_epochs = 20
    lr = 5e-4
    wd = 1e-5
    batch_size = 128  # 增大
    window_size = 32
    step_train = 32
    step_val_test = 16  # 关键优化：从1改为8

    print("================================== 训练参数 ======================================================")
    print(f"Epochs: {num_epochs} | LR: {lr} | Weight Decay: {wd} | Batch Size: {batch_size} | Window: {window_size}")

    print("================================== 加载数据集 ===================================================")
    data_df = load_dataSet("./cic2017/cic2017_train.csv")

    print("================================== 数据预处理 ==========================================")
    train_features_df, train_labels, class_names, original_df = simple_preprocess(data_df)
    feat_dim = train_features_df.shape[1]
    print(f"Feature dimension: {feat_dim}")

    print("================================== 划分数据集 ===================================================")
    train_features = torch.tensor(train_features_df.values, dtype=torch.float32)
    train_labels = torch.tensor(train_labels, dtype=torch.long)
    train_features, train_labels = shuffle(train_features, train_labels, random_state=42)

    train_ratio, valid_ratio, test_ratio = 0.7, 0.15, 0.15
    n_samples = len(train_features)
    n_train = int(n_samples * train_ratio)
    n_valid = int(n_samples * valid_ratio)
    n_test = n_samples - n_train - n_valid

    train_f = train_features[n_valid + n_test:]
    train_l = train_labels[n_valid + n_test:]
    valid_f = train_features[:n_valid]
    valid_l = train_labels[:n_valid]
    test_f = train_features[n_valid:n_valid + n_test]
    test_l = train_labels[n_valid:n_valid + n_test]

    print("================================== 预计算图 ===================================================")
    train_data = precompute_graphs(train_f, train_l, window_size, step_train)
    valid_data = precompute_graphs(valid_f, valid_l, window_size, step_val_test)
    test_data = precompute_graphs(test_f, test_l, window_size, step_val_test)

    train_iter = load_graph_array(train_data, batch_size, is_train=True)
    valid_iter = load_graph_array(valid_data, batch_size, is_train=False)
    test_iter = load_graph_array(test_data, batch_size, is_train=False)

    n_valid_size = len(valid_data)  # 用 len(valid_data) 而非 len(valid_iter.dataset)，因为是 list

    print("================================== 开始训练 ======================================================")
    net = DynamicSpatiotemporalGraph(num_classes=len(class_names), feat_dim=feat_dim, window_size=window_size)
    train_model(net, train_iter, valid_iter, num_epochs, lr, wd, n_valid_size)

    print("================================== 测试模型 ======================================================")
    net.load_state_dict(torch.load('./model/DynamicSpatiotemporalGraph_optimized.pth'))
    accuracy, precision, recall, f1 = test_model(test_iter, net, "Dynamic Spatiotemporal Graph (Optimized)",
                                                 class_names)

    writer_train.close()
    writer_valid.close()