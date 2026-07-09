import math
import os
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle

from sklearn.model_selection import train_test_split
import numpy as np

from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

writer_train = SummaryWriter("class_loss_logs/runs/exp1/train_loss")
writer_valid = SummaryWriter("class_loss_logs/runs/exp1/valid_loss")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device():
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        print(f"CUDA Device {device_id}: {torch.cuda.get_device_name(device_id)}")
        print(f"Memory Allocated: {torch.cuda.memory_allocated(device_id) / (1024 ** 2):.2f} MB")
        print(f"Memory Cached: {torch.cuda.memory_reserved(device_id) / (1024 ** 2):.2f} MB")
    else:
        print("CUDA is not available. Using CPU.")


# ================== 数据增强 ==================
def weak_augment(node_feats):
    """弱增强：小噪声"""
    noise = torch.randn_like(node_feats) * 0.03
    return node_feats + noise


def strong_augment(node_feats, adj, drop_node_rate=0.15, drop_edge_rate=0.20):
    """强增强：较大噪声，随机删除边和节点"""
    noise = torch.randn_like(node_feats) * 0.15
    node_feats = node_feats + noise

    if drop_node_rate > 0:
        keep_mask = torch.rand(node_feats.shape[:2], device=node_feats.device) > drop_node_rate
        keep_mask = keep_mask.unsqueeze(-1)
        node_feats = node_feats * keep_mask.float()

    if drop_edge_rate > 0:
        edge_mask = torch.rand_like(adj) > drop_edge_rate
        adj = adj * edge_mask.float()

    return node_feats, adj


# ================== 节点级图构建 ===================
def precompute_node_level_graphs(features, labels, window_size, step, k=3):
    data_list = []
    # 构建局部时间图
    # x条原始流量，连续取window_size条，窗口后移step条
    num_windows = (len(features) - window_size) // step + 1  # 滑动窗口切数据
    print(f"Precomputing {num_windows} windows with step={step} (node-level)...")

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

        data_list.append((node_feats, adj, win_labels))  # 每个窗口生成一份kNN图

    return data_list


# ================== Dataset & Loader ==================
class NodeLevelGraphDataset(Dataset):  # 包装
    def __init__(self, precomputed_data):
        self.data = precomputed_data

    def __getitem__(self, idx):  # 按索引取回一个窗口的(node_feats, adj,labels)
        return self.data[idx]

    def __len__(self):  # 返回总共有多少个窗口（图）
        return len(self.data)


# 每个batch包含B个元组，每个元组是(node_feats,adj,labels)
# node_feats：(batch_size, window_size, feat_dim) — B个窗口，每个窗口N条流量，每条流量F维特征
#       adjs：(batch_size, window_size, window_size) — B个邻接矩阵
#     labels：(batch_size, window_size) — B个窗口的标签序列
def collate_node_level(batch):  # 拼接batch
    node_feats = torch.stack([item[0] for item in batch])  # (B, N, F)
    adjs = torch.stack([item[1] for item in batch])  # (B, N, N)
    labels = torch.stack([item[2] for item in batch])  # (B, N)
    return node_feats, adjs, labels


def load_node_level_dataloader(precomputed_data, batch_size, is_train=True):
    dataset = NodeLevelGraphDataset(precomputed_data)
    return DataLoader(dataset, batch_size, shuffle=is_train,
                      collate_fn=collate_node_level, num_workers=4)


# ================== 模型组件 ==================
class PositionalEncoding(nn.Module):  # 位置编码，添加时间序列
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):  # 前向传播
        x = x + self.pe[:, :x.size(1)]
        return x


class GCN(nn.Module):  # 邻居聚合（空间关系）
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):  # 图结构易过拟合，正则化参数高
        super().__init__()
        self.gc1 = nn.Linear(in_dim, hidden_dim)
        self.gc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, adj):
        B, N = adj.shape[:2]
        I = torch.eye(N, device=adj.device).unsqueeze(0).repeat(B, 1, 1)
        adj = adj + I  # 聚合自身信息
        deg = adj.sum(dim=-1, keepdim=True)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        norm_adj = deg_inv_sqrt * adj * deg_inv_sqrt.transpose(1, 2)
        # 两层图卷积
        h = torch.matmul(norm_adj, x)
        h = self.act(self.gc1(h))
        h = self.dropout(h)
        h = torch.matmul(norm_adj, h)
        h = self.act(self.gc2(h))
        h = self.dropout(h)
        return h


class GAT(nn.Module):  # 图注意力网络（空间关系）
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3, heads=4):
        super().__init__()
        self.heads = heads
        self.gc1 = nn.ModuleList([nn.Linear(in_dim, hidden_dim) for _ in range(heads)])
        self.gc2 = nn.Linear(hidden_dim * heads, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, adj):
        B, N = adj.shape[:2]

        # 第一层注意力聚合
        head_outputs = []
        for i in range(self.heads):
            h = self.gc1[i](x)  # (B, N, hidden_dim)
            # 计算注意力权重（简化版：基于邻接矩阵）
            adj_mask = adj > 0
            # 使用简单的基于特征的注意力
            attn_scores = torch.matmul(h, h.transpose(-2, -1)) / (h.shape[-1] ** 0.5)
            attn_scores = attn_scores.masked_fill(~adj_mask, -float('inf'))
            attn_weights = torch.softmax(attn_scores, dim=-1)
            h = torch.matmul(attn_weights, h)
            head_outputs.append(h)

        # 拼接多头输出
        h = torch.cat(head_outputs, dim=-1)  # (B, N, hidden_dim * heads)
        h = self.act(h)
        h = self.dropout(h)

        # 第二层
        h = torch.matmul(adj, h)
        h = self.gc2(h)
        return h


class LSTMEncoder(nn.Module):  # LSTM 时间编码器
    def __init__(self, d_model, hidden_dim=96, num_layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(d_model, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D) - batch, time steps, features
        lstm_out, (h_n, c_n) = self.lstm(x)
        # 取最后一个隐藏状态
        h = h_n[-1]  # (B, hidden_dim)
        # 扩展回所有时间步
        h = h.unsqueeze(1).expand(-1, x.size(1), -1)  # (B, N, hidden_dim)
        h = self.fc(h)
        return self.dropout(h)


class TemporalEncoder(nn.Module):  # 时间编码器
    def __init__(self, d_model, nhead=4, num_layers=1, dim_feedforward=96, dropout=0.1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, x):
        x = self.pos_encoder(x)
        return self.transformer(x)


# ================== 节点级模型 ==================
class NodeLevelSpatiotemporalGraph(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gcn_hidden=48, trans_dim=48,
                 num_heads=4, trans_layers=1):
        super().__init__()
        self.gcn = GCN(feat_dim, gcn_hidden, trans_dim)
        self.temporal = TemporalEncoder(trans_dim, num_heads, trans_layers)
        self.classifier = nn.Linear(trans_dim, num_classes)

    def forward(self, x, adj):
        h_g = self.gcn(x, adj)  # (B, N, trans_dim)  GCN空间编码
        h_t = self.temporal(h_g)  # (B, N, trans_dim)  时间编码
        logits = self.classifier(h_t)  # (B, N, num_classes)  分类
        return logits


class NodeLevelSpatiotemporalLSTM(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gcn_hidden=48, lstm_hidden=96,
                 num_layers=1, dropout=0.1):
        super().__init__()
        self.gcn = GCN(feat_dim, gcn_hidden, lstm_hidden)
        self.temporal = LSTMEncoder(lstm_hidden, lstm_hidden, num_layers, dropout)
        self.classifier = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x, adj):
        h_g = self.gcn(x, adj)  # (B, N, lstm_hidden)  GCN空间编码
        h_t = self.temporal(h_g)  # (B, N, lstm_hidden)  LSTM时间编码
        logits = self.classifier(h_t)  # (B, N, num_classes)  分类
        return logits


class NodeLevelSpatiotemporalGAT(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gat_hidden=48, trans_dim=48,
                 num_heads=4, trans_layers=1, gat_heads=4):
        super().__init__()
        self.gat = GAT(feat_dim, gat_hidden, trans_dim, heads=gat_heads)
        self.temporal = TemporalEncoder(trans_dim, num_heads, trans_layers)
        self.classifier = nn.Linear(trans_dim, num_classes)

    def forward(self, x, adj):
        h_g = self.gat(x, adj)  # (B, N, trans_dim)  GAT空间编码
        h_t = self.temporal(h_g)  # (B, N, trans_dim)  时间编码
        logits = self.classifier(h_t)  # (B, N, num_classes)  分类
        return logits


class NodeLevelNoGCN(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, trans_dim=48,
                 num_heads=4, trans_layers=1):
        super().__init__()
        self.projection = nn.Linear(feat_dim, trans_dim)
        self.temporal = TemporalEncoder(trans_dim, num_heads, trans_layers)
        self.classifier = nn.Linear(trans_dim, num_classes)

    def forward(self, x, adj):
        h = self.projection(x)  # (B, N, trans_dim)  特征投影
        h_t = self.temporal(h)  # (B, N, trans_dim)  时间编码
        logits = self.classifier(h_t)  # (B, N, num_classes)  分类
        return logits


class NodeLevelNoTransformer(nn.Module):
    def __init__(self, num_classes, feat_dim, window_size, gcn_hidden=48, out_dim=48):
        super().__init__()
        self.gcn = GCN(feat_dim, gcn_hidden, out_dim)
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward(self, x, adj):
        h_g = self.gcn(x, adj)  # (B, N, out_dim)  GCN空间编码
        logits = self.classifier(h_g)  # (B, N, num_classes)  分类
        return logits


# ================== 半监督训练函数 ===================
def train_model(net, train_iter_labeled, train_iter_unlabeled, valid_iter,
                num_epochs, lr, wd, n_valid_size, lambda_u=1.0, T=0.95, mu=4,
                model_name="full"):  # 预测率≥95可作为伪标签
    # 添加早停机制
    best_valid_loss = float('inf')
    patience = 20
    counter = 0

    # 创建模型目录
    if not os.path.exists('./model'):
        os.makedirs('./model')

    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(reduction='none').to(device)

    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []

    for epoch in range(num_epochs):
        net.train()
        total_loss = total_l_loss = total_u_loss = 0.0
        total_correct = total_samples = 0
        num_batches = 0

        unlabeled_iter = iter(train_iter_unlabeled)  # 创建无标签数据迭代器

        # 每次取一个批次的有标签数据
        # 同时取一个批次的无标签数据
        for x_l, adj_l, y_l in train_iter_labeled:
            x_l, adj_l, y_l = x_l.to(device), adj_l.to(device), y_l.to(device)

            # 无标签数据训练
            try:
                x_u, adj_u, _ = next(unlabeled_iter)
            except StopIteration:  # 每个有标签配一个无标签
                unlabeled_iter = iter(train_iter_unlabeled)
                x_u, adj_u, _ = next(unlabeled_iter)
            x_u, adj_u = x_u.to(device), adj_u.to(device)

            optimizer.zero_grad()

            # 有标签损失
            logits_l = net(x_l, adj_l)  # (B, N, C)
            loss_l = loss_fn(logits_l.view(-1, logits_l.size(-1)), y_l.view(-1))
            loss_l = loss_l.mean()

            # 伪标签生成（弱增强）
            with torch.no_grad():
                x_u_weak = weak_augment(x_u)
                logits_weak = net(x_u_weak, adj_u)
                probs = torch.softmax(logits_weak, dim=-1)
                # 置信度筛选，保留高置信度预测
                max_probs, pseudo_labels = torch.max(probs, dim=-1)  # (B,N)
                mask = max_probs.ge(T).float()  # (B,N)

            # 强增强
            x_u_strong, adj_u_strong = strong_augment(x_u.clone(), adj_u.clone())
            logits_strong = net(x_u_strong, adj_u_strong)
            # 无标签损失
            loss_u = loss_fn(logits_strong.view(-1, logits_strong.size(-1)),
                             pseudo_labels.view(-1))  # (B*N,)
            loss_u = loss_u * mask.view(-1)  # 屏蔽低置信度样本
            loss_u = loss_u.sum() / mask.sum() if mask.sum() > 0 else torch.tensor(0.0, device=device)

            loss = loss_l + lambda_u * loss_u
            # 反向传播更新模型
            loss.backward()
            optimizer.step()

            # 统计（仅有标签部分计算准确率）
            _, pred = torch.max(logits_l, dim=-1)
            total_correct += (pred == y_l).sum().item()
            total_samples += y_l.numel()

            total_loss += loss.item()
            total_l_loss += loss_l.item()
            total_u_loss += loss_u.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_acc = 100. * total_correct / total_samples if total_samples > 0 else 0

        # 验证集评估
        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0

        with torch.no_grad():
            for x_v, adj_v, y_v in valid_iter:
                x_v, adj_v, y_v = x_v.to(device), adj_v.to(device), y_v.to(device)
                outputs = net(x_v, adj_v)
                loss = loss_fn(outputs.view(-1, outputs.size(-1)), y_v.view(-1))
                loss = loss.mean()
                total_valid_loss += loss.item()

                _, predicted = torch.max(outputs, dim=-1)
                total_valid_correct += (predicted == y_v).sum().item()
                num_valid_batches += 1

        avg_valid_loss = total_valid_loss / num_valid_batches if num_valid_batches > 0 else 0
        valid_accuracy = 100. * total_valid_correct / n_valid_size if n_valid_size > 0 else 0

        print(f"Epoch {epoch + 1:2d} | Loss: {avg_loss:.4f} (L:{total_l_loss / num_batches:.4f}, "
              f"U:{total_u_loss / num_batches:.4f}) | Train Acc (nodes): {train_acc:5.2f}% "
              f"| Val Loss: {avg_valid_loss:.4f} | Val Acc (nodes): {valid_accuracy:5.2f}%")

        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        # 保存训练日志
        writer_train.add_scalar('Loss', avg_loss, epoch)
        writer_train.add_scalar('Accuracy', train_acc, epoch)
        writer_valid.add_scalar('Loss', avg_valid_loss, epoch)
        writer_valid.add_scalar('Accuracy', valid_accuracy, epoch)

        # 早停机制
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            counter = 0
            torch.save(net.state_dict(), f'./model/{model_name}_semi.pth')
        else:
            counter += 1
            print(f"EarlyStopping counter: {counter}/{patience}")

            if counter >= patience:
                print("Early stopping triggered!")
                break

    metrics_df = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv(f'./model/{model_name}_metrics.csv', index=False)
    print(f"训练记录已保存至 ./model/{model_name}_metrics.csv")


# ================== Mean Teacher 训练函数 ===================
def train_model_mean_teacher(net, train_iter_labeled, train_iter_unlabeled, valid_iter,
                             num_epochs, lr, wd, n_valid_size, lambda_u=1.0, T=0.95, mu=4):
    best_valid_loss = float('inf')
    patience = 20
    counter = 0
    alpha = 0.999  # EMA 衰减系数

    if not os.path.exists('./model'):
        os.makedirs('./model')

    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(reduction='none').to(device)
    consistency_fn = nn.MSELoss(reduction='none').to(device)

    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []

    # 创建教师模型并初始化参数
    teacher_net = type(net)(
        num_classes=net.classifier.out_features,
        feat_dim=net.gcn.gc1.in_features,
        window_size=net.temporal.window_size if hasattr(net.temporal, 'window_size') else 32
    ).to(device)
    # 初始化教师模型参数与学生模型相同
    teacher_net.load_state_dict(net.state_dict())
    teacher_net.eval()  # 教师模型不参与训练

    for epoch in range(num_epochs):
        net.train()
        total_loss = total_l_loss = total_u_loss = 0.0
        total_correct = total_samples = 0
        num_batches = 0

        unlabeled_iter = iter(train_iter_unlabeled)

        for x_l, adj_l, y_l in train_iter_labeled:
            x_l, adj_l, y_l = x_l.to(device), adj_l.to(device), y_l.to(device)

            try:
                x_u, adj_u, _ = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(train_iter_unlabeled)
                x_u, adj_u, _ = next(unlabeled_iter)
            x_u, adj_u = x_u.to(device), adj_u.to(device)

            optimizer.zero_grad()

            # 有标签损失（学生模型）
            logits_l = net(x_l, adj_l)
            loss_l = loss_fn(logits_l.view(-1, logits_l.size(-1)), y_l.view(-1))
            loss_l = loss_l.mean()

            # 无标签损失（一致性损失）
            with torch.no_grad():
                teacher_logits_u = teacher_net(x_u, adj_u)

            student_logits_u = net(x_u, adj_u)
            loss_u = consistency_fn(student_logits_u.view(-1, student_logits_u.size(-1)),
                                    teacher_logits_u.view(-1, teacher_logits_u.size(-1)))
            loss_u = loss_u.mean()

            loss = loss_l + lambda_u * loss_u
            loss.backward()
            optimizer.step()

            # 更新教师模型参数（EMA）
            with torch.no_grad():
                for teacher_param, student_param in zip(teacher_net.parameters(), net.parameters()):
                    teacher_param.data = alpha * teacher_param.data + (1 - alpha) * student_param.data

            _, pred = torch.max(logits_l, dim=-1)
            total_correct += (pred == y_l).sum().item()
            total_samples += y_l.numel()

            total_loss += loss.item()
            total_l_loss += loss_l.item()
            total_u_loss += loss_u.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_acc = 100. * total_correct / total_samples if total_samples > 0 else 0

        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0

        with torch.no_grad():
            for x_v, adj_v, y_v in valid_iter:
                x_v, adj_v, y_v = x_v.to(device), adj_v.to(device), y_v.to(device)
                outputs = net(x_v, adj_v)
                loss = loss_fn(outputs.view(-1, outputs.size(-1)), y_v.view(-1))
                loss = loss.mean()
                total_valid_loss += loss.item()

                _, predicted = torch.max(outputs, dim=-1)
                total_valid_correct += (predicted == y_v).sum().item()
                num_valid_batches += 1

        avg_valid_loss = total_valid_loss / num_valid_batches if num_valid_batches > 0 else 0
        valid_accuracy = 100. * total_valid_correct / n_valid_size if n_valid_size > 0 else 0

        print(f"Epoch {epoch + 1:2d} | Loss: {avg_loss:.4f} (L:{total_l_loss / num_batches:.4f}, "
              f"U:{total_u_loss / num_batches:.4f}) | Train Acc (nodes): {train_acc:5.2f}% "
              f"| Val Loss: {avg_valid_loss:.4f} | Val Acc (nodes): {valid_accuracy:5.2f}%")

        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        writer_train.add_scalar('Loss', avg_loss, epoch)
        writer_train.add_scalar('Accuracy', train_acc, epoch)
        writer_valid.add_scalar('Loss', avg_valid_loss, epoch)
        writer_valid.add_scalar('Accuracy', valid_accuracy, epoch)

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            counter = 0
            torch.save(net.state_dict(), './model/NodeLevelSpatiotemporalGraph_mean_teacher.pth')
        else:
            counter += 1
            print(f"EarlyStopping counter: {counter}/{patience}")

            if counter >= patience:
                print("Early stopping triggered!")
                break

    metrics_df = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv('./model/mean_teacher_metrics.csv', index=False)
    print("训练记录已保存至 ./model/mean_teacher_metrics.csv")


# ================== Pseudo Label 训练函数 ===================
def train_model_pseudo_label(net, train_iter_labeled, train_iter_unlabeled, valid_iter,
                             num_epochs, lr, wd, n_valid_size, lambda_u=1.0, T=0.95, mu=4):
    best_valid_loss = float('inf')
    patience = 20
    counter = 0

    if not os.path.exists('./model'):
        os.makedirs('./model')

    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(reduction='none').to(device)

    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []

    for epoch in range(num_epochs):
        net.train()
        total_loss = total_l_loss = total_u_loss = 0.0
        total_correct = total_samples = 0
        num_batches = 0

        unlabeled_iter = iter(train_iter_unlabeled)

        for x_l, adj_l, y_l in train_iter_labeled:
            x_l, adj_l, y_l = x_l.to(device), adj_l.to(device), y_l.to(device)

            try:
                x_u, adj_u, _ = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(train_iter_unlabeled)
                x_u, adj_u, _ = next(unlabeled_iter)
            x_u, adj_u = x_u.to(device), adj_u.to(device)

            optimizer.zero_grad()

            logits_l = net(x_l, adj_l)
            loss_l = loss_fn(logits_l.view(-1, logits_l.size(-1)), y_l.view(-1))
            loss_l = loss_l.mean()

            with torch.no_grad():
                logits_u = net(x_u, adj_u)
                probs = torch.softmax(logits_u, dim=-1)
                max_probs, pseudo_labels = torch.max(probs, dim=-1)
                mask = max_probs.ge(T).float()

            loss_u = loss_fn(logits_u.view(-1, logits_u.size(-1)),
                             pseudo_labels.view(-1))
            loss_u = loss_u * mask.view(-1)
            loss_u = loss_u.sum() / mask.sum() if mask.sum() > 0 else torch.tensor(0.0, device=device)

            loss = loss_l + lambda_u * loss_u
            loss.backward()
            optimizer.step()

            _, pred = torch.max(logits_l, dim=-1)
            total_correct += (pred == y_l).sum().item()
            total_samples += y_l.numel()

            total_loss += loss.item()
            total_l_loss += loss_l.item()
            total_u_loss += loss_u.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_acc = 100. * total_correct / total_samples if total_samples > 0 else 0

        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0

        with torch.no_grad():
            for x_v, adj_v, y_v in valid_iter:
                x_v, adj_v, y_v = x_v.to(device), adj_v.to(device), y_v.to(device)
                outputs = net(x_v, adj_v)
                loss = loss_fn(outputs.view(-1, outputs.size(-1)), y_v.view(-1))
                loss = loss.mean()
                total_valid_loss += loss.item()

                _, predicted = torch.max(outputs, dim=-1)
                total_valid_correct += (predicted == y_v).sum().item()
                num_valid_batches += 1

        avg_valid_loss = total_valid_loss / num_valid_batches if num_valid_batches > 0 else 0
        valid_accuracy = 100. * total_valid_correct / n_valid_size if n_valid_size > 0 else 0

        print(f"Epoch {epoch + 1:2d} | Loss: {avg_loss:.4f} (L:{total_l_loss / num_batches:.4f}, "
              f"U:{total_u_loss / num_batches:.4f}) | Train Acc (nodes): {train_acc:5.2f}% "
              f"| Val Loss: {avg_valid_loss:.4f} | Val Acc (nodes): {valid_accuracy:5.2f}%")

        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        writer_train.add_scalar('Loss', avg_loss, epoch)
        writer_train.add_scalar('Accuracy', train_acc, epoch)
        writer_valid.add_scalar('Loss', avg_valid_loss, epoch)
        writer_valid.add_scalar('Accuracy', valid_accuracy, epoch)

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            counter = 0
            torch.save(net.state_dict(), './model/NodeLevelSpatiotemporalGraph_pseudo_label.pth')
        else:
            counter += 1
            print(f"EarlyStopping counter: {counter}/{patience}")

            if counter >= patience:
                print("Early stopping triggered!")
                break

    metrics_df = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv('./model/pseudo_label_metrics.csv', index=False)
    print("训练记录已保存至 ./model/pseudo_label_metrics.csv")


def train_model_supervised(net, train_iter, valid_iter,
                           num_epochs, lr, wd, n_valid_size, model_name="supervised"):
    best_valid_loss = float('inf')
    patience = 20
    counter = 0

    if not os.path.exists('./model'):
        os.makedirs('./model')

    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(reduction='mean').to(device)

    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []

    for epoch in range(num_epochs):
        net.train()
        total_loss = 0.0
        total_correct = total_samples = 0
        num_batches = 0

        for x, adj, y in train_iter:
            x, adj, y = x.to(device), adj.to(device), y.to(device)
            optimizer.zero_grad()
            logits = net(x, adj)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()

            _, pred = torch.max(logits, dim=-1)
            total_correct += (pred == y).sum().item()
            total_samples += y.numel()
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_acc = 100. * total_correct / total_samples if total_samples > 0 else 0

        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0

        with torch.no_grad():
            for x_v, adj_v, y_v in valid_iter:
                x_v, adj_v, y_v = x_v.to(device), adj_v.to(device), y_v.to(device)
                outputs = net(x_v, adj_v)
                loss = loss_fn(outputs.view(-1, outputs.size(-1)), y_v.view(-1))
                total_valid_loss += loss.item()
                _, predicted = torch.max(outputs, dim=-1)
                total_valid_correct += (predicted == y_v).sum().item()
                num_valid_batches += 1

        avg_valid_loss = total_valid_loss / num_valid_batches if num_valid_batches > 0 else 0
        valid_accuracy = 100. * total_valid_correct / n_valid_size if n_valid_size > 0 else 0

        print(f"Epoch {epoch + 1:2d} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:5.2f}% "
              f"| Val Loss: {avg_valid_loss:.4f} | Val Acc: {valid_accuracy:5.2f}%")

        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            counter = 0
            torch.save(net.state_dict(), f'./model/{model_name}.pth')
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered!")
                break

    metrics_df = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv(f'./model/{model_name}_metrics.csv', index=False)
    print(f"训练记录已保存至 ./model/{model_name}_metrics.csv")


# ================== 测试函数（节点级） ==================
# 绘制混淆矩阵热力图，可视化各类别的分类效果
def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    return cm


def test_model(test_iter, model, model_name="Model", class_names=None):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for node_x, adj, labels in test_iter:
            node_x, adj, labels = node_x.to(device), adj.to(device), labels.to(device)
            outputs = model(node_x, adj)  # (B, N, C) 批次 × 窗口大小 × 类别数
            _, predicted = torch.max(outputs, dim=-1)  # (B, N) 取最大概率的类别索引

            all_preds.append(predicted.cpu())
            all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds).flatten().numpy()
    all_labels = torch.cat(all_labels).flatten().numpy()

    accuracy = 100 * (all_preds == all_labels).mean()
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    total = len(all_labels)
    print(f'\n{model_name} Test Results (Node-level):')
    print(f'Total nodes: {total:,}')
    print(f'Accuracy : {accuracy:.2f}%')
    print(f'Precision: {precision:.4f}')
    print(f'Recall   : {recall:.4f}')
    print(f'F1-Score : {f1:.4f}\n')

    # 打印类别分布对比
    print("预测分布 vs 真实分布（前10大类）：")
    pred_c = Counter(class_names[all_preds])
    true_c = Counter(class_names[all_labels])
    for k in sorted(pred_c, key=pred_c.get, reverse=True)[:10]:
        print(f"{k:30}  pred:{pred_c[k]:6d}  true:{true_c[k]:6d}")

    return accuracy, precision, recall, f1


# ================== 主程序 ==================
if __name__ == '__main__':
    print("================================== 获取设备信息 ==================================")
    get_device()

    # 参数
    label_ratio = 0.1  # 标签比例
    lambda_u = 1.0  # 无标签损失权重
    T = 0.95  # 置信度阈值
    mu = 4  # 无标签batch倍数

    num_epochs = 50  # 训练轮次
    lr = 7e-4
    wd = 1e-5
    batch_size = 128  # 批次大小，一批次有多少个窗口
    window_size = 32  # 每个窗口包含n个连续时间点
    step_train = 16  # 与测试一致，每次向前滑动n个时间点（小于窗口大小，可防止跨窗口攻击）
    step_val_test = 16
    k = 1

    print("================================== 训练参数 ==================================")
    print(f"Label Ratio: {label_ratio * 100:.1f}% | lambda_u:{lambda_u} | T:{T} | mu:{mu}")
    print(f"Epochs:{num_epochs} | LR:{lr} | Batch:{batch_size} | Window:{window_size}")

    print("================================== 加载数据集 ==================================")
    data_df = pd.read_csv("./cic2017/cic2017_train.csv")  # 数据集路径

    print("================================== 数据预处理 ==================================")
    label_encoder = LabelEncoder()
    data_df[' Label'] = label_encoder.fit_transform(data_df[' Label'])
    class_names = label_encoder.classes_

    # 查看类别信息
    print(f"数据集类别总数: {len(class_names)}")
    print("类别列表：")
    for i, name in enumerate(class_names):
        count = (data_df[' Label'] == i).sum()
        print(f"  {i:2d}. {name:30s}: {count:8,d} 条样本 ({count / len(data_df) * 100:.2f}%)")
    print("=" * 60)

    features_df = data_df.drop(columns=[' Label'])
    labels = data_df[' Label'].values

    features_scaled = features_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)
    train_features = torch.tensor(features_scaled.values, dtype=torch.float32)
    train_labels = torch.tensor(labels, dtype=torch.long)

    train_features, train_labels = shuffle(train_features, train_labels, random_state=42)

    # 简单划分（后续按需调整比例）
    train_ratio, valid_ratio = 0.85, 0.15
    n_samples = len(train_features)
    n_train = int(n_samples * train_ratio)

    train_f = train_features[:n_train]
    train_l = train_labels[:n_train]
    valid_f = train_features[n_train:]
    valid_l = train_labels[n_train:]

    # 半监督划分
    # n_labeled = int(len(train_l) * label_ratio) # 保留10%标签样本
    # labeled_idx = torch.randperm(len(train_l))[:n_labeled] # 随机选取有标签样本的索引
    # train_f_labeled = train_f[labeled_idx]
    # train_l_labeled = train_l[labeled_idx]

    # ================== 分层采样 ==================
    n_labeled = int(len(train_l) * label_ratio)  # 保留10%标签样本
    train_l_numpy = train_l.numpy() if torch.is_tensor(train_l) else train_l
    indices = np.arange(len(train_l))

    # 使用 train_test_split 进行分层采样
    labeled_idx, _ = train_test_split(
        indices,
        train_size=n_labeled,
        stratify=train_l_numpy,  # 关键：按标签分层
        random_state=42
    )
    # 转换为 tensor
    labeled_idx = torch.tensor(labeled_idx, dtype=torch.long)

    train_f_labeled = train_f[labeled_idx]
    train_l_labeled = train_l[labeled_idx]

    # 创建无标签样本掩码，初始值全为True，表示该位置是无标签数据
    unlabeled_mask = torch.ones(len(train_l), dtype=torch.bool)
    unlabeled_mask[labeled_idx] = False  # 将已选为有标签的索引位置设为 False
    train_f_unlabeled = train_f[unlabeled_mask]

    print(f"有标签样本数: {len(train_f_labeled):,} | 无标签样本数: {len(train_f_unlabeled):,}")

    # 打印分层采样后的类别分布（验证）
    print("\n有标签样本的类别分布：")
    unique, counts = torch.unique(train_l_labeled, return_counts=True)
    for i, count in zip(unique, counts):
        print(f"  {class_names[i]}: {count:6,d} ({count / len(train_l_labeled) * 100:.2f}%)")

    print("================================== 预计算节点级图数据 ==================================")
    train_data_labeled = precompute_node_level_graphs(train_f_labeled, train_l_labeled, window_size, step_train, k=k)
    # 丢弃标签
    train_data_unlabeled = precompute_node_level_graphs(train_f_unlabeled,
                                                        torch.zeros(len(train_f_unlabeled), dtype=torch.long),
                                                        window_size, step_train, k=k)
    valid_data = precompute_node_level_graphs(valid_f, valid_l, window_size, step_val_test, k=k)

    train_iter_labeled = load_node_level_dataloader(train_data_labeled, batch_size, is_train=True)
    train_iter_unlabeled = load_node_level_dataloader(train_data_unlabeled, batch_size * mu, is_train=True)
    valid_iter = load_node_level_dataloader(valid_data, batch_size, is_train=False)

    n_valid_size = sum(len(item[2]) for item in valid_data)  # 节点总数
    print(f"验证集总节点数: {n_valid_size:,}")

    print("================================== 开始训练 (K=1) ==================================")

    net = NodeLevelSpatiotemporalLSTM(
        num_classes=len(class_names),
        feat_dim=train_features.shape[1],
        window_size=window_size
    )
    print("使用模型：NodeLevelSpatiotemporalLSTM (GCN + LSTM + FixMatch, K=1)")

    train_model(net, train_iter_labeled, train_iter_unlabeled, valid_iter,
                num_epochs, lr, wd, n_valid_size, lambda_u, T, mu, model_name="gcn_lstm_fixmatch_k1")

    model_path = './model/gcn_lstm_fixmatch_k1_semi.pth'
    model_display_name = "Node-Level Spatiotemporal LSTM (FixMatch, K=1)"

    print("================================== 测试模型 ==================================")
    net.load_state_dict(torch.load(model_path))

    test_iter = valid_iter

    accuracy, precision, recall, f1 = test_model(
        test_iter,
        net,
        model_display_name,
        class_names
    )

    writer_train.close()
    writer_valid.close()