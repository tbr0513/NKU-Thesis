import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from pylab import mpl
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss().to(device)

# TensorBoard
writer_train = SummaryWriter("class_loss_logs/runs/exp1/train_loss")
writer_valid = SummaryWriter("class_loss_logs/runs/exp1/valid_loss")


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
    """
    简单预处理：编码标签 + 标准化特征
    """
    df = df.copy()

    # 标签编码
    label_encoder = LabelEncoder()
    df[' Label'] = label_encoder.fit_transform(df[' Label'])
    class_names = label_encoder.classes_

    # 分离特征和标签
    X_df = df.drop(columns=[' Label'])
    y = df[' Label'].values

    # 标准化（重要！很多模型对尺度敏感）
    X_scaled = X_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)

    return X_scaled, y, class_names, df





def load_array(data_arrays, batch_size, is_train=True):
    dataset = TensorDataset(*data_arrays)
    return DataLoader(dataset, batch_size, shuffle=is_train)


class InceptionModule(nn.Module):
    def __init__(self, in_channels, f1, f2_in, f2_out, f3_in, f3_out, f4_out):
        super(InceptionModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, f1, kernel_size=1, padding='same')
        self.conv3_1 = nn.Conv1d(in_channels, f2_in, kernel_size=1, padding='same')
        self.conv3_2 = nn.Conv1d(f2_in, f2_out, kernel_size=3, padding='same')
        self.conv5_1 = nn.Conv1d(in_channels, f3_in, kernel_size=1, padding='same')
        self.conv5_2 = nn.Conv1d(f3_in, f3_out, kernel_size=5, padding='same')
        self.pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_channels, f4_out, kernel_size=1, padding='same')

        self.conv1_adjust = nn.Conv1d(f1, f4_out, kernel_size=1, padding='same')
        self.conv3_adjust = nn.Conv1d(f2_out, f4_out, kernel_size=1, padding='same')
        self.conv5_adjust = nn.Conv1d(f3_out, f4_out, kernel_size=1, padding='same')

    def forward(self, x):
        conv1 = F.relu(self.conv1(x))
        conv1 = F.relu(self.conv1_adjust(conv1))

        conv3 = F.relu(self.conv3_1(x))
        conv3 = F.relu(self.conv3_2(conv3))
        conv3 = F.relu(self.conv3_adjust(conv3))

        conv5 = F.relu(self.conv5_1(x))
        conv5 = F.relu(self.conv5_2(conv5))
        conv5 = F.relu(self.conv5_adjust(conv5))

        pool = self.pool(x)
        pool = F.relu(self.pool_conv(pool))

        return conv1 + conv3 + conv5 + pool


class CNNBIGRUTRANSFORMER(nn.Module):
    def __init__(self, num_classes):
        super(CNNBIGRUTRANSFORMER, self).__init__()
        self.inception = InceptionModule(1, 32, 64, 64, 16, 16, 16)
        self.conv1d = nn.Conv1d(16, 64, kernel_size=32, padding='same')
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.batchnorm = nn.BatchNorm1d(64)

        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.MultiheadAttention(embed_dim=128 * 2, num_heads=4, batch_first=True)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  # [N,1,features]
        x = self.inception(x)
        x = F.relu(self.conv1d(x))
        x = self.pool(x)
        x = self.batchnorm(x.squeeze(-1))  # [N,64]

        x, _ = self.gru(x.unsqueeze(1))  # [N,1,256]
        x = x.squeeze(1)  # [N,256]

        x = x.unsqueeze(1)  # for attention [N,1,256]
        x, _ = self.attn(x, x, x)
        x = x.squeeze(1)  # [N,256]

        x = self.dropout(x)
        x = self.fc(x)
        return x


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

        for features, labels in train_iter:
            features, labels = features.to(device), labels.to(device)
            trainer.zero_grad()
            outputs = net(features)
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

        # validation
        net.eval()
        total_valid_loss = 0
        total_valid_correct = 0
        num_valid_batches = 0

        with torch.no_grad():
            for X, y in valid_iter:
                X, y = X.to(device), y.to(device).long()
                outputs = net(X)
                loss = loss_fn(outputs, y)
                total_valid_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total_valid_correct += (predicted == y).sum().item()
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

    # 保存模型
    if not os.path.exists('./model'):
        os.makedirs('./model')
    torch.save(net.state_dict(), './model/CNNBIGRUTRANSFORMER_clean.pth')

    # 保存训练记录
    metrics_df = pd.DataFrame({
        'Epoch': range(1, num_epochs + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv('./model/training_metrics_clean.csv', index=False)
    print("训练记录已保存至 ./model/training_metrics_clean.csv")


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
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_iter:
            inputs, labels = inputs.to(device), labels.to(device).long()
            outputs = model(inputs)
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
    print(f'Recall   : {recall:.4f}')
    print(f'F1-Score : {f1:.4f}\n')

    if class_names is not None:
        plot_confusion_matrix(all_labels, all_preds, class_names, model_name)

    return accuracy, precision, recall, f1


if __name__ == '__main__':
    print("================================== 获取设备信息 =====================================================")
    get_device()

    num_epochs = 20
    lr = 5e-4
    wd = 1e-5
    batch_size = 256

    print("================================== 训练参数 ======================================================")
    print(f"Epochs: {num_epochs} | LR: {lr} | Weight Decay: {wd} | Batch Size: {batch_size}")

    print("================================== 加载数据集 ===================================================")
    data_df = load_dataSet("./cic2017/cic2017_train.csv")

    print("================================== 数据预处理（简单版） ==========================================")
    train_features_df, train_labels, class_names, original_df = simple_preprocess(data_df)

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

    train_iter = load_array((train_f, train_l), batch_size, is_train=True)
    valid_iter = load_array((valid_f, valid_l), batch_size, is_train=False)
    test_iter = load_array((test_f, test_l), batch_size, is_train=False)

    print("================================== 开始训练 ======================================================")
    net = CNNBIGRUTRANSFORMER(num_classes=len(class_names))
    train_model(net, train_iter, valid_iter, num_epochs, lr, wd, len(valid_f))

    print("================================== 测试模型 ======================================================")
    net.load_state_dict(torch.load('./model/CNNBIGRUTRANSFORMER_clean.pth'))
    accuracy, precision, recall, f1 = test_model(
        test_iter, net, "CNN-BiGRU-Transformer (Clean)", class_names
    )

    writer_train.close()
    writer_valid.close()