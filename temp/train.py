import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE, RandomOverSampler
from pylab import mpl
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib
matplotlib.use('TkAgg')

# 设置 TensorBoard 日志
writer_train = SummaryWriter("class_loss_logs/runs/exp1/train_loss")
writer_valid = SummaryWriter("class_loss_logs/runs/exp1/valid_loss")

# 设置中文显示字体
mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss().to(device)


def get_device():
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        print(f"CUDA Device {device_id}: {torch.cuda.get_device_name(device_id)}")
        print(f"Memory Allocated: {torch.cuda.memory_allocated(device_id) / (1024 ** 2):.2f} MB")
        print(f"Memory Cached: {torch.cuda.memory_reserved(device_id) / (1024 ** 2):.2f} MB")
        print(f"Total Memory: {torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 2):.2f} MB")
    else:
        print("CUDA is not available. Using CPU.")


def load_dataSet(path):
    df_0 = pd.read_csv(path, header=0)
    return df_0



def preprocess_data_with_gan(train_df, gan_epochs=1, batch_size=128, num_classes=8):
    train_df = train_df.copy()
    label_encoder = LabelEncoder()
    train_df[' Label'] = label_encoder.fit_transform(train_df[' Label'])
    class_names = label_encoder.classes_

    X_train_df = train_df.drop(columns=[' Label'])
    y_train = train_df[' Label'].values

    # 数据标准化
    X_train_scaled = X_train_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)

    # 随机采样30%的数据用于GAN训练
    sample_size = int(len(X_train_scaled) * 0.3)  # 取30%
    sample_indices = np.random.choice(len(X_train_scaled), sample_size, replace=False)
    X_train_scaled_sampled = X_train_scaled.iloc[sample_indices]
    y_train_sampled = y_train[sample_indices]

    # 转换为Tensor
    X_tensor = torch.tensor(X_train_scaled_sampled.values, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train_sampled, dtype=torch.long).to(device)
    data_loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size, shuffle=True)

    # 初始化GAN模型
    input_dim = 64  # 噪声维度
    output_dim = X_train_scaled.shape[1]  # 输出维度与特征数一致
    generator = ConditionalGenerator(input_dim, output_dim, num_classes).to(device)
    discriminator = ConditionalDiscriminator(output_dim, num_classes).to(device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    # GAN训练
    print("开始训练条件GAN...")
    for epoch in range(gan_epochs):
        for real_data, labels in data_loader:
            batch_size = real_data.size(0)

            # 训练判别器
            d_optimizer.zero_grad()
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # 真实数据判别
            d_real_output = discriminator(real_data, labels)
            d_real_loss = criterion(d_real_output, real_labels)

            # 生成假数据
            noise = torch.randn(batch_size, input_dim).to(device)
            fake_data = generator(noise, labels)
            d_fake_output = discriminator(fake_data.detach(), labels)
            d_fake_loss = criterion(d_fake_output, fake_labels)

            # 判别器总损失
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_optimizer.step()

            # 训练生成器
            g_optimizer.zero_grad()
            d_fake_output = discriminator(fake_data, labels)
            g_loss = criterion(d_fake_output, real_labels)
            g_loss.backward()
            g_optimizer.step()

        print(f"GAN Epoch {epoch + 1}/{gan_epochs}, D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

    # 生成增强数据
    with torch.no_grad():
        noise = torch.randn(len(y_train), input_dim).to(device)  # [2300825, 64]
        y_tensor_full = torch.tensor(y_train, dtype=torch.long).to(device)  # [2300825]
        generated_data = generator(noise, y_tensor_full)  # [2300825, output_dim]
        X_enhanced = torch.cat([X_tensor, generated_data], dim=0).cpu().numpy()  # [690247 + 2300825 = 2991072]
        y_enhanced = np.concatenate([y_train_sampled, y_train])  # [690247 + 2300825 = 2991072]

    # 转换为DataFrame
    X_enhanced_df = pd.DataFrame(X_enhanced, columns=X_train_scaled.columns)

    return X_enhanced_df, y_enhanced, train_df, class_names


# def preprocess_data_with_gan(train_df, gan_epochs=1, batch_size=128, num_classes=8):
#     train_df = train_df.copy()
#     label_encoder = LabelEncoder()
#     train_df[' Label'] = label_encoder.fit_transform(train_df[' Label'])
#     class_names = label_encoder.classes_
#
#     X_train_df = train_df.drop(columns=[' Label'])
#     y_train = train_df[' Label'].values
#
#     # 数据标准化
#     X_train_scaled = X_train_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)
#
#     # 随机采样30%的数据用于GAN训练
#     sample_size = int(len(X_train_scaled) * 0.3)  # 取30%
#     sample_indices = np.random.choice(len(X_train_scaled), sample_size, replace=False)
#     X_train_scaled_sampled = X_train_scaled.iloc[sample_indices]
#     y_train_sampled = y_train[sample_indices]
#
#     # 转换为Tensor
#     X_tensor = torch.tensor(X_train_scaled_sampled.values, dtype=torch.float32).to(device)
#     y_tensor = torch.tensor(y_train_sampled, dtype=torch.long).to(device)
#     data_loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size, shuffle=True)
#
#     # 初始化GAN模型
#     input_dim = 64  # 噪声维度
#     output_dim = X_train_scaled.shape[1]  # 输出维度与特征数一致
#     generator = ConditionalGenerator(input_dim, output_dim, num_classes).to(device)
#     discriminator = ConditionalDiscriminator(output_dim, num_classes).to(device)
#     g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
#     d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
#     criterion = nn.BCELoss()
#
#     # GAN训练
#     print("开始训练条件GAN...")
#     for epoch in range(gan_epochs):
#         for real_data, labels in data_loader:
#             batch_size = real_data.size(0)
#
#             # 训练判别器
#             d_optimizer.zero_grad()
#             real_labels = torch.ones(batch_size, 1).to(device)
#             fake_labels = torch.zeros(batch_size, 1).to(device)
#
#             # 真实数据判别
#             d_real_output = discriminator(real_data, labels)
#             d_real_loss = criterion(d_real_output, real_labels)
#
#             # 生成假数据
#             noise = torch.randn(batch_size, input_dim).to(device)
#             fake_data = generator(noise, labels)
#             d_fake_output = discriminator(fake_data.detach(), labels)
#             d_fake_loss = criterion(d_fake_output, fake_labels)
#
#             # 判别器总损失
#             d_loss = d_real_loss + d_fake_loss
#             d_loss.backward()
#             d_optimizer.step()
#
#             # 训练生成器
#             g_optimizer.zero_grad()
#             d_fake_output = discriminator(fake_data, labels)
#             g_loss = criterion(d_fake_output, real_labels)
#             g_loss.backward()
#             g_optimizer.step()
#
#         print(f"GAN Epoch {epoch + 1}/{gan_epochs}, D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")
#
#     # 生成增强数据
#     with torch.no_grad():
#         noise = torch.randn(len(y_train), input_dim).to(device)  # [2300825, 64]
#         y_tensor_full = torch.tensor(y_train, dtype=torch.long).to(device)  # [2300825]
#         generated_data = generator(noise, y_tensor_full)  # [2300825, output_dim]
#         X_enhanced = torch.cat([X_tensor, generated_data], dim=0).cpu().numpy()  # [690247 + 2300825 = 2991072]
#         y_enhanced = np.concatenate([y_train_sampled, y_train])  # [690247 + 2300825 = 2991072]
#
#         # 转换为DataFrame
#         X_enhanced_df = pd.DataFrame(X_enhanced, columns=X_train_scaled.columns)
#         # 在GAN生成数据后应用SMOTE过采样
#         # X_enhanced_resampled, y_enhanced_resampled = apply_smote(X_enhanced_df, y_enhanced)
#         # X_enhanced_resampled_df = pd.DataFrame(X_enhanced_resampled, columns=X_train_scaled.columns)
#         # 优化过采样：只对部分数据应用SMOTE或使用RandomOverSampler
#         print("开始优化过采样...")
#         X_enhanced_resampled, y_enhanced_resampled = optimized_oversampling(X_enhanced_df, y_enhanced,
#                                                                             0.7, True)
#         print("优化过采样完成...")
#         # 转换为DataFrame
#         X_enhanced_resampled_df = pd.DataFrame(X_enhanced_resampled, columns=X_train_scaled.columns)
#
#         # return X_enhanced_df, y_enhanced, train_df, class_names
#         return X_enhanced_resampled_df, y_enhanced_resampled, train_df, class_names

def optimized_oversampling(X, y, sample_fraction=0.7, use_random_oversampler=False):
    """
    优化过采样函数
    参数:
        X: 特征数据
        y: 标签数据
        sample_fraction: 用于过采样的子采样比例
        use_random_oversampler: 是否使用RandomOverSampler替代SMOTE
    返回:
        X_resampled: 过采样后的特征数据
        y_resampled: 过采样后的标签数据
    """
    # 子采样一部分数据进行过采样
    sample_size = int(len(y) * sample_fraction)
    sample_indices = np.random.choice(len(y), sample_size, replace=False)
    X_sample = X.iloc[sample_indices]
    y_sample = y[sample_indices]

    if use_random_oversampler:
        # 使用RandomOverSampler（更快，但生成样本质量可能较低）
        oversampler = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = oversampler.fit_resample(X_sample, y_sample)
        print(f"RandomOverSampler - 原始样本数: {len(y_sample)}, 过采样后样本数: {len(y_resampled)}")
    else:
        # 使用SMOTE，但限制k_neighbors以加速
        oversampler = SMOTE(random_state=42)
        X_resampled, y_resampled = oversampler.fit_resample(X_sample, y_sample)
        print(f"SMOTE - 原始样本数: {len(y_sample)}, 过采样后样本数: {len(y_resampled)}")

    # 将过采样后的数据与原始数据合并
    X_remaining = X.drop(index=sample_indices)
    y_remaining = np.delete(y, sample_indices)
    X_final = np.vstack([X_remaining.values, X_resampled])
    y_final = np.concatenate([y_remaining, y_resampled])

    return X_final, y_final

# 新增SMOTE过采样函数
def apply_smote(X, y):
    """
    使用SMOTE对数据进行过采样以平衡类别分布
    参数:
        X: 特征数据 (DataFrame 或 ndarray)
        y: 标签数据 (ndarray)
    返回:
        X_resampled: 过采样后的特征数据
        y_resampled: 过采样后的标签数据
    """
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    print(f"SMOTE前样本数: {len(y)}, SMOTE后样本数: {len(y_resampled)}")
    return X_resampled, y_resampled


class ConditionalGenerator(nn.Module):
    def __init__(self, input_dim, output_dim, num_classes):
        super(ConditionalGenerator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(input_dim + num_classes, 128),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(256),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, z, labels):
        label_emb = self.label_emb(labels)
        input = torch.cat([z, label_emb], dim=1)
        return self.model(input)


class ConditionalDiscriminator(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(ConditionalDiscriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(input_dim + num_classes, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x, labels):
        label_emb = self.label_emb(labels)
        input = torch.cat([x, label_emb], dim=1)
        return self.model(input)




def count_outcome_categories(df, dataset_name=""):
    outcome_counts = df[' Label'].value_counts()
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(x=outcome_counts.index, y=outcome_counts.values)
    plt.yscale('log')
    plt.title(f'{dataset_name} 数据集 - Outcome 类别分布')
    plt.xlabel('类别')
    plt.ylabel('数量 (对数尺度)')
    plt.xticks(rotation=45, ha='right')
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=8, color='black', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.show()



def plot_feature_importance(X_train, y_train):
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    importances = clf.feature_importances_
    feature_names = X_train.columns
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df.head(20))
    plt.subplots_adjust(left=0.25)
    plt.title('特征重要性排行 (Top 20)')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.show()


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
        self.conv3_adjust = nn.Conv1d(f2_out, f4_out, kernel_size=1, padding='same')
        self.conv5_adjust = nn.Conv1d(f3_out, f4_out, kernel_size=1, padding='same')
        self.conv1_adjust = nn.Conv1d(f1, f4_out, kernel_size=1, padding='same')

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



def train_model(net, train_iter, valid_iter, num_epochs, lr, wd, n_valid_size):
    net = net.to(device)
    trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

    # 用于记录训练和验证的损失及准确率
    train_losses, train_accuracies = [], []
    valid_losses, valid_accuracies = [], []

    for epoch in range(num_epochs):
        net.train()
        total_train_loss = 0
        total_train_correct = 0
        total_train_samples = 0
        num_batches = 0
        for i, (features, labels) in enumerate(train_iter):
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
        avg_valid_loss = total_valid_loss / num_valid_batches
        valid_accuracy = 100 * total_valid_correct / n_valid_size
        valid_losses.append(avg_valid_loss)
        valid_accuracies.append(valid_accuracy)

        print(f"Epoch {epoch + 1}, Train Loss: {avg_train_loss:.3f}, Train Accuracy: {train_accuracy:.2f}%, "
              f"Valid Loss: {avg_valid_loss:.3f}, Valid Accuracy: {valid_accuracy:.2f}%")

        writer_train.add_scalar('Loss', avg_train_loss, epoch)
        writer_train.add_scalar('Accuracy', train_accuracy, epoch)
        writer_valid.add_scalar('Loss', avg_valid_loss, epoch)
        writer_valid.add_scalar('Accuracy', valid_accuracy, epoch)

    if not os.path.exists('./model'):
        os.makedirs('./model')
    torch.save(net.state_dict(), './model/CNNBIGRUTRANSFORMER_model.pth')

    # 保存训练过程中的损失和准确率到CSV文件
    metrics_df = pd.DataFrame({
        'Epoch': range(1, num_epochs + 1),
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Valid_Loss': valid_losses,
        'Valid_Accuracy': valid_accuracies
    })
    metrics_df.to_csv('./model/training_metrics_CNNBIGRUTRANSFORMER.csv', index=False)
    print("训练过程中的损失和准确率已保存到 './model/training_metrics_CNNBIGRUTRANSFORMER.csv'")


def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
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

    # 计算精确率、召回率和F1分数
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')

    print(f'Accuracy of the {model_name} on the test set: {accuracy:.2f}%')
    print(f'Precision of the {model_name}: {precision:.4f}')
    print(f'Recall of the {model_name}: {recall:.4f}')
    print(f'F1 Score of the {model_name}: {f1:.4f}')

    if class_names is not None:
        plot_confusion_matrix(all_labels, all_preds, class_names, model_name)

    return accuracy, precision, recall, f1

def plot_class_distribution_with_smote_gan(original_df, X_smote_gan, y_smote_gan, class_names):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    original_counts = original_df[' Label'].value_counts()
    sns.barplot(x=[class_names[i] for i in original_counts.index], y=original_counts.values)
    plt.title('原始数据类别分布')
    plt.xlabel('类别')
    plt.ylabel('样本数')
    plt.xticks(rotation=45, ha='right')

    plt.subplot(1, 2, 2)
    enhanced_counts = pd.Series(y_smote_gan).value_counts()
    sns.barplot(x=[class_names[i] for i in enhanced_counts.index], y=enhanced_counts.values)
    plt.title('SMOTE+GAN融合后类别分布')
    plt.xlabel('类别')
    plt.ylabel('样本数')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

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
        x = x.unsqueeze(1)
        x = self.inception(x)
        x = F.relu(self.conv1d(x))
        x = self.pool(x)
        x = self.batchnorm(x)
        x, _ = self.gru(x.permute(0, 2, 1))
        x, _ = self.attn(x, x, x)
        x = self.global_avg_pool(x.permute(0, 2, 1))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

if __name__ == '__main__':
    print("==================================获取设备信息=====================================================")
    get_device()

    num_epochs, lr, wd, batch_size = 20, 5e-4, 1e-5, 256
    print("==================================训练参数信息=====================================================")
    print(f"Epochs: {num_epochs}, Learning Rate: {lr}, Weight Decay: {wd}, Batch Size: {batch_size}")

    print("==================================加载数据集=====================================================")
    data_df = load_dataSet("./cic2017/cic2017_train.csv")
    count_outcome_categories(data_df, "CIC2017")


    print("==================================数据预处理（GAN+Smote）=====================================================")
    train_features, train_labels, original_df, class_names = preprocess_data_with_gan(data_df)
    plot_class_distribution_with_smote_gan(original_df, train_features, train_labels, class_names)
    # plot_feature_importance(train_features, train_labels)

    print("==================================划分数据集=====================================================")
    train_features = torch.tensor(train_features.values, dtype=torch.float32)
    train_labels = torch.tensor(train_labels, dtype=torch.long)
    print(f"Feature count: {train_features.shape[1]}")
    train_features, train_labels = shuffle(train_features, train_labels, random_state=42)
    train_ratio, valid_ratio, test_ratio = 0.7, 0.15, 0.15
    n_samples = train_features.shape[0]
    n_train = int(n_samples * train_ratio)
    n_valid = int(n_samples * valid_ratio)
    n_test = n_samples - n_train - n_valid
    valid_features, valid_labels = train_features[:n_valid], train_labels[:n_valid]
    test_features, test_labels = train_features[n_valid:n_valid + n_test], train_labels[n_valid:n_valid + n_test]
    train_features, train_labels = train_features[n_valid + n_test:], train_labels[n_valid + n_test:]
    train_iter = load_array((train_features, train_labels), batch_size)
    valid_iter = load_array((valid_features, valid_labels), batch_size)
    test_iter = load_array((test_features, test_labels), batch_size, False)

    print("==================================训练模型=====================================================")
    net = CNNBIGRUTRANSFORMER(num_classes=8)
    train_model(net, train_iter, valid_iter, num_epochs=num_epochs, lr=lr, wd=wd, n_valid_size=len(valid_features))

    print("==================================测试模型=====================================================")
    net.load_state_dict(torch.load('./model/CNNBIGRUTRANSFORMER_model.pth'))
    accuracy, precision, recall, f1 = test_model(test_iter, net, model_name="CNNBIGRUTRANSFORMER Model", class_names=class_names)

    print("==================================模型性能指标=====================================================")
    print(f"CNNBIGRUTRANSFORMER Model Test Accuracy: {accuracy:.2f}%")
    print(f"CNNBIGRUTRANSFORMER Model Precision: {precision:.4f}")
    print(f"CNNBIGRUTRANSFORMER Model Recall: {recall:.4f}")
    print(f"CNNBIGRUTRANSFORMER Model F1 Score: {f1:.4f}")

    writer_train.close()
    writer_valid.close()