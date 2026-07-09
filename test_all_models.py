import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle
from torch.utils.data import DataLoader

from train import (
    precompute_node_level_graphs,
    NodeLevelGraphDataset,
    collate_node_level,
    load_node_level_dataloader,
    NodeLevelSpatiotemporalGraph,
    NodeLevelNoGCN,
    NodeLevelNoTransformer,
    test_model
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 测试参数
batch_size = 128
window_size = 32
step_val_test = 16
k = 3

def load_test_data():
    """加载测试数据"""
    print("================================== 加载测试数据集 ==================================")
    data_df = pd.read_csv("./cic2017/cic2017_train.csv")  # 这里使用验证集作为测试集

    print("================================== 数据预处理 ==================================")
    label_encoder = LabelEncoder()
    data_df[' Label'] = label_encoder.fit_transform(data_df[' Label'])
    class_names = label_encoder.classes_

    features_df = data_df.drop(columns=[' Label'])
    labels = data_df[' Label'].values

    features_scaled = features_df.apply(lambda x: (x - x.mean()) / x.std()).fillna(0)
    features = torch.tensor(features_scaled.values, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)

    # 划分测试集（使用后15%的数据）
    test_ratio = 0.15
    n_samples = len(features)
    n_test = int(n_samples * test_ratio)
    test_f = features[-n_test:]
    test_l = labels[-n_test:]

    print(f"测试集样本数: {len(test_f):,}")

    return test_f, test_l, class_names

def precompute_test_data(test_f, test_l):
    """预计算测试图数据"""
    print("================================== 预计算测试图数据 ==================================")
    test_data = precompute_node_level_graphs(test_f, test_l, window_size, step_val_test, k=k)
    test_iter = load_node_level_dataloader(test_data, batch_size, is_train=False)
    n_test_size = sum(len(item[2]) for item in test_data)  # 节点总数
    print(f"测试集总节点数: {n_test_size:,}")
    return test_iter, n_test_size

def evaluate_model(model, model_path, test_iter, model_name, class_names):
    """评估单个模型"""
    print(f"\n================================== 测试 {model_name} ==================================")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    accuracy, precision, recall, f1 = test_model(test_iter, model, model_name, class_names)
    return {
        'model': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def main():
    # 加载测试数据
    test_f, test_l, class_names = load_test_data()
    test_iter, n_test_size = precompute_test_data(test_f, test_l)

    # 初始化所有模型
    feat_dim = test_f.shape[1]
    num_classes = len(class_names)

    models = [
        {
            'model': NodeLevelSpatiotemporalGraph(
                num_classes=num_classes,
                feat_dim=feat_dim,
                window_size=window_size
            ),
            'path': './model/NodeLevelSpatiotemporalGraph_semi.pth',
            'name': 'Full Model (GCN + Transformer + FixMatch)'
        },
        {
            'model': NodeLevelNoGCN(
                num_classes=num_classes,
                feat_dim=feat_dim,
                window_size=window_size
            ),
            'path': './model/NodeLevelSpatiotemporalGraph_semi_no_gcn.pth',
            'name': 'No GCN (Linear + Transformer + FixMatch)'
        },
        {
            'model': NodeLevelNoTransformer(
                num_classes=num_classes,
                feat_dim=feat_dim,
                window_size=window_size
            ),
            'path': './model/NodeLevelSpatiotemporalGraph_semi_no_transformer.pth',
            'name': 'No Transformer (GCN + FixMatch)'
        },
        {
            'model': NodeLevelSpatiotemporalGraph(
                num_classes=num_classes,
                feat_dim=feat_dim,
                window_size=window_size
            ),
            'path': './model/NodeLevelSpatiotemporalGraph_supervised.pth',
            'name': 'Supervised (GCN + Transformer)'
        }
    ]

    # 评估所有模型
    results = []
    for model_info in models:
        try:
            result = evaluate_model(
                model_info['model'],
                model_info['path'],
                test_iter,
                model_info['name'],
                class_names
            )
            results.append(result)
        except Exception as e:
            print(f"测试 {model_info['name']} 时出错: {e}")
            continue

    # 保存结果
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv('./model/ablation_study_results.csv', index=False)
        print("\n================================== 消融实验结果 ==================================")
        print(results_df)

        # 打印最佳模型
        best_model = results_df.loc[results_df['f1'].idxmax()]
        print(f"\n最佳模型: {best_model['model']}")
        print(f"F1-Score: {best_model['f1']:.4f}")
        print(f"Accuracy: {best_model['accuracy']:.2f}%")

if __name__ == '__main__':
    main()
