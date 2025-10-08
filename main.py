import os
import torch
import random
import numpy as np
from Client import Client  # 假设你将修改后的 Client 文件命名为 Client_FedCAC.py
from Server import run_fedcac_aggregation, average_state_dicts
from Model.GCN import GCN
from Model.GraphSage import GraphSAGE
from Model.ResMLP import ResMLP
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import to_undirected


def set_seed(seed):
    """固定所有必要的随机种子以确保可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# --- 复用你的 FedAvg 辅助函数 ---

def split_client_data(data, val_ratio=0.1, test_ratio=0.1, device='cpu'):
    # ... (保持不变)
    data = data.to(device)
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    transform = RandomLinkSplit(
        num_val=val_ratio,
        num_test=test_ratio,
        is_undirected=True,
        neg_sampling_ratio=1.0
    )
    train_data, val_data, test_data = transform(data)
    val_mask = val_data.edge_label.bool()
    test_mask = test_data.edge_label.bool()
    train_data.val_pos_edge_index = val_data.edge_label_index[:, val_mask]
    train_data.val_neg_edge_index = val_data.edge_label_index[:, ~val_mask]
    train_data.test_pos_edge_index = test_data.edge_label_index[:, test_mask]
    train_data.test_neg_edge_index = test_data.edge_label_index[:, ~test_mask]
    return train_data


def load_all_clients(pyg_data_paths, encoder_params, decoder_params, training_params, device):
    # ... (保持不变，但使用 FedCAC 版本的 Client 类)
    clients = []
    for client_id, path in enumerate(pyg_data_files):
        raw_data = torch.load(path)
        data = split_client_data(raw_data, val_ratio=0.1, test_ratio=0.1, device=device)

        encoder = GraphSAGE(
            input_dim=encoder_params['input_dim'],
            hidden_dim=encoder_params['hidden_dim'],
            output_dim=encoder_params['output_dim'],
            num_layers=encoder_params['num_layers'],
            dropout=encoder_params['dropout']
        )

        decoder = ResMLP(
            input_dim=encoder_params['output_dim'] * 2,
            hidden_dim=decoder_params['hidden_dim'],
            num_layers=decoder_params['num_layers'],
            dropout=decoder_params['dropout']
        )

        # 注意：这里 Client 必须是导入的 Client_FedCAC 版本
        client = Client(
            client_id=client_id,
            data=data,
            encoder=encoder,
            decoder=decoder,
            device=device,
            lr=training_params['lr'],
            weight_decay=training_params['weight_decay']
        )
        clients.append(client)
    return clients


# Note: average_state_dicts 函数已移至 FedCAC_Server.py 并被导入。

def evaluate_all_clients(clients, use_test=False):
    # ... (保持不变)
    metrics = []
    for client in clients:
        acc, recall, precision, f1 = client.evaluate(use_test=use_test)
        metrics.append((acc, recall, precision, f1))
        print(f"Client {client.client_id}: Acc={acc:.4f}, Recall={recall:.4f}, "
              f"Prec={precision:.4f}, F1={f1:.4f}")
    avg_metrics = torch.tensor(metrics).mean(dim=0).tolist()
    print(f"\n===> Average Metrics: Acc={avg_metrics[0]:.4f}, Recall={avg_metrics[1]:.4f}, "
          f"Prec={avg_metrics[2]:.4f}, F1={avg_metrics[3]:.4f}")
    return avg_metrics


if __name__ == "__main__":
    # --- FedCAC 特有超参数 ---
    CRITICAL_RATIO_TAU = 0.3  # 关键参数比例 τ (0.3 是论文中常用值)
    BETA_THRESHOLD = 500  # 时变阈值控制参数 β
    RANDOM_SEED = 42

    set_seed(RANDOM_SEED)

    # 1. 配置路径与参数
    data_dir = "../Parsed_dataset/wd"
    pyg_data_files = sorted([os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".pt")])

    encoder_params = {
        'input_dim': torch.load(pyg_data_files[0]).x.shape[1],
        'hidden_dim': 128,
        'output_dim': 64,
        'num_layers': 3,
        'dropout': 0.5
    }

    decoder_params = {
        'hidden_dim': 128,
        'num_layers': 8,
        'dropout': 0.3
    }

    training_params = {
        'lr': 0.001,
        'weight_decay': 1e-4,
        'local_epochs': 5
    }

    num_rounds = 900
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 初始化客户端
    clients = load_all_clients(pyg_data_files, encoder_params, decoder_params, training_params, device)

    best_f1 = -1
    best_encoder_state = None
    best_decoder_states = [client.get_decoder_state() for client in clients]  # FedCAC 需要保存个性化解码器状态

    print("\n================ FedCAC Federated Training Start ================\n")
    for rnd in range(1, num_rounds + 1):
        print(f"\n--- Round {rnd} ---")

        # 3. 每个客户端本地训练
        for client in clients:
            # client.train() 内部会自动保存本地训练前的状态 (t0)
            for _ in range(training_params['local_epochs']):
                loss = client.train()

        # 4. 收集模型状态和关键参数掩码
        client_states = [client.get_full_model_state() for client in clients]
        # [FedCAC核心] 计算并获取关键参数掩码 M_i^t
        client_masks = [client.get_critical_mask(tau=CRITICAL_RATIO_TAU) for client in clients]

        # 5. 服务器端聚合：计算 w_bar^t 和定制模型 u_i^t
        global_avg_state, custom_u_i_states = run_fedcac_aggregation(
            client_states, client_masks, rnd, beta=BETA_THRESHOLD
        )

        # 将全局平均模型的 Encoder 部分作为下一轮的全局 Encoder 状态
        global_encoder_state = {k.replace('encoder.', ''): v for k, v in global_avg_state.items() if
                                k.startswith('encoder.')}

        # 6. FedCAC 模型同步 (个性化更新)
        for i, client in enumerate(clients):
            # [FedCAC核心] 使用定制 u_i^t 和全局平均 w_bar^t (即 global_avg_state) 以及本地掩码 M_i^t 进行个性化组合更新
            client.set_fedcac_state(custom_u_i_states[i], global_avg_state, client_masks[i])

            # 由于 FedCAC 的 set_fedcac_state 已经更新了全部模型，
            # 这里不需要再手动 set_encoder_state / set_decoder_state。
            # 但我们需要保存新的解码器状态，以备最佳 F1 轮次时使用。
            # FedCAC 最终的 decoder 也是个性化的。
            best_decoder_states[i] = client.get_decoder_state()

        # 7. 联邦评估 (评估的是本地更新后的模型)
        avg_acc, avg_recall, avg_prec, avg_f1 = evaluate_all_clients(clients, False)

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            # 最佳编码器是聚合后的全局状态
            best_encoder_state = global_encoder_state
            # 最佳解码器是当前客户端个性化后的状态列表
            best_decoder_states = [client.get_decoder_state() for client in clients]
            print("===> New best personalized model saved.")

    print("\n================ FedCAC Federated Training Finished ================\n")

    # 8. 最终模型评估
    for i, client in enumerate(clients):
        client.set_encoder_state(best_encoder_state)
        client.set_decoder_state(best_decoder_states[i])

    print("\n================ Final Evaluation ================")
    evaluate_all_clients(clients, use_test=True)
