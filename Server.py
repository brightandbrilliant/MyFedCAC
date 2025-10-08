import torch
import numpy as np


def average_state_dicts(state_dicts):
    """
    [复用逻辑] FedAvg 标准聚合，用于计算 w_bar^t 或定制模型 u_i^t。
    """
    if not state_dicts:
        return {}

    avg_state = {}
    for key in state_dicts[0].keys():
        # 确保堆叠的张量在同一设备上
        tensors = [sd[key].cpu() for sd in state_dicts]
        avg_state[key] = torch.stack(tensors, dim=0).mean(dim=0).to(state_dicts[0][key].device)
    return avg_state


def compute_overlap(mask_i, mask_j):
    """
    [FedCAC核心] 计算两个客户端掩码 M_i 和 M_j 之间的 Jaccard 重叠率 O_i,j^t。
    O_i,j = |M_i ∩ M_j| / |M_i ∪ M_j|
    """
    total_intersection = 0
    total_union = 0

    for name in mask_i.keys():
        # 掩码是 FloatTensor，1表示关键，0表示非关键
        # Intersection: M_i * M_j (只有 M_i=1 且 M_j=1 时为1)
        intersection = (mask_i[name] * mask_j[name]).sum().item()
        # Union: M_i + M_j - (M_i * M_j)
        # 也可以用 (M_i + M_j > 0).sum()，但前者更精确
        union = (mask_i[name] + mask_j[name] - (mask_i[name] * mask_j[name])).sum().item()

        total_intersection += intersection
        total_union += union

    if total_union == 0:
        return 0.0

    return total_intersection / total_union


def run_fedcac_aggregation(client_states, client_masks, current_round, beta=500):
    """
    [FedCAC核心] 服务器端聚合策略：计算 w_bar^t 和所有客户端的定制模型 u_i^t。

    Args:
        client_states (list): 所有客户端完整的模型 state_dict 列表。
        client_masks (list): 所有客户端的关键参数掩码 M_i^t 列表。
        current_round (int): 当前通信回合 t。
        beta (int): 时变阈值控制参数。

    Returns:
        global_avg_state (dict): 全局平均模型 w_bar^t。
        custom_u_i_states (list): 每个客户端的定制模型 u_i^t 列表。
    """
    N = len(client_states)

    # 1. 计算全局平均模型 w_bar^t (用于非关键参数协作)
    global_avg_state = average_state_dicts(client_states)

    # 2. 计算掩码重叠率矩阵 O^t
    overlap_matrix = np.zeros((N, N))
    overlap_values = []

    for i in range(N):
        for j in range(i, N):
            overlap = compute_overlap(client_masks[i], client_masks[j])
            overlap_matrix[i, j] = overlap
            overlap_matrix[j, i] = overlap  # 对称
            if i != j:
                overlap_values.append(overlap)

    if not overlap_values:
        # 如果只有1个客户端或所有掩码都是空的，则跳过定制聚合
        O_avg, O_max = 0.0, 0.0
    else:
        O_avg = np.mean(overlap_values)
        O_max = np.max(overlap_values)

    # 3. 计算时变阈值 Threshold^t
    # Threshold^t = O_avg^t + (t / β) * (O_max^t - O_avg^t)
    threshold = O_avg + (current_round / beta) * (O_max - O_avg)

    print(f"Server Aggregation: O_avg={O_avg:.4f}, O_max={O_max:.4f}, Threshold={threshold:.4f}")

    # 4. 确定协作集 C_i^t 并聚合定制模型 u_i^t
    custom_u_i_states = []

    for i in range(N):
        # 客户端 i 必须包含在自己的协作集中
        cooperation_indices = [i]
        cooperation_states = [client_states[i]]

        # 寻找协作集 C_i^t: O_i,j^t <= Threshold^t
        for j in range(N):
            if i != j and overlap_matrix[i, j] <= threshold:
                cooperation_indices.append(j)
                cooperation_states.append(client_states[j])

        # 聚合定制模型 u_i^t
        u_i_state = average_state_dicts(cooperation_states)
        custom_u_i_states.append(u_i_state)
        # print(f"Client {i} Cooperation Set Size: {len(cooperation_indices)}")

    return global_avg_state, custom_u_i_states