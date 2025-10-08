import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from copy import deepcopy


# --- FedCAC 需要的 Client 类 ---

class Client:
    def __init__(self, client_id, data, encoder, decoder, device='cpu', lr=0.005, weight_decay=1e-4):
        self.client_id = client_id
        self.data = data.to(device)
        self.device = device
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=lr,
            weight_decay=weight_decay
        )
        self.criterion = torch.nn.BCEWithLogitsLoss()

        # [FedCAC新增] 用于存储本地训练前的模型状态 (θ^t,0)
        self.model_t0_state = None

    def _save_t0_state(self):
        """保存当前模型（encoder + decoder）的权重深拷贝。"""
        # 注意：这里需要合并 encoder 和 decoder 的状态字典
        full_state = {}
        for k, v in self.encoder.state_dict().items():
            full_state[f'encoder.{k}'] = v
        for k, v in self.decoder.state_dict().items():
            full_state[f'decoder.{k}'] = v
        self.model_t0_state = deepcopy(full_state)

    def train(self):
        # [FedCAC修改] 在训练前保存初始状态
        self._save_t0_state()

        self.encoder.train()
        self.decoder.train()
        self.optimizer.zero_grad()

        # ... (训练逻辑不变) ...
        # 正样本边对来自原始图的 edge_index
        pos_edge_index = self.data.edge_index

        # 负采样：负样本数量 = 正样本数量
        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index,
            num_nodes=self.data.num_nodes,
            num_neg_samples=pos_edge_index.size(1)
        )

        # 编码器生成节点嵌入
        z = self.encoder(self.data.x, self.data.edge_index)

        # 解码器预测边对分数
        pos_pred = self.decoder(z[pos_edge_index[0]], z[pos_edge_index[1]])
        neg_pred = self.decoder(z[neg_edge_index[0]], z[neg_edge_index[1]])

        # 构造标签并计算损失
        labels = torch.cat([
            torch.ones(pos_pred.size(0), device=self.device),
            torch.zeros(neg_pred.size(0), device=self.device)
        ])
        pred = torch.cat([pos_pred, neg_pred], dim=0).squeeze()

        loss = self.criterion(pred, labels)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def get_full_model_state(self):
        """返回完整的模型状态字典（encoder + decoder）。"""
        full_state = {}
        for k, v in self.encoder.state_dict().items():
            full_state[f'encoder.{k}'] = v
        for k, v in self.decoder.state_dict().items():
            full_state[f'decoder.{k}'] = v
        return full_state

    def get_critical_mask(self, tau: float = 0.5):
        """
        [FedCAC新增核心函数]
        计算参数敏感度 s_i^t，并生成关键参数掩码 M_i^t。

        Args:
            tau (float): 关键参数的比例 (0.0 到 1.0)。

        Returns:
            critical_mask (dict): 掩码字典，1为关键参数，0为非关键参数。
        """
        if self.model_t0_state is None:
            raise ValueError("model_t0_state 未保存，请先调用 train。")

        # 当前训练后的模型状态 (θ^t,E)
        model_tE_state = self.get_full_model_state()

        # 1. 计算每个参数的敏感度 s_i^t = |Δθ_i^t * θ_i^t,E|
        sensitivities = {}
        all_sensitivities_flat = []

        for name, param_tE in model_tE_state.items():
            param_t0 = self.model_t0_state[name].to(param_tE.device)
            # 变化量 Δθ_i^t = θ_i^t,E - θ_i^t,0
            delta_theta = param_tE - param_t0
            # 敏感度 s_i^t = |Δθ_i^t * θ_i^t,E|
            sensitivity = (delta_theta * param_tE).abs()
            sensitivities[name] = sensitivity
            all_sensitivities_flat.append(sensitivity.flatten())

        # 2. 确定全局阈值：将所有参数的敏感度展平后排序
        all_sensitivities = torch.cat(all_sensitivities_flat)
        total_params = all_sensitivities.numel()

        # 找到需要成为关键参数的数量，并确定阈值
        num_critical = int(total_params * tau)
        if num_critical == 0:
            # 如果 tau 极小，防止索引出错
            threshold = all_sensitivities.min() - 1e-8
        else:
            # 找到第 num_critical 大的值作为阈值
            threshold = torch.topk(all_sensitivities, num_critical).values[-1]

        # 3. 生成掩码 M_i^t (1为关键，0为非关键)
        critical_mask = {}
        for name, sensitivity in sensitivities.items():
            # 大于阈值的为关键参数 (1)
            mask = (sensitivity >= threshold).float()
            critical_mask[name] = mask

        return critical_mask

    def set_fedcac_state(self, u_i_state, global_state, local_mask):
        """
        [FedCAC新增核心函数]
        使用本地掩码 M_i^t 组合定制模型 u_i^t 和全局平均模型 w_bar^t。
        w_{i}^{t+1} = u_{i}^{t} ⊙ M_{i}^{t} + w̄^{t} ⊙ (J - M_{i}^{t})

        Args:
            u_i_state (dict): 定制模型 (Critical Collaboration) 的 state_dict。
            global_state (dict): 全局平均模型 (Non-Critical Collaboration) 的 state_dict。
            local_mask (dict): 本地计算的关键参数掩码 M_i^t。
        """
        new_state = {}
        for name, param_mask in local_mask.items():
            # 关键参数 (mask=1) 来自定制模型 u_i
            u_i_param = u_i_state[name].to(self.device)

            # 非关键参数 (mask=0) 来自全局平均 w_bar
            global_param = global_state[name].to(self.device)

            # (1 - mask) 得到非关键参数掩码 J - M_i^t
            # 执行组合操作
            new_param = u_i_param * param_mask + global_param * (1 - param_mask)

            new_state[name] = new_param

        # 分发新状态给 Encoder 和 Decoder
        encoder_state = {k.replace('encoder.', ''): v for k, v in new_state.items() if k.startswith('encoder.')}
        decoder_state = {k.replace('decoder.', ''): v for k, v in new_state.items() if k.startswith('decoder.')}

        self.encoder.load_state_dict(encoder_state)
        self.decoder.load_state_dict(decoder_state)

    # ... (evaluate, get_encoder_state/decoder_state 等其他方法与你的 FedAvg 保持一致) ...
    def evaluate(self, use_test=False):
        self.encoder.eval()
        self.decoder.eval()
        with torch.no_grad():
            z = self.encoder(self.data.x, self.data.edge_index)
            if use_test:
                pos_edge_index = self.data.test_pos_edge_index
                neg_edge_index = self.data.test_neg_edge_index
            else:
                pos_edge_index = self.data.val_pos_edge_index
                neg_edge_index = self.data.val_neg_edge_index
            pos_pred = self.decoder(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = self.decoder(z[neg_edge_index[0]], z[neg_edge_index[1]])
            pred = torch.cat([pos_pred, neg_pred], dim=0).squeeze()
            labels = torch.cat([
                torch.ones(pos_pred.size(0), device=self.device),
                torch.zeros(neg_pred.size(0), device=self.device)
            ])
            pred_label = (torch.sigmoid(pred) > 0.5).float()
            correct = (pred_label == labels).sum().item()
            acc = correct / labels.size(0)
            TP = ((pred_label == 1) & (labels == 1)).sum().item()
            FP = ((pred_label == 1) & (labels == 0)).sum().item()
            FN = ((pred_label == 0) & (labels == 1)).sum().item()
            recall = TP / (TP + FN + 1e-8)
            precision = TP / (TP + FP + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
        return acc, recall, precision, f1

    def get_encoder_state(self):
        return self.encoder.state_dict()

    def get_decoder_state(self):
        return self.decoder.state_dict()

    def set_encoder_state(self, state_dict):
        self.encoder.load_state_dict(state_dict)

    def set_decoder_state(self, state_dict):
        self.decoder.load_state_dict(state_dict)
