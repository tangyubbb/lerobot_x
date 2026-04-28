# VKRobot 轨迹平滑改进总结与复用代码

## 1. 改进目标

本次优化围绕三条主线展开：

1. 采集阶段：对记录到数据集的动作轨迹做平滑，降低示教噪声。
2. 推理阶段：对跨 chunk 的突变点先插值，再对输出队列做平滑，减少机械臂抖动。
3. 训练阶段：增加平滑约束损失，引导模型输出更连续的动作序列。

同时补充了工程稳定性改进：去除阻塞调试逻辑、去除硬编码维度、修复除零和设备绑定问题。

---

## 2. 数据采集平滑

### 修改位置

1. 均值滤波函数入口：
[lerobot/common/datasets/lerobot_dataset.py](lerobot/common/datasets/lerobot_dataset.py#L837)

2. 在保存 episode 前应用滤波：
[lerobot/common/datasets/lerobot_dataset.py](lerobot/common/datasets/lerobot_dataset.py#L879)

3. 修复 episode_data 分支赋值：
[lerobot/common/datasets/lerobot_dataset.py](lerobot/common/datasets/lerobot_dataset.py#L866)

### 改进思路

1. 将原先固定 6 维动作的实现改为动态维度实现，适配不同自由度机械臂。
2. 使用窗口均值并自动处理边界，避免首尾越界。
3. 去掉绘图 show，避免数据采集时阻塞。

### 可复用代码块

~~~python
def actions_mean_filtering(raw_actions: list[list[float]], window: int = 5) -> list[list[float]]:
    if not raw_actions:
        return raw_actions

    action_dim = len(raw_actions)
    horizon = len(raw_actions[0])
    if action_dim == 0 or horizon == 0 or window <= 0:
        return raw_actions

    filtered_actions = [[0.0 for _ in range(horizon)] for _ in range(action_dim)]
    for dim in range(action_dim):
        for i in range(horizon):
            left = max(0, i - window)
            right = min(horizon, i + window + 1)
            values = raw_actions[dim][left:right]
            filtered_actions[dim][i] = sum(values) / len(values)

    return filtered_actions
~~~

~~~python
def smooth_episode_actions(episode_buffer: dict) -> None:
    if "action" not in episode_buffer or len(episode_buffer["action"]) == 0:
        return

    action_dim = len(episode_buffer["action"][0])
    action_list = [[] for _ in range(action_dim)]
    for i in range(len(episode_buffer["action"])):
        for j in range(action_dim):
            action_list[j].append(episode_buffer["action"][i][j])

    filtered = actions_mean_filtering(action_list)
    for i in range(len(episode_buffer["action"])):
        for j in range(action_dim):
            episode_buffer["action"][i][j] = filtered[j][i]
~~~

---

## 3. 推理阶段突变插值

### 修改位置

1. 插值函数入口：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L155)

2. 在动作队列空时触发插值：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L216)

### 改进思路

1. 使用带符号差值进行线性插值，保证插值方向正确。
2. 对插值点数量做安全保护，避免除零。
3. 插值点保持与模型输出同 device 和 dtype。

### 可复用代码块

~~~python
import math
import torch

def insert_transition_points(last_action, first_action, max_increment: float, device, dtype):
    # last_action / first_action: list[float]
    diff = [a - b for a, b in zip(first_action, last_action)]
    max_diff = max(abs(x) for x in diff)
    if max_diff <= max_increment:
        return []

    # -1 表示不重复首尾点，只插中间点
    add_point_num = max(0, int(math.ceil(max_diff / max_increment)) - 1)
    if add_point_num == 0:
        return []

    out = []
    for i in range(1, add_point_num + 1):
        ratio = i / (add_point_num + 1)
        point = [base + delta * ratio for base, delta in zip(last_action, diff)]
        out.append(torch.tensor(point, device=device, dtype=dtype).unsqueeze(0))
    return out
~~~

---

## 4. 推理阶段队列平滑

### 修改位置

1. 队列平滑入口：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L113)

2. 记录 chunk 边界末动作：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L208)

### 改进思路

1. 对预测队列做局部窗口均值，降低高频抖动。
2. 在队列前段窗口不足时，可补上上一段历史点，缓解 chunk 边界不连续。
3. 重建队列时沿用原始 tensor 的 device 和 dtype，避免跨设备错误。

### 可复用代码块

~~~python
import torch
from collections import deque

def smooth_action_queue(action_queue: deque, history_tail: list[list[float]], mean_num: int = 8):
    if len(action_queue) == 0:
        return action_queue, history_tail

    action_step_list = [step.detach().cpu().squeeze(0).tolist() for step in action_queue]
    action_num = len(action_step_list)
    action_dim = len(action_step_list[0])
    mean_actions = []

    for i in range(action_num):
        left = max(0, i - mean_num)
        right = min(action_num, i + mean_num + 1)
        neighbors = action_step_list[left:right]

        denom = len(neighbors)
        action_total = [0.0] * action_dim
        for step in neighbors:
            for k in range(action_dim):
                action_total[k] += step[k]

        if i < mean_num and len(history_tail) > 0:
            missing = min(mean_num - i, len(history_tail))
            for step in history_tail[-missing:]:
                for k in range(action_dim):
                    action_total[k] += step[k]
            denom += missing

        mean_actions.append([v / denom for v in action_total])

    queue_device = action_queue[0].device
    queue_dtype = action_queue[0].dtype
    new_queue = deque([], maxlen=action_queue.maxlen)
    for action in mean_actions:
        new_queue.append(torch.tensor(action, device=queue_device, dtype=queue_dtype).unsqueeze(0))

    return new_queue, [step[:] for step in action_step_list]
~~~

---

## 5. 训练阶段平滑损失

### 修改位置

1. 平滑损失主逻辑：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L259)

2. 修复动态维度 groups 参数：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L263)

3. 修复非 VAE 日志打印分支：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L268)

### 改进思路

1. 对模型输出动作做 depthwise 一维均值卷积，得到平滑参考轨迹。
2. 将原轨迹与平滑轨迹的 L1 差作为 mean_loss 加入总损失。
3. 动作维度从张量动态推断，兼容非 6 维动作空间。

### 可复用代码块

~~~python
import torch
import torch.nn.functional as F

def smoothness_loss(actions_hat: torch.Tensor, kernel_size: int = 11) -> torch.Tensor:
    # actions_hat: [B, T, A]
    padding = kernel_size // 2
    action_dim = actions_hat.shape[-1]

    x = actions_hat.transpose(1, 2)  # [B, A, T]
    weight = torch.ones(
        action_dim, 1, kernel_size,
        device=actions_hat.device,
        dtype=actions_hat.dtype,
    ) / kernel_size

    filtered = F.conv1d(x, weight, padding=padding, groups=action_dim).transpose(1, 2)
    return torch.abs(actions_hat - filtered).mean()
~~~

---

## 6. 工程稳定性改进

### 修改位置

1. 去除未使用依赖导入：
[lerobot/common/datasets/lerobot_dataset.py](lerobot/common/datasets/lerobot_dataset.py)
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py)
[lerobot/scripts/train.py](lerobot/scripts/train.py)

2. 队列张量设备对齐与 dtype 对齐：
[lerobot/common/policies/act/modeling_act.py](lerobot/common/policies/act/modeling_act.py#L145)

### 改进思路

1. 保证推理代码在 CPU 和 CUDA 下都能运行。
2. 避免非必要依赖影响部署稳定性。
3. 降低训练和采集中的阻塞风险。

---

## 7. 参数化复用建议

建议把以下参数集中放到配置中，而不是写死在代码：

1. 采集平滑窗口：window
2. 推理插值阈值：max_increment
3. 推理队列平滑窗口：mean_num
4. 训练平滑损失权重：mean_loss_weight
5. 训练平滑卷积核大小：kernel_size

可按统一形式接入：

~~~python
# 伪代码示例
loss = l1_loss + kl_loss * kl_weight
loss = loss + mean_loss_weight * smoothness_loss(actions_hat, kernel_size)
~~~

这样可以通过配置文件或命令行快速做消融实验，便于比较不同平滑策略对成功率与动作稳定性的影响。
