"""
Autoresearch 预训练脚本（macOS 单 GPU/单文件版本）。
整体逻辑参考并裁剪自 nanochat，并做了简化以便在本项目中直接运行。

使用方式：
    uv run train.py
"""

import os
# 一些环境变量用于改善 PyTorch 的内存分配/行为，减少训练过程中潜在的卡顿或碎片问题
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
# 关闭 HuggingFace Hub 的进度条，避免控制台被下载进度刷屏（prepare 阶段更相关）
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import time
from dataclasses import dataclass, asdict

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

def verify_macos_env():
    # 该脚本专为 macOS + Metal(MPS) 设计
    # - 非 macOS 直接报错，避免用户误以为在 Linux/Windows 也能跑
    # - 检查 MPS 是否可用，避免缺少兼容 PyTorch 构建导致的运行时失败
    if sys.platform != "darwin":
        raise RuntimeError(f"This script requires macOS with Metal. Detected platform: {sys.platform}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Metal Performance Shaders) is not available. Ensure you are running on Apple Silicon with a compatible PyTorch build.")
    print("Environment verified: macOS detected with Metal (MPS) hardware acceleration available.")
    print()

verify_macos_env()

# 从 prepare.py 引入训练所需的常量、工具与指标：
# - MAX_SEQ_LEN：训练的最大序列长度（token 数）
# - TIME_BUDGET：本次训练运行的时间预算（prepare.py 的配置口径）
# - Tokenizer：从缓存加载训练好的 tokenizer
# - make_dataloader：把 parquet 数据按 packing 规则打成 batch，并输出 (x, y, epoch)
# - evaluate_bpb：评估指标 Bits per byte（val_bpb）
from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# GPT 模型结构（Transformer 主体）
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    # 序列长度（上下文/最大 token 数），训练和 dataloader 会对齐这个长度
    sequence_len: int = 2048
    # 词表大小。由 prepare.py 训练得到的 tokenizer 决定
    vocab_size: int = 32768
    # Transformer 层数
    n_layer: int = 12
    # 注意力头数（Query 头的数量）
    n_head: int = 6
    # KV 头数（用于 GQA：K/V 的头数可以小于 Q 的头数）
    n_kv_head: int = 6
    # 模型隐藏维度（embedding 维度）
    n_embd: int = 768
    # 每层滑动窗口模式：由字符串中每个字符决定该层使用“短窗口/长窗口”
    # 例如 "SSSL" 表示前几层短窗口，最后一层长窗口
    window_pattern: str = "SSSL"


def norm(x):
    # RMSNorm：只根据最后一维做方差归一，不使用均值减法（比 LayerNorm 更轻）
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    # Value Embedding（Value Embeddings, VE）会在部分层引入。
    # 规则是交替出现：每隔一层开/关，且最后一层强制开启。
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    # RoPE（Rotary Positional Embeddings）：
    # 用 (cos, sin) 旋转 Q/K 的特征子空间，使得模型具备相对位置信息。
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        # Attention 基本超参
        self.n_head = config.n_head
        # KV 的头数（GQA：K/V 的头数可以少于 Q 的头数）
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        # 每个头的维度
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        # Q 用 n_head 头投影；K/V 用 n_kv_head 头投影
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        # 输出投影，把多头拼回 n_embd 维度
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        # Value Embeddings 的门控网络输入维度（从当前 token 表示中抽取一小段通道来算 gate）
        self.ve_gate_channels = 32
        # 只有部分层启用 Value Embedding（ve_gate 才会存在）
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        # x: [B, T, C]
        # ve: 可选的 Value Embeddings，来自 GPT.forward；当该层不用 VE 时为 None
        # cos_sin: RoPE 预计算的 (cos, sin)
        # window_size: 该层的滑动窗口配置，window_size[0] 是字符级/token 级窗口大小
        B, T, C = x.size()
        # 先分别投影得到 Q/K/V，然后 reshape 成多头形式：
        # q: [B, T, n_head, head_dim]
        # k,v: [B, T, n_kv_head, head_dim]
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual（ResFormer 风格）：
        # 当该层启用 Value Embeddings 时，把 ve 融入到 v 中，并且门控 gate 是“输入相关”的（每个 KV head 一组 gate）
        if ve is not None:
            # ve: [B, T, kv_dim]，其中 kv_dim = n_kv_head * head_dim
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            # 从 x 的前 ve_gate_channels 通道生成每个 KV head 的 gate
            # sigmoid 后再乘 2：让初始 gate 接近 1（相当于残差初期更“中性”）
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            # 把 ve 以 gate 加权残差到 v 上
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        # 对 Q/K 应用 RoPE，让注意力具备相对位置建模能力
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        # 在计算相似度前做 RMSNorm，稳定训练
        q, k = norm(q), norm(k)

        # PyTorch SDPA without FlashAttention 3
        # GQA：把 K/V 的 head 数扩展到与 Q 相同
        k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
        v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
        
        # 转置到 SDPA 期望的维度：[B, H, T, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Apply mask for sliding window（同时保证因果性）
        window = window_size[0]
        if window > 0 and window < T:
            # 构造布尔 mask：用于遮蔽窗口之外的位置
            # 具体 bool mask 的“True/False 表示允许/禁止”的语义取决于 PyTorch 的 attn_mask 约定
            # 这里沿用原实现，以实现作者定义的滑动窗口效果。
            mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
            mask = mask.triu(diagonal=1 - window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            # window 不生效时退化为标准 causal attention
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            
        # 回到 [B, T, C]，再做输出投影
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # 每一层对应的滑动窗口配置。
        # 这里 window_sizes 的元素是 (window, 0) 的二元组；
        # 注意当前实现只使用 window_size[0]，第二个数字目前占位。
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            # token embedding：把 token id 映射到模型隐藏维度
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            # N 层 Transformer block
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        # 输出头：把每个位置的隐藏状态映射回 vocab_size 的 logits
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # 每层 residual 混合系数：x = a_i * x + b_i * x0
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # Value embeddings
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        # 对启用 VE 的层，给每个 token id 学习一个 ve 向量（维度 kv_dim）
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        # Rotary embeddings
        # RoPE 预计算的长度需要覆盖训练的序列长度；这里乘了 10 以留余量
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # 初始化策略（尽量让不同模块的数值尺度合理）
        # Embedding / unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Transformer blocks（注意：把注意力投影与 MLP 投影分别初始化）
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # Per-layer scalars
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        # Value embeddings
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        # 门控网络的初始化：
        # gate = 2 * sigmoid(ve_gate(...))
        # ve_gate 初始为 0 时，sigmoid(0)=0.5 => gate=1.0
        # 这会让 VE 残差在训练初期接近“中性强度”，有助于稳定。
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)
        for ve in self.value_embeds.values():
            ve.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        # 根据 window_pattern 决定每一层使用短窗口还是长窗口
        # pattern 字符只允许出现在 "SL"：
        # - 'L'：长窗口（等于 sequence_len）
        # - 'S'：短窗口（sequence_len/2）
        # 最后一层强制为长窗口（避免最后层上下文被截断）。
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def estimate_flops(self):
        """估算每个 token 的计算量（forward + backward）。
        这是用于日志里的粗略 MFU 估计，不用于数值精确训练目标。
        """
        nparams = sum(p.numel() for p in self.parameters())
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        nparams_exclude = (self.transformer.wte.weight.numel() + value_embeds_numel +
                          self.resid_lambdas.numel() + self.x0_lambdas.numel())
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        assert len(list(self.parameters())) == (len(matrix_params) + len(embedding_params) +
            len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params))
        # Scale LR ∝ 1/√dmodel (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, reduction='mean'):
        # idx: [B, T]，token id 序列
        # targets: 可选的训练标签（同 shape），用于计算 next-token 的交叉熵
        B, T = idx.size()
        assert T <= self.cos.size(1)
        # 取出与当前序列长度对应的 RoPE 预计算值
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        # 输入 embedding + 归一化
        x = self.transformer.wte(idx)
        x = norm(x)
        # x0 是“初始表示”，后面会在每层以残差标量形式混合回去
        x0 = x
        for i, block in enumerate(self.transformer.h):
            # 每层做线性混合：x <- a_i * x + b_i * x0
            # 其中 a_i=本层 resid_lambdas[i]，b_i=本层 x0_lambdas[i]
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            # 该层是否启用 Value Embeddings
            # 启用则返回 ve 向量；否则为 None
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            # block 内部包含：
            # - Attention：带 VE 门控与滑动窗口
            # - MLP：带激活函数
            x = block(x, ve, cos_sin, self.window_sizes[i])
        # 输出前再做一次归一化，提升稳定性
        x = norm(x)

        # logits softcap：
        # 用 tanh 把过大的 logits 压缩，减少极端值导致的不稳定
        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            # ignore_index=-1：允许某些位置不参与 loss 计算
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=reduction)
            return loss
        # 推理/生成时返回 logits
        return logits

# ---------------------------------------------------------------------------
# 优化器：MuonAdamW（矩阵参数用 Muon，其它用 AdamW）
# 说明：脚本按参数形状把权重分组，然后在每步调用对应的更新规则
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    # AdamW 的 fused 单步更新（把一些标量更新逻辑合并进一个函数）
    # 这里的 p/grad/exp_avg/exp_avg_sq 都是张量；step_t、lr_t 等是“0维标量张量”，需要放到同设备同 dtype。
    step_t = step_t.to(device=p.device, dtype=p.dtype)
    lr_t = lr_t.to(device=p.device, dtype=p.dtype)
    beta1_t = beta1_t.to(device=p.device, dtype=p.dtype)
    beta2_t = beta2_t.to(device=p.device, dtype=p.dtype)
    eps_t = eps_t.to(device=p.device, dtype=p.dtype)
    wd_t = wd_t.to(device=p.device, dtype=p.dtype)
    
    # weight decay：AdamW 的“谨慎衰减”形式（与梯度更新分开）
    p.mul_(1 - lr_t * wd_t)
    # 一阶矩估计：exp_avg = beta1*exp_avg + (1-beta1)*grad
    exp_avg.lerp_(grad, 1 - beta1_t)
    # 二阶矩估计：exp_avg_sq = beta2*exp_avg_sq + (1-beta2)*grad^2
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    # 偏置修正（bias correction）
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # 分母：sqrt(二阶估计/偏置) + eps
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    # 参数更新：p -= step_size * exp_avg / denom
    p.add_(exp_avg / denom, alpha=-step_size)


def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Muon 单步更新（用于 2D 矩阵参数）。
    # 输入采用“堆叠”方式：
    # - stacked_grads: [num_groups, ...]
    # - stacked_params: 与参数形状对齐，用于同时更新同形状的一批矩阵
    # red_dim 指定如何计算方差归一/约减。
    # 同样需要把标量张量移动到同设备同 dtype。
    momentum_t = momentum_t.to(device=stacked_params.device, dtype=stacked_params.dtype)
    lr_t = lr_t.to(device=stacked_params.device, dtype=stacked_params.dtype)
    wd_t = wd_t.to(device=stacked_params.device, dtype=stacked_params.dtype)
    beta2_t = beta2_t.to(device=stacked_params.device, dtype=stacked_params.dtype)

    # Nesterov momentum：
    # 通过 momentum_buffer 与 momentum_t 组合得到“加速/提前的”梯度方向
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization：
    # 把梯度方向的某种“矩阵分解/正交化”过程用极化表达式近似。
    # ns_steps 控制迭代次数；后面会根据矩阵形状选择乘法方向。
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction：
    # 通过二阶统计（v_mean 等）把更新尺度归一，降低方差导致的不稳定。
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    
    # Needs to match second_momentum_buffer.dtype for lerp_
    beta2_cast = beta2_t.to(second_momentum_buffer.dtype)
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2_cast)
    
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + 参数更新：
    # mask = (g * stacked_params) >= 0 表示“更新方向与参数符号一致时才衰减/更新得谨慎一些”
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 用 CPU 上的 0-D tensor 作为“可变标量缓存”：
        # 这样 torch.compile 不会因为标量值变化而频繁重编译图。
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        
        # Compile conditionally
        compiler_kwargs = {"dynamic": False, "fullgraph": True}
        # 这里复用外层的 device_type 变量（在 main 部分会先检测设备）
        # - cuda/cpu：对 fused step 做 torch.compile
        # - mps：不做 compile，直接使用 Python 函数版本
        if device_type in ("cuda", "cpu"):
            self.adamw_step_fused = torch.compile(adamw_step_fused, **compiler_kwargs)
            self.muon_step_fused = torch.compile(muon_step_fused, **compiler_kwargs)
        else:
            self.adamw_step_fused = adamw_step_fused
            self.muon_step_fused = muon_step_fused

    def _step_adamw(self, group):
        # 对 kind='adamw' 的参数执行 AdamW
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            self.adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    def _step_muon(self, group):
        # 对 kind='muon' 的参数执行 Muon
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        self.muon_step_fused(stacked_grads, stacked_params,
                        state["momentum_buffer"], state["second_momentum_buffer"],
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        # 每一步根据 param_group 的 kind 分发到不同更新规则
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture（模型架构相关）
# 该实现用“深度 * 宽度比”来决定模型维度的基数，然后向上取整到 HEAD_DIM 的倍数
ASPECT_RATIO = 64       # model_dim = depth * ASPECT_RATIO（再对齐到 HEAD_DIM）
HEAD_DIM = 128          # 目标注意力头维度（每个 head 的维度）
# sliding window pattern：L=full（长窗口），S=half context（短窗口）
WINDOW_PATTERN = "L"

# Optimization（优化器/学习率相关）
# TOTAL_BATCH_SIZE 表示“每次 optimizer.step 等效处理的 token 总量”
# 由于实现使用梯度累积，所以一次 optimizer.step 可能对应多个 micro_step 的 backward。
TOTAL_BATCH_SIZE = 2**16 # ~65K tokens per optimizer step（等效 token 数）
EMBEDDING_LR = 0.6      # token embeddings（wte）的学习率（AdamW）
UNEMBEDDING_LR = 0.004  # lm_head（输出头）的学习率（AdamW）
MATRIX_LR = 0.04        # matrix 类参数的学习率（Muon）
SCALAR_LR = 0.5         # 每层的标量参数（resid_lambdas/x0_lambdas）的学习率（AdamW）
WEIGHT_DECAY = 0.2      # Muon 的谨慎 weight decay
ADAM_BETAS = (0.8, 0.95) # Adam 的 beta1/beta2
WARMUP_RATIO = 0.0      # 用于 LR warmup 的“时间预算比例”
WARMDOWN_RATIO = 0.5    # 用于 LR warmdown 的“时间预算比例”
FINAL_LR_FRAC = 0.0     # warmdown 结束时的 LR，占初始 LR 的比例

# Model size（模型规模/批大小）
DEPTH = 4               # transformer 层数
DEVICE_BATCH_SIZE = 16  # 每个 device 的 batch 大小（OOM 时需要降低）

# ---------------------------------------------------------------------------
# Setup：tokenizer / model / optimizer / dataloader
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
torch.set_float32_matmul_precision("high")

# Detect device
device_type = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
device = torch.device(device_type)

# Autocast context
if device_type == "cuda":
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
elif device_type == "cpu":
    autocast_ctx = torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
else:
    import contextlib
    # MPS 上不启用 autocast（作者选择用 nullcontext，避免不稳定/不支持）
    autocast_ctx = contextlib.nullcontext()

H100_BF16_PEAK_FLOPS = 989.5e12

tokenizer = Tokenizer.from_directory()
vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size:,}")

def build_model_config(depth):
    base_dim = depth * ASPECT_RATIO
    model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    num_heads = model_dim // HEAD_DIM
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=WINDOW_PATTERN,
    )

config = build_model_config(DEPTH)
print(f"Model config: {asdict(config)}")

with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()

param_counts = model.num_scaling_params()
print("Parameter counts:")
for key, value in param_counts.items():
    print(f"  {key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd
# 梯度累积步数：每个 micro_step 的 token 数是 DEVICE_BATCH_SIZE * MAX_SEQ_LEN
# 累积 grad_accum_steps 次后，等效 token 数达到 TOTAL_BATCH_SIZE

optimizer = model.setup_optimizer(
    unembedding_lr=UNEMBEDDING_LR,
    embedding_lr=EMBEDDING_LR,
    scalar_lr=SCALAR_LR,
    adam_betas=ADAM_BETAS,
    matrix_lr=MATRIX_LR,
    weight_decay=WEIGHT_DECAY,
)

# torch.compile 在 MPS 上不稳定，因此只在 CUDA 上尝试
if device_type == "cuda":
    model = torch.compile(model, dynamic=False)

train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
x, y, epoch = next(train_loader)  # prefetch first batch

print(f"Time budget: {TIME_BUDGET}s")
print(f"Gradient accumulation steps: {grad_accum_steps}")

# Schedules（所有 schedule 都以“训练进度 progress = training_time / TIME_BUDGET”为基准）

def get_lr_multiplier(progress):
    # 根据进度对学习率做分段调度（warmup -> 常数 -> cool down）
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

def get_muon_momentum(step):
    # Muon 的 momentum 随 step 从 0.85 慢慢上升到 0.95
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def get_weight_decay(progress):
    # 权重衰减随训练进度衰减：越到后面越小（减轻强正则带来的抑制）
    return WEIGHT_DECAY * (1 - progress)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
smooth_train_loss = 0
total_training_time = 0
step = 0

def sync_device(device_type):
    if device_type == "cuda":
        # 确保 CUDA kernel 全部完成后再计时（避免异步导致 dt 失真）
        torch.cuda.synchronize()
    elif device_type == "mps":
        # 同理：MPS 同步
        torch.mps.synchronize()

while True:
    sync_device(device_type)
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        # 梯度累积：
        # - 每次 micro_step 都会 forward + backward
        # - 但 loss 会除以 grad_accum_steps，保证最终梯度规模接近等效大 batch
        # - x/y 在每个 micro_step 后更新为下一 batch（使用 train_loader 的迭代）
        with autocast_ctx:
            loss = model(x, y)
        # 保存未归一化前的 loss（用于日志）；后面 backward 用的是除以 grad_accum_steps 的 loss
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        loss.backward()
        x, y, epoch = next(train_loader)

    # Progress and schedules
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(progress)
    # 把学习率/动量/weight decay 按当前进度写回到优化器各 param_group
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    optimizer.step()
    # 清空梯度，为下一次梯度累积做准备
    model.zero_grad(set_to_none=True)

    train_loss_f = train_loss.item()

    # Fast fail: abort if loss is exploding
    if train_loss_f > 100:
        print("FAIL")
        exit(1)

    sync_device(device_type)
    t1 = time.time()
    dt = t1 - t0

    if step > 10:
        # 跳过前一段时间的统计：早期可能包含 torch.compile / 图编译等额外开销
        # 这样总训练时间更接近“稳定训练阶段”的耗时。
        total_training_time += dt

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
    pct_done = 100 * progress
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / H100_BF16_PEAK_FLOPS
    # remaining 用于展示距离 TIME_BUDGET 还差多少秒（按当前速度估算）
    remaining = max(0, TIME_BUDGET - total_training_time)

    print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ", end="", flush=True)

    # GC management (Python's GC causes ~500ms stalls)
    if step == 0:
        # 在训练开始时强制触发一次 GC，并禁用后续频繁行为，减少卡顿
        gc.collect()
        gc.freeze()
        gc.disable()
    elif (step + 1) % 5000 == 0:
        # 每隔较长 step 再触发一次 GC（避免内存泄露越来越严重）
        gc.collect()

    step += 1

    # Time's up — but only stop after warmup steps so we don't count compilation
    if step > 10 and total_training_time >= TIME_BUDGET:
        # 到达时间预算就结束训练循环
        break

print()  # newline after \r training log

total_tokens = step * TOTAL_BATCH_SIZE

# Final eval
model.eval()
with autocast_ctx:
    # evaluate_bpb 会在固定验证切片上计算 Bits per byte（val_bpb）
    val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)

# Final summary
t_end = time.time()
startup_time = t_start_training - t_start
steady_state_mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / total_training_time / H100_BF16_PEAK_FLOPS if total_training_time > 0 else 0
if device_type == "cuda":
    # 只在 CUDA 上统计峰值显存占用（MPS 情况下此字段无意义）
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
else:
    peak_vram_mb = 0.0

print("---")
print(f"val_bpb:          {val_bpb:.6f}")  # Bits per byte (BPB)，模型对验证数据的“压缩程度/信息密度”，单位是“每个字节需要多少 bit 才能表示”。
print(f"training_seconds: {total_training_time:.1f}") # 训练循环耗时
print(f"total_seconds:    {t_end - t_start:.1f}") # 从脚本启动到结束的总耗时
print(f"peak_vram_mb:     {peak_vram_mb:.1f}") # 峰值显存占用，单位是 MB；只有 device_type == "cuda" 才会统计，当前是 macOS + MPS 跑的，所以走不到 CUDA 分支，就打印 0.0
print(f"mfu_percent:      {steady_state_mfu:.2f}") # 稳定阶段的 MFU，即每个 GPU 每秒处理的浮点数/理论峰值浮点数，单位是百分比
print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
print(f"num_steps:        {step}")
print(f"num_params_M:     {num_params / 1e6:.1f}") # 可缩放/参与训练的参数总量（百万个数量级）。这里用的是 model.num_scaling_params() 统计出来的总参数量。
print(f"depth:            {DEPTH}") # Transformer 层数
