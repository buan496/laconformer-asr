import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageAwareFrontend(nn.Module):
    """
    CNN + BiLSTM + Attention语言感知前端。
    该模块用于判断输入语音所属语言，并生成注入Conformer编码器的语言嵌入。
    """

    def __init__(self, n_mels: int = 80, n_langs: int = 2, embed_dim: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.bilstm = nn.LSTM(
            input_size=64 * 20,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.attn = nn.Linear(256, 1)
        self.lang_classifier = nn.Linear(256, n_langs)
        self.lang_embed = nn.Embedding(n_langs, embed_dim)

    def forward(self, x: torch.Tensor):
        batch_size, time_steps, _ = x.shape
        h = x.unsqueeze(1)
        h = self.cnn(h)

        # 保留原始时间分辨率，仅压缩频率维，便于后续BiLSTM继续建模帧级时序结构。
        h = F.adaptive_avg_pool2d(h, (time_steps, 20))
        h = h.permute(0, 2, 1, 3).contiguous().view(batch_size, time_steps, -1)
        h, _ = self.bilstm(h)

        # 注意力池化将帧级隐状态汇聚为整句表示，同时服务于语言分类和条件注入。
        alpha = torch.softmax(self.attn(h), dim=1)
        context = (alpha * h).sum(dim=1)
        lang_logits = self.lang_classifier(context)
        lang_id = lang_logits.argmax(dim=-1)
        lang_emb = self.lang_embed(lang_id)
        return lang_logits, lang_id, lang_emb


class FeedForward(nn.Module):
    """Macaron风格前馈模块，残差分支采用0.5缩放。"""

    def __init__(self, d_model: int = 256, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return x + 0.5 * self.net(x)


class MultiHeadSelfAttention(nn.Module):
    """用于长距离时序依赖建模的多头自注意力子层。"""

    def __init__(self, d_model: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask=None):
        h = self.norm(x)
        h, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask)
        return x + self.dropout(h)


class ConvolutionModule(nn.Module):
    """用于提取局部声学模式的Conformer卷积模块。"""

    def __init__(self, d_model: int = 256, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Linear(d_model, d_model * 2)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        h = self.norm(x)
        h = self.pointwise_in(h)
        h, gate = h.chunk(2, dim=-1)
        # GLU门控控制哪些通道特征进入后续深度卷积。
        h = h * torch.sigmoid(gate)
        h = self.depthwise(h.transpose(1, 2))
        h = F.silu(self.batch_norm(h)).transpose(1, 2)
        h = self.pointwise_out(h)
        return x + self.dropout(h)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        kernel_size: int = 31,
        ff_expansion: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ff1 = FeedForward(d_model, ff_expansion, dropout)
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForward(d_model, ff_expansion, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask=None):
        x = self.ff1(x)
        x = self.mhsa(x, key_padding_mask)
        x = self.conv(x)
        x = self.ff2(x)
        return self.norm(x)


class ConformerASR(nn.Module):
    """LAConformer-ASR：带语言感知条件控制的共享Conformer编码器。"""

    def __init__(
        self,
        vocab_sizes: dict,
        n_conformer: int = 12,
        d_model: int = 256,
        num_heads: int = 4,
        kernel_size: int = 31,
        dropout: float = 0.1,
        inject_layer: int = 6,
        use_laf: bool = True,
        use_lang_injection: bool = True,
    ):
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.n_conformer = n_conformer
        self.d_model = d_model
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.dropout_rate = dropout
        self.inject_layer = inject_layer
        self.use_laf = use_laf
        self.use_lang_injection = use_lang_injection
        self.lang_map = {0: "zh", 1: "en"}
        if not 0 <= inject_layer < n_conformer:
            raise ValueError(f"inject_layer must be in [0, {n_conformer - 1}], got {inject_layer}")

        # 输入投影层将80维对数梅尔帧映射到模型隐藏空间。
        self.input_proj = nn.Linear(80, d_model)
        self.laf = LanguageAwareFrontend(n_mels=80, n_langs=2, embed_dim=d_model) if use_laf else None
        self.lang_inject = nn.Linear(d_model, d_model) if use_lang_injection else None
        self.conformer = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    kernel_size=kernel_size,
                    ff_expansion=4,
                    dropout=dropout,
                )
                for _ in range(n_conformer)
            ]
        )
        self.ctc_zh = nn.Linear(d_model, vocab_sizes["zh"])
        self.ctc_en = nn.Linear(d_model, vocab_sizes["en"])

    def _build_padding_mask(self, lengths: torch.Tensor, max_len: int):
        """构造MultiheadAttention使用的padding mask，其中True表示补齐位置。"""

        steps = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return steps >= lengths.unsqueeze(1)

    def _project_logits(self, hidden: torch.Tensor, lang_id: int):
        """根据语言编号将单个样本路由到对应语言的CTC输出头。"""

        if lang_id == 0:
            return self.ctc_zh(hidden)
        return self.ctc_en(hidden)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None, lang_ids: torch.Tensor | None = None):
        if self.use_laf:
            lang_logits, pred_lang_id, lang_emb = self.laf(x)

            # 训练阶段使用真实语言标签稳定路由；推理阶段使用LAF预测出的语言。
            selected_lang_ids = lang_ids if lang_ids is not None else pred_lang_id
            if lang_ids is not None:
                lang_emb = self.laf.lang_embed(lang_ids)
        else:
            batch_size = x.shape[0]
            lang_logits = x.new_zeros((batch_size, len(self.lang_map)))
            pred_lang_id = torch.zeros(batch_size, dtype=torch.long, device=x.device)
            selected_lang_ids = lang_ids if lang_ids is not None else pred_lang_id
            lang_emb = None

        hidden = self.input_proj(x)
        mask = None
        if lengths is not None:
            mask = self._build_padding_mask(lengths, hidden.shape[1])

        for index, block in enumerate(self.conformer):
            if self.use_laf and self.use_lang_injection and index == self.inject_layer:
                # 将句级语言嵌入广播到所有时间帧，使后续编码层获得语言条件信息。
                hidden = hidden + self.lang_inject(lang_emb).unsqueeze(1)
            hidden = block(hidden, mask)

        # 不同语言CTC头的词表大小不同，补齐到最大维度后可维持混合语言batch张量。
        max_vocab = max(self.vocab_sizes.values())
        logits_per_sample = []
        for batch_index in range(hidden.shape[0]):
            sample_logits = self._project_logits(hidden[batch_index], int(selected_lang_ids[batch_index].item()))
            if sample_logits.shape[-1] < max_vocab:
                pad_width = max_vocab - sample_logits.shape[-1]
                # 使用当前精度可表示的最小值屏蔽补齐类别，避免AMP下float16溢出。
                pad_value = float(torch.finfo(sample_logits.dtype).min)
                sample_logits = F.pad(sample_logits, (0, pad_width), value=pad_value)
            logits_per_sample.append(sample_logits)
        logits = torch.stack(logits_per_sample, dim=0)
        return logits, lang_logits, pred_lang_id

    def get_config(self):
        return {
            "vocab_sizes": self.vocab_sizes,
            "n_conformer": self.n_conformer,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout_rate,
            "inject_layer": self.inject_layer,
            "use_laf": self.use_laf,
            "use_lang_injection": self.use_lang_injection,
        }
