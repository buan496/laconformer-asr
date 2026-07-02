import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import ID2LANG, Tokenizer
from .metrics import evaluate_results
from .model import ConformerASR


class CTCTrainer:
    """LAConformer-ASR的训练与验证控制器。"""

    def __init__(
        self,
        model: ConformerASR,
        tokenizer: Tokenizer,
        device: str = "cuda",
        lr: float = 1e-3,
        warmup_steps: int = 1000,
        lang_loss_weight: float = 0.1,
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.use_amp = device.startswith("cuda") and torch.cuda.is_available()
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
        self.lang_loss = nn.CrossEntropyLoss()
        self.lang_loss_weight = lang_loss_weight
        self.base_lr = lr
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.warmup_steps = warmup_steps
        self.step = 0
        self.history = []

    def _lr_schedule(self):
        """学习率调度：先线性预热，再按平方根反比衰减。"""

        if self.step < self.warmup_steps:
            lr = self.base_lr * (self.step + 1) / self.warmup_steps
        else:
            lr = self.base_lr * (self.warmup_steps / (self.step + 1)) ** 0.5
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _decode_target(self, ids: list[int], lang: str) -> str:
        """解码真实标签序列，真实标签不执行CTC重复合并。"""

        return self.tokenizer.decode(ids, lang, collapse_repeats=False)

    def train_epoch(self, loader: DataLoader) -> dict:
        """执行一轮监督训练并返回损失统计。"""

        self.model.train()
        total_loss = 0.0
        total_batches = 0
        for mels, mel_lens, tokens, tok_lens, lang_ids in loader:
            mels = mels.to(self.device)
            tokens = tokens.to(self.device)
            lang_ids = lang_ids.to(self.device)
            mel_lens = mel_lens.to(self.device)
            tok_lens = tok_lens.to(self.device)

            self._lr_schedule()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits, lang_logits, _ = self.model(mels, mel_lens, lang_ids)
                log_probs = logits.log_softmax(-1).transpose(0, 1)
                ctc_loss = self.ctc_loss(log_probs, tokens, mel_lens, tok_lens)
                lid_loss = self.lang_loss(lang_logits, lang_ids)

                # 语言分类损失作为辅助目标，CTC损失仍是主要优化目标。
                loss = ctc_loss + self.lang_loss_weight * lid_loss
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.step += 1
            total_loss += loss.item()
            total_batches += 1
        return {
            "loss": total_loss / max(total_batches, 1),
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict:
        """对验证集进行贪心解码，并计算分语言评价指标。"""

        self.model.eval()
        results = []
        lang_correct = 0
        lang_total = 0
        for mels, mel_lens, tokens, tok_lens, lang_ids in loader:
            mels = mels.to(self.device)
            mel_lens = mel_lens.to(self.device)
            lang_ids = lang_ids.to(self.device)
            logits, _, pred_lang_ids = self.model(mels, mel_lens, lang_ids)
            lang_correct += int((pred_lang_ids.cpu() == lang_ids.cpu()).sum().item())
            lang_total += int(lang_ids.numel())
            for index in range(mels.shape[0]):
                lang = ID2LANG[int(lang_ids[index].item())]
                pred_ids = logits[index].argmax(dim=-1)[: int(mel_lens[index].item())].cpu().tolist()
                ref_ids = tokens[index][: int(tok_lens[index].item())].tolist()
                results.append(
                    {
                        "reference": self._decode_target(ref_ids, lang),
                        "hypothesis": self.tokenizer.decode(pred_ids, lang, collapse_repeats=True),
                        "language": lang,
                    }
                )
        report = evaluate_results(results)
        report["language_accuracy"] = round(100.0 * lang_correct / max(lang_total, 1), 2)
        return report

    def save_checkpoint(self, path: str, epoch: int, metrics: dict):
        """保存模型、优化器、模型配置和训练摘要。"""

        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "step": self.step,
                "metrics": metrics,
                "model_config": self.model.get_config(),
                "history": self.history,
            },
            path,
        )
        summary_path = os.path.join(os.path.dirname(path), "train_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"epoch": epoch, "metrics": metrics, "history": self.history}, f, ensure_ascii=False, indent=2)

    def load_checkpoint(self, path: str) -> int:
        """恢复检查点，并返回检查点中记录的训练轮次。"""

        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.step = checkpoint.get("step", 0)
        self.history = checkpoint.get("history", [])
        return checkpoint.get("epoch", 0)
