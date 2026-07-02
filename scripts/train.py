import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_recognition.dataset import ASRDataset, Tokenizer, collate_fn
from speech_recognition.model import ConformerASR
from speech_recognition.training import CTCTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train ConformerASR")
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_conformer", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--inject_layer", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--lang_loss_weight", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--disable_laf", action="store_true")
    parser.add_argument("--disable_lang_injection", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_or_load_tokenizer(tokenizer_path: str, train_manifest: str) -> Tokenizer:
    """恢复训练时复用已有词表；首次训练时从manifest构建词表。"""

    tokenizer_file = Path(tokenizer_path)
    if tokenizer_file.exists():
        return Tokenizer.load(str(tokenizer_file))
    tokenizer = Tokenizer()
    tokenizer.build_from_manifest(train_manifest)
    tokenizer.save(str(tokenizer_file))
    return tokenizer


def compute_average_error(report: dict) -> float:
    """对可用语言指标取平均值，用于选择最佳检查点。"""

    metrics = []
    if report.get("zh", {}).get("count", 0) > 0:
        metrics.append(report["zh"]["CER"])
    if report.get("en", {}).get("count", 0) > 0:
        metrics.append(report["en"]["WER"])
    return sum(metrics) / len(metrics) if metrics else float("inf")


def keep_balanced_samples(dataset: ASRDataset, per_language: int):
    """为冒烟测试保留中英文数量均衡的小规模样本。"""

    counts = {"zh": 0, "en": 0}
    balanced = []
    for sample in dataset.samples:
        lang = sample[2]
        if counts.get(lang, 0) >= per_language:
            continue
        balanced.append(sample)
        counts[lang] = counts.get(lang, 0) + 1
        if all(count >= per_language for count in counts.values()):
            break
    dataset.samples = balanced


def main():
    args = parse_args()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    # 冒烟测试优先验证流程正确性，不追求最终识别精度。
    if args.smoke_test:
        args.n_conformer = 4
        args.d_model = 64
        args.inject_layer = 2
        args.batch_size = 4
        args.epochs = 2

    if args.disable_laf:
        args.disable_lang_injection = True
        args.lang_loss_weight = 0.0

    device = resolve_device(args.device)

    # 数据集构建阶段已完成时长过滤，DataLoader只负责打乱、补齐和批量读取。
    tokenizer = build_or_load_tokenizer(args.tokenizer, args.train_manifest)
    train_dataset = ASRDataset(args.train_manifest, tokenizer, augment=not args.no_augment)
    val_dataset = ASRDataset(args.val_manifest, tokenizer, augment=False)

    if args.smoke_test:
        keep_balanced_samples(train_dataset, per_language=100)
        keep_balanced_samples(val_dataset, per_language=100)

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.startswith("cuda"),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        **loader_kwargs,
    )

    vocab_sizes = {"zh": tokenizer.vocab_size("zh"), "en": tokenizer.vocab_size("en")}
    model = ConformerASR(
        vocab_sizes=vocab_sizes,
        n_conformer=args.n_conformer,
        d_model=args.d_model,
        inject_layer=args.inject_layer,
        use_laf=not args.disable_laf,
        use_lang_injection=not args.disable_lang_injection,
    )
    trainer = CTCTrainer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        lang_loss_weight=args.lang_loss_weight,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    resume_path = Path(args.resume) if args.resume else None
    if resume_path is None and args.auto_resume:
        latest_path = checkpoint_dir / "latest_model.pt"
        if latest_path.exists():
            resume_path = latest_path
    if resume_path:
        start_epoch = trainer.load_checkpoint(str(resume_path))

    # 从历史记录恢复最佳指标，避免断点续训时用较差轮次覆盖最佳模型。
    best_score = float("inf")
    best_loss = float("inf")
    for item in trainer.history:
        score = item.get("avg_error", float("inf"))
        loss = item.get("train_loss", float("inf"))
        if score < best_score or (score == best_score and loss < best_loss):
            best_score = score
            best_loss = loss
    print(f"device: {device}", flush=True)
    print(f"train samples: {len(train_dataset)} | val samples: {len(val_dataset)}", flush=True)
    print(
        f"model: n_conformer={args.n_conformer}, d_model={args.d_model}, "
        f"inject_layer={args.inject_layer}, use_laf={not args.disable_laf}, "
        f"use_lang_injection={not args.disable_lang_injection}",
        flush=True,
    )
    print(
        f"train: lr={args.lr}, warmup_steps={args.warmup_steps}, "
        f"lang_loss_weight={args.lang_loss_weight}, augment={not args.no_augment}",
        flush=True,
    )
    header = f"{'Epoch':>5} {'TrainLoss':>12} {'AvgErr':>10} {'ZhCER':>10} {'EnWER':>10} {'LangAcc':>10}"
    print(header)
    print("-" * len(header), flush=True)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_stats = trainer.train_epoch(train_loader)
        val_report = trainer.validate(val_loader)
        avg_error = compute_average_error(val_report)
        record = {
            "epoch": epoch,
            "train_loss": round(train_stats["loss"], 4),
            "validation": val_report,
            "avg_error": round(avg_error, 2),
        }
        trainer.history.append(record)

        if args.save_every > 0 and epoch % args.save_every == 0:
            epoch_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
            trainer.save_checkpoint(str(epoch_path), epoch, record)

        # latest_model.pt用于中断恢复，best_model.pt按验证错误率选择用于部署和论文评估。
        trainer.save_checkpoint(str(checkpoint_dir / "latest_model.pt"), epoch, record)
        is_better = avg_error < best_score or (avg_error == best_score and train_stats["loss"] < best_loss)
        if is_better:
            best_score = avg_error
            best_loss = train_stats["loss"]
            trainer.save_checkpoint(str(checkpoint_dir / "best_model.pt"), epoch, record)

        zh_cer = val_report.get("zh", {}).get("CER", 0.0)
        en_wer = val_report.get("en", {}).get("WER", 0.0)
        lang_acc = val_report.get("language_accuracy", 0.0)
        print(
            f"{epoch:>5} {train_stats['loss']:>12.4f} {avg_error:>10.2f} "
            f"{zh_cer:>10.2f} {en_wer:>10.2f} {lang_acc:>10.2f}",
            flush=True,
        )

    with open(checkpoint_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.history, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
