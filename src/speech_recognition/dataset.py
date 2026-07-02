import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .features import LogMelExtractor, MelConfig, SpecAugment, get_audio_duration, load_audio

LANG2ID = {"zh": 0, "en": 1}
ID2LANG = {0: "zh", 1: "en"}


class Tokenizer:
    """面向CTC训练的分语言字符级分词器。

    中文和英文分别维护词表，使每个CTC输出头只在对应语言的符号空间内竞争。
    """

    BLANK = 0
    UNK = 1

    def __init__(self):
        self.vocab = {
            "zh": {"<blank>": 0, "<unk>": 1},
            "en": {"<blank>": 0, "<unk>": 1},
        }
        self.inv_vocab = {
            "zh": {0: "<blank>", 1: "<unk>"},
            "en": {0: "<blank>", 1: "<unk>"},
        }

    def _normalize(self, text: str, lang: str) -> str:
        """按照不同语言的解码粒度对文本进行规范化。"""

        if lang == "en":
            return text.lower()
        return text.replace(" ", "")

    def build_from_manifest(self, manifest_path: str):
        """从统一manifest文件中构建中文和英文词表。"""

        chars = {"zh": set(), "en": set()}
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) != 3:
                    continue
                _, text, lang = parts
                if lang not in chars:
                    continue
                chars[lang].update(self._normalize(text, lang))
        for lang, charset in chars.items():
            for char in sorted(charset):
                if char not in self.vocab[lang]:
                    idx = len(self.vocab[lang])
                    self.vocab[lang][char] = idx
                    self.inv_vocab[lang][idx] = char

    def encode(self, text: str, lang: str):
        text = self._normalize(text, lang)
        return [self.vocab[lang].get(char, self.UNK) for char in text]

    def decode(self, ids, lang: str, collapse_repeats: bool = True):
        """将 token id 解码为文本；CTC输出可选择合并相邻重复字符。"""

        chars = []
        prev = None
        for idx in ids:
            idx = int(idx)
            if idx == self.BLANK:
                prev = None if collapse_repeats else prev
                continue
            char = self.inv_vocab[lang].get(idx, "")
            if collapse_repeats:
                if char != prev:
                    chars.append(char)
                prev = char
            else:
                chars.append(char)
        return "".join(chars)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        tokenizer = cls()
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        tokenizer.vocab = payload["vocab"]
        tokenizer.inv_vocab = {
            lang: {int(idx): char for char, idx in vocab.items()}
            for lang, vocab in tokenizer.vocab.items()
        }
        return tokenizer

    def vocab_size(self, lang: str) -> int:
        return len(self.vocab[lang])


class ASRDataset(Dataset):
    """
    Manifest format:
        audio_path|transcript|lang
    lang: zh / en
    """

    def __init__(self, manifest_path: str, tokenizer: Tokenizer, augment: bool = False, max_duration_sec: float = 20.0):
        self.samples = []
        self.tokenizer = tokenizer
        self.extractor = LogMelExtractor(MelConfig())
        self.augment = SpecAugment() if augment else None

        # 数据集初始化阶段统一过滤无效路径、不支持语言和过长语音，
        # 避免训练时 batch 长度异常导致显存波动。
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) != 3:
                    continue
                path, text, lang = parts
                if lang not in LANG2ID:
                    continue
                try:
                    duration = get_audio_duration(path)
                except Exception:
                    continue
                if duration <= 0.0 or duration > max_duration_sec:
                    continue
                self.samples.append((path, text, lang))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, text, lang = self.samples[idx]
        waveform = load_audio(path)
        mel = self.extractor(waveform).squeeze(0)
        if self.augment is not None:
            mel = self.augment(mel.unsqueeze(0)).squeeze(0)
        tokens = torch.tensor(self.tokenizer.encode(text, lang), dtype=torch.long)
        return mel, tokens, LANG2ID[lang]


def collate_fn(batch):
    """对一个batch中的变长声学特征和CTC标签序列进行补齐。"""

    mels, tokens, lang_ids = zip(*batch)
    mel_lens = torch.tensor([mel.shape[0] for mel in mels], dtype=torch.long)
    tok_lens = torch.tensor([tok.shape[0] for tok in tokens], dtype=torch.long)
    mels_pad = pad_sequence(mels, batch_first=True)
    toks_pad = pad_sequence(tokens, batch_first=True)
    return mels_pad, mel_lens, toks_pad, tok_lens, torch.tensor(lang_ids, dtype=torch.long)
