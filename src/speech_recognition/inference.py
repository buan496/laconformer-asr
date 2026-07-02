import torch

from .dataset import ID2LANG, Tokenizer
from .features import LogMelExtractor, MelConfig, get_audio_duration, load_audio
from .model import ConformerASR

LANG_NAMES = {"zh": "中文", "en": "English"}


class SpeechRecognizer:
    """命令行预测和Flask服务共用的高层推理封装。"""

    def __init__(self, checkpoint_path: str, tokenizer_path: str, vocab_sizes: dict | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.load(tokenizer_path)
        self.extractor = LogMelExtractor(MelConfig()).to(self.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model_config = checkpoint.get("model_config", {})

        # 优先使用检查点中的模型配置，保证部署结构与训练结构一致。
        if vocab_sizes is None:
            vocab_sizes = {
                "zh": self.tokenizer.vocab_size("zh"),
                "en": self.tokenizer.vocab_size("en"),
            }
        model_config["vocab_sizes"] = vocab_sizes
        self.model = ConformerASR(**model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> dict:
        """执行特征提取、语言判断、CTC解码，并封装前端需要的返回结果。"""

        waveform = load_audio(audio_path).to(self.device)
        duration = get_audio_duration(audio_path)
        mel = self.extractor(waveform.unsqueeze(0))
        lengths = torch.tensor([mel.shape[1]], device=self.device)
        logits, lang_logits, pred_lang_id = self.model(mel, lengths)
        language = ID2LANG[int(pred_lang_id[0].item())]
        pred_ids = logits[0].argmax(dim=-1).cpu().tolist()
        text = self.tokenizer.decode(pred_ids, language, collapse_repeats=True)
        confidence = torch.softmax(lang_logits[0], dim=-1).max().item()
        return {
            "text": text,
            "language": language,
            "language_name": LANG_NAMES[language],
            "confidence": round(confidence, 4),
            "duration": round(duration, 2),
        }
