from dataclasses import dataclass

import torch
import torchaudio
import torchaudio.transforms as T


@dataclass
class MelConfig:
    """训练和推理阶段共用的对数梅尔特征参数。"""

    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    f_min: float = 80.0
    f_max: float = 7600.0


class LogMelExtractor(torch.nn.Module):
    """将原始波形转换为归一化的80维对数梅尔特征。"""

    def __init__(self, config: MelConfig = MelConfig()):
        super().__init__()
        self.config = config
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            n_mels=config.n_mels,
            f_min=config.f_min,
            f_max=config.f_max,
            power=2.0,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform 支持单条语音 (T,) 或批量语音 (B, T) 两种输入形式。
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel_transform(waveform)  # (B, n_mels, T)
        log_mel = torch.log(mel + 1e-9)

        # 对每条语音独立做均值方差归一化，降低录音音量差异对声学模式的影响。
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True, unbiased=False) + 1e-9
        log_mel = (log_mel - mean) / std
        return log_mel.transpose(1, 2)  # (B, T, n_mels)


class SpecAugment(torch.nn.Module):
    """面向对数梅尔特征的时频掩码数据增强。"""

    def __init__(self, time_mask_param: int = 100, freq_mask_param: int = 27, num_masks: int = 2):
        super().__init__()
        self.time_masking = T.TimeMasking(time_mask_param=time_mask_param)
        self.freq_masking = T.FrequencyMasking(freq_mask_param=freq_mask_param)
        self.num_masks = num_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_mels)
        # torchaudio 的掩码算子要求频率维在时间维之前。
        x = x.transpose(1, 2)
        for _ in range(self.num_masks):
            x = self.freq_masking(x)
            x = self.time_masking(x)
        return x.transpose(1, 2)


def load_audio(path: str, target_sr: int = 16000) -> torch.Tensor:
    """读取音频，转换为单声道，并重采样到模型使用的采样率。"""

    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = T.Resample(sr, target_sr)(waveform)
    return waveform.squeeze(0)


def get_audio_duration(path: str) -> float:
    """在不完整加载波形的情况下返回音频时长。"""

    info = torchaudio.info(path)
    if info.sample_rate == 0:
        return 0.0
    return info.num_frames / info.sample_rate
