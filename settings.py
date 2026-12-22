"""所有实验开关都在这里。命令行、测试与运行记录共用同一套默认值。"""
import argparse
import math
from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True)
class Settings:
    seed: int = 6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 300
    save: bool = True

    # 第几轮启用对比、如何给对比损失加权
    start: str = "delay"
    delay: int = 50
    warmup: int = 50
    weight: float = 0.1
    temperature: float = 0.2
    mode: str = "e2e"
    anchor: str = "mu"

    # 真实近邻数量与生成正样本数量分别配置
    positive: str = "fused"
    topk: int = 5
    positives: int = 1
    positive_scale: float = 1.0

    # 锚点对各负簇的处理
    clusters: str = "hard"
    low_threshold: float = 0.1
    anchor_confidence: float = 0.9

    # 每个负簇的采样及其后处理
    negatives: int = 4
    scale: str = "linear"
    alpha: float = 0.5
    alpha_min: float = 0.1
    alpha_max: float = 1.0
    weighting: str = "none"
    distance_temp: float = 1.0
    filtering: str = "none"
    sample_confidence: float = 0.9
    reduction: str = "mean"

    def validate(self, n_objects=2000):
        if self.positive == "consensus" and self.mode != "e2e":
            raise ValueError("consensus 仅与 e2e 配套使用")
        for name, choices in OPTIONS.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} 必须取 {choices} 之一")
        for name, value in vars(self).items():
            if isinstance(value, float) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} 必须是非负有限数")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed 超出 K-means 支持范围")
        if min(self.epochs, self.warmup, self.positives, self.negatives) < 1 or self.delay < 0:
            raise ValueError("轮数、预热长度、采样数必须为正，delay 可以为零")
        if not 1 <= self.topk < n_objects:
            raise ValueError("topk 必须在 1 到对象总数减 1 之间")
        if min(self.temperature, self.distance_temp) <= 0 or self.alpha_min > self.alpha_max:
            raise ValueError("温度须大于 0，alpha_min 不得大于 alpha_max")
        for x in (self.low_threshold, self.anchor_confidence, self.sample_confidence):
            if not 0 <= x <= 1:
                raise ValueError("概率阈值必须在 [0,1] 内")
        if self.start == "delay" and self.weight > 0 and self.epochs <= self.delay:
            raise ValueError("本次不会进入对比阶段。短测请用 --start now，纯基线用 --start off")

    def schedule(self, epoch):
        """返回本轮对比损失系数和采样范围进度。epoch 从 1 开始。"""
        skip = self.delay if self.start == "delay" else 0
        if self.start == "off" or epoch <= skip:
            return 0.0, 0.0
        progress = (epoch - skip - 1) / max(1, self.epochs - skip - 1)
        ramp = min(1.0, epoch / self.warmup) if self.start == "ramp" else 1.0
        return self.weight * ramp, progress


OPTIONS = {
    "device": ("cpu", "cuda"),
    "anchor": ("mu", "z"),
    "positive": ("view", "fused", "component", "posterior", "mixed", "consensus"),
    "clusters": ("hard", "low", "confident", "soft"),
    "scale": ("fixed", "linear", "adaptive"),
    "weighting": ("none", "distance", "posterior"),
    "filtering": ("none", "match", "confident"),
    "reduction": ("mean", "sum"),
    "mode": ("detach", "e2e"),
    "start": ("off", "now", "delay", "ramp"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="UCI 六视图 VaDE 对比实验")
    for field in fields(Settings):
        option = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(option, type=field.type, default=field.default,
                                choices=OPTIONS.get(field.name), help="默认 %(default)s")
    cfg = Settings(**vars(parser.parse_args()))
    try:
        cfg.validate()
    except ValueError as exc:
        parser.error(str(exc))
    return cfg
