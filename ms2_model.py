"""MS2용 독립 RGB/IR DINOv2 + patch-only SALAD."""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.dinov2 import DINOv2
from models.aggregators.salad import SALAD, get_matching_probs


class MS2SALAD(nn.Module):
    def __init__(self, num_trainable_blocks=4, cluster_mass=1.0):
        super().__init__()

        if not 1 <= num_trainable_blocks <= 12:
            raise ValueError(
                "ViT-B의 num_trainable_blocks는 1~12로 지정하세요."
            )

        # RGB 전용 backbone을 생성합니다.
        self.rgb_backbone = DINOv2(
            model_name="dinov2_vitb14",
            num_trainable_blocks=num_trainable_blocks,
            norm_layer=True,
            return_token=True,
        )

        # 같은 초기 가중치로 시작하지만,
        # 파라미터를 공유하지 않는 별도 IR backbone을 만듭니다.
        self.ir_backbone = deepcopy(self.rgb_backbone)

        # 두 modality의 patch를 연결한 뒤 사용할 공통 aggregator입니다.
        self.aggregator = SALAD(
            num_channels=768,
            num_clusters=64,
            cluster_dim=128,
            token_dim=256,
        )

        # RGB와 IR backbone 각각의 학습 범위를 설정합니다.
        for backbone in (self.rgb_backbone, self.ir_backbone):

            # 우선 전체 backbone을 동결합니다.
            for parameter in backbone.parameters():
                parameter.requires_grad = False

            # 각 backbone의 뒤쪽 Transformer block만 학습합니다.
            for block in backbone.model.blocks[-num_trainable_blocks:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

            # 각 backbone의 최종 normalization도 학습합니다.
            for parameter in backbone.model.norm.parameters():
                parameter.requires_grad = True

        # CLS projection은 사용하지 않습니다.
        self.aggregator.token_features.requires_grad_(False)

        self.output_dim = 64 * 128
        self.last_ir_mass = None
        self.cluster_mass = cluster_mass

    def forward(self, images, return_ir = False):
        """
        images:
            RGB-only / DB: [B, 3, H, W]
            RGB+Thermal:   [B, 6, H, W]

        return:
            [B, 8192]
        """
        if images.ndim != 4 or images.shape[1] not in (3, 6):
            raise ValueError(
                f"Expected [B,3,H,W] or [B,6,H,W], "
                f"got {tuple(images.shape)}"
            )

        _, channels, height, width = images.shape

        if height % 14 or width % 14:
            raise ValueError(
                "이미지 높이와 너비는 14의 배수여야 합니다."
            )

        use_ir = channels == 6
        if return_ir and not use_ir:
            raise ValueError("IR 보조 descriptor에는 RGB+IR pair가 필요합니다.")
        self.last_ir_mass = None

        # RGB query와 RGB database는 RGB backbone으로 처리합니다.
        rgb_maps, _ = self.rgb_backbone(images[:, :3])

        # CLS 출력은 버리고 patch feature만 사용합니다.
        rgb_tokens = rgb_maps.flatten(2)  # [B, 768, N_rgb]
        rgb_patch_count = rgb_tokens.shape[-1]

        if use_ir:
            # IR은 독립적인 IR backbone으로 처리합니다.
            ir_maps, _ = self.ir_backbone(images[:, 3:6])
            ir_tokens = ir_maps.flatten(2)  # [B, 768, N_ir]

            # 특징 차원이 아니라 patch 개수 방향으로 연결합니다.
            tokens = torch.cat(
                (rgb_tokens, ir_tokens),
                dim=2,
            )  # [B, 768, N_rgb + N_ir]
        else:
            # RGB-only 또는 database 입력입니다.
            tokens = rgb_tokens

        # SALAD의 1×1 Conv2d head에 맞는 형태로 바꿉니다.
        head_input = tokens.unsqueeze(2)  # [B, 768, 1, N]

        # 집계에 사용할 patch 특징을 계산합니다.
        features = self.aggregator.cluster_features(
            head_input
        ).flatten(2)  # [B, 128, N]

        # 각 patch의 cluster 배정 점수를 계산합니다.
        scores = self.aggregator.score(
            head_input
        ).flatten(2)  # [B, 64, N]

        if scores.shape[-1] <= self.aggregator.num_clusters:
            raise ValueError(
                "patch 수는 cluster 수보다 커야 합니다."
            )

        # RGB+IR의 전체 patch에 하나의 OT를 적용합니다.
        log_weights = get_matching_probs(
            scores,
            self.aggregator.dust_bin,
            num_iters=3,
            cluster_mass=self.cluster_mass if use_ir else 1.0,
        )

        # Dustbin을 제외하고 실제 cluster의 할당 가중치만 사용합니다.
        weights = log_weights.exp()[:, :-1, :]  # [B, 64, N]

        # 실제 cluster에 배정된 전체 가중치 중 IR 비율을 기록합니다.
        if use_ir:
            with torch.no_grad():
                ir_mass = weights[:, :, rgb_patch_count:].sum()
                total_mass = weights.sum().clamp_min(1e-12)

                self.last_ir_mass = (
                    ir_mass / total_mass
                ).item()

        # Patch 특징을 cluster별로 가중합합니다.
        # [B, 128, N] @ [B, N, 64] -> [B, 128, 64]
        pooled = torch.bmm(
            features,
            weights.transpose(1, 2),
        )

        # 각 cluster의 특징을 정규화합니다.
        pooled = F.normalize(pooled, p=2, dim=1)

        # CLS를 결합하지 않고 patch 집계 결과만 펼칩니다.
        descriptor = pooled.flatten(1)  # [B, 8192]

        descriptor = F.normalize(descriptor, p=2, dim=1)
        if not return_ir:
            return descriptor

        # 위에서 이미 추출한 IR patch만 별도로 SALAD 집계
        ir_head = ir_tokens.unsqueeze(2)
        ir_features = self.aggregator.cluster_features(ir_head).flatten(2)
        ir_scores = self.aggregator.score(ir_head).flatten(2)

        ir_weights = get_matching_probs(
            ir_scores,
            self.aggregator.dust_bin,
            num_iters=3,
        ).exp()[:, :-1, :]

        ir_pooled = torch.bmm(
            ir_features,
            ir_weights.transpose(1, 2),
        )
        ir_pooled = F.normalize(ir_pooled, p=2, dim=1)
        ir_descriptor = F.normalize(ir_pooled.flatten(1), p=2, dim=1)

        return descriptor, ir_descriptor


def load_weights(model, checkpoint):
    """
    지원하는 checkpoint:
        1. 공식 SALAD checkpoint
        2. 기존 shared-backbone MS2 checkpoint
        3. 새로운 독립 RGB/IR backbone MS2 checkpoint

    1, 2의 backbone 가중치는 RGB와 IR 양쪽에 복사합니다.
    3은 RGB와 IR 각각의 학습된 가중치를 그대로 불러옵니다.
    """
    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    # DataParallel로 저장된 checkpoint의 접두사를 제거합니다.
    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }

    converted_state = {}

    for key, value in state.items():
        if key.startswith("backbone."):
            # 기존 단일 backbone을 두 backbone의 초기값으로 사용합니다.
            suffix = key[len("backbone."):]

            converted_state[f"rgb_backbone.{suffix}"] = value
            converted_state[f"ir_backbone.{suffix}"] = value
        else:
            # Aggregator 또는 이미 분리된 backbone의 가중치입니다.
            converted_state[key] = value

    # 각 모듈에 값이 복사되므로 RGB/IR 파라미터는 공유되지 않습니다.
    model.load_state_dict(converted_state, strict=True)
