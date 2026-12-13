"""독립 RGB/IR patch-only SALAD의 global descriptor를 합치는 baseline.

두 branch는 초기값만 같고 backbone, head, dustbin 파라미터를 공유하지 않습니다.
query는 rgb/ir/rgbt 중 선택하며, database는 항상 RGB branch를 사용합니다.
"""

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from models.backbones.dinov2 import DINOv2
from models.aggregators.salad import SALAD, get_matching_probs


class PatchOnlySALAD(nn.Module):
    """영상 하나를 [B, 8192] descriptor로 변환하는 완전한 SALAD branch."""

    def __init__(self, num_trainable_blocks=4):
        super().__init__()
        if not 1 <= num_trainable_blocks <= 12:
            raise ValueError("ViT-B의 num_trainable_blocks는 1~12로 지정하세요.")

        self.backbone = DINOv2(
            model_name="dinov2_vitb14",
            num_trainable_blocks=num_trainable_blocks,
            norm_layer=True,
            return_token=True,
        )
        self.aggregator = SALAD(
            num_channels=768,
            num_clusters=64,
            cluster_dim=128,
            token_dim=256,
        )

        # 각 branch의 뒤쪽 block과 최종 normalization만 fine-tuning합니다.
        self.backbone.requires_grad_(False)
        for block in self.backbone.model.blocks[-num_trainable_blocks:]:
            block.requires_grad_(True)
        self.backbone.model.norm.requires_grad_(True)

        # 공식 checkpoint와의 호환을 위해 모듈은 유지하되 사용하지 않습니다.
        self.aggregator.token_features.requires_grad_(False)
        self.output_dim = 64 * 128

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected [B,3,H,W], got {tuple(images.shape)}")
        height, width = images.shape[-2:]
        if height % 14 or width % 14:
            raise ValueError("이미지 높이와 너비는 14의 배수여야 합니다.")

        patch_maps, _ = self.backbone(images)
        head_input = patch_maps.flatten(2).unsqueeze(2)
        features = self.aggregator.cluster_features(head_input).flatten(2)
        scores = self.aggregator.score(head_input).flatten(2)
        if scores.shape[-1] <= self.aggregator.num_clusters:
            raise ValueError("patch 수는 cluster 수보다 커야 합니다.")

        log_weights = get_matching_probs(
            scores, self.aggregator.dust_bin, num_iters=3
        )
        weights = log_weights.exp()[:, :-1, :]
        pooled = torch.bmm(features, weights.transpose(1, 2))
        pooled = F.normalize(pooled, p=2, dim=1)
        return F.normalize(pooled.flatten(1), p=2, dim=1)


class MS2LateFusionSALAD(nn.Module):
    """각 SALAD를 통과한 뒤 정규화된 descriptor를 합산합니다."""

    def __init__(self, num_trainable_blocks=4, input_modality="rgbt"):
        super().__init__()
        if input_modality not in ("rgb", "ir", "rgbt"):
            raise ValueError(f"지원하지 않는 query 입력: {input_modality}")
        self.input_modality = input_modality
        self.rgb_salad = PatchOnlySALAD(num_trainable_blocks)

        # deepcopy는 동일 초기값을 가진 독립 파라미터를 생성합니다.
        self.ir_salad = deepcopy(self.rgb_salad)
        if input_modality == "rgb":
            # RGB-only에서는 사용하지 않는 IR branch를 optimizer에서 제외합니다.
            self.ir_salad.requires_grad_(False)

        self.output_dim = self.rgb_salad.output_dim
        # 각 OT가 독립적이므로 공동 OT의 IR 할당 비율은 정의하지 않습니다.
        self.last_ir_mass = None

    def forward(self, images, modality="rgb"):
        """3채널은 명시한 branch로, 6채널 rgbt는 두 branch로 처리합니다.

        modality의 기본값은 RGB입니다. IR-only 모델에서도 DB는 항상 RGB입니다.
        query에는 encode_query(), DB에는 encode_database()를 사용하세요.
        """
        if modality == "rgb":
            return self.rgb_salad(images)
        if modality == "ir":
            return self.ir_salad(images)
        if modality != "rgbt":
            raise ValueError(f"지원하지 않는 입력 모드: {modality}")
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError(f"Expected [B,6,H,W], got {tuple(images.shape)}")

        # 두 descriptor는 각 branch 안에서 이미 L2 정규화됩니다.
        rgb_descriptor = self.rgb_salad(images[:, :3])
        ir_descriptor = self.ir_salad(images[:, 3:6])
        return F.normalize(rgb_descriptor + ir_descriptor, p=2, dim=1)

    def encode_query(self, pairs):
        """Dataset의 [B,6,H,W] RGB-T pair에서 query 입력을 선택합니다."""
        if pairs.ndim != 4 or pairs.shape[1] != 6:
            raise ValueError(f"Expected paired [B,6,H,W], got {tuple(pairs.shape)}")
        if self.input_modality == "rgb":
            return self(pairs[:, :3], modality="rgb")
        if self.input_modality == "ir":
            return self(pairs[:, 3:6], modality="ir")
        return self(pairs, modality="rgbt")

    def encode_database(self, images):
        """input_modality가 ir이어도 DB는 RGB branch로 인코딩합니다."""
        return self(images, modality="rgb")


def load_weights(model, checkpoint):
    """공식/기존 MS2 checkpoint로 초기화하거나 새 late-fusion 가중치를 로드.

    공식 SALAD: backbone과 aggregator를 두 독립 branch에 각각 복사.
    기존 MS2: 독립 backbone을 유지하고 공통 aggregator를 두 head에 복사.
    새 late-fusion: 모든 branch별 가중치를 그대로 복원.
    기존 형식은 초기화용이며, optimizer resume에는 사용하지 않습니다.
    """
    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    state = {key.removeprefix("module."): value for key, value in state.items()}
    converted = {}
    for key, value in state.items():
        if key.startswith(("rgb_salad.", "ir_salad.")):
            destinations = (key,)
        elif key.startswith("backbone.") or key.startswith("aggregator."):
            destinations = (f"rgb_salad.{key}", f"ir_salad.{key}")
        elif key.startswith("rgb_backbone."):
            suffix = key[len("rgb_backbone."):]
            destinations = (f"rgb_salad.backbone.{suffix}",)
        elif key.startswith("ir_backbone."):
            suffix = key[len("ir_backbone."):]
            destinations = (f"ir_salad.backbone.{suffix}",)
        else:
            raise ValueError(f"지원하지 않는 checkpoint parameter: {key}")
        for destination in destinations:
            if destination in converted:
                raise ValueError(f"중복 checkpoint parameter: {destination}")
            converted[destination] = value

    # load_state_dict는 값을 복사하므로 두 branch의 storage는 공유되지 않습니다.
    model.load_state_dict(converted, strict=True)
