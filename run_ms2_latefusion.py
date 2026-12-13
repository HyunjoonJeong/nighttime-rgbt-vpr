import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ms2_late_options import parse_args
from ms2_late_eval import check_data, evaluate
from ms2_late_train import train
from ms2_late_model import MS2LateFusionSALAD, load_weights


def main():
    args = parse_args()

    # 실험의 난수 설정
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 실행별 저장 폴더
    root = Path(__file__).resolve().parent
    parent = "logs" if args.mode == "train" else "evaluation"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

    run_dir = root / parent / args.save_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
        ],
        force=True,
    )

    logging.info("실행 설정: %s", vars(args))
    with open(run_dir / "args.json", "w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, ensure_ascii=False)

    # 데이터와 정합만 검사
    if args.mode == "check":
        check_data(args)
        return

    # 별도 평가에는 학습 checkpoint 필요
    if args.mode == "eval" and not args.resume:
        raise ValueError("평가할 checkpoint를 --resume으로 지정하세요.")

    weight_path = Path(args.resume or args.pretrained)
    if not weight_path.is_file():
        raise FileNotFoundError(f"checkpoint가 없습니다: {weight_path}")

    checkpoint = torch.load(
        weight_path,
        map_location="cpu",
        weights_only=False,
    )

    # 학습 checkpoint와 실행 설정이 일치하는지 확인
    if args.resume:
        config = checkpoint.get("config", {})
        if config.get("model_variant") != args.model_variant:
            raise ValueError(
                "--resume에는 새 late-fusion 학습 checkpoint만 사용할 수 있습니다. "
                "공식/기존 모델은 --pretrained로 새 학습을 시작하세요."
            )

        for key in ("input_modality", "resize", "num_trainable_blocks", "loss"):
            if key in config and config[key] != getattr(args, key):
                raise ValueError(
                    f"{key} 설정 불일치: "
                    f"checkpoint={config[key]}, 실행={getattr(args, key)}"
                )

    # 모델 생성 및 가중치 로드
    model = MS2LateFusionSALAD(
        num_trainable_blocks=args.num_trainable_blocks,
        input_modality=args.input_modality,
    )
    load_weights(model, checkpoint)
    model = model.to(args.device)

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    logging.info("학습 가능한 파라미터: %.2fM", trainable / 1e6)
    logging.info(
        "독립 SALAD late fusion: query=%s, DB=rgb, descriptor=%d; "
        "CLS 제외, branch별 OT, 정규화 descriptor 합산",
        args.input_modality, model.output_dim,
    )

    if args.mode == "train":
        train(args, model, run_dir, checkpoint)
    else:
        _, results = evaluate(args, model)

        with open(run_dir / "recalls.json", "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

    logging.info("결과 저장 위치: %s", run_dir)


if __name__ == "__main__":
    main()
