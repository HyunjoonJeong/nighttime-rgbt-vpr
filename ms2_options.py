import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()

    # 실행 방식
    parser.add_argument("--mode", choices=["check", "train", "eval"],
                        default="train")
    parser.add_argument("--input_modality", choices=["rgb", "rgbt"],
                        default="rgb")
    parser.add_argument("--save_dir", default="ms2_salad")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)

    # 데이터와 정합
    parser.add_argument("--datasets_folder", default="Datasets")
    parser.add_argument("--ms2_root", default="Datasets/sync_data")
    parser.add_argument("--alignment", type=int, choices=[0, 1], default=1)
    parser.add_argument("--resize", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--train_seq", nargs="+", default=["Campus"])
    parser.add_argument("--test_seq", nargs="+",
                        default=["Residential", "Urban"])
    parser.add_argument("--train_img_time", default="other_drives")
    parser.add_argument("--img_time", default="other_drives")
    parser.add_argument("--train_positives_dist_threshold",
                        type=float, default=10)

    # 모델
    parser.add_argument("--pretrained", default="weights/dino_salad.ckpt")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--num_trainable_blocks", type=int, default=4)
    parser.add_argument("--cluster_mass", type=float, default=1.0,
                        help="RGB+thermal query에서 각 실제 cluster의 목표 질량 (RGB DB는 1)")

    # 학습
    parser.add_argument("--loss", choices=["multisim", "triplet"],
                        default="multisim")
    parser.add_argument(
        "--ir_aux_weight",
        type=float,
        default=0.0,
        help="IR-only triplet 보조 loss의 가중치",
    )
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--negs_num_per_query", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--infer_batch_size", type=int, default=16)
    parser.add_argument("--queries_per_epoch", type=int, default=5000)
    parser.add_argument("--epochs_num", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--recall_values", type=int, nargs="+",
                        default=[1, 5, 10, 100])

    args = parser.parse_args()

    # 상대 경로는 salad_rgbt 폴더를 기준으로 해석합니다.
    root = Path(__file__).resolve().parent
    for name in ("datasets_folder", "ms2_root", "pretrained", "resume"):
        value = getattr(args, name)
        if value:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = root / path
            setattr(args, name, str(path))

    args.alignment = bool(args.alignment)
    args.sequences = None
    args.night2day_root = None
    args.recall_values = sorted(set(args.recall_values))

    if not 0 < args.train_positives_dist_threshold <= 25:
        parser.error("positive 거리 기준은 0보다 크고 25m 이하여야 합니다.")
    if args.negs_num_per_query < 1:
        parser.error("negative 개수는 1 이상이어야 합니다.")
    if args.queries_per_epoch < 1 or args.epochs_num < 1:
        parser.error("query 수와 epoch 수는 1 이상이어야 합니다.")
    if not {1, 5}.issubset(args.recall_values):
        parser.error("recall_values에는 1과 5가 필요합니다.")
    patch_count = (args.resize[0] // 14) * (args.resize[1] // 14)
    if patch_count == 0 or not 0 < args.cluster_mass < 2 * patch_count / 64:
        parser.error("cluster_mass는 0보다 크고 2N/64보다 작아야 합니다.")

    return args
