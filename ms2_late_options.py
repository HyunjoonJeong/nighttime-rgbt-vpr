import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="독립 RGB/IR SALAD global-descriptor late fusion")

    # 실행 방식
    parser.add_argument("--mode", choices=["check", "train", "eval"],
                        default="train")
    parser.add_argument("--input_modality", choices=["rgb", "ir", "rgbt"],
                        default="rgb")
    parser.add_argument("--save_dir", default="ms2_salad_latefusion")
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
    parser.add_argument("--train_img_time", default="nighttime")
    parser.add_argument("--img_time", default="nighttime")
    parser.add_argument("--train_positives_dist_threshold",
                        type=float, default=10)

    # 모델
    parser.add_argument("--pretrained", default="weights/dino_salad.ckpt")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--num_trainable_blocks", type=int, default=4)

    # 학습
    parser.add_argument("--loss", choices=["multisim", "triplet"],
                        default="triplet")
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--negs_num_per_query", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--infer_batch_size", type=int, default=16)
    parser.add_argument("--queries_per_epoch", type=int, default=5000)
    parser.add_argument("--epochs_num", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--recall_values", type=int, nargs="+",
                        default=[1, 5, 10, 100])

    args = parser.parse_args(argv)
    args.model_variant = "latefusion_independent_patchonly"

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

    times = ("allday", "daytime", "nighttime", "other_drives")
    if args.train_img_time not in times or args.img_time not in times:
        parser.error(f"img_time / train_img_time은 {times} 중 하나여야 합니다.")
    if not 1 <= args.num_trainable_blocks <= 12:
        parser.error("num_trainable_blocks는 1~12로 지정하세요.")
    if args.lr <= 0 or args.margin <= 0:
        parser.error("lr과 margin은 0보다 커야 합니다.")
    if args.train_batch_size < 1 or args.infer_batch_size < 1:
        parser.error("batch 크기는 1 이상이어야 합니다.")
    if any(size <= 0 or size % 14 for size in args.resize):
        parser.error("resize는 양수인 14의 배수여야 합니다.")
    if args.patience < 1 or args.num_workers < 0:
        parser.error("patience는 1 이상, num_workers는 0 이상이어야 합니다.")

    return args
