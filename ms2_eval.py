import logging

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets_dual


def make_loader(args, dataset, batch_size):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )


def query_input(pairs, modality):
    """RGB-only는 앞 3채널, RGB+Thermal은 전체 6채널 사용."""
    if modality == "rgb":
        return pairs[:, :3]
    if modality == "rgbt":
        return pairs
    raise ValueError(f"지원하지 않는 입력 모드: {modality}")


@torch.no_grad()
def encode_database(args, dataset, model):
    """현재 모델로 RGB DB 전체를 인코딩합니다."""
    rgb_dataset = datasets_dual.RGBList(
        dataset.rgb_database_paths, args.resize
    )
    loader = make_loader(args, rgb_dataset, args.infer_batch_size)

    model.eval()
    bank = torch.empty(
        dataset.database_num, model.output_dim, dtype=torch.float32
    )

    for images, ids in tqdm(loader, desc="RGB DB 추출", ncols=100):
        descriptors = model(images.to(args.device))
        bank[ids.long()] = descriptors.float().cpu()

    return bank


@torch.no_grad()
def evaluate(args, model, writer=None, step=0):
    """전체 query 및 날씨별 Recall을 계산합니다."""
    model.eval()
    results = {}

    for sequence in args.test_seq:
        args.sequences = [sequence]
        dataset = datasets_dual.QueryPairs(args, split="test")

        bank = encode_database(args, dataset, model).to(args.device)
        top_k = min(max(args.recall_values), dataset.database_num)
        predictions = np.empty(
            (dataset.queries_num, top_k), dtype=np.int64
        )

        loader = make_loader(args, dataset, args.infer_batch_size)

        for pairs, ids in tqdm(loader, desc=sequence, ncols=100):
            inputs = query_input(
                pairs.to(args.device), args.input_modality
            )
            descriptors = model(inputs)

            # 정규화된 descriptor의 내적으로 검색합니다.
            nearest = (descriptors @ bank.T).topk(
                top_k, dim=1
            ).indices.cpu().numpy()

            predictions[ids.numpy()] = nearest

        positives = dataset.get_positives()
        valid = np.array([len(p) > 0 for p in positives])

        # 정답이 없는 query도 기존 평가와 동일하게 포함합니다.
        hits = np.array([
            [
                np.isin(predictions[q, :k], positives[q]).any()
                for k in args.recall_values
            ]
            for q in range(dataset.queries_num)
        ], dtype=bool)

        masks = {"all": np.ones(dataset.queries_num, dtype=bool)}
        for drive in dict.fromkeys(dataset.queries_drive):
            masks[drive] = dataset.queries_drive == drive

        results[sequence] = {}

        for drive, mask in masks.items():
            recalls = 100 * hits[mask].mean(axis=0)
            results[sequence][drive] = recalls.tolist()

            message = ", ".join(
                f"R@{k}: {value:.1f}"
                for k, value in zip(args.recall_values, recalls)
            )
            ceiling = 100 * valid[mask].mean()

            logging.info(
                "%s / %s (%d개): %s; 정답 존재 비율 %.1f%%",
                sequence, drive, int(mask.sum()), message, ceiling,
            )

            if writer is not None:
                for k, value in zip(args.recall_values, recalls):
                    writer.add_scalar(
                        f"Recall/{sequence}/{drive}/R@{k}",
                        float(value), step,
                    )

        del bank

    mean_recalls = np.mean(
        [entry["all"] for entry in results.values()], axis=0
    )
    mean_r1 = mean_recalls[args.recall_values.index(1)]
    mean_r5 = mean_recalls[args.recall_values.index(5)]
    score = float(mean_r1 + mean_r5)

    if writer is not None:
        for k, value in zip(args.recall_values, mean_recalls):
            writer.add_scalar(f"Recall/mean_R@{k}", float(value), step)
        writer.add_scalar("Recall/mean_R@1_plus_R@5", score, step)
        writer.flush()

    logging.info(
        "전체 평균 R@1: %.2f, R@5: %.2f, 선택 점수: %.3f",
        mean_r1, mean_r5, score,
    )
    return score, results


def check_data(args):
    """모델을 불러오지 않고 데이터 연결과 정합을 확인합니다."""
    train_dataset = datasets_dual.TrainPairs(args)
    pair, q = train_dataset[0]

    logging.info(
        "학습: DB=%d, 사용 query=%d/%d, 입력=%s, 정합=%s",
        train_dataset.database_num,
        len(train_dataset),
        train_dataset.queries_num,
        tuple(pair.shape),
        train_dataset.alignment.mode,
    )
    logging.info("RGB 경로: %s", train_dataset.rgb_queries_paths[q])
    logging.info("Thermal 경로: %s", train_dataset.t_queries_paths[q])

    if tuple(pair.shape) != (6, *args.resize):
        raise ValueError("학습 이미지 shape이 예상과 다릅니다.")

    for sequence in args.test_seq:
        args.sequences = [sequence]
        dataset = datasets_dual.QueryPairs(args, split="test")
        pair, _ = dataset[0]

        if tuple(pair.shape) != (6, *args.resize):
            raise ValueError(f"{sequence} 이미지 shape이 예상과 다릅니다.")

        logging.info(
            "평가 %s: DB=%d, query=%d, 입력=%s",
            sequence, dataset.database_num,
            dataset.queries_num, tuple(pair.shape),
        )

    logging.info("데이터 연결과 각 split의 첫 이미지 정합 확인 완료")
