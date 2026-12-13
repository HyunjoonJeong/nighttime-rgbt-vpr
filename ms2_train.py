import logging
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import datasets_dual
from ms2_eval import encode_database, evaluate, query_input


def train(args, model, run_dir, checkpoint):
    run_dir = Path(run_dir)

    # 학습 query와 RGB DB 이미지 로더
    dataset = datasets_dual.TrainPairs(args)
    rgb_dataset = datasets_dual.RGBList(
        dataset.rgb_database_paths, args.resize
    )

    query_count = min(args.queries_per_epoch, len(dataset))
    if query_count < args.train_batch_size:
        raise ValueError("학습 query 수가 batch 크기보다 작습니다.")

    generator = torch.Generator().manual_seed(args.seed)
    if args.resume and "sampler_state" in checkpoint:
        generator.set_state(checkpoint["sampler_state"])

    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        sampler=RandomSampler(
            dataset,
            num_samples=query_count,
            generator=generator,
        ),
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    # Positive: 기본 10m 이내
    # Negative 제외 영역: 25m 이내
    pos_mask = torch.zeros(
        dataset.queries_num, dataset.database_num, dtype=torch.bool
    )
    soft_mask = torch.zeros_like(pos_mask)

    for q in range(dataset.queries_num):
        pos_mask[q, dataset.positives[q]] = True
        soft_mask[q, dataset.soft_positives_per_query[q]] = True

    valid_ids = torch.tensor(dataset.query_ids, dtype=torch.long)
    negative_counts = (~soft_mask[valid_ids]).sum(dim=1)

    if negative_counts.min().item() < args.negs_num_per_query:
        raise ValueError("일부 학습 query에 필요한 negative가 부족합니다.")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=9.5e-9,
    )

    ms_loss = None
    if args.loss == "multisim":
        from pytorch_metric_learning.losses import MultiSimilarityLoss
        ms_loss = MultiSimilarityLoss(
            alpha=2, beta=50, base=0.5
        ).to(args.device)

    start_epoch = 0
    best_score = -float("inf")
    not_improved = 0

    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_score = checkpoint["best_score"]
        not_improved = checkpoint["not_improved"]

        previous_best = Path(args.resume).parent / "best_model.pth"
        if previous_best.is_file():
            shutil.copy2(previous_best, run_dir / "best_model.pth")

    writer = SummaryWriter(str(run_dir / "tensorboard"))

    def save(epoch, results, is_best):
        state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "not_improved": not_improved,
            "sampler_state": generator.get_state(),
            "config": vars(args),
            "recalls": results,
        }
        torch.save(state, run_dir / "last_model.pth")
        if is_best:
            torch.save(state, run_dir / "best_model.pth")

    try:
        # 학습 전 성능도 기록하고 checkpoint로 보관
        if not args.resume:
            best_score, results = evaluate(args, model, writer, step=0)
            save(0, results, is_best=True)

        for epoch in range(start_epoch + 1, args.epochs_num + 1):
            logging.info("에폭 %d / %d", epoch, args.epochs_num)

            # 현재 모델로 전체 DB 특징을 갱신하여 mining에 사용
            bank = encode_database(args, dataset, model).to(args.device)
            model.train()

            total_loss = 0.0
            total_ir_loss = 0.0
            total_batches = 0
            ir_mass_sum = 0.0
            ir_mass_batches = 0

            for pairs, query_ids in tqdm(
                loader, desc=f"학습 {epoch}", ncols=100
            ):
                optimizer.zero_grad(set_to_none=True)

                pairs = pairs.to(args.device)
                inputs = query_input(pairs, args.input_modality)
                if args.ir_aux_weight:
                    anchors, ir_anchors = model(inputs, return_ir=True)
                else:
                    anchors = model(inputs)

                # 다음 DB forward 전에 query의 IR 할당량 기록
                if model.last_ir_mass is not None:
                    ir_mass_sum += model.last_ir_mass
                    ir_mass_batches += 1

                batch_size = anchors.shape[0]
                k = args.negs_num_per_query

                with torch.no_grad():
                    similarities = anchors.detach() @ bank.T
                    positive_allowed = pos_mask[query_ids].to(args.device)
                    negative_excluded = soft_mask[query_ids].to(args.device)

                    # 정답 후보 중 가장 유사한 이미지
                    positive_ids = similarities.masked_fill(
                        ~positive_allowed, -torch.inf
                    ).argmax(dim=1)

                    # 25m 밖에서 가장 유사한 오답 k개
                    negative_ids = similarities.masked_fill(
                        negative_excluded, -torch.inf
                    ).topk(k, dim=1).indices
                    if args.ir_aux_weight:
                        ir_similarities = ir_anchors.detach() @ bank.T

                        ir_positive_ids = ir_similarities.masked_fill(
                            ~positive_allowed, -torch.inf
                        ).argmax(dim=1)

                        ir_negative_ids = ir_similarities.masked_fill(
                            negative_excluded, -torch.inf
                        ).topk(k, dim=1).indices
                    selected_ids = torch.cat(
                        (positive_ids, negative_ids.flatten())
                    )
                    unique_ids, inverse = torch.unique(
                        selected_ids, sorted=True, return_inverse=True
                    )

                # 선택한 DB 이미지를 현재 모델로 다시 계산
                # 이 경로에도 gradient가 흐름
                db_images = torch.stack([
                    rgb_dataset[i][0]
                    for i in unique_ids.cpu().tolist()
                ]).to(args.device)

                current_db = model(db_images)
                positive_local = inverse[:batch_size]
                negative_local = inverse[batch_size:].reshape(batch_size, k)

                if args.loss == "triplet":
                    loss = F.triplet_margin_loss(
                        anchors.repeat_interleave(k, dim=0),
                        current_db[positive_local].repeat_interleave(k, dim=0),
                        current_db[negative_local.flatten()],
                        margin=args.margin,
                        p=2,
                    )
                    if args.ir_aux_weight:
                        ir_loss = F.triplet_margin_loss(
                            ir_anchors.repeat_interleave(k, dim=0),
                            bank[ir_positive_ids].repeat_interleave(k, dim=0),
                            bank[ir_negative_ids.flatten()],
                            margin=args.margin,
                            p=2,
                        )
                        loss = loss + args.ir_aux_weight * ir_loss
                        total_ir_loss += ir_loss.item()
                else:
                    # query ID를 장소 label로 사용하지 않음
                    # 좌표로 정한 positive·negative 쌍을 직접 전달
                    embeddings = torch.cat((anchors, current_db), dim=0)
                    anchor_ids = torch.arange(
                        batch_size, device=args.device
                    )
                    pairs_tuple = (
                        anchor_ids,
                        batch_size + positive_local,
                        anchor_ids.repeat_interleave(k),
                        batch_size + negative_local.flatten(),
                    )
                    loss = ms_loss(
                        embeddings, indices_tuple=pairs_tuple
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError("Loss에 NaN 또는 Inf가 발생했습니다.")

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_batches += 1

            del bank

            mean_loss = total_loss / total_batches
            writer.add_scalar("Loss/train", mean_loss, epoch)
            if args.ir_aux_weight:
                writer.add_scalar(
                    "Loss/IR_aux",
                    total_ir_loss / total_batches,
                    epoch,
                )
            writer.add_scalar(
                "Train/lr", optimizer.param_groups[0]["lr"], epoch
            )

            if ir_mass_batches:
                writer.add_scalar(
                    "Fusion/IR_assignment_mass",
                    ir_mass_sum / ir_mass_batches,
                    epoch,
                )

            logging.info("에폭 %d: loss=%.6f", epoch, mean_loss)

            # 갱신된 모델로 DB와 query를 모두 다시 추출하여 평가
            score, results = evaluate(args, model, writer, step=epoch)

            is_best = score > best_score
            if is_best:
                best_score = score
                not_improved = 0
            else:
                not_improved += 1

            save(epoch, results, is_best)

            logging.info(
                "최고 점수=%.3f, 개선 없는 에폭=%d/%d",
                best_score, not_improved, args.patience,
            )

            if not_improved >= args.patience:
                break
    finally:
        writer.close()
