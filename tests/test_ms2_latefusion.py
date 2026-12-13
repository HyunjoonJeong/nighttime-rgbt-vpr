"""다운로드 없이 CPU에서 실제 SALAD/OT와 새 실행 경로를 검사합니다.

DINOv2와 MS2 로더만 작은 합성 대체물로 바꿉니다. SALAD projection, Sinkhorn,
descriptor fusion, triplet loss, optimizer, 평가와 checkpoint는 실제 코드를 사용합니다.
"""

import importlib
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

import ms2_late_model as late
from ms2_late_options import parse_args


class SmallBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(768))
        self.bias = nn.Parameter(torch.zeros(768))

    def forward(self, x):
        return x * (1 + 0.01 * self.scale) + 0.01 * self.bias


class SmallBackbone(nn.Module):
    def __init__(self, num_trainable_blocks=4, **kwargs):
        super().__init__()
        self.num_trainable_blocks = num_trainable_blocks
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList([SmallBlock() for _ in range(12)])
        self.model.norm = nn.LayerNorm(768)

    def forward(self, images):
        height, width = images.shape[-2:]
        x = F.adaptive_avg_pool2d(images, (height // 14, width // 14))
        x = x.repeat(1, 256, 1, 1).flatten(2).transpose(1, 2)
        with torch.no_grad():
            for block in self.model.blocks[:-self.num_trainable_blocks]:
                x = block(x)
        x = x.detach()
        for block in self.model.blocks[-self.num_trainable_blocks:]:
            x = block(x)
        x = self.model.norm(x)
        maps = x.transpose(1, 2).reshape(
            len(images), 768, height // 14, width // 14
        )
        return maps, x.mean(1)


@pytest.fixture(autouse=True)
def no_network_backbone(monkeypatch):
    monkeypatch.setattr(late, "DINOv2", SmallBackbone)
    torch.manual_seed(0)


def make_model(modality="rgbt"):
    return late.MS2LateFusionSALAD(4, input_modality=modality)


@pytest.mark.parametrize("modality", ["rgb", "ir", "rgbt"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_shape_routing_and_normalized_sum(modality, batch_size):
    model = make_model(modality).eval()
    pairs = torch.randn(batch_size, 6, 224, 224)
    db = torch.randn(batch_size, 3, 224, 224)
    observed = {"rgb": [], "ir": []}
    hooks = [
        model.rgb_salad.backbone.register_forward_pre_hook(
            lambda module, args: observed["rgb"].append(args[0].detach().clone())
        ),
        model.ir_salad.backbone.register_forward_pre_hook(
            lambda module, args: observed["ir"].append(args[0].detach().clone())
        ),
    ]
    with torch.no_grad():
        descriptor = model.encode_query(pairs)
        database = model.encode_database(db)
    for hook in hooks:
        hook.remove()

    assert descriptor.shape == database.shape == (batch_size, 8192)
    torch.testing.assert_close(descriptor.norm(dim=1), torch.ones(batch_size))
    torch.testing.assert_close(database.norm(dim=1), torch.ones(batch_size))
    assert model.last_ir_mass is None
    torch.testing.assert_close(observed["rgb"][-1], db)
    if modality in ("ir", "rgbt"):
        torch.testing.assert_close(observed["ir"][0], pairs[:, 3:6])
    else:
        assert not observed["ir"]
    if modality == "ir":
        assert len(observed["rgb"]) == 1  # DB만 RGB branch 사용
    else:
        torch.testing.assert_close(observed["rgb"][0], pairs[:, :3])

    with torch.no_grad():
        if modality == "rgbt":
            expected = F.normalize(
                model.rgb_salad(pairs[:, :3]) + model.ir_salad(pairs[:, 3:6]),
                dim=1,
            )
        else:
            expected = getattr(model, f"{modality}_salad")(
                pairs[:, :3] if modality == "rgb" else pairs[:, 3:6]
            )
    torch.testing.assert_close(descriptor, expected)


def test_independent_parameters_and_partial_freeze():
    model = make_model()
    for (name, rgb), (ir_name, ir) in zip(
        model.rgb_salad.named_parameters(), model.ir_salad.named_parameters()
    ):
        assert name == ir_name
        assert rgb.data_ptr() != ir.data_ptr()
        torch.testing.assert_close(rgb, ir)
    for branch in (model.rgb_salad, model.ir_salad):
        for i, block in enumerate(branch.backbone.model.blocks):
            assert all(p.requires_grad == (i >= 8) for p in block.parameters())
        assert all(p.requires_grad for p in branch.backbone.model.norm.parameters())
        assert not any(p.requires_grad for p in branch.aggregator.token_features.parameters())
        assert branch.aggregator.dust_bin.requires_grad


def test_two_independent_ot_calls(monkeypatch):
    shapes = []
    actual_ot = late.get_matching_probs

    def record(scores, *args, **kwargs):
        shapes.append(tuple(scores.shape))
        return actual_ot(scores, *args, **kwargs)

    monkeypatch.setattr(late, "get_matching_probs", record)
    with torch.no_grad():
        make_model().eval().encode_query(torch.randn(2, 6, 224, 224))
    assert shapes == [(2, 64, 256), (2, 64, 256)]


@pytest.mark.parametrize("modality", ["rgb", "ir", "rgbt"])
def test_triplet_gradients_follow_active_query_and_rgb_db(modality):
    model = make_model(modality).train()
    anchor = model.encode_query(torch.randn(2, 6, 126, 126))
    positive = model.encode_database(torch.randn(2, 3, 126, 126))
    negative = model.encode_database(torch.randn(2, 3, 126, 126))
    loss = F.triplet_margin_loss(anchor, positive, negative, margin=10)
    loss.backward()
    assert torch.isfinite(loss)
    for name in ("rgb_salad", "ir_salad"):
        branch = getattr(model, name)
        active = name == "rgb_salad" or modality != "rgb"
        gradients = [p.grad for p in branch.parameters() if p.grad is not None]
        assert bool(gradients) == active
        if active:
            assert sum(g.abs().sum().item() for g in gradients) > 0
            for head in (branch.aggregator.cluster_features, branch.aggregator.score):
                assert head[0].weight.grad.abs().sum() > 0
            assert branch.aggregator.dust_bin.grad is not None
            assert branch.backbone.model.norm.weight.grad is not None
        assert all(p.grad is None for p in branch.backbone.model.blocks[0].parameters())
        assert all(p.grad is None for p in branch.aggregator.token_features.parameters())


@pytest.mark.parametrize("layout", ["official", "shared_ms2", "split_ms2", "late"])
def test_checkpoint_layouts_and_storage_independence(layout):
    source = make_model()
    branch_state = source.rgb_salad.state_dict()
    if layout in ("official", "shared_ms2"):
        state = branch_state
    elif layout == "split_ms2":
        state = {}
        for branch, prefix in ((source.rgb_salad, "rgb"), (source.ir_salad, "ir")):
            for key, value in branch.backbone.state_dict().items():
                state[f"{prefix}_backbone.{key}"] = value
        for key, value in source.rgb_salad.aggregator.state_dict().items():
            state[f"aggregator.{key}"] = value
    else:
        with torch.no_grad():
            source.ir_salad.aggregator.dust_bin.add_(0.25)
        state = source.state_dict()
    wrapped = {"module." + key: value for key, value in state.items()}
    checkpoint = {"state_dict" if layout == "official" else "model_state_dict": wrapped}
    target = make_model()
    late.load_weights(target, checkpoint)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value)
    assert target.rgb_salad.aggregator.dust_bin.data_ptr() != target.ir_salad.aggregator.dust_bin.data_ptr()


def test_rgb_matches_original_patch_only_implementation(monkeypatch):
    original = importlib.import_module("ms2_model")
    monkeypatch.setattr(original, "DINOv2", SmallBackbone)
    baseline = make_model("rgb").eval()
    old = original.MS2SALAD(4).eval()
    original.load_weights(old, baseline.rgb_salad.state_dict())
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(baseline.encode_database(images), old(images))


def test_invalid_shapes_and_incompatible_checkpoint():
    model = make_model()
    with pytest.raises(ValueError):
        model.encode_query(torch.randn(1, 3, 224, 224))
    with pytest.raises(ValueError):
        model.encode_database(torch.randn(1, 3, 225, 224))
    with pytest.raises(ValueError):
        model.encode_database(torch.randn(1, 3, 112, 112))
    with pytest.raises(RuntimeError):
        late.load_weights(model, {"backbone.model.norm.weight": torch.ones(768)})


def test_options_support_ir_and_night_defaults():
    args = parse_args(["--input_modality", "ir"])
    assert args.input_modality == "ir"
    assert args.train_img_time == args.img_time == "nighttime"
    assert args.loss == "triplet" and args.lr == 3e-6
    assert args.model_variant == "latefusion_independent_patchonly"
    assert Path(args.pretrained).is_absolute()
    assert parse_args([]).input_modality == "rgb"


@pytest.fixture
def synthetic_data(monkeypatch):
    """실제 trainer/evaluator가 읽을 최소 MS2 인터페이스."""
    db_images = torch.randn(5, 3, 126, 126)
    query_pairs = torch.randn(4, 6, 126, 126)

    class RGBList(torch.utils.data.Dataset):
        def __init__(self, paths, resize):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            return db_images[index], index

    class QueryPairs(torch.utils.data.Dataset):
        def __init__(self, args, split="test"):
            self.database_num = 5
            self.queries_num = 3
            self.rgb_database_paths = list(range(5))
            self.rgb_queries_paths = [f"rgb-{i}" for i in range(4)]
            self.t_queries_paths = [f"ir-{i}" for i in range(4)]
            self.alignment = types.SimpleNamespace(mode="synthetic")
            self.queries_drive = np.array(["nighttime"] * 3)
            self.soft_positives_per_query = [np.array([0]), np.array([1]), np.array([], dtype=int)]

        def __len__(self):
            return self.queries_num

        def __getitem__(self, index):
            return query_pairs[index], index

        def get_positives(self):
            return self.soft_positives_per_query

    class TrainPairs(QueryPairs):
        def __init__(self, args):
            super().__init__(args)
            self.queries_num = 4
            self.query_ids = list(range(4))
            self.positives = [np.array([i]) for i in range(4)]
            self.soft_positives_per_query = self.positives

    module = types.ModuleType("datasets_dual")
    module.RGBList, module.QueryPairs, module.TrainPairs = RGBList, QueryPairs, TrainPairs
    monkeypatch.setitem(sys.modules, "datasets_dual", module)
    evaluation = importlib.import_module("ms2_late_eval")
    training = importlib.import_module("ms2_late_train")
    monkeypatch.setattr(evaluation, "datasets_dual", module)
    monkeypatch.setattr(training, "datasets_dual", module)
    return evaluation, training


@pytest.mark.parametrize("modality", ["rgb", "ir", "rgbt"])
def test_train_evaluate_checkpoint_and_resume(tmp_path, synthetic_data, modality):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    evaluation, training = synthetic_data
    args = parse_args([
        "--input_modality", modality, "--device", "cpu", "--num_workers", "0",
        "--resize", "126", "126", "--train_batch_size", "2",
        "--infer_batch_size", "2", "--queries_per_epoch", "4",
        "--negs_num_per_query", "2", "--epochs_num", "1",
    ])
    model = make_model(modality)
    train_dir = tmp_path / "first"
    train_dir.mkdir()
    training.train(args, model, train_dir, {})
    assert (train_dir / "best_model.pth").is_file()
    checkpoint = torch.load(train_dir / "last_model.pth", weights_only=False)
    assert checkpoint["epoch"] == 1
    assert checkpoint["config"]["input_modality"] == modality
    assert checkpoint["config"]["model_variant"] == args.model_variant
    assert set(checkpoint["recalls"]) == {"Residential", "Urban"}
    events = EventAccumulator(str(train_dir / "tensorboard"))
    events.Reload()
    tags = events.Tags()["scalars"]
    assert "Loss/train" in tags and "Recall/mean_R@1" in tags
    assert "Fusion/IR_assignment_mass" not in tags
    # 정답 없는 query도 분모에 포함하므로 R@5의 상한은 2/3입니다.
    for result in checkpoint["recalls"].values():
        assert result["all"][1] == pytest.approx(200 / 3)

    if modality == "ir":
        restored = make_model(modality)
        late.load_weights(restored, checkpoint)
        args.resume = str(train_dir / "last_model.pth")
        args.epochs_num = 2
        resume_dir = tmp_path / "resumed"
        resume_dir.mkdir()
        training.train(args, restored, resume_dir, checkpoint)
        resumed = torch.load(resume_dir / "last_model.pth", weights_only=False)
        assert resumed["epoch"] == 2
        assert resumed["optimizer_state_dict"]["state"]
        assert (resume_dir / "best_model.pth").is_file()


@pytest.mark.parametrize("mode", ["check", "train", "eval"])
def test_runner_modes(tmp_path, monkeypatch, synthetic_data, mode):
    runner = importlib.import_module("run_ms2_latefusion")
    # 실제 프로젝트에 로그를 만들지 않고 새 runner의 전 과정을 검증합니다.
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "run_ms2_latefusion.py"))
    checkpoint_path = tmp_path / "initial.pth"
    source = make_model("ir")
    argv = [
        "run_ms2_latefusion.py", "--mode", mode, "--input_modality", "ir",
        "--device", "cpu", "--num_workers", "0", "--resize", "126", "126",
        "--train_batch_size", "2", "--infer_batch_size", "2",
        "--queries_per_epoch", "4", "--negs_num_per_query", "2", "--epochs_num", "1",
    ]
    if mode == "eval":
        config = vars(parse_args(argv[1:]))
        torch.save({"model_state_dict": source.state_dict(), "config": config}, checkpoint_path)
        argv.extend(["--resume", str(checkpoint_path)])
    elif mode == "train":
        # 공식 checkpoint와 같은 backbone./aggregator. key 형식입니다.
        torch.save({"state_dict": source.rgb_salad.state_dict()}, checkpoint_path)
        argv.extend(["--pretrained", str(checkpoint_path)])
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    args_files = list(tmp_path.rglob("args.json"))
    assert len(args_files) == 1
    directory = args_files[0].parent
    assert (directory / "run.log").exists()
    if mode == "train":
        assert (directory / "last_model.pth").is_file()
    if mode == "eval":
        assert (directory / "recalls.json").is_file()


def test_runner_rejects_old_optimizer_resume(tmp_path, monkeypatch, synthetic_data):
    runner = importlib.import_module("run_ms2_latefusion")
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "run_ms2_latefusion.py"))
    checkpoint_path = tmp_path / "old_joint_ot.pth"
    torch.save({"config": {"input_modality": "ir"}}, checkpoint_path)
    monkeypatch.setattr(sys, "argv", [
        "run_ms2_latefusion.py", "--mode", "eval", "--input_modality", "ir",
        "--resume", str(checkpoint_path), "--device", "cpu",
    ])
    with pytest.raises(ValueError, match="late-fusion"):
        runner.main()
