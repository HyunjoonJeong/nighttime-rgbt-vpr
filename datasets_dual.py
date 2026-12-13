"""
MS2 datasets for RGB-T query -> RGB database place recognition (.mat splits of ART-VPR, which also list the RGB
query paths).

  BaseMS2     database = RGB of the morning drive, queries = RGB-thermal pairs of the chosen drives, positives by UTM
  RGBList     RGB images of a path list (database images, encoded by the current RGB branch)
  QueryPairs  evaluation: the RGB-thermal query pairs of BaseMS2
  TrainPairs  training: RGB-thermal query pairs with a positive within 10 m, and their query index

Query pair preprocessing (ART-VPR, datasets_dual.py and image_alignment.py): thermal raw -> Celsius, clipped to
[-20, 60] and min-max to 8 bit; the thermal image is warped onto the RGB image (1224 x 384) with the fixed
30 m-plane calibration + ECC homography (tools/alignment_30m); both images resized to args.resize (224 x 224) and
normalised with the ImageNet statistics (ART-VPR does it in the network).
"""
import os

import cv2
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from scipy.io import loadmat
from sklearn.neighbors import NearestNeighbors

from image_alignment import PairedImageAlignment

base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# query drives of the MS2 .mat files (morning is the drive the database comes from)
QUERY_DRIVES = {
    "allday": ["morning", "clearsky", "rainy", "nighttime"],
    "daytime": ["morning", "clearsky", "rainy"],
    "nighttime": ["nighttime"],
    "other_drives": ["clearsky", "rainy", "nighttime"],
}


# STheReO (KAIST / SNU / Valley; ART-VPR datasets_dual.py): query drives of each --img_time, and where the images are here
STHEREO_PLACES = ("KAIST", "SNU", "Valley")
STHEREO_DRIVES = {
    "allday": ["morning", "afternoon", "evening"],
    "daytime": ["morning", "afternoon"],
    "nighttime": ["evening"],
    "other_drives": ["afternoon", "evening"],       # ART-VPR "latetime": the drives other than the database's (morning)
}
STHEREO_ROOT = os.environ.get("STHEREO_ROOT", "/data2/datasets/sthereo")


def ms2_path(path, root):
    """Absolute path stored in the .mat files -> the same file here: MS2 (.../sync_data/<seq>/...) under root,
    STheReO (.../sthereo/<seq>/...) under STHEREO_ROOT."""
    path = str(path).strip()
    i = path.find("/sthereo/")
    if i >= 0:
        return os.path.join(STHEREO_ROOT, path[i + len("/sthereo/"):])
    i = path.find("/sync_data/")
    return os.path.join(root, path[i + len("/sync_data/"):]) if i >= 0 else path


def raw_to_celsius(raw):
    """MS2 thermal raw value -> degrees Celsius (ART-VPR utils.Raw2Celsius)."""
    R, B, F, O = 380747, 1428, 1, -88.539
    return B / np.log(R / (raw - O) + F) - 273.15


def read_rgb(path):
    if "/sthereo/" in str(path):        # STheReO stores the Bayer image (ART-VPR get_rgb_img)
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_BAYER_BG2RGB)
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def read_thermal(path, min_temp=-20, max_temp=60):
    """ART-VPR MS2 thermal: Celsius clipped to [min_temp, max_temp], min-max to 8 bit, 3 channels.
    STheReO thermal (ART-VPR get_thermal_img): the 14-bit image min-max to 8 bit, 3 channels."""
    if "/sthereo/" in str(path):
        img = cv2.normalize(cv2.imread(str(path), cv2.IMREAD_ANYDEPTH), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = np.clip(raw_to_celsius(cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)), min_temp, max_temp)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


class BaseMS2(data.Dataset):
    """
    One or more MS2 places (args.sequences) of a split ("train" / "test"), query drives args.img_time.
    soft_positives_per_query[q]: database frames within 25 m (train) or 10 m (test) of query q.
    """
    def __init__(self, args, split):
        super().__init__()
        self.args = args
        sthereo = [seq in STHEREO_PLACES for seq in args.sequences]
        assert all(sthereo) or not any(sthereo), f"MS2 and STheReO places cannot be mixed in one dataset: {args.sequences}"
        self.dataset = "sthereo" if all(sthereo) else "ms2"
        mats = [loadmat(os.path.join(args.datasets_folder, "save_mat", split, seq, f"{self.dataset}_{split}.mat"))["dbStruct"]
                for seq in args.sequences]
        drives = (STHEREO_DRIVES if self.dataset == "sthereo" else QUERY_DRIVES)[args.img_time]

        self.database_utms = np.concatenate([mat["db_pose"][0, 0] for mat in mats])
        self.queries_utms = np.concatenate([np.concatenate([mat[f"q_pose_{d}"][0, 0] for d in drives]) for mat in mats])
        knn = NearestNeighbors(n_jobs=-1).fit(self.database_utms)
        self.soft_positives_per_query = knn.radius_neighbors(self.queries_utms, radius=25 if split == "train" else 10,
                                                             return_distance=False)

        def paths(keys):
            """Paths under args.ms2_root, in the order of the UTMs: place by place, key by key."""
            return np.array([ms2_path(p, args.ms2_root) for mat in mats for k in keys for p in np.asarray(mat[k][0, 0]).ravel()])
        self.rgb_database_paths = paths(["db_rgb"])
        self.rgb_queries_paths = paths([f"q_rgb_{d}" for d in drives])
        self.t_queries_paths = paths([f"q_t_{d}" for d in drives])
        # drive of each query (the .mat keys q_*_<drive>), same order as the UTMs and paths
        self.queries_drive = np.array([d for mat in mats for d in drives for _ in range(len(mat[f"q_pose_{d}"][0, 0]))])
        assert len(self.rgb_database_paths) == len(self.database_utms)
        assert len(self.rgb_queries_paths) == len(self.t_queries_paths) == len(self.queries_utms) == len(self.queries_drive)

        self.database_num = len(self.rgb_database_paths)
        self.queries_num = len(self.rgb_queries_paths)
        self.alignment = PairedImageAlignment(args, self.dataset, split)

    def query_pair(self, q):
        """원본 RGB와 정합한 thermal을 [6, H, W]로 반환합니다."""

        # 원본 RGB 이미지
        rgb = read_rgb(self.rgb_queries_paths[q])

        # 원본 thermal:
        # raw → Celsius → 온도 범위 제한 → 8 bit → 3채널
        thermal = read_thermal(self.t_queries_paths[q])

        # 기존 calibration + ECC 파라미터로 정합
        rgb, thermal = self.alignment(rgb, thermal)

        # 기존과 같은 정규화 및 resize
        rgb = transforms.functional.resize(
            base_transform(rgb),
            self.args.resize,
            antialias=True,
        )

        thermal = transforms.functional.resize(
            base_transform(thermal),
            self.args.resize,
            antialias=True,
        )

        # 앞 3채널 RGB, 뒤 3채널 thermal
        return torch.cat((rgb, thermal), dim=0)

    def get_positives(self):
        return self.soft_positives_per_query


class RGBList(data.Dataset):
    """RGB images of a path list at `resize` (database images, encoded once by the frozen RGB model)."""
    def __init__(self, paths, resize):
        self.paths, self.resize = list(paths), resize

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return transforms.functional.resize(base_transform(read_rgb(self.paths[i])), self.resize, antialias=True), i


class QueryPairs(BaseMS2):
    """Evaluation queries: item i = (RGB-thermal pair of query i, i)."""
    def __len__(self):
        return self.queries_num

    def __getitem__(self, i):
        return self.query_pair(i), i


class TrainPairs(BaseMS2):
    """
    Training queries of the train place (args.train_seq, query drives args.train_img_time).
    positives[q]: database frames within train_positives_dist_threshold (10 m);
    soft_positives_per_query[q]: within 25 m, never used as negatives.
    """
    def __init__(self, args):
        img_time, sequences = args.img_time, getattr(args, "sequences", None)
        args.img_time, args.sequences = args.train_img_time, args.train_seq
        super().__init__(args, split="train")
        args.img_time, args.sequences = img_time, sequences
        knn = NearestNeighbors().fit(self.database_utms)
        self.positives = knn.radius_neighbors(self.queries_utms, radius=args.train_positives_dist_threshold,
                                              return_distance=False)
        self.query_ids = [q for q in range(self.queries_num) if len(self.positives[q]) > 0]

    def __len__(self):
        return len(self.query_ids)

    def __getitem__(self, i):
        q = self.query_ids[i]
        return self.query_pair(q), q
