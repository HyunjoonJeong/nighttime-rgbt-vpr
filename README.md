# 패치 특징 공동 집계를 이용한 RGB·열영상 장소 인식

이 저장소에는 야간 시각적 장소 인식(Visual Place Recognition, VPR) 과제에 사용한 코드가 있습니다. **장소 데이터베이스는 아침에 촬영한 RGB 영상**으로 구성합니다. 검색에 사용할 영상은 RGB, 열영상 또는 정렬된 RGB·열영상 쌍입니다. 제안 방법은 서로 독립적인 DINOv2 ViT-B/14 인코더로 224×224 영상마다 패치 토큰 256개를 추출합니다. 두 영상의 토큰을 연결한 512개 토큰을 **하나의 SALAD 최적 수송 집계 모듈**에서 처리하여 8192차원 전역 기술자를 만듭니다. 이 기술자에는 CLS 토큰을 사용하지 않습니다.

최적 수송 집계와 사전학습된 DINOv2/SALAD 구성 요소는 [SALAD](https://github.com/serizba/salad)를 바탕으로 합니다. 여기서 비교하는 핵심은 **RGB와 열영상의 정보를 결합하는 시점**입니다. 각 영상의 전역 기술자를 따로 만든 뒤 결합하는 방법과, 패치 할당 단계에서 함께 집계하는 방법을 비교합니다. 원 구현의 GPL-3.0 라이선스는 [`LICENSE`](LICENSE)에 유지했습니다.

## 논문에 사용한 방법과 실행 명령

네 실험은 모두 KAIST에서 학습하고 SNU, Valley, Residential, Urban에서 평가합니다. `nighttime` 옵션은 STheReO(KAIST, SNU, Valley)에서는 **저녁 주행**, MS²(Residential, Urban)에서는 **야간 주행**을 선택합니다. 열영상 단독 실험에서도 데이터베이스는 RGB입니다.

환경 설정을 마친 뒤 저장소 최상위 폴더에서 실행하세요. `GPU`에는 사용할 CUDA 장치 번호를 넣고, 실험별로 `NAME`을 다르게 지정하면 결과 폴더가 구분됩니다.

| 논문 내 방법 | 검색 영상의 기술자 | 학습 명령 |
| --- | --- | --- |
| RGB 단독 | RGB 분기 사용 | `GPU=0 KIND=rgb NAME=kaist_rgb_night_base bash scripts/train_ms2_latefusion.sh` |
| 열영상 단독 | 열영상 분기 사용, RGB 분기로 DB 인코딩 | `GPU=0 KIND=ir NAME=kaist_ir_night_base bash scripts/train_ms2_latefusion.sh` |
| 전역 기술자 결합 | RGB·열영상의 독립적인 SALAD 기술자를 L2 정규화 후 합산 | `GPU=0 KIND=rgbt NAME=kaist_rgbt_night_latefusion bash scripts/train_ms2_latefusion.sh` |
| 패치 공동 집계(제안 방법) | RGB·열영상 패치를 하나의 최적 수송 과정에서 할당 | `GPU=0 KIND=rgbt IRAUX=0 CLUSTER_MASS=1.0 NAME=kaist_rgbt_night_joint bash scripts/run_kaist.sh` |

제공받은 원본 소스에는 RGB·열영상 검색 영상에 대한 `cluster_mass=2.5`가 `ms2_model.py`에 직접 적혀 있었습니다. 현재 저장소에서는 `CLUSTER_MASS`로 지정하며, 위 명령의 `1.0`은 **새 실행을 위한 예시 설정**입니다. 원본 소스로 학습한 실행을 같은 조건으로 재현하려면 `CLUSTER_MASS=2.5`를 지정하세요. RGB 데이터베이스와 열영상 보조 분기는 질량 1.0을 사용합니다. 다만 아래에 기록한 과거 결과가 실제로 어느 값에서 나왔는지는 당시 실행에 사용한 코드·로그가 있어야 확정할 수 있습니다. 원본 `args.json`에는 질량 설정이 없었습니다. 선택적으로 사용할 수 있는 `IRAUX` 보조 손실 분기는 논문의 네 가지 방법을 비교한 표에는 포함되지 않습니다.

과제에서 기록한 R@1(%) 결과는 다음과 같습니다.

| 방법 | SNU(저녁) | Valley(저녁) | Residential(야간) | Urban(야간) | 네 장소 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB 단독 | 66.9 | 63.8 | 55.9 | 57.0 | 60.88 |
| 열영상 단독 | 74.3 | 88.4 | 58.4 | 58.6 | 69.94 |
| 전역 기술자 결합 | 66.7 | 63.0 | 56.1 | 55.4 | 60.30 |
| 패치 공동 집계 | 85.6 | 93.9 | 61.6 | 64.8 | 76.44 |

이 값은 **기록된 결과**이며, 공개한 소스만으로 새로 재현한 결과는 아닙니다. 원래 학습에 사용한 체크포인트, 데이터셋 및 분할 정보 `.mat` 파일은 저장소에 포함하지 않았습니다. 표에 표시된 소수 첫째 자리 값으로 평균을 다시 계산하면 반올림 때문에 마지막 자리가 조금 다를 수 있습니다.

## 설치와 데이터 준비

```bash
conda env create -f environment.yml
conda activate nighttime-rgbt-vpr
```

기본 설정에서는 CUDA를 사용합니다. 모델을 생성할 때 `torch.hub`가 DINOv2 ViT-B/14 구조를 불러옵니다. 해당 다운로드를 허용하거나 Torch Hub 캐시를 미리 준비하세요. [SALAD 원 저장소](https://github.com/serizba/salad)의 공식 DINOv2 SALAD 체크포인트를 받아 `weights/dino_salad.ckpt`에 저장하세요. 데이터 영상과 사전학습 가중치는 Git에 포함하지 않았습니다.

### 데이터 다운로드와 분할 파일

1. **STheReO:** [데이터셋 공식 다운로드 페이지](https://sites.google.com/view/rpmsthereo/download)에서 KAIST, SNU, Valley의 Morning·Afternoon·Evening 주행 데이터를 받으세요. 원본 그대로 [RGB-Thermal-VPR의 학습 분할 노트북](https://github.com/HITSZ-NRSL/RGB-Thermal-VPR/blob/main/Dataset/STheReO_train_split.ipynb)과 [평가 분할 노트북](https://github.com/HITSZ-NRSL/RGB-Thermal-VPR/blob/main/Dataset/STheReO_test_split.ipynb)을 실행하려면 세 시간대가 모두 필요합니다. 노트북의 `dataset_dir`, `save_path`, `seq`를 본인 경로에 맞춰 설정하고, KAIST의 학습 `.mat`과 SNU·Valley의 평가 `.mat`을 아래 위치에 배치하세요. 노트북에 기록되는 영상 경로가 로더의 `STHEREO_ROOT` 치환에 맞으려면 경로 중 `/sthereo/` 부분을 소문자로 유지하세요.
2. **MS²:** [데이터셋 공식 신청 페이지](https://sites.google.com/view/multi-spectral-stereo-dataset/download)의 설문을 제출하면 다운로드 링크를 안내받습니다. Residential·Urban의 필요한 아침 DB와 야간 검색 주행을 받아 `sync_data/` 디렉터리를 준비하세요. 이 저장소가 사용하는 `ms2_test.mat`은 원본 영상 다운로드만으로 생기지 않으며, **사용한 실험 분할 파일을 별도로 확보해야 합니다.** 현재 저장소에는 MS²용 분할 파일이나 생성 코드가 없으므로 공식 데이터만 내려받아서는 네 장소 평가를 바로 실행할 수 없습니다.

데이터 로더는 `dbStruct`가 들어 있는 분할 정보 파일을 사용합니다. STheReO에는 `db_rgb`, `db_pose`, `q_rgb_evening`, `q_t_evening`, `q_pose_evening` 등의 키가 필요하며, MS²에는 대응하는 `nighttime` 키가 필요합니다. 이 `.mat` 파일은 **실행에 반드시 필요하지만 저장소에서 생성하지 않습니다**. 예상 위치는 다음과 같습니다.

```text
Datasets/save_mat/train/KAIST/sthereo_train.mat
Datasets/save_mat/test/SNU/sthereo_test.mat
Datasets/save_mat/test/Valley/sthereo_test.mat
Datasets/save_mat/test/Residential/ms2_test.mat
Datasets/save_mat/test/Urban/ms2_test.mat
```

기본 경로가 아닌 곳에 데이터가 있다면 아래 환경변수로 경로를 지정하세요. STheReO 영상은 분할 파일의 `/sthereo/` 경로를 기준으로, MS² 영상은 `/sync_data/` 경로를 기준으로 연결됩니다. 실제 디렉터리 구조는 분할 파일에 기록된 경로의 뒤쪽 부분과 일치해야 합니다.

```bash
export STHEREO_ROOT=/path/to/sthereo
export MS2_ROOT=/path/to/MS2dataset/sync_data
export DATASETS_FOLDER=/path/to/split-metadata-root
export PRETRAINED=/path/to/dino_salad.ckpt
```

`tools/alignment_30m/alignment_params.json`에는 로더가 사용하는 C0–T0 정렬용 30 m 평면 및 ECC 보정 매개변수가 있습니다. 모델을 로딩하기 전에 아래 명령으로 데이터 접근을 먼저 확인할 수 있습니다.

```bash
python run_ms2.py --mode check --input_modality rgbt \
  --train_seq KAIST --test_seq SNU Valley Residential Urban \
  --train_img_time nighttime --img_time nighttime \
  --datasets_folder "$DATASETS_FOLDER" --ms2_root "$MS2_ROOT"
```

## 실험 환경

실험은 Docker 이미지 `hjjeong/salad:12.1.1-devel-ubuntu22.04`의 `SALAD` Conda 환경에서 수행했습니다. 당시 컨테이너에서 확인한 주요 버전은 다음과 같습니다.

| 구성 요소 | 버전 |
| --- | --- |
| Python | 3.10.22 |
| PyTorch / CUDA | 2.1.0 / 12.1 |
| Torchvision | 0.16.0 |
| OpenCV | 4.10.0 (`opencv-python-headless==4.10.0.84`) |
| NumPy | 1.26.4 |
| xFormers | 0.0.22.post7 |
| FAISS GPU | 1.7.2 |
| PyTorch Lightning / Metric Learning | 2.1.2 / 2.3.0 |

이미지 태그의 공개 여부와 정확한 이미지 다이제스트는 확인되지 않았습니다. 저장소의 `environment.yml`은 별도로 환경을 구성하기 위한 파일이며, 이 실험 환경의 완전한 잠금 파일은 아닙니다.

## 공통 학습 및 평가 설정

두 스크립트 모두 triplet loss, 학습률 `3e-6`, 사용 중인 각 백본의 마지막 4개 DINOv2 블록 학습, 배치 크기 4, 에폭당 최대 5,000개 검색 영상, 검색 영상당 채굴한 오답 10개, 최대 50에폭, patience 5, 입력 크기 224×224, 고정된 영상 정렬을 사용합니다. 정답은 거리 10 m 이내로 정의하고, 25 m 이내 후보는 오답에서 제외합니다. 채굴과 평가에 사용하는 RGB DB 기술자는 **현재 학습 중인 모델**로 다시 추출합니다.

평가에서는 10 m 이내에 DB 영상이 없는 검색 영상도 오답으로 셉니다. 장소와 주행 구간별 R@1, R@5, R@10, R@100을 기록합니다. `best_model.pth`는 매 에폭 SNU, Valley, Residential, Urban에서 계산한 **네 장소 평균 R@1과 평균 R@5의 합**이 가장 큰 모델입니다. 따라서 이 평가 결과는 체크포인트 선택에도 사용되며, 학습 과정에서 전혀 보지 않은 최종 테스트셋의 결과로 해석하면 안 됩니다. 실행 결과는 `logs/<NAME>/<timestamp>/` 아래에 `args.json`, `run.log`, `last_model.pth`, `best_model.pth`, TensorBoard 이벤트로 저장됩니다.

학습된 체크포인트를 별도로 평가할 때는 원래 학습한 입력 종류를 지정하세요. RGB·열영상 공동 집계 모델에는 학습 당시의 cluster mass도 맞춰야 합니다.

```bash
CUDA_VISIBLE_DEVICES=0 python run_ms2.py --mode eval --input_modality rgbt \
  --cluster_mass 1.0 --resume /path/to/best_model.pth \
  --test_seq SNU Valley Residential Urban --img_time nighttime \
  --save_dir eval_joint

CUDA_VISIBLE_DEVICES=0 python run_ms2_latefusion.py --mode eval --input_modality ir \
  --resume /path/to/best_model.pth \
  --test_seq SNU Valley Residential Urban --img_time nighttime \
  --save_dir eval_ir
```

기본값과 다른 데이터 위치를 사용하면 `--datasets_folder`, `--ms2_root`도 지정하세요. STheReO 영상의 위치는 `STHEREO_ROOT`로 지정합니다. 원본 코드로 생성한 체크포인트에는 `cluster_mass` 설정이 저장되지 않으므로, 평가할 때 학습 당시 코드에서 사용한 값을 직접 명시해야 합니다. 원본 압축 파일의 RGB·열영상 경로 값은 2.5입니다.

## 파일 안내

| 파일 | 역할 |
| --- | --- |
| `run_ms2.py`, `ms2_options.py` | 공동 집계 모델 실행과 명령행 인수·설정 검증 |
| `ms2_model.py` | 독립적인 RGB·열영상 DINOv2 인코더, 공용 패치 SALAD 집계 모듈, 선택적 열영상 보조 기술자 |
| `ms2_train.py`, `ms2_eval.py` | 공동 집계 모델의 오답 채굴, triplet 학습, DB 인코딩, Recall 평가, 체크포인트 저장 |
| `run_ms2_latefusion.py`, `ms2_late_options.py` | 독립 기술자 모델 실행과 설정 |
| `ms2_late_model.py` | 각자 별도의 집계 모듈을 가진 RGB·열영상 SALAD 분기. `rgbt`는 정규화된 두 기술자를 합산 |
| `ms2_late_train.py`, `ms2_late_eval.py` | RGB 단독, 열영상 단독, 전역 기술자 결합 방식의 학습과 평가 |
| `datasets_dual.py` | 분할 `.mat` 파일·영상 로딩, 정렬된 RGB·열영상 쌍 구성, 좌표 기반 정답·오답 정의 |
| `image_alignment.py`, `tools/alignment_30m/` | 고정 보정 및 ECC 정렬, 정렬 매개변수와 독립 실행 도구 |
| `models/backbones/dinov2.py` | 마지막 Transformer 블록을 학습할 수 있는 DINOv2 백본 래퍼 |
| `models/aggregators/salad.py` | SALAD의 점수·특징 투영, dustbin, Sinkhorn 할당 |
| `scripts/run_kaist.sh` | KAIST 공동 집계 학습 실행 스크립트 |
| `scripts/train_ms2_latefusion.sh` | KAIST의 RGB·열영상·전역 기술자 결합 학습 실행 스크립트 |
| `tests/test_ms2_latefusion.py` | 독립 기술자 분기의 입력 경로, 체크포인트, gradient를 확인하는 기존 테스트 |
| `environment.yml`, `LICENSE` | 실행 환경 명세와 원 구현에서 유지한 라이선스 |

## 출처

이 코드는 Sergio Izquierdo와 Javier Civera의 [DINOv2 SALAD 구현](https://github.com/serizba/salad)을 바탕으로 수정했습니다. 최적 수송 모듈에는 `models/aggregators/salad.py`에 있던 OpenGlue 출처 표기도 유지했습니다. 데이터셋의 권리와 이용 조건은 각 데이터셋 저자에게 있으며, 이 저장소에는 영상 데이터를 배포하지 않습니다.
