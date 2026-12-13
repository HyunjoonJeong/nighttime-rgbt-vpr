RGB–Thermal C0–T0 alignment: fixed calibration + ECC, 30m reference plane
========================================================================

1. 이 폴더만 전달하면 됩니다

필수 파일:
  align_rgb_thermal.py    독립 실행 코드. 기존 연구 저장소에 의존하지 않습니다.
  alignment_params.json  K, D, 최종 H, calibration H, ECC 이동 행렬의 전체 정밀도 값.
  requirements.txt       NumPy와 OpenCV.

설치:
  python -m pip install -r requirements.txt

검증 환경: Python 3.10, OpenCV 4.13.0, NumPy 2.2.6.
정합에 GPU, PyTorch, LiDAR, 원본 calibration 폴더는 필요하지 않습니다.

2. 입력과 적용 범위

STheReO C0–T0:
  RGB:     image/stereo_left/*.png, 원본 1280×560, 8-bit Bayer.
  Thermal: image/stereo_thermal_14_left/*.png, 원본 640×512, uint16.
  Bayer 변환은 현재 연구 코드의 COLOR_BAYER_RG2RGB와 같은 관례를 사용합니다.
  파일 입출력과 함수 인터페이스는 OpenCV BGR입니다.

MS2 C0–T0:
  RGB:     sync_data/<sequence>/rgb/img_left/*.png, 1224×384.
  Thermal: sync_data/<sequence>/thr/img_left/*.png, 640×256, uint16.
  이 배포본은 이미 왜곡 보정/좌우 rectification/crop이 적용되어 D=0입니다.

원래 사용하던 RGB–Thermal pair를 넣으세요. 코드는 timestamp/pair를 바꾸지 않습니다.
이 파라미터는 C0–T0용입니다. 오른쪽 T1에는 그대로 사용할 수 없습니다.
정합 전에 224×224 등으로 resize하지 마세요. 코드가 원본 크기를 검사합니다.

3. 실행 예시

STheReO: 두 영상의 렌즈 왜곡을 제거한 RGB 좌표계로 정합:
  python align_rgb_thermal.py --dataset sthereo --rgb /path/to/C0.png --thermal /path/to/T0.png --output ./aligned_sthereo --reference undistorted

기존 STheReO 웹 뷰어처럼 RGB 원본을 유지한 좌표계로 정합:
  python align_rgb_thermal.py --dataset sthereo --rgb /path/to/C0.png --thermal /path/to/T0.png --output ./aligned_sthereo_raw_rgb --reference raw

MS2:
  python align_rgb_thermal.py --dataset ms2 --rgb /path/to/rgb/img_left/000001.png --thermal /path/to/thr/img_left/000001.png --output ./aligned_ms2

정합 후 양쪽 모두 224×224로 resize하려면 위 명령에 다음을 추가:
  --resize 224 224

출력 폴더는 새 경로를 사용합니다. 기존 폴더를 덮어쓰지 않습니다.

4. 출력 파일

  rgb_aligned.png             정합 기준 RGB. undistorted이면 왜곡 제거, raw이면 원본 유지.
  thermal_aligned.png         RGB와 같은 크기·좌표계. 원래 uint16 타입/센서 수치 스케일 유지.
  thermal_aligned_preview.png 정성 확인용 8-bit Thermal. 학습 입력 정책에 맞춰 별도 사용.
  valid_mask.png             RGB/Thermal 양쪽 모두 실제 관측된 영역, 255=유효, 0=무효.
  overlay.png                RGB와 보정 Thermal을 50%씩 중첩.
  comparison.jpg             원본 RGB/Thermal과 출력 RGB/Thermal의 2×2 비교.
  parameters_used.json        실제 사용한 H, K, D, 해상도, 출력 좌표계, 라이브러리 버전.

uint16 센서 수치를 유지한다는 것은 정규화나 온도 변환을 하지 않는다는 의미입니다.
warp에는 bilinear 보간이 있으므로 픽셀 값은 공간적으로 보간됩니다.
Preview는 기존 실험과 같은 표시 변환을 정합 전에 적용합니다:
  STheReO: 원본 Thermal의 min/max를 0..255로 변환.
  MS2: 기존 온도 변환과 -20..60도 clip 후 min/max를 0..255로 변환.
Preview의 정규화를 thermal_aligned.png에 다시 적용한 것과는 약간 다를 수 있습니다.

5. 행렬의 방향과 합성

모든 최종 H는 원본 해상도의 "왜곡을 제거한 Thermal → 왜곡을 제거한 RGB"입니다.
  [u_RGB, v_RGB, 1]^T ~ H_final @ [u_T, v_T, 1]^T

STheReO H_final (640×512 → 1280×560):
  [[1.8355184482552318, 0.0,   25.485764519468077],
   [0.0, 1.8409458498907278, -201.65071245992158],
   [0.0, 0.0, 1.0]]

MS2 H_final (640×256 → 1224×384), 표시용 수치:
  [[1.8942870520432136, -0.26906654238133776, 12.83963935957158],
   [0.018336353250883813, 1.8027911070578813, -24.62375602927214],
   [-0.000005396646464373701, -0.00043047292381821593, 1.0]]

ECC W는 calibration으로 예측한 Thermal 좌표 → 관측 Thermal 좌표입니다.
  W = [[1,0,dx], [0,1,dy], [0,0,1]]
  H_final = H_calibration @ inverse(W)

ECC dx,dy, 원본 Thermal 픽셀 기준:
  STheReO: (+19.287523838977016, -27.64431037505468)
  MS2:     (-0.5053537935018539, +3.095071792602539)

H_final에는 이미 ECC가 들어 있습니다. 실행할 때 ECC를 다시 적용하지 않습니다.
MS2는 기존 30m 실험의 98/100 성공 프레임 중앙값입니다.
50m 비교에서 쓴 동일 97장 통제용 파라미터와 구분합니다.
STheReO는 KAIST morning/afternoon 200장 중 성공한 196장의 조건별 평균을 균등 평균했습니다.
위 행렬은 반올림 표시이며, 코드는 JSON의 전체 정밀도 숫자를 사용합니다.

6. 왜 cv2.remap을 사용하는가?

STheReO 원본에는 렌즈 왜곡이 남아 있어 3×3 H만 원본 픽셀에 적용할 수 없습니다.
아래 순서로 출력 픽셀이 가져올 원본 Thermal 위치를 구합니다:
  출력 RGB 좌표
    → undistorted RGB 좌표 (reference=raw일 때만 추가 변환)
    → inverse(H_final)
    → undistorted Thermal 좌표
    → Thermal 렌즈 왜곡 모델로 원본 Thermal 샘플링 좌표 계산
    → cv2.remap

reference=undistorted에서는 RGB도 K와 D로 왜곡을 제거합니다.
왜곡 제거 시 newCameraMatrix는 원래 K이고 rectification R은 I입니다.
좌우 stereo rectification, 자동 확대, crop은 추가하지 않습니다.
이 합성은 undistort 후 warp와 같은 기하학적 변환이지만, 보간은 한 번만 합니다.
중간 Thermal undistorted 영상을 원래 크기로 잘라 저장하면서 잃는 가장자리도 피합니다.
따라서 별도로 cv2.undistort를 호출한 이미지를 이 코드에 다시 넣으면 안 됩니다.

7. 다른 데이터로더에서 사용

  import cv2
  from align_rgb_thermal import get_aligner, read_rgb

  aligner = get_aligner('sthereo', reference='undistorted')
  rgb_bgr = read_rgb('/path/to/C0.png', 'sthereo')
  thermal_u16 = cv2.imread('/path/to/T0.png', cv2.IMREAD_UNCHANGED)
  rgb_u, thermal_on_rgb, valid = aligner.align(rgb_bgr, thermal_u16)

  # 필요하면 이 다음에 두 영상을 같은 크기로 resize하고 모델 전처리를 적용합니다.
  # 많은 프레임에서 같은 aligner를 재사용하면 remap을 다시 계산하지 않습니다.

기존 뷰어 좌표계가 필요하면 reference='raw'를 선택하세요.
이는 RGB와 Thermal의 새로운 timestamp 동기화나 깊이별 정합을 수행하는 코드는 아닙니다.
30m 가상 평면과 고정 ECC 보정에 따른 전역 정합이며, 깊이에 따른 잔여 parallax는 남습니다.
