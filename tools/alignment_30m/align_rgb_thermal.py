"""Apply the frozen 30m calibration+ECC correction to a C0/T0 image pair.

Dependencies: numpy, opencv-python-headless. No repository modules are imported.
All H matrices map undistorted native thermal pixels FORWARD to native RGB
pixels. Lens correction and H are composed into inverse sampling maps, so the
thermal image is interpolated once and no intermediate undistorted crop is lost.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_PARAMETERS = Path(__file__).with_name('alignment_params.json')


def _sampling_map_valid(mapping, source_wh):
    width, height = source_wh
    return (np.isfinite(mapping).all(axis=2)
            & (mapping[..., 0] >= 0) & (mapping[..., 0] <= width - 1)
            & (mapping[..., 1] >= 0) & (mapping[..., 1] <= height - 1))


def _undistorted_to_raw(pixels, K, distortion):
    """Distort pinhole pixels to obtain coordinates in the original sensor PNG."""
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T
    return cv2.projectPoints(np.ascontiguousarray(rays), np.zeros(3), np.zeros(3),
                             K, distortion)[0].reshape(-1, 2)


class FixedAligner:
    """Build maps once and reuse align() for every C0/T0 pair of this dataset.

    reference='undistorted': lens-correct RGB and align thermal to that RGB grid.
    reference='raw': preserve the original RGB grid; reproduces the existing
    STheReO gallery's native-resolution geometry. MS2 has D=0, so both coincide.

    Input RGB is OpenCV BGR uint8. Thermal is a single-channel uint8/uint16
    array, whose dtype and numeric scale are preserved by align().
    """

    def __init__(self, dataset, reference='undistorted', parameters=DEFAULT_PARAMETERS):
        if reference not in ('undistorted', 'raw'):
            raise ValueError('reference must be undistorted or raw')
        self.dataset, self.reference = dataset, reference
        all_parameters = json.loads(Path(parameters).read_text())
        if dataset not in all_parameters['datasets']:
            raise ValueError(f'Unknown dataset: {dataset}')
        self.parameters = all_parameters['datasets'][dataset]
        p = self.parameters
        self.rgb_wh, self.thermal_wh = tuple(p['rgb']['size_wh']), tuple(p['thermal']['size_wh'])
        kr, kt = np.asarray(p['rgb']['K'], float), np.asarray(p['thermal']['K'], float)
        dr, dt = np.asarray(p['rgb']['D'], float), np.asarray(p['thermal']['D'], float)
        self.H = np.asarray(p['H_thermal_to_rgb_native'], float)
        # H already includes ECC. Never apply W_ECC again.
        composed = np.asarray(p['H_calibration_native']) @ np.linalg.inv(np.asarray(p['W_ecc_native_thermal']))
        composed /= composed[2, 2]
        if not np.allclose(composed, self.H, atol=1e-10, rtol=0):
            raise ValueError('Parameter file has inconsistent calibration/ECC composition')
        width, height = self.rgb_wh
        y, x = np.mgrid[:height, :width]
        output_pixels = np.stack([x, y], -1).reshape(-1, 1, 2).astype(np.float64)
        if reference == 'raw':
            rgb_undistorted_pixels = cv2.undistortPointsIter(
                output_pixels, kr, dr, None, kr,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)).reshape(-1, 2)
            self.rgb_map = None
            rgb_valid = np.ones((height, width), bool)
        else:
            rgb_undistorted_pixels = output_pixels.reshape(-1, 2)
            mx, my = cv2.initUndistortRectifyMap(kr, dr, np.eye(3), kr,
                                               self.rgb_wh, cv2.CV_32FC1)
            self.rgb_map = np.stack([mx, my], -1)
            rgb_valid = _sampling_map_valid(self.rgb_map, self.rgb_wh)
        thermal_undistorted_pixels = cv2.perspectiveTransform(
            rgb_undistorted_pixels[:, None], np.linalg.inv(self.H)).reshape(-1, 2)
        self.thermal_map = _undistorted_to_raw(thermal_undistorted_pixels, kt, dt).reshape(
            height, width, 2).astype(np.float32)
        self.thermal_valid = _sampling_map_valid(self.thermal_map, self.thermal_wh)
        self.valid_mask = rgb_valid & self.thermal_valid

    def _check_shape(self, image, expected_wh, label):
        if image is None or image.shape[:2] != expected_wh[::-1]:
            actual = None if image is None else image.shape[:2][::-1]
            raise ValueError(f'{label}: expected original size {expected_wh}, got {actual}. '
                             'Align before resizing; these matrices are in native coordinates.')

    def warp_thermal(self, thermal):
        self._check_shape(thermal, self.thermal_wh, 'Thermal')
        if thermal.ndim != 2 or thermal.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
            raise ValueError('Thermal must be a single-channel numeric image')
        return cv2.remap(thermal, self.thermal_map[..., 0], self.thermal_map[..., 1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def align(self, rgb_bgr, thermal):
        self._check_shape(rgb_bgr, self.rgb_wh, 'RGB')
        if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise ValueError('RGB must be an OpenCV BGR image with three channels')
        if self.rgb_map is None:
            rgb_aligned = rgb_bgr.copy()
        else:
            rgb_aligned = cv2.remap(rgb_bgr, self.rgb_map[..., 0], self.rgb_map[..., 1],
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return rgb_aligned, self.warp_thermal(thermal), self.valid_mask.copy()


@lru_cache(maxsize=4)
def get_aligner(dataset, reference='undistorted', parameters=str(DEFAULT_PARAMETERS)):
    return FixedAligner(dataset, reference=reference, parameters=parameters)


def read_rgb(path, dataset):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 2:
        if dataset != 'sthereo' or image.dtype != np.uint8:
            raise ValueError('Only STheReO 8-bit Bayer input is converted automatically')
        # Same Bayer convention as the current VPR loader. BGR is used for OpenCV IO.
        image = cv2.cvtColor(image, cv2.COLOR_BAYER_RG2BGR)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Expected 8-bit RGB/BGR or original STheReO Bayer PNG')
    return image


def thermal_preview(thermal, dataset):
    """Display conversion only; align() itself never normalizes sensor values."""
    if dataset == 'ms2':
        values = np.clip(1428 / np.log(380747 / (thermal.astype(float) + 88.539) + 1)
                         - 273.15, -20, 60)
    else:
        values = thermal
    return cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot save {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['sthereo', 'ms2'])
    parser.add_argument('--rgb', required=True, type=Path)
    parser.add_argument('--thermal', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New output folder')
    parser.add_argument('--reference', choices=['undistorted', 'raw'], default='undistorted')
    parser.add_argument('--parameters', type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument('--resize', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                        help='Optional full-image resize AFTER alignment; no crop')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output folder already exists; choose a new folder')
    if args.resize is not None and min(args.resize) <= 0:
        parser.error('Resize dimensions must be positive')
    aligner = get_aligner(args.dataset, args.reference, str(args.parameters.resolve()))
    rgb = read_rgb(args.rgb, args.dataset)
    thermal = cv2.imread(str(args.thermal), cv2.IMREAD_UNCHANGED)
    if thermal is None:
        raise FileNotFoundError(args.thermal)
    rgb_aligned, ir_aligned, valid = aligner.align(rgb, thermal)
    original_preview = thermal_preview(thermal, args.dataset)
    aligned_preview = aligner.warp_thermal(original_preview)
    if args.resize is not None:
        size = tuple(args.resize)
        rgb_aligned = cv2.resize(rgb_aligned, size, interpolation=cv2.INTER_LINEAR)
        ir_aligned = cv2.resize(ir_aligned, size, interpolation=cv2.INTER_LINEAR)
        aligned_preview = cv2.resize(aligned_preview, size, interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) >= 1-1e-6
    preview_bgr = cv2.cvtColor(aligned_preview, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(rgb_aligned, .5, preview_bgr, .5, 0)
    args.output.mkdir(parents=True)
    _save(args.output/'rgb_aligned.png', rgb_aligned)
    _save(args.output/'thermal_aligned.png', ir_aligned)
    _save(args.output/'thermal_aligned_preview.png', aligned_preview)
    _save(args.output/'valid_mask.png', valid.astype(np.uint8)*255)
    _save(args.output/'overlay.png', overlay)
    tiles = []
    for label, image in [('Original RGB', rgb), ('Original thermal', original_preview),
                         ('Output RGB / '+args.reference, rgb_aligned), ('Aligned thermal', aligned_preview)]:
        image = cv2.resize(image, (672, 672), interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        header = np.full((40, 672, 3), 24, np.uint8)
        cv2.putText(header, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([header, image]))
    _save(args.output/'comparison.jpg', np.concatenate([
        np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)]))
    used = dict(dataset=args.dataset, camera_pair='C0-T0', reference=args.reference,
        plane_depth_m=30., rgb_path=str(args.rgb), thermal_path=str(args.thermal),
        input_rgb_wh=list(aligner.rgb_wh), input_thermal_wh=list(aligner.thermal_wh),
        output_wh=list(rgb_aligned.shape[:2][::-1]), thermal_dtype=str(ir_aligned.dtype),
        valid_fraction=float(valid.mean()),
        H_thermal_to_rgb_native=aligner.H.tolist(), parameters=aligner.parameters,
        implementation='One interpolation: compose lens correction and inverse H into cv2.remap.',
        reference_note='H describes undistorted native camera coordinates even when reference=raw.',
        ECC_reestimated=False, numpy_version=np.__version__, opencv_version=cv2.__version__)
    (args.output/'parameters_used.json').write_text(json.dumps(used, indent=2, ensure_ascii=False))
    print(json.dumps(dict(output=str(args.output), reference=args.reference,
        output_wh=used['output_wh'], thermal_dtype=used['thermal_dtype'],
        valid_fraction=used['valid_fraction']), indent=2))


if __name__ == '__main__':
    main()
