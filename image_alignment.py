"""Fixed C0/T0 preprocessing shared by training, mining and evaluation."""
import hashlib
import json
import logging
from pathlib import Path

import cv2

from tools.alignment_30m.align_rgb_thermal import DEFAULT_PARAMETERS, get_aligner


class PairedImageAlignment:
    """Normalize thermal in the loader first, then align at native resolution.

    Sampling maps are cached lazily inside each worker process. The frozen H
    already includes ECC; no image registration is estimated while loading.
    """

    def __init__(self, args, dataset, split):
        self.mode = 'calibration_ecc' if getattr(args, 'alignment', False) else 'none'
        self.dataset = dataset
        self.reference = 'raw'
        self.metadata = {'mode': self.mode, 'dataset': dataset}
        if self.mode == 'none':
            return
        if dataset not in ('sthereo', 'ms2'):
            raise ValueError(f'Fixed calibration+ECC parameters are unavailable for {dataset}')
        self.parameters_path = str(DEFAULT_PARAMETERS.resolve())
        contents = Path(self.parameters_path).read_bytes()
        parameters = json.loads(contents)
        if parameters.get('camera_pair') != 'C0-T0':
            raise ValueError('Alignment parameter file must describe C0-T0')
        if dataset not in parameters['datasets']:
            raise ValueError(f'Alignment parameter file is missing {dataset}')
        self.metadata.update(reference=self.reference, camera_pair='C0-T0',
            plane_depth_m=parameters['plane_depth_m'], parameters_path=self.parameters_path,
            parameters_sha256=hashlib.sha256(contents).hexdigest(),
            parameters=parameters['datasets'][dataset], ECC_reestimated=False)
        logging.info('[%s / %s] Fixed alignment: %s, reference=%s, plane=%sm, params SHA256=%s',
                     dataset, split, self.mode, self.reference,
                     self.metadata['plane_depth_m'], self.metadata['parameters_sha256'])

    def __call__(self, rgb, thermal):
        if self.mode == 'none':
            return rgb, thermal
        aligner = get_aligner(self.dataset, self.reference, self.parameters_path)
        rgb, thermal, _ = aligner.align(rgb, thermal[..., 0])
        return rgb, cv2.cvtColor(thermal, cv2.COLOR_GRAY2RGB)
