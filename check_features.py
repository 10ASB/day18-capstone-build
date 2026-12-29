"""Run python check_features.py after practical.py to validate the local feature archive."""
from collections import Counter
from hashlib import sha256
import numpy as np


def validate(path):
    seen = set()
    with np.load(path, allow_pickle=False) as data:
        for key, count in [('reference',169), ('calibration',40), ('test',83)]:
            features = data[key]
            if features.shape != (count,196,384) or not np.isfinite(features).all():
                raise ValueError(f'Invalid {key} dimensions or nonfinite values')
            for row in features:
                digest = sha256(row.tobytes()).digest()
                if digest in seen:
                    raise ValueError(f'Duplicate feature map in {key}')
                seen.add(digest)
            # Two unit-normalized feature blocks yield a squared norm of two.
            # A large layer can hide a zero layer when only the total is checked.
            for block in (features[:, :, :128], features[:, :, 128:]):
                norms = np.einsum('npc,npc->np', block, block)
                if not np.allclose(norms, 1, atol=1e-5):
                    raise ValueError(f'Unexpected feature scaling in {key}')
        names = data['names'].tolist()
        counts = Counter(name.split('/')[1] for name in names)
        expected = {'good':20, 'broken_large':20, 'broken_small':22, 'contamination':21}
        if len(set(names)) != 83 or counts != expected:
            raise ValueError('Unexpected test filenames or class counts')
    return len(seen)


if __name__ == '__main__':
    print('Distinct feature maps verified', validate('mvtec_features.npz'))
