"""Run python check_features.py after practical.py to validate the local feature archive."""
from collections import Counter
from hashlib import sha256
import re
import numpy as np


def validate(path):
    seen = set()
    with np.load(path, allow_pickle=False) as data:
        validate_names(data['names'])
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
    return len(seen)


def validate_names(names):
    expected = {'good':20, 'broken_large':20, 'broken_small':22, 'contamination':21}
    if names.shape != (83,) or names.dtype.kind != 'U':
        raise ValueError('Expected 83 text paths')
    paths = names.tolist()
    if any(not re.fullmatch(r'test/[a-z_]+/[0-9]{3}[.]png', path) for path in paths):
        raise ValueError('Expected test/category/NNN.png paths')
    for path in paths:
        _, group, filename = path.split('/')
        if int(filename[:3]) >= expected.get(group, 0):
            raise ValueError(f'Unknown test image: {path}')
    counts = Counter(path.split('/')[1] for path in paths)
    if len(set(paths)) != len(paths) or counts != expected:
        raise ValueError('Unexpected test filenames or class counts')


if __name__ == '__main__':
    print('Distinct feature maps verified', validate('mvtec_features.npz'))
