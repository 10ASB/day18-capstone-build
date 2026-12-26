"""Audit a local MVTec AD glass bottle root before extraction. Run python lab.py PATH."""
import sys
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
for folder, count in [('train/good',209), ('test/good',20), ('test/broken_large',20),
                      ('test/broken_small',22), ('test/contamination',21)]:
    images = sorted((root / folder).glob('*.png'))
    assert len(images) == count, folder
    for path in images:
        with Image.open(path) as image:
            image.verify()
        if folder.startswith('test/') and folder != 'test/good':
            mask = root / 'ground_truth' / path.parent.name / (path.stem + '_mask.png')
            with Image.open(mask) as annotation:
                assert annotation.getbbox(), mask
    print(folder, count)
