"""python practical.py /path/to/bottle
Use the original MVTec AD glass bottle folders. Install torch torchvision pillow numpy.
Keep the dataset and all generated features local. No synthetic fallback.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import Compose, Resize, ToTensor, Normalize


def extractor():
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    trunk = torch.nn.Sequential(*list(net.children())[:6])
    transform = Compose([Resize((224, 224)), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])

    @torch.inference_mode()
    def encode(images):
        low = trunk(torch.stack([transform(im.convert('RGB')) for im in images]))
        high = net.layer3(low)
        low = torch.nn.functional.avg_pool2d(low, 3, 2, 1)
        high = torch.nn.functional.avg_pool2d(high, 3, 1, 1)
        features = torch.cat([torch.nn.functional.normalize(t, dim=1) for t in (low, high)], 1)
        return features.flatten(2).transpose(1, 2).contiguous().numpy()
    return encode


def main(root):
    torch.set_num_threads(2)
    counts = {'train/good': 209, 'test/good': 20, 'test/broken_large': 20,
              'test/broken_small': 22, 'test/contamination': 21}
    paths = []
    for folder, expected in counts.items():
        files = sorted((root / folder).glob('*.png'))
        if len(files) != expected:
            raise ValueError(f'{folder}: expected {expected} PNGs, found {len(files)}')
        paths.extend(files)
    encode = extractor()
    seen, batches = set(), []
    for start in range(0, len(paths), 8):
        images = []
        for path in paths[start:start+8]:
            with Image.open(path) as im:
                image = im.convert('RGB')
            key = hashlib.sha256(image.tobytes()).digest()
            if key in seen:
                raise ValueError(f'Duplicate image: {path}')
            seen.add(key)
            images.append(image)
        batches.append(encode(images))
    features = np.concatenate(batches)
    assert features.shape == (292, 196, 384) and np.isfinite(features).all()
    order = np.random.default_rng(42).permutation(209)
    np.savez('mvtec_features.npz', reference=features[order[:169]],
             calibration=features[order[169:]], test=features[209:],
             names=[p.relative_to(root).as_posix() for p in paths[209:]])
    print('Extracted', len(seen), 'unique images. Reference 169, calibration 40, test 83.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
