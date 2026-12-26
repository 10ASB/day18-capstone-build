"""python practical.py [image_root]. Install torch torchvision pillow numpy scikit-learn.
Optional root must contain train, val and test, each with good and anomaly folders.
Use independent labeled splits. Without a root, generate synthetic glass bottle sketches.
"""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

torch.set_num_threads(2)
rng = np.random.default_rng(42)
weights = ResNet18_Weights.DEFAULT
net = resnet18(weights=weights)
net.fc = torch.nn.Identity()
net.eval()
transform = weights.transforms()
root = Path(sys.argv[1]) if len(sys.argv)>1 else None
seen = set()

def sketch(defect):
    im = Image.new('RGB',(256,256),'whitesmoke')
    pen = ImageDraw.Draw(im)
    x,y = map(int,rng.integers(-8,9,2))
    pen.ellipse((42+x,42+y,214+x,214+y),fill='lightcyan',outline='teal',width=10)
    pen.ellipse((68+x,68+y,188+x,188+y),outline='slategray',width=4)
    pen.ellipse((98+x,98+y,158+x,158+y),outline='cadetblue',width=3)
    if defect:
        pen.line([(128+x,45+y),(110+x,81+y),(132+x,91+y),(99+x,126+y)],fill='black',width=int(rng.integers(2,7)))
    return im

def samples(split,label,count):
    if root is None:
        for _ in range(count):
            yield sketch(label)
    else:
        folder = root / split / ['good','anomaly'][label]
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
                with Image.open(p) as im:
                    yield im.convert('RGB')

out = {'source':'synthetic sketches' if root is None else 'local labeled images'}
for split,count in [('train',32),('val',12),('test',12)]:
    inputs,labels = [],[]
    for label in [0,1]:
        for im in samples(split,label,count):
            key = hashlib.sha256(im.tobytes()).digest()
            if key in seen:
                if root is None:
                    continue
                raise ValueError('Duplicate image detected. Check splits.')
            seen.add(key)
            inputs.append(transform(im))
            labels.append(label)
    if set(labels)!={0,1}:
        raise ValueError('Both classes are required for '+split)
    with torch.inference_mode():
        features = torch.cat([net(torch.stack(inputs[i:i+16])) for i in range(0,len(inputs),16)])
    out[split] = features.numpy()
    out[split+'_y'] = np.array(labels)
    print(split,features.shape)
model = LogisticRegression(max_iter=1000).fit(out['train'],out['train_y'])
print(out['source'],'validation F1',f1_score(out['val_y'],model.predict(out['val'])))
np.savez_compressed('features.npz',**out)
