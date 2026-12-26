# Reproducible anomaly-detection baseline on synthetic features
# Install: pip install scikit-learn numpy
import numpy as np
from sklearn.ensemble import IsolationForest
rng=np.random.default_rng(42)
train=rng.normal(0,1,(200,2))
test=np.vstack([rng.normal(0,1,(40,2)),rng.normal(7,1,(10,2))])
model=IsolationForest(contamination=.05,random_state=42).fit(train)
pred=model.predict(test)==-1
print("Anomalies detected:",pred[-10:].sum(),"/10")
assert pred[-10:].sum()>=8
