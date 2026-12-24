"""Model definitions.

Why absolute error on log10(flux)? The best forecast for MAE is the conditional
median, and the median survives a log transform: median(log y) = log(median y).
So training with L1 loss on log-flux still targets the official raw MAE, while
staying numerically stable across six orders of magnitude.
"""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

SEED = 0
TREE = dict(learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, max_features=0.5, early_stopping=False, random_state=SEED)


def ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-1, 4, 11)))


def tree_median():
    return HistGradientBoostingRegressor(loss="absolute_error", **TREE)


def tree_quantile(q):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, **TREE)


def tree_mclass():
    return HistGradientBoostingClassifier(**TREE)


class SolarCNN(nn.Module):
    """Small CNN (~97k weights). Outputs [log10 flux, logit of P(>= M class)]."""

    def __init__(self, n_inputs=12, dropout=0.3):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(block(n_inputs, 24), block(24, 48), block(48, 64), block(64, 96))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(96 * 2 + n_inputs, 2))

    def forward(self, x, mask):
        h = self.body(x)
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3)), mask], 1))


def to_tensor(images_u8, mask):
    """uint8 images -> roughly [-1, 1]; missing images -> exactly 0."""
    m = torch.as_tensor(np.asarray(mask), dtype=torch.float32)
    x = torch.tensor(np.array(images_u8), dtype=torch.float32).sub_(128).div_(64)
    return x * m[:, :, None, None], m


@torch.no_grad()
def cnn_predict(model, images, mask, batch=256):
    model.eval()
    return torch.cat([model(*to_tensor(images[i:i + batch], mask[i:i + batch])) for i in range(0, len(images), batch)]).numpy()
