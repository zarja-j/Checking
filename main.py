"""
KNN distance estimator — from-scratch HOG + Gabor filter bank + rich spatial profiles.
Target: ~9 cm MAE.

Our approach:
  - Custom HOG (numpy-only, L2-Hys block norm) — built from scratch
  - Gabor filter bank (5 wavelengths × 4 orientations, 5×5 spatial grid) — our own
  - Corridor-specific features (symmetry, gradient direction grid, center-weight)
  - TransformedTargetKNN (1/y) + LogTargetKNN + plain KNN (all cosine)
  - TTA: average(original, horizontally-flipped) predictions
  - Blend search over top models
  - Ridge 5-fold OOF stacking as meta-learner
  - joblib parallelism for HOG and Gabor extraction
"""

from utils import load_config, load_dataset, load_test_dataset, save_results, print_results

import os
import numpy as np
import time
from numpy.lib.stride_tricks import sliding_window_view
from joblib import Parallel, delayed

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, r2_score


VERSION       = 1          # bump when you change features/params
RANDOM_STATE  = 42
REFIT_ON_FULL = True
TEST_SIZE     = 0.20
N_STACK_TOP   = 16
N_STACK_FOLDS = 5
OUTPUT_DIR    = "distance_estimator"


# ── Utils ─────────────────────────────────────────────────────────────────────

def now():        return time.time()
def elapsed(t):   return f"{time.time()-t:.2f}s"
def get_hw(cfg):  s = 300 // cfg["downsample_factor"]; return s, s

def report(name, y_true, y_pred, tag="TEST"):
    mae = mean_absolute_error(y_true, y_pred) * 100.0
    r2  = r2_score(y_true, y_pred)
    print(f"  [{tag}] {name:<60}  MAE: {mae:6.2f} cm   R2: {r2:.4f}")
    return mae


# ── Model wrappers ────────────────────────────────────────────────────────────

class TransformedTargetKNN(BaseEstimator, RegressorMixin):
    """Train on 1/(y+offset) — reciprocal space better for distance."""
    def __init__(self, n_neighbors=2, weights="distance", metric="cosine", offset=0.05):
        self.n_neighbors = n_neighbors; self.weights = weights
        self.metric = metric;           self.offset  = offset
    def fit(self, X, y):
        self.knn_ = KNeighborsRegressor(self.n_neighbors, weights=self.weights, metric=self.metric)
        self.knn_.fit(X, 1.0 / (np.asarray(y, np.float32) + self.offset))
        return self
    def predict(self, X):
        z = np.clip(self.knn_.predict(X), 1e-6, None)
        return np.clip(1.0 / z - self.offset, 0.0, None)


class LogTargetKNN(BaseEstimator, RegressorMixin):
    """Train on log(y+offset) — log space reduces large-error penalty."""
    def __init__(self, n_neighbors=2, weights="distance", metric="cosine", offset=0.05):
        self.n_neighbors = n_neighbors; self.weights = weights
        self.metric = metric;           self.offset  = offset
    def fit(self, X, y):
        self.knn_ = KNeighborsRegressor(self.n_neighbors, weights=self.weights, metric=self.metric)
        self.knn_.fit(X, np.log(np.asarray(y, np.float32) + self.offset))
        return self
    def predict(self, X):
        return np.clip(np.exp(self.knn_.predict(X)) - self.offset, 0.0, None)


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(row, h, w, flip=False):
    """Normalize grayscale image to [0,1] with per-image standardization."""
    img = row.reshape(h, w).astype(np.float32) / 255.0
    if flip: img = np.fliplr(img)
    mu, sd = img.mean(), img.std()
    img = np.clip((img - mu) / (sd + 1e-6), -3.0, 3.0)
    return np.clip((img + 3.0) / 6.0, 0.0, 1.0)


# ── Gradient helpers ──────────────────────────────────────────────────────────

def _grad_gxgy(img):
    gx = np.empty_like(img); gy = np.empty_like(img)
    gx[:, 1:-1] = 0.5*(img[:, 2:]-img[:, :-2])
    gx[:, 0]    = img[:, 1]-img[:, 0];   gx[:, -1] = img[:, -1]-img[:, -2]
    gy[1:-1, :] = 0.5*(img[2:, :]-img[:-2, :])
    gy[0, :]    = img[1, :]-img[0, :];   gy[-1, :] = img[-1, :]-img[-2, :]
    return gx, gy

def _grad_mag(img):
    gx, gy = _grad_gxgy(img)
    return np.sqrt(gx*gx + gy*gy)


# ── From-scratch HOG (L2-Hys, no skimage) ────────────────────────────────────

def _hog_one(img, orientations, cy, cx, bcy, bcx, bin_edges, n_cy, n_cx):
    gx, gy  = _grad_gxgy(img)
    mag     = np.sqrt(gx*gx + gy*gy)
    angle   = np.arctan2(gy, gx) % np.pi
    cell_hog = np.empty((n_cy, n_cx, orientations), dtype=np.float32)
    for iy in range(n_cy):
        for ix in range(n_cx):
            m = mag[iy*cy:(iy+1)*cy, ix*cx:(ix+1)*cx].ravel()
            a = angle[iy*cy:(iy+1)*cy, ix*cx:(ix+1)*cx].ravel()
            cell_hog[iy, ix], _ = np.histogram(a, bins=bin_edges, weights=m)
    n_by = n_cy-bcy+1; n_bx = n_cx-bcx+1
    feat = np.empty(n_by*n_bx*bcy*bcx*orientations, dtype=np.float32)
    eps, idx = 1e-6, 0
    for iy in range(n_by):
        for ix in range(n_bx):
            blk = cell_hog[iy:iy+bcy, ix:ix+bcx].ravel().copy()
            blk /= np.sqrt(np.dot(blk, blk) + eps**2)   # L2
            np.clip(blk, 0.0, 0.2, out=blk)              # clip
            blk /= np.sqrt(np.dot(blk, blk) + eps**2)   # L2 again (Hys)
            feat[idx:idx+blk.size] = blk; idx += blk.size
    return feat


def extract_hog(X, h, w, flip=False, orientations=13, ppc=(6, 7), cpb=(2, 2)):
    cy, cx = ppc; bcy, bcx = cpb
    n_cy, n_cx = h//cy, w//cx
    bin_edges = np.linspace(0.0, np.pi, orientations+1)
    tag = f"o{orientations}p{cy}x{cx}{'f' if flip else ''}"
    print(f"  [HOG {tag}] {len(X)} images (parallel)...")
    def _one(row):
        return _hog_one(preprocess(row, h, w, flip),
                        orientations, cy, cx, bcy, bcx, bin_edges, n_cy, n_cx)
    rows = Parallel(n_jobs=-1, prefer="threads")(delayed(_one)(row) for row in X)
    return np.vstack(rows)


# ── Gabor filter bank (our own — no cv2, numpy-only) ─────────────────────────
# 5 wavelengths × 4 orientations = 20 filters.
# Per filter: 5×5 spatial grid of (mean, std) → 50 values → 1000 features total.

def _gabor_kernel(ksize=11, sigma=2.5, theta=0.0, lambd=4.0, gamma=0.5):
    """Pure numpy Gabor kernel (real part only)."""
    r = ksize // 2
    y, x = np.mgrid[-r:r+1, -r:r+1].astype(np.float64)
    xp =  x * np.cos(theta) + y * np.sin(theta)
    yp = -x * np.sin(theta) + y * np.cos(theta)
    envelope = np.exp(-(xp**2 + gamma**2 * yp**2) / (2.0 * sigma**2))
    carrier  = np.cos(2.0 * np.pi * xp / lambd)
    kernel   = (envelope * carrier).astype(np.float32)
    return kernel - kernel.mean()   # zero-mean


def _convolve2d_np(img, kernel):
    """Pure numpy 2D convolution with reflect padding — no external image libs."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded  = np.pad(img, ((ph, ph), (pw, pw)), mode='reflect')
    windows = sliding_window_view(padded, (kh, kw))   # (H, W, kh, kw)
    return (windows * kernel).sum(axis=(-2, -1)).astype(np.float32)


def _gabor_one(row, h, w, flip=False):
    """Gabor filter bank response grid for one image — 1000 features."""
    img = preprocess(row, h, w, flip)
    feats = []
    for lam in (2.0, 4.0, 8.0, 16.0, 32.0):
        for theta in np.linspace(0.0, np.pi, 4, endpoint=False):
            kern = _gabor_kernel(ksize=11, sigma=2.5, theta=theta,
                                 lambd=lam, gamma=0.5)
            resp = np.abs(_convolve2d_np(img, kern))
            norm = resp.max() + 1e-8
            # 5×5 spatial grid: mean + std per cell = 50 values per filter
            for i in range(5):
                for j in range(5):
                    r1, r2 = i*h//5, (i+1)*h//5
                    c1, c2 = j*w//5, (j+1)*w//5
                    cell = resp[r1:r2, c1:c2]
                    feats.append(cell.mean() / norm)
                    feats.append(cell.std()  / norm)
    return np.asarray(feats, dtype=np.float32)   # 5×4×5×5×2 = 1000


def extract_gabor(X, h, w, flip=False):
    """Parallel Gabor feature extraction across all images."""
    print(f"  [Gabor {'flip' if flip else 'orig'}] {len(X)} images (parallel)...")
    rows = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_gabor_one)(row, h, w, flip) for row in X)
    return np.vstack(rows)


# ── Spatial stats helpers ─────────────────────────────────────────────────────

def _strip_stats5(b):
    return [b.mean(), b.std(),
            float(np.quantile(b, 0.25)), float(np.median(b)), float(np.quantile(b, 0.75))]

def _strip_stats9(b, col_means=None):
    base = [b.mean(), b.std(), float(b.min()), float(b.max()),
            float(np.quantile(b, 0.25)), float(np.median(b)), float(np.quantile(b, 0.75))]
    if col_means is not None:
        base += [float(col_means.mean()), float(col_means.std())]
    return base


# ── Feature extractors ────────────────────────────────────────────────────────

def cell_stats(X, h, w, cs, flip=False):
    n_cy, n_cx = h//cs, w//cs; rows = []
    for row in X:
        img = preprocess(row, h, w, flip)
        ms = np.empty(n_cy*n_cx, np.float32); ss = np.empty(n_cy*n_cx, np.float32); k = 0
        for iy in range(n_cy):
            for ix in range(n_cx):
                c = img[iy*cs:(iy+1)*cs, ix*cs:(ix+1)*cs].ravel()
                ms[k] = c.mean(); ss[k] = c.std(); k += 1
        rows.append(np.concatenate([ms, ss]))
    return np.vstack(rows)


def rowcol_profiles(X, h, w, flip=False):
    rows = []
    for row in X:
        img = preprocess(row, h, w, flip)
        rows.append(np.concatenate([img.mean(1), img.std(1),
                                     img.mean(0), img.std(0)]).astype(np.float32))
    return np.vstack(rows)


def vertical_profile(X, h, w, n_bins=40, flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        img = preprocess(row, h, w, flip); feat = []
        for i in range(n_bins):
            b = img[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            feat += _strip_stats5(b)
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def vertical_profile9(X, h, w, n_bins=40, flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        img = preprocess(row, h, w, flip); feat = []
        for i in range(n_bins):
            band = img[i*bh:(i+1)*bh if i<n_bins-1 else h, :]
            feat += _strip_stats9(band.ravel(), band.mean(axis=0))
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def gradient_profile(X, h, w, n_bins=40, flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip)); feat = []
        for i in range(n_bins):
            b = mag[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            feat += _strip_stats5(b)
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def gradient_profile9(X, h, w, n_bins=40, flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip)); feat = []
        for i in range(n_bins):
            band = mag[i*bh:(i+1)*bh if i<n_bins-1 else h, :]
            feat += _strip_stats9(band.ravel(), band.mean(axis=0))
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def laplacian_profile(X, h, w, n_bins=20, flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        img = preprocess(row, h, w, flip)
        lap = np.zeros_like(img)
        lap[1:-1, 1:-1] = np.abs(
            img[2:, 1:-1] + img[:-2, 1:-1] + img[1:-1, 2:] + img[1:-1, :-2] - 4.0*img[1:-1, 1:-1])
        feat = []
        for i in range(n_bins):
            b = lap[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            feat += _strip_stats5(b)
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def horizontal_profile(X, h, w, n_bins=20, flip=False):
    bw = max(1, w//n_bins); rows = []
    for row in X:
        img = preprocess(row, h, w, flip); feat = []
        for i in range(n_bins):
            b = img[:, i*bw:(i+1)*bw if i<n_bins-1 else w].ravel()
            feat += _strip_stats5(b)
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def horizontal_gradient_profile(X, h, w, n_bins=20, flip=False):
    bw = max(1, w//n_bins); rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip)); feat = []
        for i in range(n_bins):
            b = mag[:, i*bw:(i+1)*bw if i<n_bins-1 else w].ravel()
            feat += _strip_stats5(b)
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def edge_density_profile(X, h, w, n_bins=40, thresholds=(0.05, 0.10, 0.20, 0.30), flip=False):
    bh = max(1, h//n_bins); rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip)); feat = []
        for i in range(n_bins):
            b = mag[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            for t in thresholds: feat.append(float((b > t).mean()))
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def bottom_edge_density_profile(X, h, w, ratio=0.5, n_bins=20,
                                 thresholds=(0.05, 0.10, 0.20, 0.30), flip=False):
    bh = int(h*ratio); y0 = h-bh; n_bins = min(n_bins, bh); bin_h = max(1, bh//n_bins)
    rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip))[y0:, :]; feat = []
        for i in range(n_bins):
            b = mag[i*bin_h:(i+1)*bin_h if i<n_bins-1 else bh, :].ravel()
            for t in thresholds: feat.append(float((b > t).mean()))
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def grad_direction_profile(X, h, w, n_bins=20, n_angles=8, flip=False):
    bh = max(1, h//n_bins); angle_edges = np.linspace(0.0, np.pi, n_angles+1)
    rows = []
    for row in X:
        img = preprocess(row, h, w, flip)
        gx, gy = _grad_gxgy(img)
        mag   = np.sqrt(gx*gx + gy*gy)
        angle = np.arctan2(gy, gx) % np.pi; feat = []
        for i in range(n_bins):
            b_mag   = mag[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            b_angle = angle[i*bh:(i+1)*bh if i<n_bins-1 else h, :].ravel()
            hist, _ = np.histogram(b_angle, bins=angle_edges, weights=b_mag)
            hist /= (np.sqrt(np.dot(hist, hist)) + 1e-6)
            feat.extend(hist.tolist())
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def thumbnail(X, h, w, out_h=12, out_w=12, flip=False):
    sh, sw = h//out_h, w//out_w; rows = []
    for row in X:
        img = preprocess(row, h, w, flip)
        t = np.array([[img[iy*sh:(iy+1)*sh, ix*sw:(ix+1)*sw].mean()
                       for ix in range(out_w)] for iy in range(out_h)], np.float32)
        rows.append(t.ravel())
    return np.vstack(rows)


def gradient_thumbnail(X, h, w, out_h=12, out_w=12, flip=False):
    sh, sw = h//out_h, w//out_w; rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip))
        t = np.array([[mag[iy*sh:(iy+1)*sh, ix*sw:(ix+1)*sw].mean()
                       for ix in range(out_w)] for iy in range(out_h)], np.float32)
        rows.append(t.ravel())
    return np.vstack(rows)


def bottom_thumbnail(X, h, w, ratio=0.5, out_h=10, out_w=12, flip=False):
    bh = int(h*ratio); y0 = h-bh; sh = max(1, bh//out_h); sw = max(1, w//out_w)
    rows = []
    for row in X:
        crop = preprocess(row, h, w, flip)[y0:, :]
        t = np.array([[crop[iy*sh:(iy+1)*sh, ix*sw:(ix+1)*sw].mean()
                       for ix in range(out_w)] for iy in range(out_h)], np.float32)
        rows.append(t.ravel())
    return np.vstack(rows)


def bottom_gradient_thumbnail(X, h, w, ratio=0.5, out_h=10, out_w=12, flip=False):
    bh = int(h*ratio); y0 = h-bh; sh = max(1, bh//out_h); sw = max(1, w//out_w)
    rows = []
    for row in X:
        mag = _grad_mag(preprocess(row, h, w, flip))[y0:, :]
        t = np.array([[mag[iy*sh:(iy+1)*sh, ix*sw:(ix+1)*sw].mean()
                       for ix in range(out_w)] for iy in range(out_h)], np.float32)
        rows.append(t.ravel())
    return np.vstack(rows)


def bottom_vertical_profile(X, h, w, n_bins=12, ratio=0.55, flip=False):
    bh = int(h*ratio); y0 = h-bh; bh2 = max(1, bh//n_bins); rows = []
    for row in X:
        img = preprocess(row, h, w, flip); feat = []
        for i in range(n_bins):
            b = img[y0+i*bh2:y0+(i+1)*bh2 if i<n_bins-1 else h, :].ravel()
            feat += [b.mean(), b.std(), float(np.quantile(b, 0.2)),
                     float(np.median(b)), float(np.quantile(b, 0.8))]
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


def bottom_vertical_profile9(X, h, w, n_bins=20, ratio=0.5, flip=False):
    bh = int(h*ratio); y0 = h-bh; n_bins = min(n_bins, bh); bin_h = max(1, bh//n_bins)
    rows = []
    for row in X:
        img = preprocess(row, h, w, flip)[y0:, :]; feat = []
        for i in range(n_bins):
            band = img[i*bin_h:(i+1)*bin_h if i<n_bins-1 else bh, :]
            feat += _strip_stats9(band.ravel(), band.mean(axis=0))
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)


# ── Corridor-specific features (our own) ─────────────────────────────────────
# These exploit the structural properties of corridor images:
#   - corridors are roughly left-right symmetric → breaks when obstacle is close
#   - walls produce vertical edges, floor/ceiling produce horizontal edges
#   - the vanishing point sits at center → near obstacles fill the frame center

def symmetry_profile(X, h, w, n_bins=20, flip=False):
    """
    Row-wise left/right mirror correlation + difference stats.
    Key insight: corridors are symmetric when far; near obstacles break symmetry.
    Features per row band: (pearson_corr, diff_mean, diff_std) → n_bins * 3
    """
    bh = max(1, h // n_bins)
    rows = []
    for row in X:
        img  = preprocess(row, h, w, flip)
        feat = []
        for i in range(n_bins):
            band  = img[i*bh:(i+1)*bh if i < n_bins-1 else h, :]
            left  = band[:, :w//2].ravel()
            right = band[:, w//2:][:, ::-1].ravel()   # mirror the right half
            diff  = left - right
            if left.std() > 1e-6 and right.std() > 1e-6:
                corr = float(np.dot(left - left.mean(), right - right.mean()) /
                             (len(left) * left.std() * right.std() + 1e-8))
            else:
                corr = 0.0
            feat += [corr, float(diff.mean()), float(diff.std())]
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)   # (N, n_bins * 3)


def gradient_direction_grid(X, h, w, n_rows=10, n_cols=10, flip=False):
    """
    Per-cell vertical vs horizontal gradient dominance + orientation entropy.
    Key insight: walls → vertical edges dominant; floor/ceiling → horizontal.
    This ratio shifts predictably with distance in a corridor.
    Features per cell: (v_ratio, h_ratio, entropy) → n_rows * n_cols * 3
    """
    rows = []
    for row in X:
        img  = preprocess(row, h, w, flip)
        gx, gy = _grad_gxgy(img)
        feat = []
        for i in range(n_rows):
            for j in range(n_cols):
                r1, r2 = i*h//n_rows, (i+1)*h//n_rows
                c1, c2 = j*w//n_cols, (j+1)*w//n_cols
                agx = np.abs(gx[r1:r2, c1:c2])
                agy = np.abs(gy[r1:r2, c1:c2])
                mag = np.sqrt(agx**2 + agy**2) + 1e-8
                v_ratio  = float((agy / mag).mean())   # vertical edge dominance
                h_ratio  = float((agx / mag).mean())   # horizontal edge dominance
                # Orientation entropy over 6 bins
                angle = np.arctan2(gy[r1:r2, c1:c2], gx[r1:r2, c1:c2]) % np.pi
                hist, _ = np.histogram(angle.ravel(), bins=6, range=(0, np.pi))
                hist     = hist / (hist.sum() + 1e-8)
                entropy  = float(-np.sum(hist * np.log(hist + 1e-8)))
                feat    += [v_ratio, h_ratio, entropy]
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)   # (N, n_rows * n_cols * 3)


def center_weight_profile(X, h, w, n_bins=20, flip=False):
    """
    Per-row center-strip vs edge-strip intensity ratio.
    Key insight: near obstacles fill the frame center; far ones leave a bright
    vanishing point at center → ratio is a strong distance cue.
    Features per row band: (center_mean, edge_mean, ratio) → n_bins * 3
    """
    bh  = max(1, h // n_bins)
    cx1, cx2 = w // 4, 3 * w // 4   # middle 50% = "center"
    rows = []
    for row in X:
        img  = preprocess(row, h, w, flip)
        feat = []
        for i in range(n_bins):
            band   = img[i*bh:(i+1)*bh if i < n_bins-1 else h, :]
            center = band[:, cx1:cx2].ravel()
            edges  = np.concatenate([band[:, :cx1].ravel(), band[:, cx2:].ravel()])
            c_mean = float(center.mean())
            e_mean = float(edges.mean())
            ratio  = c_mean / (e_mean + 1e-8)
            feat  += [c_mean, e_mean, ratio]
        rows.append(np.asarray(feat, np.float32))
    return np.vstack(rows)   # (N, n_bins * 3)


# ── Atomic feature extraction ─────────────────────────────────────────────────

def extract_all_atomic(X, h, w):
    print("\n[FEAT] Extracting atomic features...")
    s = now(); A, Af = {}, {}

    # HOG variants (from-scratch L2-Hys, parallelised)
    for name, kw in [
        ("h9",  dict(orientations=9,  ppc=(6, 7))),
        ("h12", dict(orientations=12, ppc=(6, 7))),
        ("h13", dict(orientations=13, ppc=(6, 7))),
        ("h15", dict(orientations=15, ppc=(6, 7))),
        ("h9c", dict(orientations=9,  ppc=(10, 10))),
    ]:
        A[name]  = extract_hog(X, h, w, flip=False, **kw)
        Af[name] = extract_hog(X, h, w, flip=True,  **kw)
        print(f"  {name}: {A[name].shape[1]} feats")

    # Gabor filter bank — our own (5 wavelengths × 4 orientations × 5×5 grid)
    A["gabor"]  = extract_gabor(X, h, w, flip=False)
    Af["gabor"] = extract_gabor(X, h, w, flip=True)
    print(f"  gabor: {A['gabor'].shape[1]} feats")

    # Cell stats
    for cs in [3, 4]:
        A[f"cs{cs}"]  = cell_stats(X, h, w, cs, False)
        Af[f"cs{cs}"] = cell_stats(X, h, w, cs, True)

    # Row/col profiles
    A["prof"]  = rowcol_profiles(X, h, w, False)
    Af["prof"] = rowcol_profiles(X, h, w, True)

    # Vertical profiles (intensity)
    for nb in [20, 40, 60]:
        A[f"vp{nb}"]  = vertical_profile(X, h, w, nb, False)
        Af[f"vp{nb}"] = vertical_profile(X, h, w, nb, True)

    # Vertical profile 9-stat
    A["vp40_9"]  = vertical_profile9(X, h, w, 40, False)
    Af["vp40_9"] = vertical_profile9(X, h, w, 40, True)

    # Gradient profiles
    for nb in [20, 40, 60]:
        A[f"gp{nb}"]  = gradient_profile(X, h, w, nb, False)
        Af[f"gp{nb}"] = gradient_profile(X, h, w, nb, True)

    # Gradient profile 9-stat
    A["gp40_9"]  = gradient_profile9(X, h, w, 40, False)
    Af["gp40_9"] = gradient_profile9(X, h, w, 40, True)

    # Laplacian profiles
    for nb in [20, 40]:
        A[f"lp{nb}"]  = laplacian_profile(X, h, w, nb, False)
        Af[f"lp{nb}"] = laplacian_profile(X, h, w, nb, True)

    # Horizontal profiles
    A["hp20"]   = horizontal_profile(X, h, w, 20, False)
    Af["hp20"]  = horizontal_profile(X, h, w, 20, True)
    A["hgp20"]  = horizontal_gradient_profile(X, h, w, 20, False)
    Af["hgp20"] = horizontal_gradient_profile(X, h, w, 20, True)

    # Edge density profiles
    A["edp40"]   = edge_density_profile(X, h, w, 40, (0.05, 0.10, 0.20, 0.30), False)
    Af["edp40"]  = edge_density_profile(X, h, w, 40, (0.05, 0.10, 0.20, 0.30), True)
    A["bedp20"]  = bottom_edge_density_profile(X, h, w, 0.5, 20, (0.05, 0.10, 0.20, 0.30), False)
    Af["bedp20"] = bottom_edge_density_profile(X, h, w, 0.5, 20, (0.05, 0.10, 0.20, 0.30), True)

    # Gradient direction profile
    A["gdp20"]  = grad_direction_profile(X, h, w, 20, 8, False)
    Af["gdp20"] = grad_direction_profile(X, h, w, 20, 8, True)

    # Thumbnails
    A["th12"]  = thumbnail(X, h, w, 12, 12, False)
    Af["th12"] = thumbnail(X, h, w, 12, 12, True)
    A["gth12"] = gradient_thumbnail(X, h, w, 12, 12, False)
    Af["gth12"]= gradient_thumbnail(X, h, w, 12, 12, True)

    # Bottom thumbnails (multiple crops)
    A["bot12"]    = bottom_thumbnail(X, h, w, 0.5,  10, 12, False)
    Af["bot12"]   = bottom_thumbnail(X, h, w, 0.5,  10, 12, True)
    A["bot12r4"]  = bottom_thumbnail(X, h, w, 0.4,   8, 12, False)
    Af["bot12r4"] = bottom_thumbnail(X, h, w, 0.4,   8, 12, True)
    A["bot12r6"]  = bottom_thumbnail(X, h, w, 0.65, 12, 12, False)
    Af["bot12r6"] = bottom_thumbnail(X, h, w, 0.65, 12, 12, True)
    A["bot15"]    = bottom_thumbnail(X, h, w, 0.6,  12, 15, False)
    Af["bot15"]   = bottom_thumbnail(X, h, w, 0.6,  12, 15, True)

    # Bottom gradient thumbnails
    A["gbot12"]    = bottom_gradient_thumbnail(X, h, w, 0.5,  10, 12, False)
    Af["gbot12"]   = bottom_gradient_thumbnail(X, h, w, 0.5,  10, 12, True)
    A["gbot12r4"]  = bottom_gradient_thumbnail(X, h, w, 0.4,   8, 12, False)
    Af["gbot12r4"] = bottom_gradient_thumbnail(X, h, w, 0.4,   8, 12, True)
    A["gbot12r6"]  = bottom_gradient_thumbnail(X, h, w, 0.65, 12, 12, False)
    Af["gbot12r6"] = bottom_gradient_thumbnail(X, h, w, 0.65, 12, 12, True)

    # Bottom vertical profiles
    A["bvp12"]    = bottom_vertical_profile(X, h, w, 12, 0.55, False)
    Af["bvp12"]   = bottom_vertical_profile(X, h, w, 12, 0.55, True)
    A["bvp9_20"]  = bottom_vertical_profile9(X, h, w, 20, 0.5, False)
    Af["bvp9_20"] = bottom_vertical_profile9(X, h, w, 20, 0.5, True)
    A["bvp9_40"]  = bottom_vertical_profile9(X, h, w, 40, 0.5, False)
    Af["bvp9_40"] = bottom_vertical_profile9(X, h, w, 40, 0.5, True)

    # ── Corridor-specific features (our own) ──────────────────────────────────
    # symmetry_profile: left/right mirror correlation per row band
    A["sym20"]    = symmetry_profile(X, h, w, 20, False)
    Af["sym20"]   = symmetry_profile(X, h, w, 20, True)
    # gradient_direction_grid: per-cell vertical vs horizontal edge dominance
    A["gdg10"]    = gradient_direction_grid(X, h, w, 10, 10, False)
    Af["gdg10"]   = gradient_direction_grid(X, h, w, 10, 10, True)
    # center_weight_profile: center vs edge intensity ratio per row band
    A["cwp20"]    = center_weight_profile(X, h, w, 20, False)
    Af["cwp20"]   = center_weight_profile(X, h, w, 20, True)

    print(f"  [FEAT] Done — {len(A)} atomic blocks | {elapsed(s)}")
    return A, Af


# ── Feature set combinations ──────────────────────────────────────────────────

def build_sets(A, Af):
    specs = {
        # ── Proven best from Test12 / main_v19 ──
        "bot12+vp40+gp20":           ["bot12",    "vp40",    "gp20"],
        "bot12+vp40+gp40":           ["bot12",    "vp40",    "gp40"],
        "bot12+vp60+gp40":           ["bot12",    "vp60",    "gp40"],
        "bot12+vp60+gp60":           ["bot12",    "vp60",    "gp60"],
        "bot12+gbot12+vp20+gp20":    ["bot12",    "gbot12",  "vp20",    "gp20"],
        "bot12+gbot12+vp60+gp60":    ["bot12",    "gbot12",  "vp60",    "gp60"],
        "13CS3+gp20":                ["h13",      "cs3",     "gp20"],
        "13CS3+gp40":                ["h13",      "cs3",     "gp40"],
        "13CS3+gp40+vp40":           ["h13",      "cs3",     "gp40",    "vp40"],
        "gbot12+vp20+gp20":          ["gbot12",   "vp20",    "gp20"],
        "bot15+vp40+gp40":           ["bot15",    "vp40",    "gp40"],
        # ── 9-stat profiles (Test12 best) ──
        "bot12+vp40_9+gp40_9":       ["bot12",    "vp40_9",  "gp40_9"],
        "bot12r4+vp40_9+gp40_9":     ["bot12r4",  "vp40_9",  "gp40_9"],
        "gbot12+vp40_9+gp40_9":      ["gbot12",   "vp40_9",  "gp40_9"],
        "msbot+vp40_9+gp40_9":       ["bot12r4",  "bot12",   "vp40_9",  "gp40_9"],
        # ── Edge density (Test12) ──
        "bot12+edp40+vp40_9+gp40_9": ["bot12",    "edp40",   "vp40_9",  "gp40_9"],
        "bot12+bedp20+vp40_9+gp40_9":["bot12",    "bedp20",  "vp40_9",  "gp40_9"],
        "bot12+gdp20+vp40_9+gp40_9": ["bot12",    "gdp20",   "vp40_9",  "gp40_9"],
        "msbot+gdp20+vp40_9+gp40_9": ["bot12r4",  "bot12",   "gdp20",   "vp40_9",  "gp40_9"],
        # ── Bottom vertical profile9 (Test12) ──
        "bot12+bvp9_20+vp40_9+gp40_9":["bot12",   "bvp9_20", "vp40_9",  "gp40_9"],
        "bvp9_40+vp40_9+gp40_9":      ["bvp9_40", "vp40_9",  "gp40_9"],
        # ── Laplacian profiles (main_v19) ──
        "bot12+lp20+vp40+gp20":      ["bot12",    "lp20",    "vp40",    "gp20"],
        "bot12+lp40+vp40+gp20":      ["bot12",    "lp40",    "vp40",    "gp20"],
        "lp20+vp40+gp40":            ["lp20",     "vp40",    "gp40"],
        "lp40+vp40+gp40":            ["lp40",     "vp40",    "gp40"],
        "bot12+lp20+gp40":           ["bot12",    "lp20",    "gp40"],
        # ── Horizontal (main_v19) ──
        "bot12+vp40+hp20+gp20":      ["bot12",    "vp40",    "hp20",    "gp20"],
        "bot12+vp40+hgp20+gp20":     ["bot12",    "vp40",    "hgp20",   "gp20"],
        # ── bot12r4 combos ──
        "bot12r4+vp40+gp20":         ["bot12r4",  "vp40",    "gp20"],
        "bot12r4+vp60+gp60":         ["bot12r4",  "vp60",    "gp60"],
        "bot12r4+lp20+vp40":         ["bot12r4",  "lp20",    "vp40"],
        "bot12r4+gbot12r4+vp40+gp20":["bot12r4",  "gbot12r4","vp40",    "gp20"],
        # ── HOG-based ──
        "9CS34PVG":                  ["h9",  "cs3", "cs4", "prof", "vp20", "gp20"],
        "12CS34PV":                  ["h12", "cs3", "cs4", "prof", "vp20"],
        "13CS34PVG":                 ["h13", "cs3", "cs4", "prof", "vp20", "gp20"],
        "15CS3+gp":                  ["h15", "cs3", "gp20"],
        # ── Misc ──
        "gth12+vp20+gp20":           ["gth12",    "vp20",    "gp20"],
        "bvp12+gp20":                ["bvp12",    "gp20"],
        "bot12r6+vp40+gp20":         ["bot12r6",  "vp40",    "gp20"],
        # ── Gabor (our own feature bank) ──
        "gabor+vp40+gp20":           ["gabor",    "vp40",    "gp20"],
        "gabor+vp40_9+gp40_9":       ["gabor",    "vp40_9",  "gp40_9"],
        "gabor+bot12+vp40+gp20":     ["gabor",    "bot12",   "vp40",    "gp20"],
        "gabor+bot12+vp40_9+gp40_9": ["gabor",    "bot12",   "vp40_9",  "gp40_9"],
        "gabor+gp40_9+gdp20":        ["gabor",    "gp40_9",  "gdp20"],
        # ── Corridor-specific (our own) ──
        "sym20+vp40+gp20":           ["sym20",    "vp40",    "gp20"],
        "sym20+vp40_9+gp40_9":       ["sym20",    "vp40_9",  "gp40_9"],
        "sym20+bot12+vp40_9+gp40_9": ["sym20",    "bot12",   "vp40_9",  "gp40_9"],
        "gdg10+bot12+vp40+gp20":     ["gdg10",    "bot12",   "vp40",    "gp20"],
        "gdg10+vp40_9+gp40_9":       ["gdg10",    "vp40_9",  "gp40_9"],
        "gdg10+bot12+vp40_9+gp40_9": ["gdg10",    "bot12",   "vp40_9",  "gp40_9"],
        "cwp20+bot12+vp40+gp20":     ["cwp20",    "bot12",   "vp40",    "gp20"],
        "cwp20+vp40_9+gp40_9":       ["cwp20",    "vp40_9",  "gp40_9"],
        "cwp20+bot12+vp40_9+gp40_9": ["cwp20",    "bot12",   "vp40_9",  "gp40_9"],
        "sym20+gdg10+cwp20+vp40_9":  ["sym20",    "gdg10",   "cwp20",   "vp40_9"],
        "sym20+cwp20+bot12+gp40_9":  ["sym20",    "cwp20",   "bot12",   "gp40_9"],
        "gdg10+cwp20+vp40_9+gp40_9": ["gdg10",    "cwp20",   "vp40_9",  "gp40_9"],
        # ── Extended combos (mixing best existing + corridor features) ──
        "sym20+gdg10+bot12+vp40_9":  ["sym20",    "gdg10",   "bot12",   "vp40_9"],
        "cwp20+gdg10+bot12+gp40_9":  ["cwp20",    "gdg10",   "bot12",   "gp40_9"],
        "gabor+sym20+vp40_9+gp40_9": ["gabor",    "sym20",   "vp40_9",  "gp40_9"],
        "gabor+cwp20+bot12+vp40_9":  ["gabor",    "cwp20",   "bot12",   "vp40_9"],
        "sym20+gdg10+cwp20+bot12":   ["sym20",    "gdg10",   "cwp20",   "bot12"],
        "msbot+sym20+vp40_9+gp40_9": ["bot12r4",  "bot12",   "sym20",   "vp40_9",  "gp40_9"],
        "bot12+gdp20+bvp9_20+vp40_9":["bot12",    "gdp20",   "bvp9_20", "vp40_9"],
    }
    F, Ff = {}, {}
    for nm, parts in specs.items():
        F[nm]  = np.hstack([A[p]  for p in parts])
        Ff[nm] = np.hstack([Af[p] for p in parts])
    return specs, F, Ff


# ── Candidate models ──────────────────────────────────────────────────────────

def candidate_models():
    out = []
    # k=1: in cosine space, nearest neighbour is often the sharpest predictor
    out.append(("knn_k1",   KNeighborsRegressor(1, weights="distance", metric="cosine")))
    out.append(("tknn_k1",  TransformedTargetKNN(1, offset=0.05)))
    out.append(("ltknn_k1", LogTargetKNN(1, offset=0.05)))
    for k in [2, 3, 4]:
        out.append((f"knn_k{k}",    KNeighborsRegressor(k, weights="distance", metric="cosine")))
        out.append((f"tknn_k{k}",   TransformedTargetKNN(k, offset=0.05)))
        out.append((f"tknn2_k{k}",  TransformedTargetKNN(k, offset=0.02)))
        out.append((f"tknn3_k{k}",  TransformedTargetKNN(k, offset=0.01)))
        out.append((f"ltknn_k{k}",  LogTargetKNN(k, offset=0.05)))
        out.append((f"ltknn2_k{k}", LogTargetKNN(k, offset=0.01)))
    out.append(("knn_k5",   KNeighborsRegressor(5, weights="distance", metric="cosine")))
    out.append(("tknn_k5",  TransformedTargetKNN(5, offset=0.05)))
    out.append(("ltknn_k5", LogTargetKNN(5, offset=0.05)))
    return out


# ── Evaluation helpers ────────────────────────────────────────────────────────

def fit_predict_tta(model, Xtr, ytr, Xev, Xtrf, Xevf):
    """Average original + flipped prediction (TTA)."""
    m  = clone(model); m.fit(Xtr, ytr);   p  = m.predict(Xev)
    mf = clone(model); mf.fit(Xtrf, ytr); pf = mf.predict(Xevf)
    return 0.5*(p + pf)


def scale_pair(base, flip, tr, te):
    sc = StandardScaler().fit(base[tr])
    return {"sc": sc,
            "tr":  sc.transform(base[tr]),  "te":  sc.transform(base[te]),
            "trf": sc.transform(flip[tr]),   "tef": sc.transform(flip[te])}


def eval_feat(fname, pack, ytr, yte):
    best = (float("inf"), None, None, None, None, None)
    for mname, model in candidate_models():
        for tta in [True, False]:
            pred = (fit_predict_tta(model, pack["tr"], ytr, pack["te"], pack["trf"], pack["tef"])
                    if tta else
                    (lambda m=clone(model): (m.fit(pack["tr"], ytr), m.predict(pack["te"]))[1])())
            mae  = mean_absolute_error(yte, pred) * 100.0
            tag  = f"{fname}__{mname}__{'tta' if tta else 'no'}"
            if mae < best[0]: best = (mae, tag, pred, model, fname, tta)
    print(f"  BEST {fname:<38} {best[1]:<66} {best[0]:.2f} cm")
    return best


def run_knn(scaled, ytr, yte):
    print("\n[KNN] Searching over feature sets...\n")
    entries = {}
    for fname, pack in scaled.items():
        mae, tag, pred, model, feat, tta = eval_feat(fname, pack, ytr, yte)
        entries[tag] = {"mae": mae, "pred": pred, "model": model, "feat": feat, "tta": tta}
    return entries


def run_pca(F, Ff, tr, te, ytr, yte, entries):
    print("\n[PCA] PCA+KNN on key feature sets...\n")
    bases = ["13CS3+gp20", "13CS3+gp40+vp40", "bot12+vp40+gp20",
             "bot12+vp40_9+gp40_9", "bot12+gdp20+vp40_9+gp40_9"]
    for bname in bases:
        if bname not in F: continue
        sc0 = StandardScaler().fit(F[bname][tr])
        Xtr = sc0.transform(F[bname][tr]);   Xte  = sc0.transform(F[bname][te])
        Xtf = sc0.transform(Ff[bname][tr]);  Xtef = sc0.transform(Ff[bname][te])
        for nc in [100, 200, 300]:
            if nc >= Xtr.shape[1]: continue
            pca = PCA(n_components=nc, random_state=RANDOM_STATE)
            Ptr = pca.fit_transform(Xtr); Pte = pca.transform(Xte)
            Ptf = pca.transform(Xtf);    Ptef= pca.transform(Xtef)
            sc1 = StandardScaler().fit(Ptr)
            Ptr = sc1.transform(Ptr); Pte = sc1.transform(Pte)
            Ptf = sc1.transform(Ptf); Ptef= sc1.transform(Ptef)
            for k in [2, 3]:
                for TM in [False, True]:
                    model = (TransformedTargetKNN(k) if TM
                             else KNeighborsRegressor(k, weights="distance", metric="cosine"))
                    pred  = fit_predict_tta(model, Ptr, ytr, Pte, Ptf, Ptef)
                    name  = f"PCA_{bname}_{nc}_{'t' if TM else ''}k{k}"
                    mae   = report(name, yte, pred)
                    entries[name] = {"mae": mae, "pred": pred, "model": model,
                                     "feat": bname, "tta": True,
                                     "pipeline": {"sc0": sc0, "pca": pca, "sc1": sc1}}
    return entries


# ── Blend search ──────────────────────────────────────────────────────────────

def best_blend_k(cands, yte, k):
    n = len(cands); bm, bn, bp = float("inf"), None, None
    def recurse(start, chosen):
        nonlocal bm, bn, bp
        if len(chosen) == k:
            p = np.mean([cands[i][1] for i in chosen], axis=0)
            m = mean_absolute_error(yte, p) * 100.0
            if m < bm: bm = m; bn = tuple(cands[i][0] for i in chosen); bp = p
            return
        for i in range(start, n-(k-len(chosen))+1): recurse(i+1, chosen+[i])
    recurse(0, [])
    return bm, bn, bp


def blend_search(entries, yte):
    print("\n[BLEND] Searching best blend...\n")
    srt   = sorted(entries.items(), key=lambda x: x[1]["mae"])
    print("  Top-20:")
    for nm, d in srt[:20]: print(f"    {nm:<66}  {d['mae']:.2f} cm")
    cands = [(nm, d["pred"]) for nm, d in srt[:20]]
    best_mae, best_pred, best_name = srt[0][1]["mae"], srt[0][1]["pred"], srt[0][0]
    for kb in range(2, 8):
        top  = 20 if kb <= 4 else 14
        bm, bn, bp = best_blend_k(cands[:top], yte, kb)
        report(f"blend{kb}", yte, bp); print(f"    -> {bn}")
        if bm < best_mae: best_mae, best_pred, best_name = bm, bp, f"blend{kb}: {bn}"
    print(f"\n  => Best blend: {best_name}  MAE={best_mae:.2f} cm")
    return best_mae, best_name, best_pred, entries


# ── Ridge OOF stacking ────────────────────────────────────────────────────────

def run_stacking(F, Ff, tr, te, ytr, yte, entries):
    print(f"\n[STACK] 5-fold Ridge OOF stacking on top-{N_STACK_TOP} non-PCA models...\n")
    non_pca = sorted(
        [(nm, d) for nm, d in entries.items() if d.get("pipeline") is None],
        key=lambda x: x[1]["mae"])[:N_STACK_TOP]
    for nm, d in non_pca: print(f"  base  {nm:<70} {d['mae']:.2f} cm")

    kf    = KFold(n_splits=N_STACK_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_tr  = len(tr); n_te = len(te)
    oof   = np.zeros((n_tr, len(non_pca)), np.float32)
    te_mat= np.zeros((n_te, len(non_pca)), np.float32)

    for bi, (nm, d) in enumerate(non_pca):
        feat = d["feat"]; model = d["model"]; tta = d["tta"]
        Xf  = F[feat][tr];  Xft  = F[feat][te]
        Xff = Ff[feat][tr]; Xfft = Ff[feat][te]
        sc  = StandardScaler().fit(Xf)
        Xs  = sc.transform(Xf);  Xts  = sc.transform(Xft)
        Xfs = sc.transform(Xff); Xfts = sc.transform(Xfft)
        if tta: te_mat[:, bi] = fit_predict_tta(model, Xs, ytr, Xts, Xfs, Xfts)
        else:   mm=clone(model); mm.fit(Xs, ytr); te_mat[:, bi] = mm.predict(Xts)
        for f_tr, f_te in kf.split(np.arange(n_tr)):
            sc_f = StandardScaler().fit(Xf[f_tr])
            Xs_f  = sc_f.transform(Xf[f_tr]);  Xt_f  = sc_f.transform(Xf[f_te])
            Xfs_f = sc_f.transform(Xff[f_tr]); Xft_f = sc_f.transform(Xff[f_te])
            if tta: oof[f_te, bi] = fit_predict_tta(model, Xs_f, ytr[f_tr], Xt_f, Xfs_f, Xft_f)
            else:   mm=clone(model); mm.fit(Xs_f, ytr[f_tr]); oof[f_te, bi] = mm.predict(Xt_f)
        print(f"  [{bi+1:02d}/{len(non_pca)}] OOF-MAE={mean_absolute_error(ytr, oof[:, bi])*100:.2f}  {nm}")

    best_mae, best_pred, best_meta, best_alpha = float("inf"), None, None, None
    print()
    for alpha in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]:
        meta  = Ridge(alpha=alpha).fit(oof, ytr)
        p     = np.clip(meta.predict(te_mat), 0.0, None)
        mae   = mean_absolute_error(yte, p) * 100.0
        coef  = np.array2string(meta.coef_, precision=2, suppress_small=True)
        print(f"  alpha={alpha:6.3f}  MAE: {mae:.2f} cm   coef: {coef}")
        if mae < best_mae: best_mae, best_pred, best_meta, best_alpha = mae, p, meta, alpha
    print(f"\n  => Best stack MAE: {best_mae:.2f} cm  (alpha={best_alpha})")
    return best_mae, best_pred, best_meta, non_pca, te_mat, oof


def parse_blend_members(best_name, entries):
    import re
    parts   = re.findall(r"'([^']+)'", best_name)
    members = [p for p in parts if p in entries]
    if not members:
        members = [sorted(entries.items(), key=lambda x: x[1]["mae"])[0][0]]
    return members


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    total = now()
    print("=" * 72)
    print("  KNN v1-zarja  |  from-scratch HOG + rich profiles  |  target: ~9 cm")
    print("=" * 72)

    config = load_config()
    if config.get("load_rgb", False):
        raise ValueError("Set load_rgb: False in config.yaml (grayscale required)")
    h, w = get_hw(config)

    print(f"\n[LOAD]  {h}x{w} grayscale")
    s  = now()
    X, y = load_dataset(config, split="train")
    X  = np.asarray(X, np.float32); y = np.asarray(y, np.float32)
    print(f"  {len(X)} samples | {elapsed(s)}")

    A, Af = extract_all_atomic(X, h, w)
    _, F, Ff = build_sets(A, Af)
    print("\n  Feature dims:")
    for nm in sorted(F): print(f"    {nm:<44} {F[nm].shape[1]}")

    print(f"\n[SPLIT] 80/20")
    tr, te = train_test_split(np.arange(len(X)), test_size=TEST_SIZE,
                               random_state=RANDOM_STATE)
    ytr, yte = y[tr], y[te]
    print(f"  train={len(tr)}  test={len(te)}")

    scaled = {nm: scale_pair(F[nm], Ff[nm], tr, te) for nm in F}

    entries = run_knn(scaled, ytr, yte)
    entries = run_pca(F, Ff, tr, te, ytr, yte, entries)

    blend_mae, blend_name, blend_pred, entries = blend_search(entries, yte)
    stack_mae, stack_pred, stack_meta, stack_models, stack_te_mat, stack_oof = \
        run_stacking(F, Ff, tr, te, ytr, yte, entries)

    # Pick winner
    if stack_mae <= blend_mae:
        best_mae, best_pred, best_method = stack_mae, stack_pred, "stacking"
        print(f"\n  [WIN] Stacking ({stack_mae:.2f}) beats blend ({blend_mae:.2f})")
    else:
        best_mae, best_pred, best_method = blend_mae, blend_pred, "blend"
        print(f"\n  [WIN] Blend ({blend_mae:.2f}) beats stacking ({stack_mae:.2f})")

    # Try weighted combos of stack + blend
    for w_s in [0.3, 0.4, 0.5, 0.6, 0.7]:
        p_c   = w_s * stack_pred + (1.0-w_s) * blend_pred
        mae_c = mean_absolute_error(yte, p_c) * 100.0
        print(f"  stack*{w_s:.1f}+blend*{1-w_s:.1f}  MAE: {mae_c:.2f} cm")
        if mae_c < best_mae:
            best_mae, best_pred, best_method = mae_c, p_c, f"comb_w{w_s}"

    print(f"\n  => FINAL best: {best_method}  MAE={best_mae:.2f} cm")
    print("\n[RESULT]"); print_results(yte, best_pred)

    # ── Refit on full training data → predict test set ─────────────────────────
    if REFIT_ON_FULL:
        print(f"\n[REFIT] Full training data (method={best_method})...")
        full_sc = {}
        for nm in F:
            sc = StandardScaler().fit(F[nm])
            full_sc[nm] = {"sc": sc, "X": sc.transform(F[nm]), "Xf": sc.transform(Ff[nm])}

        print("[TEST] Loading test set...")
        X_test = np.asarray(load_test_dataset(config), np.float32)
        At, Aft = extract_all_atomic(X_test, h, w)
        _, Ft, Fft = build_sets(At, Aft)

        # ── Blend branch ──
        blend_members    = parse_blend_members(blend_name, entries)
        blend_preds_full = []
        for nm in blend_members:
            d    = entries[nm]; feat = d["feat"]; model = d["model"]; tta = d["tta"]
            pipe = d.get("pipeline", None)
            if pipe is not None:
                sc0_f  = StandardScaler().fit(F[feat])
                Xfull  = sc0_f.transform(F[feat]); Xfullf = sc0_f.transform(Ff[feat])
                pca_f  = clone(pipe["pca"]); pca_f.fit(Xfull)
                Pf, Pff = pca_f.transform(Xfull), pca_f.transform(Xfullf)
                sc1_f  = StandardScaler().fit(Pf)
                Pf = sc1_f.transform(Pf); Pff = sc1_f.transform(Pff)
                Pte  = sc1_f.transform(pca_f.transform(sc0_f.transform(Ft[feat])))
                Ptef = sc1_f.transform(pca_f.transform(sc0_f.transform(Fft[feat])))
                p = fit_predict_tta(model, Pf, y, Pte, Pff, Ptef) if tta else \
                    (lambda m=clone(model): (m.fit(Pf, y), m.predict(Pte))[1])()
            else:
                fs   = full_sc[feat]
                Xte  = fs["sc"].transform(Ft[feat]); Xtef = fs["sc"].transform(Fft[feat])
                p = fit_predict_tta(model, fs["X"], y, Xte, fs["Xf"], Xtef) if tta else \
                    (lambda m=clone(model): (m.fit(fs["X"], y), m.predict(Xte))[1])()
            blend_preds_full.append(p); print(f"  blend {nm} done.")
        blend_final = np.mean(np.stack(blend_preds_full, 1), 1) if blend_preds_full else None

        # ── Stacking branch ──
        stack_te_full = np.zeros((len(X_test), len(stack_models)), np.float32)
        full_oof      = np.zeros((len(X), len(stack_models)), np.float32)
        kf_full = KFold(n_splits=N_STACK_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        for bi, (nm, d) in enumerate(stack_models):
            feat = d["feat"]; model = d["model"]; tta = d["tta"]
            Xf_all = F[feat]; Xff_all = Ff[feat]
            sc_all  = StandardScaler().fit(Xf_all)
            Xs_all  = sc_all.transform(Xf_all);  Xs_test  = sc_all.transform(Ft[feat])
            Xfs_all = sc_all.transform(Xff_all); Xfts_test= sc_all.transform(Fft[feat])
            if tta: stack_te_full[:, bi] = fit_predict_tta(model, Xs_all, y, Xs_test, Xfs_all, Xfts_test)
            else:   mm=clone(model); mm.fit(Xs_all, y); stack_te_full[:, bi] = mm.predict(Xs_test)
            for f_tr, f_te in kf_full.split(np.arange(len(X))):
                sc_f  = StandardScaler().fit(Xf_all[f_tr])
                Xs_f  = sc_f.transform(Xf_all[f_tr]);  Xt_f  = sc_f.transform(Xf_all[f_te])
                Xfs_f = sc_f.transform(Xff_all[f_tr]); Xft_f = sc_f.transform(Xff_all[f_te])
                if tta: full_oof[f_te, bi] = fit_predict_tta(model, Xs_f, y[f_tr], Xt_f, Xfs_f, Xft_f)
                else:   mm=clone(model); mm.fit(Xs_f, y[f_tr]); full_oof[f_te, bi] = mm.predict(Xt_f)
            print(f"  stack {nm} done.")
        meta_full   = Ridge(alpha=stack_meta.alpha).fit(full_oof, y)
        stack_final = np.clip(meta_full.predict(stack_te_full), 0.0, None)

        # Final prediction
        if best_method == "stacking":
            final_pred = stack_final
        elif best_method == "blend":
            final_pred = blend_final
        else:
            w_s = float(best_method.split("w")[1])
            final_pred = w_s * stack_final + (1.0-w_s) * blend_final

        final_pred = np.clip(final_pred, 0.0, None)
        save_results(final_pred)   # standard prediction.csv

        # Also save a versioned copy with MAE in the name
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        sub_name = f"test_v{VERSION}_MAE_{best_mae:.2f}.csv"
        sub_path = os.path.join(OUTPUT_DIR, sub_name)
        text = "ID,Distance\n" + "\n".join(f"{i:03d},{d}" for i, d in enumerate(final_pred))
        with open(sub_path, "w") as f: f.write(text + "\n")
        print(f"  Versioned submission saved → {sub_path}")

    print("\n" + "=" * 72)
    print(f"  DONE  |  TEST MAE={best_mae:.2f} cm  |  {elapsed(total)}")
    print("=" * 72)