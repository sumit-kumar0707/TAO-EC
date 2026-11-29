"""Attribute-based anomaly scoring (AI-VAD as used by TAO), CPU version.

Ports TAO/extract_anomalous_boxes/{score_calibration,evaluate}.py with faiss-GPU -> faiss-cpu (exact L2 search,
numerically identical). There is NO training here: a 2-component Gaussian Mixture is fitted on normal-video
velocity features and nearest-neighbour indexes are built over normal-video CLIP / pose features.
"""
import numpy as np
import faiss
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture


def load_object_array(path):
    return np.load(path, allow_pickle=True)


def concat_nonempty(obj_arr):
    parts = [np.asarray(x) for x in obj_arr if len(x)]
    return np.concatenate(parts, 0)


def knn_index(train_feats):
    index = faiss.IndexFlatL2(train_feats.shape[1])
    index.add(np.ascontiguousarray(train_feats.astype(np.float32)))
    return index


def knn_scores(index, feats):
    """Squared L2 distance to the nearest normal sample, one score per row (as in the original: mean over k=1)."""
    if len(feats) == 0:
        return np.zeros((0,), np.float32)
    D, _ = index.search(np.ascontiguousarray(np.asarray(feats, dtype=np.float32)), 1)
    return np.mean(D, axis=1)


def calibration_scores(train_feats_obj, train_clip_lengths):
    """Leave-one-video-out kNN distances on the training set (score_calibration.py). Returns per-object scores."""
    n = len(train_feats_obj)
    all_idx = np.arange(n)
    scores, prev = [], 0
    for cur in train_clip_lengths:
        cur_range = np.arange(prev, cur)
        rest = concat_nonempty(train_feats_obj[np.setdiff1d(all_idx, cur_range)])
        cur_feats = concat_nonempty(train_feats_obj[cur_range])
        scores.append(knn_scores(knn_index(rest), cur_feats))
        prev = cur
    return np.concatenate(scores, 0)


class AttributeScorer:
    """Fit on normal (training) features, then score objects of test frames."""

    def __init__(self, dataset_name="ped2"):
        self.gmm_components = 2 if dataset_name == "ped2" else 5
        self.dataset_name = dataset_name

    def fit(self, train_velocity_obj, train_deep_obj, train_pose_obj, train_deep_scores, train_pose_scores):
        train_velocity = concat_nonempty(train_velocity_obj)
        self.gmm = GaussianMixture(n_components=self.gmm_components, random_state=0).fit(train_velocity)
        train_velocity_scores = -self.gmm.score_samples(train_velocity)
        self.index_deep = knn_index(concat_nonempty(train_deep_obj))
        self.index_pose = knn_index(concat_nonempty(train_pose_obj)) if train_pose_obj is not None else None
        # normalisation ranges exactly as evaluate.py
        self.min_deep, self.max_deep = np.min(train_deep_scores), np.max(train_deep_scores)
        self.min_vel, self.max_vel = np.min(train_velocity_scores), np.percentile(train_velocity_scores, 99.9)
        if train_pose_scores is not None:
            self.min_pose, self.max_pose = np.min(train_pose_scores), np.percentile(train_pose_scores, 99.9)
        return self

    def object_scores(self, velocity, deep, pose=None):
        """Raw per-object scores for one frame (higher = more anomalous)."""
        out = {
            "velocity": -self.gmm.score_samples(np.asarray(velocity, dtype=np.float64)) if len(velocity) else np.zeros(0),
            "deep": knn_scores(self.index_deep, deep),
        }
        if self.index_pose is not None:
            out["pose"] = knn_scores(self.index_pose, pose) if pose is not None and len(pose) else np.zeros(0)
        return out

    def normalise(self, scores):
        """Min-max with the training ranges (evaluate.py). Returns dict of arrays in roughly [0, 1]."""
        eps = 1e-8
        n = {"velocity": (scores["velocity"] - self.min_vel) / (self.max_vel - self.min_vel + eps),
             "deep": (scores["deep"] - self.min_deep) / (self.max_deep - self.min_deep + eps)}
        if "pose" in scores and self.index_pose is not None:
            n["pose"] = (scores["pose"] - self.min_pose) / (self.max_pose - self.min_pose + eps)
        return n


def gaussian_video(video, lengths, sigma=3):
    scores = np.zeros_like(video)
    prev = 0
    for cur in lengths:
        scores[prev:cur] = gaussian_filter1d(video[prev:cur], sigma)
        prev = cur
    return scores


def macro_auc(video, labels, lengths):
    import sys
    prev, auc = 0, 0.0
    for cur in lengths:
        auc += roc_auc_score(np.concatenate(([0], labels[prev:cur], [1])),
                             np.concatenate(([0], video[prev:cur], [sys.float_info.max])))
        prev = cur
    return auc / len(lengths)
