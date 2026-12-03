"""Bounded dual-depth alignment for the background point-cloud viewer."""

import math

import cv2
import numpy as np

from . import perception
from .live_mapping import _boxes


def _features(packet, geom, detector):
    gray = packet.image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.shape != (geom.height, geom.width):
        if gray.shape != ((geom.height + 1)//2, (geom.width + 1)//2):
            return np.empty((0, 2)), None
        gray = cv2.resize(gray, (geom.width, geom.height), interpolation=cv2.INTER_LINEAR)
    mask = np.full(gray.shape, 255, np.uint8)
    for left, top, right, bottom in _boxes(packet.person_boxes):
        cv2.rectangle(mask, (int(left*geom.width)-24, int(top*geom.height)-20),
                      (math.ceil(right*geom.width)+24, math.ceil(bottom*geom.height)+20), 0, -1)
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    if descriptors is None:
        return np.empty((0, 2)), None
    return np.array([feature.pt for feature in keypoints]), descriptors


def _correspondences(a, b):
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def best(query, reference):
        matches = matcher.knnMatch(query, reference, k=2)
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matches
                if len(pair) == 2 and pair[0].distance < .73 * pair[1].distance}

    forward, reverse = best(a, b), best(b, a)
    return np.array([(i, j) for i, j in forward.items() if reverse.get(j) == i],
                    dtype=np.intp).reshape(-1, 2)


def _axle_points(pixels, packet, geom, mount):
    registered = perception.raw_to_registered(pixels, geom)
    x, y = np.rint(registered).astype(np.intp).T
    depth = packet.depth_mm
    u = (x[:, None] + [0, 2, -2, 0, 0]).clip(0, depth.shape[1] - 1)
    v = (y[:, None] + [0, 0, 0, 2, -2]).clip(0, depth.shape[0] - 1)
    patch = depth[v, u].astype(np.float32) * .001
    measured = np.median(patch, axis=1)
    good = ((x >= 2) & (x < geom.width - 2) & (y >= 2) & (y < geom.height - 2)
            & (measured >= .4) & (measured <= 6.5)
            & (np.ptp(patch, axis=1) <= .12))
    rays = perception.registered_ray(*registered.T, geom)
    points = perception.to_base(np.c_[rays, np.ones(len(rays))] * measured[:, None], mount)
    return points, good


def _rigid_planar(src, dst):
    a, b = src[:, :2], dst[:, :2]
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    ac, bc = (a-ma).T, (b-mb).T
    yaw = math.atan2(float(ac[0] @ bc[1] - ac[1] @ bc[0]),
                     float(ac[0] @ bc[0] + ac[1] @ bc[1]))
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    return rotation, mb - rotation @ ma, yaw


def _fit_motion(src, dst, pixels, shape, dt):
    transform, ransac = cv2.estimateAffinePartial2D(
        np.ascontiguousarray(src[:, :2], dtype=np.float32),
        np.ascontiguousarray(dst[:, :2], dtype=np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=.065,
        maxIters=160, confidence=.995, refineIters=0)
    if transform is None or ransac is None:
        return None
    keep = ransac[:, 0].astype(bool) & (abs(src[:, 2] - dst[:, 2]) <= .055)
    for _ in range(2):
        if np.count_nonzero(keep) < 12:
            return None
        rotation, shift, yaw = _rigid_planar(src[keep], dst[keep])
        error_xy = src[:, :2] @ rotation.T + shift - dst[:, :2]
        error = np.linalg.norm(np.c_[error_xy, src[:, 2] - dst[:, 2]], axis=1)
        keep = error <= .085
    if (keep.sum() < max(12, .65 * len(keep))
            or np.median(error[keep]) > .053
            or np.linalg.norm(shift) > .10 + .62 * dt
            or abs(yaw) > .055 + 1.7 * dt):
        return None
    # Match more than an isolated logo, edge, or small patch of a wall.
    cells = np.floor(pixels[keep] / [shape[1]/6, shape[0]/4])
    if len(np.unique(cells, axis=0)) < 4 or np.linalg.norm(np.ptp(src[keep, :2], axis=0)) < .60:
        return None
    return float(shift[0]), float(shift[1]), float(yaw)


def estimate_reset_motion(previous, current, mount):
    """Return previous-axle-from-current-axle SE(2) for one nearby reset.

    This coarse visualization estimate uses both exposures' depths and
    static image matches. It supplies no route or live control authority.
    """
    dt = current.depth_exposure_s - previous.depth_exposure_s
    if (current.camera_generation != previous.camera_generation or not 0 < dt <= .60
            or previous.person_boxes is None or current.person_boxes is None):
        return None
    old_geom = perception.camera_geometry(previous.binding, previous.depth_mm.shape)
    new_geom = perception.camera_geometry(current.binding, current.depth_mm.shape)
    if old_geom != new_geom:
        return None
    detector = cv2.SIFT_create(nfeatures=800, contrastThreshold=.015)
    old_pixels, old_descriptors = _features(previous, old_geom, detector)
    new_pixels, new_descriptors = _features(current, new_geom, detector)
    if old_descriptors is None or new_descriptors is None:
        return None
    i, j = _correspondences(old_descriptors, new_descriptors).T
    if len(i) < 12:
        return None
    old, old_ok = _axle_points(old_pixels[i], previous, old_geom, mount)
    new, new_ok = _axle_points(new_pixels[j], current, new_geom, mount)
    good = old_ok & new_ok
    if good.sum() < 12:
        return None
    return _fit_motion(new[good], old[good], new_pixels[j][good],
                       (new_geom.height, new_geom.width), dt)

