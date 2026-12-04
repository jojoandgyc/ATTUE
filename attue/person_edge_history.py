"""Short-lived 3-D contacts along person silhouettes, owned by the history worker."""
from copy import copy
import math

import numpy as np

from .evidence_map import change_frame, cleared_by_depth, voxel_keys


# Several exposures and a changed line of sight must support the same spatial
# voxel before an ambiguous edge can outlive the ordinary person-contact TTL.
_MIN_EXPOSURES = 3
_MIN_SPAN_S = .4
_MIN_LATERAL_BASELINE_M = .06
_MAX_CONTACTS = 2048
_CONTACT = np.dtype([
    ('point', np.float64, 3), ('first_camera_xy', np.float64, 2),
    ('first', np.float64), ('last', np.float64), ('views', np.uint8), ('confirmed', bool),
])


def _camera_xy(pose, mount):
    if mount is None:
        return (math.nan, math.nan)
    x, y, yaw = pose
    mx, my = mount['camera_x_m'], mount['camera_y_m']
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c*mx - s*my, y + s*mx + c*my)


def _new_contacts(points, stamp, camera_xy):
    contacts = np.zeros(len(points), dtype=_CONTACT)
    contacts['point'] = points
    contacts['first_camera_xy'] = camera_xy
    contacts['first'] = contacts['last'] = stamp
    contacts['views'] = 1
    return contacts


class PersonEdgeHistory:
    """Keep the height of each ambiguous hit until contradicted or aged out.

    A rolling 2-D map cannot clear a sleeve or chair leg at the correct height.
    These points stay separate from the ordinary static layer until the final
    planner view, even when independent measurements give them a longer lifetime.
    """
    def __init__(self, resolution, contact_ttl, static_ttl):
        self.resolution = resolution
        self.contact_ttl = contact_ttl
        self.static_ttl = static_ttl
        self.epoch = None
        self.latest_stamp = -math.inf
        self._contacts = np.empty(0, dtype=_CONTACT)
        self.cleared_count = 0

    def fork(self):
        # Updates build a new immutable array. Cancelling a map revision cannot
        # add evidence to the last accepted revision or remove any of its hits.
        return copy(self)

    def update(self, stamp, epoch, pose, points, *, depth=None, geom=None, mount=None, with_stamps=False):
        """Return occupied world XYZ for this exposure; repeats do not vote twice."""
        old = self._contacts
        if epoch != self.epoch:
            old = old[:0]
        elif stamp < self.latest_stamp:
            raise ValueError("out-of-order person-edge observation")
        elif stamp == self.latest_stamp:
            return (old['point'], old['last']) if with_stamps else old['point']

        cleared_count = 0
        if len(old):
            ttl = np.where(old['confirmed'], self.static_ttl, self.contact_ttl)
            old = old[stamp - old['last'] <= ttl]
            if len(old) and depth is not None and geom is not None and mount is not None:
                cleared = cleared_by_depth(old['point'], pose, geom, mount, depth)
                cleared_count = int(np.count_nonzero(cleared))
                old = old[~cleared]

        if points is not None and len(points):
            world = change_frame(np.asarray(points, dtype=np.float64), pose)
            keys, index = np.unique(voxel_keys(world, self.resolution), return_index=True)
            camera_xy = _camera_xy(pose, mount)
            current = _new_contacts(world[index], stamp, camera_xy)
            if len(old):
                old_keys = voxel_keys(old['point'], self.resolution)
                _, oi, ni = np.intersect1d(old_keys, keys, assume_unique=True, return_indices=True)
                if len(oi):
                    prior = old[oi]
                    first_camera = prior['first_camera_xy']
                    # Rotating a camera about its own optical centre gives no
                    # parallax, even if its reported yaw changes substantially.
                    ray = prior['point'][:, :2] - first_camera
                    shift = camera_xy - first_camera
                    cross = ray[:, 0]*shift[:, 1] - ray[:, 1]*shift[:, 0]
                    lateral = np.abs(cross) / np.maximum(np.linalg.norm(ray, axis=1), .01)
                    views = np.minimum(prior['views'] + 1, _MIN_EXPOSURES)
                    supported = ((views >= _MIN_EXPOSURES) &
                                 (stamp - prior['first'] >= _MIN_SPAN_S) &
                                 (lateral >= _MIN_LATERAL_BASELINE_M))
                    current['confirmed'][ni] = prior['confirmed'] | supported
                    current['views'][ni] = views
                    current['first'][ni] = prior['first']
                    current['first_camera_xy'][ni] = first_camera
                    keep = np.ones(len(old), dtype=bool)
                    keep[oi] = False
                    old = old[keep]
            contacts = np.concatenate((old, current)) if len(old) else current
        else:
            contacts = old

        # Keep all current contacts in this output even if an unusually dense
        # frame exceeds the history budget. Prefer corroborated, recent entries
        # when deciding which observations to carry to the next exposure.
        contacts.setflags(write=False)
        if len(contacts) > _MAX_CONTACTS:
            retain = np.lexsort((contacts['last'], contacts['confirmed']))[-_MAX_CONTACTS:]
            self._contacts = contacts[retain]
            self._contacts.setflags(write=False)
        else:
            self._contacts = contacts
        self.latest_stamp, self.epoch = stamp, epoch
        self.cleared_count = cleared_count
        return (contacts['point'], contacts['last']) if with_stamps else contacts['point']
