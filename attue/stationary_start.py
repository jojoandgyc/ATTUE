"""Visual evidence for transferring an operator-inspected start area across an odom reset."""
import math

import cv2
import numpy as np

from . import perception as pc
from .live_mapping import _boxes, _gray_mask, _step


def _depth_agrees(first, second, mask):
    # Compare independent registered depths at the same ideal pixels. Per-tile
    # medians reduce stereo speckle and prevent one large textured plane from
    # concealing a systematic depth change elsewhere.
    a = first[::16,::16].astype(np.int32)
    b = second[::16,::16].astype(np.int32)
    valid = (mask[::8,::8] > 0) & (a >= 250) & (a <= 6000) & (b >= 250) & (b <= 6000)
    diff = a-b
    medians = []
    for r in np.array_split(np.arange(a.shape[0]),3):
        for c in np.array_split(np.arange(a.shape[1]),4):
            ix = np.ix_(r,c)
            values = diff[ix][valid[ix]]
            if len(values) >= 12:
                medians.append(abs(np.median(values)))
    half_cell_mm = pc.RESOLUTION * 500.
    return len(medians) >= 4 and np.median(medians) < half_cell_mm


def _displacement(transform, radius):
    angle = math.acos(np.clip((np.trace(transform[:3,:3])-1.)/2.,-1.,1.))
    return np.linalg.norm(transform[:3,3]) + 2*radius*math.sin(angle/2)


def stationary_view(previous_packet,current_packet,mount,corner_radius):
    """True only with mutually consistent measured background poses within half a cell.

    The caller checks measured wheel standstill, time continuity and the motor
    command history. This comparison cannot certify what happened between views.
    """
    a,b = previous_packet,current_packet
    if a is None or b is None or not math.isfinite(corner_radius) or corner_radius <= 0:
        return False
    try:
        if (a.camera_generation != b.camera_generation or not a.cap < b.cap
                or not a.color_exposure_s < b.color_exposure_s or not a.depth_exposure_s < b.depth_exposure_s
                or a.person_boxes is None or b.person_boxes is None):
            return False
        serial = a.binding["device"]["serial"]
        geom = pc.camera_geometry(a.binding,a.depth_mm.shape)
        if (not serial or serial != b.binding["device"]["serial"]
                or geom != pc.camera_geometry(b.binding,b.depth_mm.shape)
                or a.depth_mm.dtype != np.uint16 or b.depth_mm.dtype != np.uint16):
            return False
        boxes = _boxes(a.person_boxes) + _boxes(b.person_boxes)
        g0,mask,k = _gray_mask(a.image,geom,boxes)
        g1,_,_ = _gray_mask(b.image,geom,boxes)
        if not _depth_agrees(a.depth_mm,b.depth_mm,mask):
            return False
        x,y,z,pitch,roll = pc._mount_parameters(mount)
        axle_from_camera = np.eye(4)
        axle_from_camera[:3,:3] = pc._rotation(pitch,roll)
        axle_from_camera[:3,3] = x,y,z
        camera_from_axle = np.linalg.inv(axle_from_camera)
        estimates = []
        for g,depth,other in ((g0,a.depth_mm,g1),(g1,b.depth_mm,g0)):
            fit = _step((g,mask,depth),other,mask,k)
            if (fit["status"] != "estimated" or fit["inliers"] < 20
                    or fit["inlier_fraction"] < .75 or fit["reprojection_median_gray_px"] > .5):
                return False
            camera_delta = np.eye(4)
            camera_delta[:3,:3] = fit["R_reference_from_next"]
            camera_delta[:3,3] = fit["next_center_in_reference_m"]
            estimates.append(axle_from_camera @ camera_delta @ camera_from_axle)
        forward,backward = estimates
        motion = max(_displacement(forward,corner_radius),_displacement(backward,corner_radius))
        closure_error = _displacement(forward @ backward,corner_radius)
        return bool(motion + closure_error < pc.RESOLUTION / 2)
    except (AttributeError,IndexError,KeyError,TypeError,ValueError,np.linalg.LinAlgError,cv2.error):
        return False
