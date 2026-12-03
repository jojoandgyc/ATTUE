"""Rolling occupancy submaps sharing a geometrically verified map frame."""
from collections import OrderedDict
from dataclasses import dataclass
import math

import numpy as np

from attue.history_map import HistoryMap


@dataclass
class _Layer:
    grid: HistoryMap
    map_from_odom: tuple


class OccupancyAtlas:
    """Background-only. Each source grid is inserted once in its own local frame.

    Only a verified relocalization may keep the atlas frame across a new
    odometry epoch. A graph correction changes the small placement transform,
    not the cells or their original timestamps.
    """

    def __init__(self, resolution, ttl, size_m, *, max_layers=4):
        if not isinstance(max_layers, int) or max_layers < 1:
            raise ValueError("max_layers must be positive")
        self.resolution, self.ttl, self.size_m = resolution, ttl, size_m
        self.max_layers = max_layers
        self.map_id = self.epoch = self.last_stamp = None
        self.layers = OrderedDict()

    def adopt_epoch(self, other, epoch, map_from_odom, *, map_id,
                    reference_epoch, verified=False):
        """Move a quarantined local layer into an explicitly verified atlas.

        A correspondence actually proven by the caller supplies the destination
        map identity, reference epoch and the new placement transform. Keeping
        that reference's old occupancy layer is not the proof: bounded cache
        eviction cannot invalidate an independent geometric correspondence.
        This is an ownership transfer, not a new observation: the HistoryMap,
        original per-cell times, ring window and last-frame cache stay intact.
        The old atlas cannot remain another mutable owner of the moved layer.
        """
        correction=tuple(map(float,map_from_odom))
        if len(correction)!=3 or not all(map(math.isfinite,correction)):
            raise ValueError("expected a finite verified planar placement")
        if verified is not True:
            raise ValueError("adoption requires an explicit verified submap link")
        initializing=self.map_id is None and not self.layers
        if (map_id is None or reference_epoch is None
                or not initializing and map_id!=self.map_id):
            raise ValueError("verified link does not identify a known atlas reference")
        if not isinstance(other,OccupancyAtlas) or other is self:
            raise ValueError("expected a distinct provisional source atlas")
        if (self.resolution,self.ttl,self.size_m)!=(other.resolution,other.ttl,other.size_m):
            raise ValueError("incompatible atlas geometry or original retention lifetime")
        layer=other.layers.get(epoch)
        if (epoch is None or other.epoch!=epoch or layer is None
                or layer.grid.epoch!=epoch or layer.grid.latest_stamp is None):
            raise ValueError("verified link does not match the provisional local epoch")
        if epoch in self.layers:
            raise ValueError("destination already owns this local epoch")
        if (self.last_stamp is not None and layer.grid.latest_stamp<self.last_stamp):
            raise ValueError("provisional layer predates the current atlas observation")
        # All checks precede either atlas mutation. Do not call update/view,
        # resample old cells or assign a new source stamp during migration.
        del other.layers[epoch]
        self.layers[epoch]=_Layer(layer.grid,correction)
        if initializing:
            # The verified producer can restore an evicted destination frame;
            # no fabricated reference layer or blank observation is inserted.
            self.map_id=map_id
        self.epoch,self.last_stamp=epoch,layer.grid.latest_stamp
        while len(self.layers)>self.max_layers:
            self.layers.popitem(last=False)
        if other.layers:
            other.epoch=next(reversed(other.layers))
            other.last_stamp=max(item.grid.latest_stamp for item in other.layers.values())
        else:
            other.map_id=other.epoch=other.last_stamp=None
        return layer.grid

    def observe(self, map_id, epoch, transform, stamp, pose, cells, origin, *, linked=False):
        """Insert current observed cells and apply the latest verified transform."""
        correction = tuple(map(float, transform))
        if len(correction) != 3 or not all(map(math.isfinite, (*correction, stamp))):
            raise ValueError("expected a finite planar map transform and source time")
        if map_id is None or epoch is None:
            raise ValueError("map frame and local odometry epoch are required")
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("atlas observations must advance in original exposure order")
        if map_id == self.map_id and self.epoch != epoch:
            if not linked or epoch in self.layers:
                raise ValueError("new local epoch has no verified new atlas link")

        new_map = map_id != self.map_id
        layer = self.layers.get(epoch) if not new_map else None
        if layer is None:
            layer = _Layer(HistoryMap(self.resolution, self.ttl, self.size_m), correction)
        layer.grid.update(stamp, pose, cells, origin, epoch)
        if new_map:
            self.layers.clear()
        layer.map_from_odom = correction
        self.layers[epoch] = layer
        self.map_id, self.epoch, self.last_stamp = map_id, epoch, stamp
        while len(self.layers) > self.max_layers:
            self.layers.popitem(last=False)

    def view(self, stamp, shape, origin):
        """Newest measured evidence wins. Missing depth does not erase a cell."""
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise ValueError("the atlas cannot return an earlier observation")
        output = np.full(shape, -1, dtype=np.int8)
        for layer in self.layers.values():
            x, y, yaw = layer.map_from_odom
            c, s = math.cos(yaw), math.sin(yaw)
            local_from_world = (-c*x - s*y, s*x - c*y, -yaw)
            cells = layer.grid.view(stamp, local_from_world, shape, origin)
            measured = cells >= 0
            output[measured] = cells[measured]
        return output
