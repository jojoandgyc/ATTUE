"""Bounded background waypoint selection for a genuinely lost, bound target.

The graph supplies coordinate identity/corrections, not free-space permission.
Only original current depth cells update rolling free-space history. A global
route is a suggestion; the local planner and the sole wheel writer still own
collision checking and execution. This module has no hardware interface.
"""
from dataclasses import dataclass, replace
from collections import OrderedDict
import math
import threading
import time

import numpy as np

from .history_map import HistoryMap
from .live_planner import EXPLORATION_ARRIVAL_M, EXPLORATION_YAW_TOL
from .map_snapshot import occupied_hints_odom
from .occupancy_atlas import OccupancyAtlas
from .planner import Grid, Pose, body_box
from .source_sweep import patch_evidence


@dataclass(frozen=True)
class TargetAnchor:
    identity: tuple
    epoch: tuple
    cap: int
    stamp: float
    xy_odom: tuple
    map_scope: tuple | None = None
    xy_map: tuple | None = None
    map_revision: int | None = None
    visual_stamp: float | None = None


@dataclass(frozen=True)
class ExplorationJob:
    revision: int
    observation: object
    snapshot: object
    anchor: TargetAnchor | None
    loss: object


@dataclass(frozen=True)
class ExplorationResult:
    revision: int
    epoch: tuple
    map_scope: tuple
    map_revision: int
    source_cap: int
    source_stamp: float
    loss_anchor: tuple | None
    status: str
    kind: str | None
    poses_odom: tuple
    goal_odom: tuple | None
    selected_at: float
    visited_count: int
    global_status: str = "found"
    map_hint_cells: int = 0
    map_cells: object = None
    map_origin: tuple = ()
    map_resolution: float = .05
    goal_yaw_odom: float | None = None
    route_source_cap: int | None = None
    route_source_stamp: float | None = None


@dataclass(frozen=True)
class ExplorationWaypoint:
    identity: tuple
    anchor: tuple
    anchor_stamp: float
    loss_stamp: float
    expires_at: float
    token: tuple
    xy_odom: tuple
    kind: str
    yaw_odom: float | None = None


def _planar(snapshot):
    t = snapshot.T_map_from_odom
    # Navigation is planar. A non-planar global solution needs a separately
    # supported ground projection; it must not silently distort a 2-D grid.
    if not np.allclose(t[2, :3], (0., 0., 1.), atol=1e-5):
        raise ValueError("non_planar_global_snapshot")
    return float(t[0, 3]), float(t[1, 3]), math.atan2(t[1, 0], t[0, 0])


def _map_xy(pose, xy):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x+c*xy[0]-s*xy[1], y+s*xy[0]+c*xy[1]


def _odom_xy(pose, xy):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[0]-x, xy[1]-y
    return c*dx+s*dy, -s*dx+c*dy


def _world_scope(scope):
    return None if scope is None else (scope[0],scope[2],scope[3])


class ExplorationWorker:
    """Latest-only background map/route work; no graph or optimizer waits.

    select_route implements the director's pure map contract. The pending
    queue has one item. A task result cannot grant identity, resume a gesture
    pause or authorize a wheel command. An episode is bounded separately from
    each local segment; repeated negative frames cannot reset that budget.
    """
    def __init__(self, select_route, body, *, clock=time.monotonic, on_ready=None,
                 size_m=12., resolution=.05, ttl=30., max_episode_s=30., max_anchor_gap_s=.60,
                 max_expansions=192):
        if not callable(select_route) or not 0 < max_episode_s <= 120:
            raise ValueError("expected a pure selector and bounded episode")
        self.selector, self.body, self.clock = select_route, body, clock
        self.on_ready = on_ready
        self.history = HistoryMap(resolution, ttl, size_m)
        self.atlases = OrderedDict()
        self.max_episode_s = float(max_episode_s)
        if not 0<max_anchor_gap_s<=3.:
            raise ValueError("expected a bounded metric-to-sighting interval")
        self.max_anchor_gap_s=float(max_anchor_gap_s)
        if not isinstance(max_expansions,int) or not 1<=max_expansions<=10000:
            raise ValueError("expected a bounded background search")
        self.max_expansions=max_expansions
        self._atlas_scopes={}
        self.condition = threading.Condition()
        self.pending = self.result = self.anchor = None
        self.quarantined_anchor = None
        self._trusted_scope = None
        self.revision = 0
        self.scope = self.epoch = self.episode = None
        self.paused = False
        self.closed = False
        self.visited = []
        self._visited_cache = OrderedDict()
        self._visited_key = None
        self._selected_goal = None
        self._submitted_key = None
        self._last_seen_reached = False
        self.error = None
        self.invalidated_at = -math.inf
        self.thread = None
        self.submitted = self.superseded = self.completed = 0

    def _activate_visits(self, identity, world_scope):
        """Keep observation history separate for at most two actual worlds.

        A provisional map may collect visits without erasing this person's
        established map. Only the caller's accepted map identity selects a
        cache; names alone never establish a link or authorize motion.
        Called with the condition held.
        """
        key = None if world_scope is None else (tuple(identity),world_scope)
        if self._visited_key == key:
            return
        if self._visited_key is not None:
            if self._visited_key[0] != tuple(identity):
                self._visited_cache.clear()
            else:
                self._visited_cache[self._visited_key] = tuple(self.visited[-64:])
        self.visited = list(self._visited_cache.get(key, ()))
        self._visited_key = key
        if key is not None:
            self._visited_cache[key] = tuple(self.visited)
            self._visited_cache.move_to_end(key)
        while len(self._visited_cache)>2:
            self._visited_cache.popitem(last=False)
        self._selected_goal = None

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="attue-exploration", daemon=True)
            self.thread.start()
        return self

    def operator(self, paused):
        with self.condition:
            if self.paused != bool(paused):
                self.paused = bool(paused)
                self.revision += 1
                self.invalidated_at = self.clock()
                self.pending = self.result = None
                self._submitted_key = None
                self.episode = None
                if paused:
                    self.anchor = None
                    self.quarantined_anchor = None
                    self._trusted_scope = None
                    self._last_seen_reached = False
                    self.visited = []
                    self._visited_cache.clear()
                    self._visited_key = None
                    self._selected_goal = None

    def sight(self, identity, epoch, cap, stamp, xy_odom, snapshot=None, *, visual_stamp=None):
        if visual_stamp is not None and (not math.isfinite(visual_stamp) or abs(stamp-visual_stamp)>.006):
            raise ValueError("metric capture has no supported RGB-D pair clock")
        anchor = TargetAnchor(tuple(identity), tuple(epoch), int(cap), float(stamp), tuple(xy_odom),
                              visual_stamp=visual_stamp)
        if not all(map(math.isfinite, (*anchor.xy_odom, anchor.stamp))) or len(anchor.xy_odom) != 2:
            raise ValueError("invalid real target anchor")
        if snapshot is not None and snapshot.matches(epoch[0], epoch):
            try:
                correction = _planar(snapshot)
            except ValueError:
                correction = None
            if correction is not None:
                anchor = replace(anchor,map_scope=snapshot.scope,
                    xy_map=_map_xy(correction,anchor.xy_odom),map_revision=snapshot.revision)
        with self.condition:
            if self.paused:
                return
            old = self.anchor
            if old is not None and (old.identity, old.epoch) == (anchor.identity, anchor.epoch):
                if anchor.stamp <= old.stamp:
                    return
            # A new actual sighting ends a loss episode. Ordinary positive
            # updates should not invalidate mapping-only work every frame.
            if old is None or (old.identity, old.epoch) != (anchor.identity, anchor.epoch) or self.episode is not None:
                self.revision += 1
                self.invalidated_at = anchor.stamp
                self.pending = self.result = None
                self.episode = None
                self._submitted_key = None
            self.anchor = anchor
            self.quarantined_anchor = None
            self._activate_visits(anchor.identity,_world_scope(anchor.map_scope))
            if anchor.map_scope is not None:
                self._trusted_scope=anchor.map_scope
            self._last_seen_reached = False

    def submit(self, observation, snapshot, loss=None):
        if snapshot is None or observation.pose is None:
            return False
        epoch = (observation.camera_generation, observation.epoch)
        if not snapshot.matches(observation.camera_generation, epoch):
            return False
        try:
            correction = _planar(snapshot)
        except ValueError as exc:
            with self.condition:
                self.error = str(exc)
            return False
        with self.condition:
            if self.closed or self.paused:
                return False
            if self.epoch != epoch or self.scope != snapshot.scope:
                self.revision += 1
                self.invalidated_at = observation.depth_exposure_s
                self.result = None
                self.episode = None
                self._submitted_key = None
                if self.anchor is not None and (self.anchor.epoch != epoch
                        or self.anchor.map_scope is not None and self.anchor.map_scope != snapshot.scope):
                    # Keep source metadata inactive while the second independent
                    # query needed for a real submap link is still pending.
                    # A new identity/sighting or pause replaces this quarantine.
                    self.quarantined_anchor=self.anchor
                    self.anchor = None
                self.epoch, self.scope = epoch, snapshot.scope
            anchor = self.anchor or self.quarantined_anchor
            if anchor is not None and anchor.map_scope is None and anchor.epoch==epoch:
                anchor = replace(anchor,map_scope=snapshot.scope,
                    xy_map=_map_xy(correction,anchor.xy_odom),map_revision=snapshot.revision)
                self.anchor = anchor
                self._trusted_scope=snapshot.scope
            supported=anchor is not None and anchor.map_scope==snapshot.scope and anchor.epoch==epoch
            if (anchor is not None and not supported and snapshot.continuity_verified
                    and snapshot.reference_scope==self._trusted_scope
                    and _world_scope(anchor.map_scope)==snapshot.world_scope):
                # The backend has two independent references AND queries and
                # an explicit transform. Original target CAP/epoch/time remain
                # historical; only current local planning uses the new epoch.
                supported=True
            if (anchor is not None and not supported and snapshot.continuity_verified
                    and anchor.epoch==epoch and anchor.map_scope is not None
                    and (anchor.map_scope[0],anchor.map_scope[1],anchor.map_scope[3],anchor.map_scope[4])
                        ==(snapshot.scope[0],snapshot.scope[1],snapshot.scope[3],snapshot.scope[4])):
                # A real sighting in a provisional new submap preceded link
                # verification. Rebind those same measured odometry coordinates
                # to the now proved world frame; this is not a new sighting.
                anchor=replace(anchor,map_scope=snapshot.scope,
                    xy_map=_map_xy(correction,anchor.xy_odom),map_revision=snapshot.revision)
                supported=True
            if (anchor is not None and not supported and snapshot.scope==self._trusted_scope
                    and _world_scope(anchor.map_scope)==snapshot.world_scope):
                supported=True  # Previously accepted explicit link, same snapshot scope.
            if supported:
                self.anchor=anchor
                self.quarantined_anchor=None
                self._trusted_scope=snapshot.scope
                self._activate_visits(anchor.identity,snapshot.world_scope)
            search_authorized=True
            if loss is not None:
                if (not supported or anchor.identity != loss.identity
                        or not self._metric_support(anchor,loss,observation,correction)
                        or not 0 <= self.clock()-loss.loss_s < .35
                        or self.clock() >= loss.anchor_s+self.max_episode_s):
                    # Isolated maps still accumulate *real* depth while no
                    # trusted global target/bridge exists. No motion result is
                    # issued, and link proof can later migrate this exact ring.
                    loss=None
                    search_authorized=False
                else:
                    episode = loss.generation, loss.identity, loss.anchor
                    if episode != self.episode:
                        self.revision += 1
                        self.result = None
                        self.episode = episode
            if loss is None and self.episode is not None:
                self.revision += 1
                self.result = None
                self.episode = None
            key = epoch, observation.cap, observation.depth_exposure_s, snapshot.scope, snapshot.revision, self.episode
            if key == self._submitted_key:
                return False
            self._submitted_key = key
            if self.pending is not None:
                self.superseded += 1
            self.pending = ExplorationJob(self.revision, observation, snapshot, anchor, loss)
            self.submitted += 1
            self.condition.notify()
            return search_authorized

    def _metric_support(self, anchor, loss, observation, correction):
        if anchor.cap==loss.anchor_cap:
            visual=anchor.stamp if anchor.visual_stamp is None else anchor.visual_stamp
            return visual==loss.anchor_s and abs(anchor.stamp-visual)<=.006
        if not (anchor.cap<loss.anchor_cap and 0<=loss.anchor_s-anchor.stamp<=self.max_anchor_gap_s):
            return False
        start=_map_xy(correction,observation.pose[:2])
        bearing=math.remainder(math.atan2(anchor.xy_map[1]-start[1],anchor.xy_map[0]-start[0])
                               -observation.pose[2]-correction[2],2*math.pi)
        if loss.direction==0:
            return abs(bearing)<=math.radians(30)
        return loss.direction*bearing>=-math.radians(15)

    def latest(self):
        with self.condition:
            return self.result

    def valid(self, token, now):
        with self.condition:
            return (not self.closed and not self.paused and self.episode is not None
                    and token[0] == self.revision and token[1] == self.scope
                    and token[3] == self.episode[2]
                    and now < self.episode[2][1]+self.max_episode_s)

    def waypoint(self, observation, snapshot, loss, now):
        """Recheck source/episode/frame at the local planning handoff."""
        with self.condition:
            result, revision, anchor = self.result, self.revision, self.anchor
            paused = self.paused
        epoch = (observation.camera_generation, observation.epoch)
        if (paused or snapshot is None or result is None or anchor is None
                or result.revision != revision or result.epoch != epoch
                or result.map_scope != snapshot.scope or result.map_revision != snapshot.revision
                or result.loss_anchor != loss.anchor or anchor.identity != loss.identity
                or result.status not in ("found","at_goal","local_probe","retained_route","partial_route") or not result.poses_odom
                or not 0 <= now-loss.loss_s < .35
                or now >= loss.anchor_s+self.max_episode_s):
            return None
        # Choose a short onward point, rather than directly signing a global
        # path or borrowing its old map's collision assumptions.
        # Project the current position onto the returned polyline first. A
        # delayed result must never send us back to its old first pose.
        current_xy = tuple(observation.pose[:2])
        points = [tuple(p[:2]) for p in result.poses_odom]
        best = None
        for index,(a,b) in enumerate(zip(points,points[1:])):
            dx,dy=b[0]-a[0],b[1]-a[1]
            length=dx*dx+dy*dy
            t=0. if length==0 else min(1.,max(0.,((current_xy[0]-a[0])*dx+(current_xy[1]-a[1])*dy)/length))
            projected=(a[0]+t*dx,a[1]+t*dy)
            score=math.dist(projected,current_xy)
            if best is None or score<best[0]:
                best=(score,index,projected)
        onward=points if best is None else [best[2],*points[best[1]+1:]]
        if result.goal_odom is not None and (not onward or math.dist(onward[-1],result.goal_odom)>1e-8):
            # The lattice terminates within a positional tolerance. The final
            # tiny correction remains a waypoint for fresh local checking,
            # rather than getting stuck at a sampled endpoint beside the goal.
            onward.append(result.goal_odom)
        xy = current_xy
        remaining = .60
        for point in onward:
            distance = math.dist(xy, point)
            if distance >= remaining and distance > 0:
                xy = tuple(a+(b-a)*remaining/distance for a,b in zip(xy,point))
                break
            xy = point
            remaining -= distance
        at_end=result.goal_odom is not None and math.dist(xy,result.goal_odom)<.05
        yaw=result.goal_yaw_odom if (result.kind=="frontier" or result.status=="local_probe") and at_end else None
        token = result.revision, result.map_scope, result.map_revision, loss.anchor
        return ExplorationWaypoint(loss.identity, loss.anchor, anchor.stamp,
            loss.loss_s, loss.anchor_s+self.max_episode_s, token, xy, result.kind,yaw)

    def _frontier_hint(self, cells, origin, resolution, start, target, visited):
        """An observation-direction hint, explicitly NOT a verified route.

        The fallback never changes cells or certifies unknown space. Its only
        consumer is the current local planner, which signs a fresh short sweep
        under the project's existing unknown-space policy.
        """
        free=cells==0;unknown=cells==-1
        edge=np.zeros(cells.shape,bool)
        edge[1:] |= free[1:] & unknown[:-1]
        edge[:-1] |= free[:-1] & unknown[1:]
        edge[:,1:] |= free[:,1:] & unknown[:,:-1]
        edge[:,:-1] |= free[:,:-1] & unknown[:,1:]
        rows,cols=np.nonzero(edge)
        options=[]
        for row,col in zip(rows,cols):
            edge_xy=(origin[0]+(col+.5)*resolution,origin[1]+(row+.5)*resolution)
            desired=math.atan2(target[1]-start[1],target[0]-start[0])
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                nr,nc=row+dy,col+dx
                if not (0<=nr<cells.shape[0] and 0<=nc<cells.shape[1] and cells[nr,nc]==-1):
                    continue
                # The cell at the unknown edge is a viewing direction, not
                # the axle's destination. Keep the nose on the measured side
                # and allow a near/same-XY observation goal to finish its turn.
                setback=self.body.front+2*resolution
                xy=(edge_xy[0]-dx*setback,edge_xy[1]-dy*setback)
                distance=math.dist(start[:2],xy)
                if distance>self.history.size_m/math.sqrt(2):
                    continue
                if any(math.dist(xy,p)<.45 for p in visited):
                    continue
                yaw=math.atan2(dy,dx)
                score=.6*math.dist(edge_xy,target)+distance+.25*abs(math.remainder(yaw-desired,2*math.pi))
                options.append((score,xy,yaw))
        grid=Grid.from_cells(cells,resolution)
        for _,xy,yaw in sorted(options):
            pose=Pose(xy[0]-origin[0],xy[1]-origin[1],yaw)
            # This is only an observation hint: unknowns stay unknown, and
            # never certify motion. Measured walls reject the goal outright;
            # the real local planner checks the complete approaching sweep.
            if not any(kind=="occupied" for kind,_,_ in grid.box_contacts(*body_box(pose,self.body))):
                return xy,yaw
        return None

    def local_hints(self, observation, snapshot):
        """Place only known world contacts into an unknown local planning area.

        Global failure cannot erase a real wall by falling back to a local
        observation probe. Conversely an older map point cannot overwrite a
        current measured free patch; the caller preserves current/history-free
        evidence and raw depth remains a separate layer in the wheel guards.
        """
        with self.condition:
            result=self.result
            if result is None or result.revision!=self.revision:return None
        epoch=(observation.camera_generation,observation.epoch)
        if (snapshot is None or result.map_cells is None or result.epoch!=epoch
                or result.map_scope!=snapshot.scope or result.map_revision!=snapshot.revision):
            return None
        correction=_planar(snapshot)
        xy=_map_xy(correction,observation.pose[:2])
        pose=(*xy,observation.pose[2]+correction[2])
        rows,cols=np.indices(observation.grid.shape)
        x=observation.origin[0]+(cols+.5)*observation.resolution
        y=observation.origin[1]+(rows+.5)*observation.resolution
        return patch_evidence(result.map_cells,result.map_origin,result.map_resolution,
            pose,(0.,0.,0.),x,y,observation.resolution/2,observation.resolution/2)==1

    def _calculate(self, job):
        obs, snapshot = job.observation, job.snapshot
        epoch = obs.camera_generation, obs.epoch
        correction = _planar(snapshot)
        # Instantaneous people remain in local collision checks; they are not
        # persistent walls in the exploration free-space memory.
        grid = np.where(obs.dynamic, -1, obs.grid).astype(np.int8)
        atlas=self.atlases.get(snapshot.world_scope)
        if atlas is None:
            atlas=OccupancyAtlas(self.history.resolution,self.history.ttl,self.history.size_m,max_layers=4)
            self.atlases[snapshot.world_scope]=atlas
            while len(self.atlases)>2:self.atlases.popitem(last=False)
        self.atlases.move_to_end(snapshot.world_scope)
        if snapshot.continuity_verified and epoch not in atlas.layers:
            for world,provisional in tuple(self.atlases.items()):
                scope=self._atlas_scopes.get((world,epoch))
                if (provisional is not atlas and epoch in provisional.layers
                        and scope is not None and (scope[0],scope[1],scope[3],scope[4])
                        ==(snapshot.session_id,snapshot.submap_id,snapshot.generation,epoch)):
                    atlas.adopt_epoch(provisional,epoch,correction,map_id=snapshot.world_scope,
                        reference_epoch=snapshot.reference_scope[-1],verified=True)
                    break
        if atlas.last_stamp is None or obs.depth_exposure_s>atlas.last_stamp:
            atlas.observe(snapshot.world_scope,epoch,correction,obs.depth_exposure_s,
                obs.pose,grid,obs.origin,linked=snapshot.continuity_verified)
        elif obs.depth_exposure_s==atlas.last_stamp and epoch==atlas.epoch:
            # A new background correction can arrive without a new depth
            # measurement. Change placement only, never reinsert or re-stamp.
            atlas.layers[epoch].map_from_odom=correction
        else:
            return None
        self.history=atlas.layers[epoch].grid
        self._atlas_scopes[(snapshot.world_scope,epoch)]=snapshot.scope
        self._atlas_scopes={key:value for key,value in self._atlas_scopes.items()
                            if key[0] in self.atlases and key[1] in self.atlases[key[0]].layers}
        if job.loss is None:
            return None
        start_xy = _map_xy(correction, obs.pose[:2])
        start = (*start_xy, obs.pose[2]+correction[2])
        if _world_scope(job.anchor.map_scope) != snapshot.world_scope:
            raise ValueError("unverified_target_map_frame")
        # A lost person's last world measurement is fixed in its map frame.
        # A later loop correction changes our estimated position, not that
        # measurement's source time or its saved world coordinate.
        target = job.anchor.xy_map
        # History is kept in continuous odometry. Query it in map axes with the
        # current correction; changing loop correction never re-stamps cells.
        side, res = self.history.side, self.history.resolution
        origin = (start_xy[0]-side*res/2, start_xy[1]-side*res/2)
        cells = atlas.view(obs.depth_exposure_s,(side,side),origin)
        # Sparse graph endpoints add only positive hints in previously unknown
        # cells. Current observed free space wins over an older graph point;
        # absence of ORB points never adds free space.
        hints = occupied_hints_odom(snapshot,generation=obs.camera_generation,epoch=epoch)
        hint_count=0
        if len(hints):
            c,s=math.cos(correction[2]),math.sin(correction[2])
            mapped=hints @ np.array(((c,s),(-s,c)))+np.array(correction[:2])
            indices=np.floor((mapped-np.asarray(origin))/res).astype(int)
            valid=(indices[:,0]>=0)&(indices[:,1]>=0)&(indices[:,0]<side)&(indices[:,1]<side)
            cols,rows=indices[valid].T
            unknown=cells[rows,cols]==-1
            hint_count=len(set(zip(rows[unknown],cols[unknown])))
            cells[rows[unknown],cols[unknown]]=1
        cells = np.frombuffer(cells.tobytes(), dtype=np.int8).reshape(cells.shape)
        with self.condition:
            visited = tuple(self.visited)
            selected = self._selected_goal
            last_seen_reached = self._last_seen_reached
            previous = self.result
        if math.dist(start_xy,target)<.25:
            last_seen_reached=True
            with self.condition:
                if job.revision==self.revision:self._last_seen_reached=True
        visited_now=(selected is not None and selected[0]==snapshot.world_scope
            and selected[4]=="frontier" and math.dist(start_xy,selected[1])<=EXPLORATION_ARRIVAL_M
            and selected[2] is not None
            and abs(math.remainder(start[2]-selected[2],2*math.pi))<=EXPLORATION_YAW_TOL
            and obs.depth_exposure_s>selected[3] and (obs.grid>=0).any())
        if visited_now:
            with self.condition:
                if (job.revision == self.revision and snapshot.scope == self.scope
                        and selected[1] not in self.visited):
                    self.visited.append(selected[1])
                    self.visited = self.visited[-64:]
                visited = tuple(self.visited)
        route = self.selector(cells, origin, res, start, target, self.body,
                              visited=visited, search_frontiers=True,
                              prefer_last_seen=not last_seen_reached,
                              known_current_body=getattr(obs,"quality",None) in ("tracking","wheel_aligned"),
                              max_expansions=self.max_expansions,frontier_candidates=8,allow_prefix=True)
        if route.status=="at_goal" and route.kind=="last_seen":
            with self.condition:
                if job.revision==self.revision:self._last_seen_reached=True
            last_seen_reached=True
            route=self.selector(cells, origin, res, start, target, self.body,
                visited=visited,search_frontiers=True,prefer_last_seen=False,
                known_current_body=getattr(obs,"quality",None) in ("tracking","wheel_aligned"),
                max_expansions=self.max_expansions,frontier_candidates=8,allow_prefix=True)
        global_status=route.status
        status,kind=route.status,route.kind
        goal = None if route.goal_xy is None else tuple(route.goal_xy)
        poses = tuple(tuple(p) for p in route.poses)
        frontier=getattr(route,"frontier_xy",None)
        desired_map_yaw=(math.atan2(frontier[1]-goal[1],frontier[0]-goal[0])
                         if frontier is not None and goal is not None else None)
        route_source_cap,route_source_stamp=obs.cap,obs.depth_exposure_s
        previous_stamp=(None if previous is None else
            previous.source_stamp if previous.route_source_stamp is None else previous.route_source_stamp)
        # Exhausting a background CPU budget is not new obstacle evidence.
        # Keep a compatible old path only as a navigation hint; the collision
        # cells below are from this actual new observation, and every issued
        # short segment still needs the fresh local sweep and wheel guards.
        if (global_status=="search_limit" and previous is not None
                and previous.status in ("found","retained_route","partial_route")
                and previous.revision==job.revision and previous.epoch==epoch
                and previous.map_scope==snapshot.scope and previous.map_revision==snapshot.revision
                and previous.loss_anchor==job.loss.anchor and previous.goal_odom is not None
                and previous.poses_odom and previous.kind in ("last_seen","frontier")
                and not (previous.kind=="last_seen" and last_seen_reached)
                and _map_xy(correction,previous.goal_odom) not in visited
                and 0<=obs.depth_exposure_s-previous_stamp<=self.history.ttl):
            status,kind="retained_route",previous.kind
            goal=_map_xy(correction,previous.goal_odom)
            poses=tuple((*_map_xy(correction,p[:2]),p[2]+correction[2]) for p in previous.poses_odom)
            desired_map_yaw=(None if previous.goal_yaw_odom is None else previous.goal_yaw_odom+correction[2])
            route_source_cap=(previous.source_cap if previous.route_source_cap is None else previous.route_source_cap)
            route_source_stamp=previous_stamp
        if status not in ("found","at_goal","retained_route","partial_route"):
            hint=self._frontier_hint(cells,origin,res,start,target,visited)
            if hint is not None:
                # No fake 'found' global route. Actual local depth, body and
                # brake sweep decide whether this short probe can be issued.
                goal,desired_map_yaw=hint
                status,kind="local_probe","frontier"
                poses=(start,(*goal,desired_map_yaw))
        if any(len(p) != 3 or not all(map(math.isfinite, p)) for p in poses):
            raise ValueError("invalid global route poses")
        odom = tuple((*_odom_xy(correction, p[:2]), p[2]-correction[2]) for p in poses)
        goal_yaw=(desired_map_yaw-correction[2] if desired_map_yaw is not None
                  else odom[-1][2] if odom and kind=="frontier" else None)
        if goal is not None and (len(goal) != 2 or not all(map(math.isfinite, goal))):
            raise ValueError("invalid global route goal")
        result = ExplorationResult(job.revision, epoch, snapshot.scope, snapshot.revision,
            obs.cap, obs.depth_exposure_s, job.loss.anchor, status, kind,
            odom, None if goal is None else _odom_xy(correction, goal), self.clock(), len(visited),global_status,hint_count,
            cells,origin,res,goal_yaw,route_source_cap,route_source_stamp)
        return result, goal

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                job, self.pending = self.pending, None
            try:
                value = self._calculate(job)
            except Exception as exc:
                # Exploration is optional: its diagnostic failure cannot stop
                # the existing local FOLLOW/perception/motor workers.
                with self.condition:
                    self.error = str(exc)
                    if job.revision == self.revision:
                        self.result = None
            else:
                with self.condition:
                    self.completed += 1
                    if job.revision == self.revision and not self.paused:
                        self.result = None if value is None else value[0]
                        if value is not None and value[1] is not None:
                            yaw=value[0].goal_yaw_odom
                            yaw=None if yaw is None else yaw+_planar(job.snapshot)[2]
                            self._selected_goal = (job.snapshot.world_scope,value[1],yaw,
                                                   job.observation.depth_exposure_s,value[0].kind)
                        self.error = None
            if self.on_ready is not None:
                self.on_ready()

    def close(self, timeout=2.):
        with self.condition:
            self.closed = True
            self.pending = self.result = None
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout)
        return self.thread is None or not self.thread.is_alive()
