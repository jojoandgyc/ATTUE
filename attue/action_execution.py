"""Finite wheel-measured execution, separate from observation admission clocks.

No command RPM enters progress. A source frame is kept unchanged and accepted
feedback carries its pose forward for the lifetime of one bounded action.
"""
from dataclasses import dataclass
import math


def _integrate_feedback(history, start, end, model, *, exposure=False):
    if not all(map(math.isfinite, (start, end))) or end < start:
        raise ValueError("invalid execution integration clock")
    rows = [row for row in history if row[0] <= end]
    index = next((i for i in range(len(rows)-1, -1, -1) if rows[i][0] <= start), None)
    if index is None:
        raise ValueError("missing feedback at action source")
    rows = rows[index:]
    bracket = next((row for row in history if row[0] > end), None) if exposure else None
    end_bracketed = (bracket is not None and len(bracket) >= 4 and bracket[3] is True
                     and all(map(math.isfinite, bracket[:3]))
                     and 0 < bracket[0]-rows[-1][0] <= .30+1e-9)
    if start-rows[0][0] > .15+1e-9:
        # This is a historical interval, not the freshness of current motion.
        # Already received samples on both sides establish a measured bracket;
        # retain the same piecewise-held integration and 300 ms gap bound.
        following = rows[1] if len(rows)>1 else bracket if end_bracketed else None
        if following is None or not start<following[0]<=rows[0][0]+.3+1e-9:
            raise ValueError("missing feedback at action source")
    if (end-rows[-1][0] > .15+1e-9 and not end_bracketed
            or any(len(row)<4 or row[3] is not True
                   or not all(math.isfinite(v) for v in row[:3]) for row in rows)
            or any(not 0 < b[0]-a[0] <= .3+1e-9 for a,b in zip(rows,rows[1:]))):
        raise ValueError("untrusted or discontinuous execution feedback")
    x = y = yaw = distance = rotation = 0.
    stamp = start
    for i,row in enumerate(rows):
        until = rows[i+1][0] if i+1 < len(rows) else end
        dt = until-stamp
        v,w = model.motion(row[1],row[2])
        if not all(map(math.isfinite,(v,w))) or dt < 0:
            raise ValueError("invalid measured execution motion")
        if abs(w)<1e-9:
            x += v*dt*math.cos(yaw)
            y += v*dt*math.sin(yaw)
        else:
            x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
            y -= v/w*(math.cos(yaw+w*dt)-math.cos(yaw))
        yaw += w*dt
        distance += abs(v)*dt
        rotation += abs(w)*dt
        stamp = until
    return (x,y,yaw),model.motion(rows[-1][1],rows[-1][2]),distance,rotation


def motion_from_feedback(history, start, end, model):
    """Measured SE(2) over an arbitrary interval, with unchanged sample checks.

    Unlike short observation projection, this has no 600 ms total-duration
    ceiling. The caller owns a finite action deadline and enough wheel history.
    A historical start may be bracketed by already received trusted samples
    at most 300 ms apart. Unbracketed starts and the latest current sample
    remain subject to 150 ms freshness; gaps may not exceed 300 ms.
    """
    pose,motion,_,_ = _integrate_feedback(history,start,end,model)
    return pose,motion


def motion_between_exposures(history, start, end, model, *, max_interval_sec=.60):
    """Use received feedback on either side of old exposure timestamps."""
    if not 0 <= start <= end or not 0 <= end-start <= max_interval_sec <= .60:
        raise ValueError("invalid exposure integration clock")
    pose, motion, _, _ = _integrate_feedback(history, start, end, model, exposure=True)
    return pose, motion


def stationary_feedback(history, start, now, model):
    """Require continuous accepted zero readings and current sample freshness."""
    rows = tuple(row for row in history if row[0] <= now)
    before = next((i for i in range(len(rows)-1, -1, -1) if rows[i][0] <= start), None)
    if before is None or any(row[1:3] != (0., 0.) for row in rows[before:]):
        return False
    try:
        motion_from_feedback(rows, start, now, model)
    except ValueError:
        return False
    return True


def _frozen(value):
    return tuple(_frozen(v) for v in value) if isinstance(value,(list,tuple)) else value


def candidate_key(route):
    plan = route.plan
    return (getattr(route.observation,"camera_generation",None),_frozen(plan.epoch),
            _frozen(plan.target_id),_frozen(getattr(plan,"search_anchor",None)),
            plan.cap,plan.map_stamp,getattr(plan,"target_stamp",plan.map_stamp),
            plan.action,plan.distance_m,plan.angle_rad,
            getattr(plan,"authority_stamp",None),_frozen(getattr(plan,"exploration_token",None)),
            getattr(plan,"search_deadline_s",None),getattr(plan,"wheel_search_recovery",False))


def fresh_candidate(route, now, not_before=-math.inf):
    if route is None:
        return False
    p = route.plan
    target = getattr(p,"authority_stamp",None)
    target = getattr(p,"target_stamp",p.map_stamp) if target is None else target
    if getattr(p,"search_anchor",None) is not None:
        from .live_body_follow import BODY_FOLLOW_FRAME
        if getattr(p,"frame_id",None)==BODY_FOLLOW_FRAME and p.target_stamp<not_before:
            return False
    recovery = getattr(p, "search_recovery_at", None)
    # Reusing the last bearing can cross this localization reset only.
    if recovery is not None and not not_before <= recovery <= min(p.map_stamp, target):
        return False
    accepted=getattr(route,"accepted_at",None)
    commit=now if accepted is None else accepted
    return (all(map(math.isfinite,(p.map_stamp,target,p.valid_until,now,commit,p.distance_m,p.angle_rad)))
            and min(p.map_stamp,target,commit)>=not_before
            and max(p.map_stamp,target)<=commit<p.valid_until and commit<=now
            and 0<=now-commit<=8.)


def same_direction(a, b):
    """Same ownership/episode and forward/reverse/turn sense, not exact curvature."""
    p,q = a.plan,b.plan
    if (p.epoch!=q.epoch or p.target_id!=q.target_id
            or getattr(a.observation,"camera_generation",None)!=getattr(b.observation,"camera_generation",None)
            or getattr(p,"search_anchor",None)!=getattr(q,"search_anchor",None)
            or p.action=="hold" or q.action=="hold"):
        return False
    if bool(p.distance_m)!=bool(q.distance_m):
        return False
    if p.distance_m*q.distance_m<0 or p.angle_rad*q.angle_rad<0:
        return False
    return True


def source_not_older(candidate, reference):
    """Out-of-order work for one owner cannot replace a newer admitted source."""
    p,q=candidate.plan,reference.plan
    if (p.epoch!=q.epoch or p.target_id!=q.target_id
            or getattr(candidate.observation,"camera_generation",None)!=getattr(reference.observation,"camera_generation",None)):
        return True
    a,b=getattr(p,"authority_stamp",None),getattr(q,"authority_stamp",None)
    a=getattr(p,"target_stamp",p.map_stamp) if a is None else a
    b=getattr(q,"target_stamp",q.map_stamp) if b is None else b
    return (p.map_stamp>=q.map_stamp
            and a>=b)


@dataclass
class ActionExecution:
    execution_id: int
    revision: tuple
    route: object
    admitted_at: float
    expires_at: float
    consumed_distance: float = 0.
    consumed_angle: float = 0.
    waiting_for_direction: bool = False

    @classmethod
    def admit(cls, execution_id, route, now, history, model, nominal_speed, acceleration, braking):
        if not fresh_candidate(route,now):
            raise ValueError("candidate source is not fresh for admission")
        accepted=getattr(route,"accepted_at",None)
        commit=now if accepted is None else accepted
        action = cls(execution_id,candidate_key(route),route,commit,commit)
        _,_,remaining = action.progress(history,commit,model)
        if remaining<=1e-9 or nominal_speed<=0 or min(acceleration,braking)<=0:
            raise ValueError("empty execution budget")
        # Time is an independent backstop: stopped wheels cannot keep an action
        # alive forever. Source expiry itself is never changed or renewed.
        ramp = nominal_speed/acceleration+nominal_speed/braking
        action.expires_at = commit+min(8.,remaining/nominal_speed+ramp+.31)
        search_deadline = getattr(route.plan,"search_deadline_s",None)
        if search_deadline is not None and route.plan.action in ("search_left", "search_right"):
            if not math.isfinite(search_deadline):
                raise ValueError("invalid search execution deadline")
            action.expires_at = min(action.expires_at,search_deadline)
        if now>=action.expires_at:
            raise TimeoutError("execution handoff budget already elapsed")
        _,_,remaining = action.progress(history,now,model)
        if remaining<=0:
            raise TimeoutError("execution handoff travel already consumed")
        return action

    def progress(self, history, now, model):
        p = self.route.plan
        pose,motion,distance,rotation = _integrate_feedback(history,p.map_stamp,now,model)
        # Physical backtracking/jitter cannot refund already consumed travel.
        self.consumed_distance=max(self.consumed_distance,distance)
        self.consumed_angle=max(self.consumed_angle,rotation)
        return pose,motion,self.remaining()

    def remaining(self, *, additional_distance=0., additional_angle=0.):
        """Evaluate prospective travel without updating measured progress."""
        p = self.route.plan
        distance = self.consumed_distance+additional_distance
        rotation = self.consumed_angle+additional_angle
        if p.distance_m:
            remaining=abs(p.distance_m)-distance
            if abs(p.angle_rad)>1e-9:
                angular=(abs(p.angle_rad)-rotation)*abs(p.distance_m/p.angle_rad)
                remaining=min(remaining,angular)
        else:
            remaining=abs(p.angle_rad)-rotation
        return remaining
