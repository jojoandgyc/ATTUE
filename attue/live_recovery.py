"""Bounded link recovery on the existing single motor owner, not a new writer."""
import math


POLICY = 'bounded_session_recovery_v1'
LINK_RECOVERY_S = 6.
FEEDBACK_RETRY_S = .02
STILLNESS_MAX_GAP_S = .30
MAX_LINK_RECOVERIES = 2
LINK_RECOVERY_RATE_WINDOW_S = 10.


def _link_proof(report):
    return (isinstance(report,dict) and report.get('outcome')=='recovered'
            and report.get('fence_completed') is True
            and set(report.get('stop_acknowledged') or ())=={'left','right'}
            and report.get('error_codes')==dict(left=0,right=0))


class LinkRecovery:
    """Fence old RPM, then wait for a proven link and real post-recovery zeros."""
    def __init__(self,executor,log,*,clock,report=None):
        self.executor,self.log,self.clock=executor,log,clock
        self.started_at=self.clock()
        self.deadline=self.started_at+LINK_RECOVERY_S
        self.proven_at=self.previous_zero=None
        self.report=report
        self.failed_sequence=report.get('failed_sequence') if isinstance(report,dict) else None
        executor.fence_motor_recovery(self.started_at)
        log.emit('attue_recovery',phase='quarantined',event_at=self.started_at,deadline=self.deadline)

    def require_time(self):
        if self.clock()>=self.deadline:
            self.log.emit('attue_recovery',phase='deadline_exhausted',event_at=self.started_at,
                          deadline=self.deadline)
            raise RuntimeError('motor recovery deadline exceeded; standstill unconfirmed')

    def rejected(self):
        self.previous_zero=None

    def pending_link(self):
        """A new driver handshake invalidates any preceding stillness proof."""
        if self.proven_at is not None or self.report is not None:
            self.failed_sequence=None
        self.proven_at=self.previous_zero=None
        self.report=None
        if self.failed_sequence is None:
            report=getattr(self.executor.motor,'feedback_recovery_diagnostics',None)
            if isinstance(report,dict) and report.get('outcome')=='in_progress':
                self.failed_sequence=report.get('failed_sequence')

    def observe(self):
        """Consume the latest accepted read; the original deadline never moves."""
        self.require_time()
        now=self.clock()
        motor=self.executor.motor
        if motor.feedback_recovery_active:
            self.pending_link()
            return False
        if self.proven_at is None:
            report=self.report if self.report is not None else motor.feedback_recovery_diagnostics
            if (not _link_proof(report) or self.failed_sequence is not None
                    and self.failed_sequence!=report.get('failed_sequence')):
                raise RuntimeError('motor recovery cleared without proven dual STOP and wire fence')
            # Do not count the handshake's last snapshot as a later read.
            self.proven_at=now
            self.log.emit('attue_recovery',phase='link_verified',event_at=self.started_at,t=now)
            return False
        stamp,left,right,trusted=self.executor.history[-1]
        clean=(trusted is True and all(map(math.isfinite,(stamp,left,right)))
               and self.proven_at<stamp<=now and now-stamp<=.15 and left==right==0.)
        last=self.previous_zero
        self.previous_zero=stamp if clean else None
        complete=clean and last is not None and 0<stamp-last<=STILLNESS_MAX_GAP_S
        self.log.emit('attue_recovery_stillness',event_at=self.started_at,sampled_at=stamp,
                      left_rpm=left,right_rpm=right,consecutive_zero=2 if complete else int(clean))
        if complete:
            self.executor.confirm_motor_recovery(now)
            self.log.emit('attue_recovery',phase='standstill_verified',event_at=self.started_at,
                          verified_at=now,zero_sample_times=[last,stamp],requires_new_route=True)
        return complete