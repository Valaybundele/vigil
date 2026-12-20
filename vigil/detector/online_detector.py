class OnlineEpisodicDetector:
    """Opens an episode when s1 >= t1. Each frame in the episode adds dt * max(max(s1, s2) - k0, 0), where dt is
    the number of frames since the previous episode frame. Confirms once the sum reaches a_conf and the log mask area
    has changed by at least `jump` between two episode frames. Closes at the first frame with s1 < t1 that comes at
    least `merge` frames after the last frame with s1 >= t1."""

    def __init__(self, t1=0.06, a_conf=3.0, jump=0.2, k0=0.15, merge=24):
        self.t1, self.a_conf, self.jump, self.k0, self.merge = t1, a_conf, jump, k0, merge
        self.reset()

    def reset(self):
        self._open = False
        self._area = 0.0
        self._jump_ok = False
        self._confirmed = False
        self._last_logA = None
        self._last_fire_fidx = None

    def feed(self, fidx, s1, s2, logA):
        s1 = 0.0 if s1 is None else float(s1)
        s2 = 0.0 if s2 is None else float(s2)
        sc = max(s1, s2)
        fire = s1 >= self.t1
        confirmed_now = None

        if self._open:
            if self._last_fire_fidx is not None and (fidx - self._last_fire_fidx) >= self.merge and not fire:
                self._open = False
        if not self._open and fire:
            self._open = True
            self._area = 0.0
            self._jump_ok = False
            self._confirmed = False
            self._prev_in_event = None

        if self._open:
            dt = 1.0 if self._prev_in_event is None else max(1.0, fidx - self._prev_in_event)
            self._area += dt * max(0.0, sc - self.k0)
            if (
                self._prev_in_event is not None
                and self._last_logA is not None
                and logA is not None
                and abs(logA - self._last_logA) >= self.jump
            ):
                self._jump_ok = True
            if not self._confirmed and self._area >= self.a_conf and self._jump_ok:
                self._confirmed = True
                confirmed_now = fidx
            self._prev_in_event = fidx
            if fire:
                self._last_fire_fidx = fidx

        if logA is not None:
            self._last_logA = logA
        return confirmed_now
