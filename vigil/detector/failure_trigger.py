from typing import Any, Dict, Optional, Set

# Written into results.json (per-object "sfd" -> "config").
GENERATOR_VERSION = "2026-09-13-sfd-trigger-v1"

# Thresholds set on SA-V val.
TAU_NOW = 0.24864978826642758
TAU_WAIT = 0.21867794524834774
TAU_PTR_COS_RAW = 0.13880868256092072
TAU_OBJECTNESS = -2.859375

COMMISSION_RULES = ("C1", "C2")
ABSENCE_RULES = ("A1", "A2")


class FailureTrigger:
    """Turns detector confirmations and empty-mask polls into corrector calls.

    VIGIL uses C1 and A2:
      C1 (wrong object): fires on an episode confirmation with s1 >= tau_now.
      A2 (missed object): every poll_frames consecutive empty frames, fires when objectness_logit >= tau_objectness.
    C2 and A1 are alternative rules that VIGIL does not use.
    """

    def __init__(
        self,
        commission: Optional[str] = None,
        absence: Optional[str] = None,
        tau_now: float = TAU_NOW,
        tau_wait: float = TAU_WAIT,
        wait_frames: int = 12,
        poll_frames: int = 12,
        tau_ptr_cos: float = TAU_PTR_COS_RAW,
        tau_objectness: float = TAU_OBJECTNESS,
    ):
        if commission not in (None, "C1", "C2"):
            raise ValueError(f"commission rule must be None/C1/C2, got {commission!r}")
        if absence not in (None, "A1", "A2"):
            raise ValueError(f"absence rule must be None/A1/A2, got {absence!r}")
        if commission is None and absence is None:
            raise ValueError("at least one rule is required")
        self.commission = commission
        self.absence = absence
        self.tau_now = float(tau_now)
        self.tau_wait = float(tau_wait)
        self.wait_frames = int(wait_frames)
        self.poll_frames = int(poll_frames)
        self.tau_ptr_cos = float(tau_ptr_cos)
        self.tau_objectness = float(tau_objectness)
        if self.wait_frames < 1 or self.poll_frames < 1:
            raise ValueError("wait_frames and poll_frames must be >= 1")
        self.n_frames = 0
        self.n_confirms = 0
        self.n_swallowed = 0
        self.n_scheduled = 0
        self.n_wait_checks = 0
        self.n_wait_dropped = 0
        self.n_polls = 0
        self.n_missing_signal = 0
        self.n_fires: Dict[str, int] = {r: 0 for r in COMMISSION_RULES + ABSENCE_RULES}
        self.n_resets = 0
        self.n_restep_cleared = 0
        self.fires = []
        self._pending: Set[int] = set()
        self._empty_run = 0
        self._last_fidx: Optional[int] = None

    def reset(self):
        self._pending.clear()
        self._empty_run = 0
        self.n_resets += 1

    def config(self) -> Dict[str, Any]:
        return dict(
            generator_version=GENERATOR_VERSION,
            commission=self.commission,
            absence=self.absence,
            tau_now=self.tau_now,
            tau_wait=self.tau_wait,
            wait_frames=self.wait_frames,
            poll_frames=self.poll_frames,
            tau_ptr_cos_raw=self.tau_ptr_cos,
            tau_objectness=self.tau_objectness,
        )

    def is_poll_frame(self, pred_area) -> bool:
        if self.absence is None:
            return False
        if (pred_area or 0) > 0:
            return False
        return (self._empty_run + 1) % self.poll_frames == 0

    def step(
        self,
        fidx: int,
        pred_area,
        s1: Optional[float],
        confirm: bool,
        ptr_cos: Optional[float] = None,
        objectness_logit: Optional[float] = None,
    ) -> Dict[str, Any]:
        fidx = int(fidx)
        if self._last_fidx is not None and fidx <= self._last_fidx and self._pending:
            self._pending.clear()
            self.n_restep_cleared += 1
        self._last_fidx = fidx
        self.n_frames += 1
        box = (pred_area or 0) > 0
        out: Dict[str, Any] = dict(
            fire=None,
            channel=None,
            confirm=bool(confirm),
            swallowed=False,
            scheduled=None,
            wait_check=False,
            poll=False,
            missing_signal=False,
            s1=s1,
            ptr_cos=ptr_cos,
            objectness_logit=objectness_logit,
            pred_area=int(pred_area or 0),
            empty_run=None,
        )

        if self.commission is not None:
            stale = [p for p in self._pending if p < fidx]
            for p in stale:
                self._pending.discard(p)
                self.n_wait_dropped += 1
            if fidx in self._pending:
                self._pending.discard(fidx)
                out["wait_check"] = True
                self.n_wait_checks += 1
                if box and s1 is not None and float(s1) >= self.tau_wait:
                    out["fire"] = "C2"
                elif box and s1 is None:
                    out["missing_signal"] = True
                    self.n_missing_signal += 1
            if confirm:
                self.n_confirms += 1
                if self.commission == "C1":
                    if s1 is None:
                        out["missing_signal"] = True
                        self.n_missing_signal += 1
                        out["swallowed"] = True
                    elif float(s1) >= self.tau_now:
                        assert out["fire"] is None
                        out["fire"] = "C1"
                    else:
                        out["swallowed"] = True
                else:
                    tgt = fidx + self.wait_frames
                    self._pending.add(tgt)
                    out["scheduled"] = tgt
                    out["swallowed"] = True
                    self.n_scheduled += 1
                if out["swallowed"]:
                    self.n_swallowed += 1

        if self.absence is not None:
            if box:
                self._empty_run = 0
            else:
                self._empty_run += 1
                if self._empty_run % self.poll_frames == 0:
                    out["poll"] = True
                    self.n_polls += 1
                    if self.absence == "A1":
                        if ptr_cos is None:
                            out["missing_signal"] = True
                            self.n_missing_signal += 1
                        elif float(ptr_cos) <= self.tau_ptr_cos:
                            assert out["fire"] is None
                            out["fire"] = "A1"
                    else:
                        if objectness_logit is None:
                            out["missing_signal"] = True
                            self.n_missing_signal += 1
                        elif float(objectness_logit) >= self.tau_objectness:
                            assert out["fire"] is None
                            out["fire"] = "A2"
            out["empty_run"] = self._empty_run

        if out["fire"] is not None:
            out["channel"] = "commission" if out["fire"] in COMMISSION_RULES else "absence"
            self.n_fires[out["fire"]] += 1
            self.fires.append((fidx, out["fire"]))
        return out

    def stats(self) -> Dict[str, Any]:
        return dict(
            frames=self.n_frames,
            confirms=self.n_confirms,
            swallowed=self.n_swallowed,
            scheduled=self.n_scheduled,
            wait_checks=self.n_wait_checks,
            wait_dropped=self.n_wait_dropped,
            polls=self.n_polls,
            missing_signal=self.n_missing_signal,
            fires=dict(self.n_fires),
            n_fires=len(self.fires),
            resets=self.n_resets,
            restep_cleared=self.n_restep_cleared,
            pending=sorted(self._pending),
        )
