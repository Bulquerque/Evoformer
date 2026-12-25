"""Online policy based solely on earlier internal validation events."""
from collections import deque
from statistics import median


class AdaptiveController:
    """Switch the incumbent gate and operator credit independently.

    A short rolling history and fixed thresholds avoid tuning on benchmark
    outcomes. No held-out predictions or task identifiers enter decisions.
    """
    def __init__(self):
        self.window = deque(maxlen=12)

    def decide(self, remaining):
        history = list(self.window)
        if len(history)<4:
            return dict(credit=False,gate=False,warmup=True,remaining=max(0.,remaining))
        costs,weak,useful = zip(*history)
        typical=max(.005,median(costs))
        left=max(0.,remaining)/typical
        spread=max(costs)/typical
        unstable=sum(weak)/len(history)
        signal=sum(useful)/len(history)
        return dict(credit=bool(signal>0 and (spread>=1.75 or left<=8)),
                    gate=bool(unstable>=.5 or left<=4),
                    warmup=False,remaining=max(0.,remaining),left=left,
                    spread=spread,unstable=unstable,signal=signal)

    def observe(self, cost, edit, guard):
        self.window.append((max(.005,cost),
                            abs(guard['paired_mse_gain'])<=guard['standard_error'],
                            edit['discounted']>0))
