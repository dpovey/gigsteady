"""One line of progress on stderr: live in a terminal, a line per quarter in a log file."""
import sys
import time


class Progress:
    def __init__(self, label: str, total: int, unit: str = "frames"):
        self.label, self.total, self.unit = label, total, unit
        self.t0, self.shown, self.quarter = time.time(), 0.0, 0
        self.live = sys.stderr.isatty()
        self._say(f"{label}: {total} {unit}", end="" if self.live else "\n")

    def _say(self, text: str, end: str) -> None:
        print(f"\r\033[K{text}" if self.live else text, end=end, file=sys.stderr, flush=True)

    def update(self, done: int) -> None:
        now, share = time.time(), done / max(self.total, 1)
        left = (now - self.t0) * (1 - share) / share if share else 0.0
        text = f"{self.label}: {share:.0%} of {self.total} {self.unit}, about {left:.0f} s left"
        if self.live and now - self.shown > 0.2:
            self.shown = now
            self._say(text, end="")
        elif not self.live and int(share * 4) > self.quarter and share < 1:
            self.quarter = int(share * 4)
            self._say(text, end="\n")

    def done(self) -> None:
        self._say(f"{self.label}: done in {time.time() - self.t0:.0f} s", end="\n")
