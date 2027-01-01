"""The agent as it is submitted, with a notebook on its shoulder: one line for every reply, for submit/gpu_whole_test.py. It only looks, it changes nothing."""
import agent, chooser

def noting(self, things, real=chooser.Chooser.extra): self.patched = real(self, things); return self.patched
chooser.Chooser.extra = noting
WAYS = {"go left", "go right", "go up", "go down"}

class Agent(agent.Agent):
    trace = None
    @property
    def talk(self):
        """What the vision model said, and why its programs ended: (time, who, text)."""
        return self.pilot.diary if self.last_t is not None else []
    def step(self, obs, tools):
        if self.last_t is None or obs.elapsed_s < self.last_t: self.trace = []
        tip = self.coach.tip if self.last_t is not None else None; was = self.coach.now if self.last_t is not None else None
        try: return super().step(obs, tools)
        finally:
            c, k, note = self.coach, self.skill, self.note; choice = getattr(k, "now", None) if isinstance(k, chooser.Chooser) else None; by = choice is not None and choice[0] in note; what = choice[1] if by else ()
            long = by and (choice[0] in WAYS or choice[0].startswith("press ") or what[0] == "spot") if getattr(k, "guided", False) else by and what[0] == "at" and any(abs(what[1] - q[0]) + abs(what[2] - q[1]) < 1 for q in getattr(k, "patched", ()))
            self.trace.append(dict(t=round(obs.elapsed_s, 1), now=c.now, kind=c.kind, duel=c.duel, points=self.watcher.points, sure=bool(self.watcher.sure and not self.watcher.doubtful), drex=by, wide=bool(getattr(k, "wide", False)), long=bool(long), tip=tip if c.now != was and tip == c.now else None, page=note.split(": ")[-1] if note.startswith("the model sees a page") else None, waits=self.judge.said if self.judge.d.url else "", model=self.by_model()))
    def by_model(self):
        """Who gave this reply while the vision model is in charge: its line of commands, its small program, waiting for its move in a game of turns, or our own player filling in."""
        n = self.note
        return "" if self.skill.name != "model" else "ours" if "filling in" in n else "program" if "program:" in n else "waiting" if "waiting for the coach" in n else "coach" if "coach's move" in n else "actor"
