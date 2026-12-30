"""Reads the free-text brief: which keys do what, whether the mouse matters, and what kind of game it sounds like."""
import re
ARROWS = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
WASD = {"left": "a", "right": "d", "up": "w", "down": "s"}
START = r"start|begin|new game|play again|restart|retry|replay|try again|after a (?:game|loss|crash)|choose a hero|continue|skip|in the menu"
KINDS = {   # first match wins; words a brief would use, never a title
    "crawl": r"^(?=.*(?:arrows?\b|wasd)).*(?:\bturn-based\b|\broguelikes?\b|\bone (?:grid )?(?:step|tile|square|cell) (?:per|for each|with each) (?:key ?)?press)",
    "follow": r"^(?!.*\b(?:cars?|driv\w+|rac(?:e|es|ing)|laps?|jump\w*|mouse)\b).*\b(?:stay|keep|remain|follow|stick)\w*(?: \w+){0,7} (?:line|path|trail|ribbon|lane|strip|road|track|rope|beam|route)\b",
    "roam": r"^(?!.*\b(?:jump\w*|mazes?|labyrinth|paddle|bricks?|towers?|pipes?|cars?|laps?|roads?|dungeons?|rooms?|tiles?|runner|endless|runs? (?:through|as far|along|forward|from)|aims?|aiming|mines?|(?:to|hold \w+ to) (?:fire|shoot|attack)|strikes?|(?:fires|shoots|attacks)(?! (?:by (?:itself|themselves)|on (?:its|their) own|auto\w+|for you)))\b).*(?:\b(?:eat|swallow|absorb|consume)\w*\b.*\b(?:smaller|bigger|larger)\b|\b(?:smaller|bigger|larger)\b.*\b(?:eat|swallow|absorb|consume)\w*\b|\bsurviv\w*\b.*\b(?:waves?|hordes?|swarms?|enem\w+|zombies|monsters|chas\w+)\b|\b(?:waves?|hordes?|swarms?|enem\w+|zombies|monsters)\b.*\bsurviv\w*\b|\bdodg\w+\b|\b(?:snake|worm|cell|blob)\b.*\b(?:mouse|cursor|pointer)\b|\bcatch\w*\b.*\bfall\w*\b|\bfall\w*\b.*\bcatch\w*\b)",
    "roll": r"\b(?:ball|marble)\b.*\b(?:maze|labyrinth)\b|\b(?:maze|labyrinth)\b.*\b(?:ball|marble)\b",
    "slide": r"\bslide\b.*\btiles?\b|\btiles?\b.*\bmerge|\b(?:slide|swipe)\b.*\b(?:merg|combin)\w+", "falling": r"falling pieces|full rows|clear (?:lines|rows)|stack the falling",
    "mines": r"\bmines?\b|mine(?:field|sweeper)|\b(?:reveal|uncover)\w*\b.*\bbombs?\b", "race": r"\bdrive\b|\brace\b|\blap\b|\bcar\b|\btrack\b|\broad\b",
    "flap": r"\bflap\b|between (?:the )?pipes", "runner": r"\brun\b.*\bavoid\b|endless|obstacles",
    "paddle": r"paddle|table tennis|\bball in play\b|\b(?:ball|racket|bat)\b.*\bbricks?\b|\bbricks?\b.*\bball\b", "drop": r"swinging|\bdrops?\b.*\b(?:block|claw|it)\b|\bclaw\b",
    "defense": r"\btowers?\b.*\b(?:waves?|enem)|turrets?", "dogfight": r"mouse aims|\b(?:ships?|fly)\b.*\baim\b|\baim\b.*\b(?:ships?|fly)\b", "aim": r"mouse aims|\baim\b", "shooter": r"\bbombs?\b|invaders?|\bshoot\b.*\brows?\b|ship",
    "snake": r"\bsnake\b|longer", "platform": r"\bjumps?\b", "fight": r"\bstrikes?\b|\bknight\b|\battack\b|\bfight\b",
    "dungeon": r"\bdungeons?\b", "dig": r"\bdig\b", "maze": r"\bmaze\b|\bdots?\b|\bdungeon\b|\bdig\b|\bexit\b",
    "field": r"^(?!.*\b(?:shoot\w*|fir(?:e|es|ing)|drag|type|typing|words?|cards?)\b).*\b(?:avoid|collect|eat|catch|gather|surviv|escape|dodg)\w*"}

class Brief:
    def __init__(self, description="", controls=""):
        self.text = f"{description} {controls}"; self.controls = controls or ""; low = self.text.lower()
        self.dirs, self.start, self.fire, self.jump, self.gas, self.other = {}, [], None, None, None, []
        for clause in re.split(r"[.;]|, (?=[a-z]+ (?:key|arrow|button|to\b))", self.controls): self._clause(clause)
        if re.search(r"\barrow keys?\b|\barrows?\b", low) and not self.dirs: self.dirs = dict(ARROWS)
        self.mouse = bool(re.search(r"\bclicks?\b|\bmouse\b|\bdrag\b|\btap\b", low))
        self.click_start = bool(re.search(r"click (?:play|start|new|the|a )", low)); self.clicks_act = bool(re.search(r"(?:left[- ])?click(?:s|ing)? (?!play|start|replay|try|new)|\bto drop\b|button to fire|hold (?:the )?left", low))
        self.kind = next((k for k, p in KINDS.items() if re.search(p, low)), "unknown")
        self.start = list(dict.fromkeys(self.start)); keys = [k for k in self.other if k not in self.start + ["Escape", "Tab", "p", "m"]]
        self.act = self.fire or self.jump or ("Space" if "Space" in self.other + self.start else keys[0] if keys else None)      # the key to use when nobody says what it does

    def _keys(self, c):
        """Keys named in a clause, in order."""
        out = []
        for m in re.finditer(r"\bspace(?:bar)?\b|\benter\b|\bescape\b|\bshift\b|\btab\b|\bWASD\b|\b(left|right|up|down)(?: and (left|right|up|down))? arrows?\b|\barrow keys?\b|\barrows\b|\b[A-Z]\b|\b[0-9]\b", c, re.I):
            w = m[0]; l = w.lower()
            if l.startswith("space"): out.append("Space")
            elif l in ("enter", "escape", "shift", "tab"): out.append(l.capitalize())
            elif l == "wasd": out += list("wasd")
            elif m[1]: out += [ARROWS[x.lower()] for x in (m[1], m[2]) if x]
            elif "arrow" in l: out += list(ARROWS.values())
            elif w.isdigit() or (w.isupper() and w not in ("I",) and not (w == "A" and re.match(r" [a-z]+", c[m.end():]) and not re.match(r" (?:moves|to|key|is|and)\b", c[m.end():]))): out.append(l)
        return list(dict.fromkeys(out))

    def _clause(self, c):
        low = c.lower(); keys = self._keys(c)
        if "arrow" in self.controls.lower():                                               # "Up arrow accelerates, down brakes, left and right steer"
            for d in re.findall(r"\b(up|down|left|right)\b(?! (?:paddle|hand|side|mouse|button|click))", low): self.dirs.setdefault(d, ARROWS[d])
        if not keys: return
        arrows = [k for k in keys if k in ARROWS.values()]
        if re.search(r"\bmoves?\b|\bsteers?\b|\bslides?\b|\bturns?\b|\bfl(?:y|ies)\b|\baccelerates?\b|\brotates?\b|\bducks?\b", low) or arrows:
            for d, k in ARROWS.items():
                if k in arrows: self.dirs[d] = k
            if {"w", "a", "s", "d"} <= set(keys) and not self.dirs: self.dirs = dict(WASD)
            for m in re.finditer(r"\b([A-Z])\b[^,.;]*?\b(up|down|left|right)\b(?! (?:paddle|hand|side|mouse))", c):      # "Q moves your left paddle up and A moves it down"
                self.dirs[m[2]] = m[1].lower()
        extra = [k for k in keys if k not in self.dirs.values() and k not in "wasd"]
        if re.search(r"accelerat|throttle|\bgas\b", low): self.gas = self.dirs.get("up") or (extra or keys)[0]
        if re.search(START, low): self.start += [k for k in extra or keys if k not in arrows]
        self.other += [k for k in extra if k not in self.other]
        extra = [k for k in extra if k not in ("Shift", "Enter", "Escape", "Tab") or re.search(rf"\\b{k.lower()} (?:to )?(?:fire|shoot|attack|strike|jump|flap)", low)]
        if re.search(r"\bfires?\b|\bshoots?\b|\battacks?\b|\bstrikes?\b", low) and extra: self.fire = "Space" if "Space" in extra else extra[0]
        if re.search(r"\bjumps?\b|\bflaps?\b", low) and extra: self.jump = "Space" if "Space" in extra else extra[0]

    @property
    def axis(self):
        d = set(self.dirs); return "x" if d == {"left", "right"} else "y" if d == {"up", "down"} else "xy"
