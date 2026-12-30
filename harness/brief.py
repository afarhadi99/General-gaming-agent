"""Reads the free-text brief: which keys do what, what the mouse is for, how a game starts and starts again, which controls to
leave alone, and what kind of game it sounds like."""
import re
ARROWS = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
WASD = {"left": "a", "right": "d", "up": "w", "down": "s"}
WAYS = ("left", "right", "up", "down")
START = r"start|begin|new game|play again|restart|retry|replay|try again|after a (?:game|loss|crash)|choose a hero|continue|skip|in the menu"
ROLES = {   # what a control is for, from the words around it. One control can have several
    "avoid": r"\bpaus(?:e|es|ing)\b|\b(?:un)?mut(?:e|es|ing)\b|\bsounds?\b|\bmusic\b|\bvolume\b|full ?-?screen|\bquits?\b|\bgives? up\b|\bundo(?:es)?\b|\bexits? (?:to|the game)\b|\bhelp\b|\bscreenshots?\b|\bsettings\b|\boptions\b|\b(?:shows?|opens?|closes?|toggles?) (?:the |a |your )?(?:menu|map|inventory|journal|log|music|sound)\b|\bsaves?(?: (?:the|your) game)?$",
    "again": r"\brestarts?\b|\bagain\b.*\b(?:after|when|once)\b|\b(?:play|start|try) again\b|\bretry\b|\breplay\b|\bresets?\b|\bstart(?:s)? over\b|\bnew (?:game|round|puzzle|word|level|run)\b|\bafter (?:a|an|the|you|your|each|every|losing|dying|it|that)\b",
    "start": r"\bstarts?\b(?! (?:over|again))|\bbegins?\b|\bto play\b|\bplay button\b|\bplay\b(?= *$)|\bplays the game\b|\bnew game\b|\bget going\b",
    "confirm": r"\bconfirms?\b|\bcontinues?\b|\badvances? (?:the )?(?:text|dialog\w*|story|screen)|\bskips?\b|\bdismiss\w*|\bin the menus?\b|\bproceeds?\b|\bmenu (?:items?|choices?|options?)\b|\bchoose a (?:hero|character|class|level|mode)\b|\bon other screens\b",
    "skip": r"\bskips?\b|\bnext (?:level|puzzle|round|hole)\b",
    "jump": r"\bjumps?\b|\bflaps?\b|\bhops?\b|\bleaps?\b", "fire": r"\bfires?\b|\bshoots?\b|\battacks?\b|\bstrikes?\b|\bpunch(?:es)?\b",
    "aim": r"\baims?\b|\bpoints? (?:the|your)\b", "move": r"(?<!\ba )(?<!\byour )\bmov(?:e|es|ing)\b|\bsteers?\b|\bslides?\b|(?<!\bin )(?<!\byour )\bturns?\b|\bfl(?:y|ies)\b|\baccelerates?\b|\brotates?\b|\bducks?\b|\bwalks?\b|\bruns?\b|\bdrives?\b|\bswims?\b|\bscrolls?\b|\bthrusts?\b"}
KINDS = {   # first match wins; words a brief would use, never a title
    "board": r"^",                                              # turn-based board games: board.py knows their rules by the words
    "cards": r"\bsolitaire\b|\bpatience\b|\bcards?\b.*\b(?:suits?|aces?|kings?|foundations?|piles?)\b",      # stacks of playing cards: cards.py
    "tubes": r"\b(?:tubes?|bottles?|flasks?|vials?|jars?|glasses|pegs?|poles?|rods?)\b.*\b(?:sort\w*|pour\w*|same colou?r|one colou?r|single colou?r)\b|\b(?:sort\w*|pour\w*)\b.*\b(?:tubes?|bottles?|flasks?|vials?|jars?|glasses|pegs?|poles?|rods?)\b",
    "words": r"\bhangman\b|\b(?:guess|find|spell|type|typing|solve)\w*\b[^.]*\b(?:words?|letters?)\b|\bhidden word\b",
    "quiz": r"\b(?:sums?|equations?|arithmetic|math\w*|addition|subtraction|multiplication|multiply|times tables?)\b.*\b(?:answers?|solv\w+|results?|questions?)\b|\b(?:answers?|solv\w+|results?|questions?)\b.*\b(?:sums?|equations?|arithmetic|math\w*|addition|subtraction|multiplication)\b",
    "crawl": r"^(?=.*(?:arrows?\b|wasd)).*(?:\bturn-based\b|\broguelikes?\b|\bone (?:grid )?(?:step|tile|square|cell) (?:per|for each|with each) (?:key ?)?press)",
    "towers": r"^(?!.*\b(?:gather|harvest|mine|workers?|barracks|villagers?|colony)\b)(?=.*\b(?:build|plac|put|buy|set)\w*\b[^.;]*\b(?:towers?|turrets?|cannons?)\b)(?=.*\b(?:paths?|roads?|routes?|waves?|enem\w+|creeps?|monsters?)\b)|\btower defen[cs]e\b",
    "match": r"\b(?:same|matching) (?:colou?r|kind|type)|\bmatch(?:es|ing)? (?:three|3|colou?r)|\b(?:three|3) (?:or more|in a row|of a kind)\b|\bswap\b.*\b(?:gems?|jewels?|cand(?:y|ies)|tiles?|neighbou?rs?)\b",
    "lanes": r"^(?!.*\b(?:cars?|driv\w+|rac(?:e|es|ing)|laps?|notes?|rhythm|frogs?|chickens?|cross\w*|towers?)\b)(?=.*\blanes?\b).*\b(?:run\w*|jump\w*|dodg\w+|obstacles?|endless|slid\w+)\b",      # seen from behind: change lanes, jump, slide
    "follow": r"^(?!.*\b(?:cars?|driv\w+|rac(?:e|es|ing)|laps?|jump\w*|mouse)\b).*\b(?:stay|keep|remain|follow|stick)\w*(?: \w+){0,7} (?:line|path|trail|ribbon|lane|strip|road|track|rope|beam|route)\b",
    "command": r"\bbuild\b.*\bright[- ]click(?:s|ing)? (?:to )?(?:moves?|sends?|orders?)\b",      # one unit sent about with the mouse, and things to build
    "rhythm": r"\bnotes?\b[^.;]*\b(?:lines?|lanes?|beat|keys?|cross\w*|reach\w*)\b|\brhythm\b|\b(?:piano|black) tiles?\b|\b(?:on|to|with) the (?:beat|music|song)\b|\bin time with\b|\b(?:each|every) note\b",
    "clicker": r"^(?!.*\b(?:enem\w+|towers?|waves?|monsters?|soldiers?|units?)\b).*(?:\bidle\b|\bclicker\b|\b(?:click|press|tap)\w*\b.*\b(?:buy|buys|upgrades?)\b)",
    "catch": r"^(?!.*\b(?:fish\w*|claws?|hook|ball)\b)(?=.*\b(?:basket|bucket|catch\w*|(?:collect|gather|grab) (?:the )?falling)\b).*\b(?:fall\w*|drop\w*|rain\w*|basket|bucket)\b",
    "targets": r"^(?!.*\b(?:groups? of|same|matching|cards?|words?|merge\w*|aim)\b).*(?:\bwhac\w*|\bmoles?\b|\bballoons?\b|\btargets\b|\bswat\w*|\bsquash\w*|\bsla(?:sh|shes|shing)\b|\bslic(?:e|es|ing)\b[^.;]*\b(?:fruit|pieces?|them|every\w*)|\bfruit\b[^.;]*\bslic|\bpop up\b|\b(?:click|tap|hit|pop|burst|smash|shoot|strike)\w*\b[^.;]*\b(?:before (?:they|it)\b|as (?:they|it) (?:appear|fl|pass|pop|float|cross|run|rise)))",
    "roll": r"\b(?:ball|marble)\b.*\b(?:maze|labyrinth)\b|\b(?:maze|labyrinth)\b.*\b(?:ball|marble)\b",
    "launch": r"\bgolf|\bputts?\b|slingshot|catapult|\bcannonball|\bbilliards?\b|\b(?:drag|pull)\w*\b.*\brelease\b|\brelease\b.*\b(?:launch|shoot|throw)",
    "slide": r"\bslide\b.*\btiles?\b|\btiles?\b.*\bmerge|\b(?:slide|swipe)\b.*\b(?:merg|combin)\w+", "falling": r"falling pieces|full rows|clear (?:lines|rows)|stack the falling",
    "mines": r"\bmines?\b|mine(?:field|sweeper)|\b(?:reveal|uncover)\w*\b.*\bbombs?\b", "race": r"\bdrive\b|\brace\b|\blap\b|\bcar\b|\btrack\b|\broad\b",
    "flap": r"\bflap\b|between (?:the )?pipes", "runner": r"\brun\b.*\bavoid\b|endless|obstacles|\brunner\b|\bruns?\b.*\b(?:by (?:it|him|her|them)sel(?:f|ves)|automatically|on (?:its|his|her) own|without stopping)\b|\b(?:by itself|automatically|never stops)\b.*\bjump|\b(?:flip|switch|revers|invert)\w* (?:the )?gravity\b",
    "paddle": r"paddle|table tennis|\bball in play\b|\b(?:ball|racket|bat)\b.*\bbricks?\b|\bbricks?\b.*\bball\b", "drop": r"swinging|\bdrops?\b.*\b(?:block|claw|it)\b|\bclaws?\b|\bright (?:moment|time)\b|\bstops? (?:the|a) (?:needle|marker|bar|pointer|cursor|arrow)|\bstack\w*\b.*\b(?:slabs?|blocks?|layers?|floors?|crates?)\b|\b(?:sliding|moving) (?:block|slab|floor|layer)",
    "defense": r"\btowers?\b.*\b(?:waves?|enem)|turrets?", "dogfight": r"mouse aims|\b(?:ships?|fly)\b.*\baim\b|\baim\b.*\b(?:ships?|fly)\b", "aim": r"mouse aims|\baim\b", "shooter": r"\bbombs?\b|invaders?|\bshoot\b.*\brows?\b|\b(?:space|star|battle|enemy |alien )?ships?\b",
    "snake": r"\bsnake\b|longer", "platform": r"\bjumps?\b", "fight": r"\bstrikes?\b|\bknight\b|\battack\b|\bfight\b",
    "dungeon": r"\bdungeons?\b|^(?=.*\b(?:shoots?|shooting|fires?|guns?)\b)(?=.*\b(?:monsters?|guards?|enem(?:y|ies)|creatures?|zombies)\b)(?=.*\b(?:rooms?|floors?|doors?|corridors?|exits?|maze)\b)", "dig": r"\bdig\b", "maze": r"\bmaze\b|\bdots?\b|\bdungeon\b|\bdig\b|\bexit\b"}
STEER = lambda b: bool({"left", "right"} <= set(b.dirs) or {"up", "down"} <= set(b.dirs))
CLICK = lambda b: b.clicks_act or bool(b.point & {"click", "hold"})
FITS = {    # a word can mislead ("hold longer", "park the car", "avoid the mines"): the controls must suit the skill as well
    "rhythm": lambda b: len(set(b.other) | set(b.dirs.values())) > 2 and not b.jump, "clicker": lambda b: not b.dirs and (CLICK(b) or bool(b.act)), "targets": lambda b: not b.dirs and not b.jump and bool(b.point & {"click", "drag", "swipe", "hold", "draw"}),
    "catch": lambda b: bool({"left", "right"} <= set(b.dirs) or b.point & {"drag", "move"}) and not b.jump and not b.fire,
    "board": lambda b: __import__("board").family(b) is not None,
    "cards": lambda b: bool(b.point & {"click", "drag"}) and not b.dirs and not b.has(r"\benem(?:y|ies)\b|\battacks?\b|\bopponents?\b|\bmana\b"), "tubes": lambda b: bool(b.point & {"click", "drag"}) and not b.dirs and not b.has(r"\bwaves?\b|\benem(?:y|ies)\b|\bshoot\w*\b"),
    "words": lambda b: not b.dirs and (b.types or b.has(r"\btyp(?:e|es|ing)\b|\bkeyboard\b|\bletters?\b")), "quiz": lambda b: not b.dirs and (b.types or bool(b.point) or b.has(r"\btyp(?:e|es|ing)\b|\bnumber keys\b|\bdigits?\b")),
    "lanes": lambda b: {"left", "right"} <= set(b.dirs), "roll": STEER, "slide": STEER, "falling": STEER, "paddle": STEER, "dig": STEER, "maze": lambda b: STEER(b) and not b.fire_dirs, "dungeon": lambda b: STEER(b) and not b.fire_dirs, "snake": lambda b: STEER(b) and not b.has(r"\b(?:hold|holding|drag|press)\w*\b[^.]*\blonger|longer (?:drag|hold|press|pull)"),
    "mines": lambda b: "click" in b.point and not b.dirs and not b.has(r"\bdig(?:ging)? for\b|\bgold ?mine\b|\bmine carts?\b"),
    "race": lambda b: STEER(b) and not b.has(r"\bpark(?:s|ed|ing)?\b|\bcross(?:es|ing)? (?:the|a|busy|each)\b"),
    "flap": lambda b: bool(b.jump or b.act) or CLICK(b), "runner": lambda b: not {"left", "right"} <= set(b.dirs) and bool(b.jump or b.act or "up" in b.dirs) or CLICK(b), "drop": lambda b: bool(b.act) or CLICK(b),
    "towers": lambda b: "click" in b.point, "defense": lambda b: "click" in b.point, "aim": lambda b: (b.mouse and STEER(b) or bool(b.fire_dirs)) and not b.jump and not b.has(r"\bbubbles?\b|\bgroups? of\b"), "shooter": lambda b: {"left", "right"} <= set(b.dirs) and not b.fire_dirs and bool(b.fire or b.act),
    "platform": lambda b: {"left", "right"} <= set(b.dirs) and bool(b.jump or "up" in b.dirs), "fight": lambda b: STEER(b) and not b.fire_dirs}
COLORS = "red|orange|yellow|green|blue|purple|pink|white|black|cyan|grey|gray|brown|gold"
NAMED = r"(?:space(?:bar)?|enter|return|esc(?:ape)?|shift|ctrl|control|tab|backspace|wasd|arrow keys?|arrows|(?:left|right|up|down) arrows?)\b"
ONE_KEY = rf"(?:(?i:{NAMED})|(?-i:['\"]?[A-Z]['\"]?|[0-9])(?![a-z0-9]))"

class Brief:
    def __init__(self, description="", controls=""):
        self.text = f"{description} {controls}"; self.controls = controls or ""; low = self.text.lower()
        self.dirs, self.fire_dirs, self.start, self.fire, self.jump, self.gas, self.other = {}, {}, [], None, None, None, []
        self.first, self.again, self.avoid, self.confirm, self.uses, self.point, self.ways, self.both = [], [], [], [], [], set(), {}, set()      # first and again: moves that start a game, and start one after a loss
        self._read()
        for clause in re.split(r"[.;]|, (?=[a-z]+ (?:key|arrow|button|to\b))", self.controls): self._clause(clause)
        if re.search(r"\barrow keys?\b|\barrows\b", low) and not self.dirs and not self.fire_dirs: self.dirs = dict(ARROWS)
        self._finish(low)
        self.mouse = bool(re.search(r"\bclicks?\b|\bmouse\b|\bdrag\b|\btap\b", low))
        self.click_start = any(u[0] == "click" and u[2] & {"start"} for u in self.uses); self.clicks_act = bool(re.search(r"(?:left[- ])?click(?:s|ing)? (?!play|start|replay|try|new)|\bto drop\b|button to fire|hold (?:the )?left", low)) and bool(self.point - {"move"})
        self.start = list(dict.fromkeys(self.start)); spare = [k for k in self.other if k not in self.start + ["Escape", "Tab", "p", "m"]]
        self.act = self.fire or self.jump or ("Space" if "Space" in self.other else spare[0] if spare else None)      # the key to use when nobody says what it does
        self.mash = self.has(r"as fast as|\bmash|\brapid|\bin turn\b|\balternat|\brepeatedly|\bquickly\b"); self.types = self.has(r"\btype\b|\bletter keys\b") and not self.dirs
        self.likes = self._colors(r"\b(?:collect|eat|grab|catch|gather|pick up|take|touch|get|reach|follow|on)\b"); self.shuns = [c for c in self._colors(r"\b(?:avoid|dodge|not touch|don't touch|never touch|away from|beware of|escape)\b")]
        self.kind = next((k for k, p in KINDS.items() if re.search(p, low) and FITS.get(k, lambda b: True)(self) and not {"draw"} & self.point), "unknown")

    def has(self, pattern): return bool(re.search(pattern, self.text.lower()))
    def _colors(self, verb):
        out = []
        for part in re.split(r"[.;,]| and (?=[a-z]+ (?:the |all |any )?[a-z]+)", self.text.lower()):
            if re.search(verb, part): out += re.findall(rf"\b({COLORS})\b", part)
        return list(dict.fromkeys(out))

    # -- which control does what: the text is cut so that each piece holds one control and the words about it
    def _pieces(self, s):
        """'WASD moves, K jumps and confirms, hold L to aim' -> three pieces. A piece with a control but no words joins the next one
        ("Z, X or C to ..."), and words with no control belong to the control before them ("..., and continues on other screens")."""
        cut = [0]
        for m in re.finditer(rf",\s*|\s+(?:and|then|while|but|or)\s+|:\s+|\s*[()]\s*", s):
            rest = s[m.end():]; before = s[cut[-1]:m.start()]
            if "," not in m[0] and ":" not in m[0] and not re.match(rf"(?:also |then |you )?(?:(?:press|hold|tap|click|use|drag|swipe|release|scroll|draw|type|move the mouse|left[- ]click|right[- ]click|right mouse|left mouse|double|the mouse)\b|(?:shoot|fire|aim|attack|jump|dash|move|steer|rotate|drop)\b[^,.;]{{0,14}}\b(?:with|using)\b|{ONE_KEY})", rest, re.I): continue
            if re.search(r"\b(left|right|up|down)\W*$", before, re.I) and re.match(r"(left|right|up|down)\b", rest, re.I): continue
            cut.append(m.end())
        bits = [s[a:b].strip(" ,:()") for a, b in zip(cut, cut[1:] + [len(s)])]; out, wait = [], ""
        for b in bits:
            if not b: continue
            has = bool(self._keys(b) or self._pointer(b) or wait and re.fullmatch(r"[0-9]", b)); words = re.sub(rf"\b{ONE_KEY}|\b(?:or|and|press|hold|use|the|key|keys|tap|either|then|click)\b|\W", "", b, flags=re.I)
            if has and not words and not self._pointer(b): wait += b + " or "
            elif has: out.append(wait + b); wait = ""
            elif out and not wait and not re.match(r"(?:to|after|when|once|if|in)\b", b, re.I): out[-1] += ", " + b
            else: wait += b + ", "
        if wait.strip(", "): out.append((out.pop() + (" or " if self._keys(wait) else ", ") if out else "") + wait)      # "Click Start or press Enter"
        return out

    def _pointer(self, c):
        """Pointer moves a piece asks for: click, right-click, hold, drag, swipe, draw, move, scroll; with the direction if it names one."""
        low = c.lower(); out = []; way = re.search(r"\b(?:drag|swip|flick|pull)\w*(?: \w+){0,3}? (left|right|up|down)\b(?! (?:mouse|button))", low); keys = bool(self._keys(c))
        if re.search(r"\bdraw(?:s|ing)?\b(?! (?:a |the |more |new |from |\d+ )*(?:cards?|deck|pile))|\btraces?\b|\bsketch", low): return [("draw", None)]
        if re.search(r"\bswip(?:e|es|ing)\b|\bflicks?\b", low): out.append(("swipe", way and way[1]))
        elif re.search(r"\bdrag(?:s|ging)?\b|\bpull(?:s|ing)? back\b", low): out.append(("drag", way and way[1]))
        if re.search(r"\bright[- ]?(?:mouse )?(?:click\w*|button)\b", low): out.append(("right-click", None))
        rest = re.sub(r"\bright[- ]?(?:mouse )?(?:click\w*|button)\b", "", low)
        if out and out[0][0] in ("drag", "swipe"): return out
        if re.search(r"\bhold(?:s|ing)? (?:down )?(?:the )?(?:left )?(?:mouse|button|click)|\bclick and hold\b|\bpress and hold\b", rest) and not keys: out.append(("hold", None))
        elif re.search(r"\b(?:double[- ])?click(?:s|ing)?\b|\b(?:left|mouse) (?:mouse )?button\b", rest) or re.search(r"\btap(?:s|ping)?\b", rest) and not keys: out.append(("click", None))
        if re.search(r"\bmouse (?:moves|aims|steers|controls|turns|to (?:aim|move|steer))|\bmov(?:e|es|ing) (?:the |your )?(?:mouse|pointer|cursor)|\b(?:follows?|with|using|use) (?:the |your )?(?:mouse|cursor|pointer)(?! button)", rest): out.append(("move", None))
        return out

    def _read(self):
        """Fills uses with (how, control, roles, words), and from them the start moves, restarts and what to leave alone."""
        for s in re.split(r"(?<=[.;!?])\s+|[;\n]", self.controls):
            for c in self._pieces(s.strip().rstrip(".;!?")):
                low = c.lower(); roles = {r for r, p in ROLES.items() if re.search(p, low)}; keys = self._keys(c); held = "hold" if re.search(r"\bhold", low) else "tap"
                again = bool(re.search(ROLES["again"], low))
                if again and re.search(r"\b(?:starts?|begins?)\b(?! (?:over|again))|\bto play\b(?! again)", low): roles.add("start")
                elif again and not re.search(r"\bstarts? a new\b|\bnew game\b(?!.*\b(?:after|when)\b)", low): roles.discard("start")
                moves = sorted([(m.start(), ("key", k)) for k in keys for m in [re.search(re.escape(k.lower()), low)] if m] + [(99, ("key", k)) for k in keys if k.lower() not in low], key=lambda q: q[0]); ptr = self._pointer(c)
                at = lambda g: next((m.start() for m in [re.search({"click": "click|tap", "hold": "hold", "drag": "drag|pull", "swipe": "swip|flick"}.get(g, g), low)] if m), 0)
                both = [m for _, m in sorted([(at(g[0]), g) for g in ptr if g[0] != "move"] + moves, key=lambda q: q[0])]
                if re.search(r"\b(?:any|a) key\b", low) and roles & {"start", "confirm", "again"}: both = [("key", "Space"), ("key", "Enter")] + both
                self.uses += [(held if m[0] == "key" else m[0], m[1], roles, low) for m in both + [g for g in ptr if g[0] == "move"]]
                go = [m for m in both if not (m[0] == "key" and "Arrow" in m[1]) and m[0] != "right-click"]; plain = re.search(r"\bclick (?:on )?(?:the )?(?:play|start|ok|new game|begin)\b", low)
                if plain and "again" not in roles: roles.add("start")
                if roles & {"start", "confirm"}: self.first += go
                if "again" in roles: self.again += go; self.both |= {k for k in keys if re.search(r"\bto\b.*\bto\b|\band\b", low)}      # "Space to place it, and to start again" has a use in play as well
                if roles <= {"avoid", "skip"} and "avoid" in roles or "avoid" in roles and not roles & {"fire", "jump", "move", "start"}: self.avoid += [k for k in keys if k not in ARROWS.values()]
                for g, w in ptr:
                    if w and roles & {"start", "confirm", "again", "avoid", "skip"}: self.ways[g, w] = self.ways.get((g, w), set()) | roles
                    if not roles & {"start", "again", "skip"} or roles & {"fire", "jump", "move", "aim"}: self.point.add(g)
        self.first, self.again = list(dict.fromkeys(self.first)), [m for m in dict.fromkeys(self.again) if m not in self.first]
        self.confirm = [m for m in self.first if any(u[1] == m[1] and "confirm" in u[2] for u in self.uses)]

    def _finish(self, low):
        """Settle what the pieces said: keys to leave alone, a second set of directions that shoots, and jobs the mouse does instead of a key."""
        needed = {k for how, k, roles, _ in self.uses if how in ("hold", "tap") and roles & {"fire", "jump"} and k and "avoid" not in roles}; self.avoid = [k for k in dict.fromkeys(self.avoid) if k not in needed and k not in self.dirs.values()]
        gone = [k for k in self.avoid if ("key", k) not in self.first]; self.first = [m for m in self.first if m[1] not in gone]; self.again = [m for m in self.again if m[1] not in gone]
        self.start = [k for k in self.start if k not in gone]; self.other = [k for k in self.other if k not in self.avoid and (("key", k) not in self.again or k in self.both)]
        if self.fire in self.avoid: self.fire = None
        if self.jump in self.avoid: self.jump = None
        for how, k, roles, c in self.uses:
            if how == "move" and not self.dirs and re.search(ROLES["move"] + r"|\bcontrols?\b|\bfollows?\b|left (?:and|or) right|sideways", re.sub(r"\bmov(?:e|es|ing) (?:the |your )?(?:mouse|pointer|cursor)", "", c)):
                side = re.search(r"left and right|sideways|paddle|\bbat\b|basket|bucket", c + low); tall = re.search(r"up and down", c); self.dirs = {w: "@" + w for w in (("left", "right") if side and not tall else ("up", "down") if tall else WAYS)}
            if how == "swipe" and not self.dirs and not roles & {"start", "again", "skip"}: self.dirs = {w: "@swipe-" + w for w in (("left", "right") if re.search(r"left (?:or|and) right|sideways", c) and not re.search(r"\bup\b", c) else WAYS)}
            if how in ("click", "hold") and "jump" in roles and not self.jump: self.jump = "@click"
            if how in ("click", "hold") and "fire" in roles and not self.fire and "move" not in self.point and self.dirs: self.fire = "@click"
        keys = [m[1] for m in self.first + self.again if m[0] == "key"]; self.start = list(dict.fromkeys(self.start + keys))      # what other skills call start: every key that begins a game or begins it again
        firsts = [k for k in self.start if ("key", k) not in self.again]; self.start = firsts + [k for k in self.start if k not in firsts]

    def _keys(self, c):
        """Keys named in a clause, in order."""
        out = []; press = re.search(r"\b(?:press|keys?|hit|choose|select|use|tap)\b", c, re.I)
        for m in re.finditer(r"\bspace(?:[ -]?bar)?\b(?! (?:ship|station|pirate|invader))|\benter\b(?! (?:the|a|an)\b)|\breturn key\b|\bescape\b(?! (?:the|a|from)\b)|\besc\b|\bshift\b|\bctrl\b|\bcontrol key\b|\bbackspace\b|\btab\b|\bWASD\b|\bW/A/S/D\b|\b(left|right|up|down)(?:(?: and | or |/)(left|right|up|down))? arrows?\b|\barrow keys?\b|\barrows\b|\b[A-Z]\b|\b[0-9]\b", c, re.I):
            w = m[0]; l = w.lower()
            if l.startswith("space"): out.append("Space")
            elif l in ("return key",): out.append("Enter")
            elif l == "esc": out.append("Escape")
            elif l in ("ctrl", "control key"): out.append("Control")
            elif l in ("enter", "escape", "shift", "tab", "backspace"): out.append(l.capitalize())
            elif l in ("wasd", "w/a/s/d"): out += list("wasd")
            elif m[1]: out += [ARROWS[x.lower()] for x in (m[1], m[2]) if x]
            elif "arrow" in l: out += list(ARROWS.values())
            elif w.isdigit():
                if press and not re.search(r"\b(?:reaches|to|of|at|for|every|than|after|below|above|hits|or more)\s*$", c[:m.start()], re.I): out.append(l)
                elif press and out and out[-1].isdigit() and re.search(r"[0-9]\s*(?:to|-)\s*$", c[:m.start()]): out += [str(i) for i in range(int(out[-1]) + 1, int(w) + 1)]
            elif w.isupper() and w not in ("I",) and not (w == "A" and re.match(r" [a-z]+", c[m.end():]) and not re.match(r" (?:moves|turns|rotates|jumps|fires|shoots|steers|goes|attacks|walks|strafes|to|or|key|is|and)\b", c[m.end():])) and c[m.start() - 1:m.start()] not in ("'",) + tuple("abcdefghijklmnopqrstuvwxyz-") or w.isupper() and re.match(r"['\"]", c[m.end():]) and re.search(r"['\"]$", c[:m.start()]): out.append(l)
        return list(dict.fromkeys(out))

    def _clause(self, c):
        low = c.lower(); keys = self._keys(c); mouse = self._pointer(c) and not keys
        if "arrow" in self.controls.lower() and not mouse or not mouse and re.search(r"(?:^\s*|\b(?:press|hold|use|tap|with) (?:the )?)(?:left|right|up|down)\b(?! mouse)", low):      # "Up arrow accelerates, down brakes, left and right steer"
            for d in re.findall(r"\b(up|down|left|right)\b(?! (?:paddle|hand|side|mouse|button|click|edge|half))", low): self.dirs.setdefault(d, ARROWS[d])
        if not keys: return
        arrows = [k for k in keys if k in ARROWS.values()]; pieces = self._pieces(c); wasd = {"w", "a", "s", "d"} <= set(keys)
        shooting = next((q for q in pieces if re.search(r"\b(?:shoots?|fires?|aims?|attacks?)\b", q, re.I) and not re.search(ROLES["move"], q, re.I) and len(set(self._keys(q)) & set(ARROWS.values())) == 4), None)
        if wasd and shooting: self.fire_dirs = dict(ARROWS); self.dirs = dict(WASD); arrows = []
        elif shooting and re.search(r"\bWASD\b", self.controls): self.fire_dirs = dict(ARROWS); arrows = []
        elif len(arrows) == 4 and next((q for q in pieces if re.search(r"\b(?:shoots?|fires?|aims?)\b", q, re.I) and not re.search(ROLES["move"], q, re.I) and wasd and "w" in self._keys(q)), None): self.fire_dirs = dict(WASD)
        if re.search(r"\bmoves?\b|\bsteers?\b|\bslides?\b|\bturns?\b|\bfl(?:y|ies)\b|\baccelerates?\b|\brotates?\b|\bducks?\b|\bwalks?\b|\bdrives?\b|\bstrafes?\b|\bswims?\b|\bgo(?:es)?\b|\bruns?\b", low) or arrows:
            for d, k in ARROWS.items():
                if k in arrows: self.dirs[d] = k
            if wasd and not self.dirs: self.dirs = dict(WASD)
            for m in () if wasd else re.finditer(r"\b([A-Z])\b[^,.;]*?\b(up|down|left|right)\b(?! (?:paddle|hand|side|mouse|button)| and (?:up|down|left|right))", c):      # "Q moves your left paddle up and A moves it down"
                if not self.dirs or self.dirs.get(m[2]) not in ARROWS.values(): self.dirs[m[2]] = m[1].lower()
            for q in pieces:                                                                   # "A and D move", "Z and X steer left and right"
                two = self._keys(q)
                if len(two) == 2 and all(len(k) == 1 and k.isalpha() for k in two) and re.search(ROLES["move"], q, re.I) and not {"left", "right"} <= set(self.dirs): self.dirs.update(zip(("up", "down") if set(two) == {"w", "s"} or re.search(r"\bup (?:and|or) down\b", q, re.I) else ("left", "right"), two if two != ["d", "a"] else ["a", "d"]))
        extra = [k for k in keys if k not in self.dirs.values() and k not in self.fire_dirs.values() and not (wasd and k in "wasd")]
        if re.search(r"accelerat|throttle|\bgas\b", low): self.gas = self.dirs.get("up") or (extra or keys)[0]
        if re.search(START, low) and not self.first and not self.again: self.start += [k for k in extra or keys if k not in arrows]
        self.other += [k for k in extra if k not in self.other]
        for role in ("fire", "jump"):
            mine = [k for q in pieces if re.search(ROLES[role], q, re.I) for k in self._keys(q) if k in extra]
            if mine: setattr(self, role, "Space" if "Space" in mine else mine[0])

    @property
    def axis(self):
        d = set(self.dirs); return "x" if d == {"left", "right"} else "y" if d == {"up", "down"} else "xy"
