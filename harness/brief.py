"""Reads the free-text brief: which keys do what, what the mouse is for, how a game starts and starts again, which controls to
leave alone. What kind of game it sounds like is weighed in kinds.py."""
import re
import kinds
ARROWS = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
WASD = {"left": "a", "right": "d", "up": "w", "down": "s"}
WAYS = ("left", "right", "up", "down")
START = r"start|begin|new game|play again|restart|retry|replay|try again|after a (?:game|loss|crash)|choose a hero|continue|skip|in the menu"
ROLES = {   # what a control is for, from the words around it. One control can have several
    "avoid": r"\bpaus(?:e|es|ed|ing)\b|\b(?:stops?|freezes?) (?:the )?(?:time|game|clock)\b|\b(?:for a|is|=|:) ?break\b|\bholds? (?:the game|it\W*$)|\bgoes back\W*$|\bstops? (?:it|everything) for a while\b|\b(?:reverses?|cancels?) (?:a|the|your|one) (?:last )?(?:move|step|turn)\b|\bhides? the (?:grid|board|game)\b|\berases? (?:the |your )?(?:saved?|progress)\b|\btak(?:e|es|ing) (?:\w+ ){0,4}back\b|\b(?:sets?|gives?) (?:it|the mouse) free\b|\b(?:un)?mut(?:e|es|ing)\b|\bsounds?\b|\bmusic\b|\bvolume\b|full ?-?screen|\bquits?\b|\bgives? up\b|\bundo(?:es)?\b|\bexits? (?:to|the game)\b|\bhelp\b|\b(?:goes|go|returns?|gets?|back) (?:back )?(?:to )?(?:the |a )?(?:main )?(?:menu|title|song list|level list|map screen)\b|\bleaves? the (?:game|puzzle|level|room|match|table|song|map)\b|^\W*esc(?:ape)?(?: or)?\W+(?:the |main |opens? |shows? )*menu\b|\bback to the (?:menu|title|song list|list)\b|\bscreenshots?\b|\bsettings\b|\boptions\b|\b(?:shows?|opens?|closes?|toggles?) (?:the |a |your )?(?:menu|map|inventory|journal|log|music|sound)\b|\bsaves?(?: (?:the|your) game)?$",
    "again": r"\brestart(?:s|ing)?\b|\b(?:wipes?|empties|resets?|restores?|remakes?|reshuffles?) (?:the|your|all)\b|\b(?:as it was|anew|afresh|first tree)\b|\bsets? up a\b|\brespawns?\b|\bagain\b.*\b(?:after|when|once(?! more))\b|\b(?:play|start|try|tries|run|begin|go|fly|race)s? (?:it |the \w+ )?again\b|\bup again\b|\bagain\W*$|\b(?:for|with) the same\b|\bclears? the (?:level|board|puzzle)\b|\bAGAIN\b|\brematch\b|\brebuilds?\b|\bfrom the (?:beginning|start)\b|\bat the beginning\b|\beverything (?:back|away)\b|\bclears? everything\b|\bretry\b|\breplay\b|\bresets?\b|\bstart(?:s)? (?:the \w+ )?over\b|\bnew (?!card|tile|piece|tower|unit|seed|bubble|ball|fruit|block|line|object|weapon|direction|square|place|spot|position|path|life|cell|column|pile|one|turn|colour|item|row)\w+|\banother (?:go|try|minute|chance|turn)\b|\b(?:new|another|fresh) (?:game|round|puzzle|word|run|board|field|flight|try|attempt|go|hand|match|deal|grid|picture|race|ball)\b|\bnew level\b|\bonce more after\b|\bback (?:to|at) (?:the )?(?:start|beginning|last checkpoint|checkpoint)\b|\bputs? the \w+ back\b|\bthe level again\b|\bplays? once more\b|\bafter (?:game over|death|a|an|the|you|your|each|every|losing|dying|it|that)\b",
    "start": r"\bstarts?\b(?! (?:over|again))|\bbegins?\b|\bto play\b|\bplay button\b|\bplay\b(?= *$)|\bplays the game\b|\bnew game\b|\bget going\b|\bto go\W*$|\b(?:gets?|sets?) (?:the |you |it )(?:\w+ )?(?:going|moving|rolling|off|in motion)\b|\bto (?:depart|deploy|set off|take off|enter|dive in)\b|\blights are off\b|^\W*coin\b|\bstart\b(?=\W*$)|\bsets? (?:off|out)\b|\blets? you in\b|\b(?:fires?|powers?|warms?) up the\b|\bto launch\W*$|\bcapture the mouse\b|\bthe first (?:press|click|tap)\b|\bwhen you are ready\b|\b(?:on|at) the title\b|\btitle screen\b|\bto (?:join|enter)\b|\b(?:inserts?|puts?)(?: in)? (?:a |the |another )?coins?\b",
    "confirm": r"\bconfirms?\b|\bcontinues?\b|\badvances? (?:the )?(?:text|dialog\w*|story|screen)|\bskips?\b(?! (?:a|one|your|the) turn)|\bdismiss\w*|\bin the menus?\b|\blevel (?:list|menu|select\w*|map|[0-9])\b|\bleaves? the title\b|\bproceeds?\b|\bmenu (?:items?|choices?|options?)\b|\bchoose a (?:hero|character|class|level|mode)\b|\bon other screens\b|\b(?:pick|choose|select|open|enter)s? (?:a|an|the|your|one) (?:\w+ )?(?:level|song|stage|track|map|mode|difficulty|puzzle)\b|\b(?:goes|go|moves|lead|leads) on\b|\b(?:for|to|starts?|begins?|goes to|loads?|opens?) (?:the |a )?next (?:level|puzzle|round|hole|castle|stage|board|screen|song|picture)\b|\b(?:the (?:next|following)|^next) (?!to\b|piece|ball|wave|round|bubble|weapon|card|tile|turn|one\b|fruit|block|shape|direction|two\b|ones\b|bird|move|note|item|colou?r)(?:\w+ )?(?:house|lock|day|position|lab\w*|island|city|table|room|yard|field|night|course|\w+)\W*$|\b(?:next|following) (?:level|puzzle|room|hole|castle|stage|board|box|picture|area|chapter|page|maze|planet|floor|track|map)\b",
    "skip": r"\bskips?\b(?! (?:a|one|your|the) turn)|\bnext (?:level|puzzle|round|hole)\b",
    "jump": r"\bjump(?:s|ing)?\b|\bflaps?\b|\bbeats? (?:the|its|your|his|her) wings\b|\bhops?\b|\bleaps?\b|\bflips? gravity\b|\b(?:switch|turn|revers|invert)\w* gravity\b", "fire": r"\bfires?\b|\bshoots?\b|\battacks?\b|\bstrikes?\b|\bpunch(?:es)?\b|\bfiring\b|\bspits?\b|(?<!release )(?<!release to )(?<!go )(?<!go to )\bthrow(?:s|ing)?\b(?! (?:out|it|(?:the|a|your) (?:rope|hook|line|grapple)|the ball|harder))|\bfor (?:more )?(?:power|strength)\b|^\W*guns?\b|\btorpedo(?:es)?\b|\bslash(?:es)?\b|\bstabs?\b|\bkicks?\b|\bshooting\b|\bcasts?\b|\bjabs?\b|[=:]\s*(?:the |your )?(?:sword|gun|laser|punch|kick|weapon|blade|sabre|axe)\b|\b(?:launch|releas|drop)\w* (?:a |your |the )?(?:torpedo\w*|missiles?|rockets?)\b|\bfor (?:a |the |your )?(?:torpedo\w*|missiles?|rockets?|laser|guns?|cannon|punch|kick)\b|\bswings? (?:the|your|a) (?:sword|axe|blade|club)\b",
    "aim": r"\baims?\b|\bpoints? (?:the|your)\b", "move": r"(?<!\ba )(?<!\byour )\bmov(?:e|es|ing)\b|(?<![-+] )\bshifts?\b (?:the|it|your|a|left|right|sideways)\b|\bchanges? lanes?\b|\b(?:mov|walk|steer|driv|fly|runn|swimm)ing\b|\btilts?\b|\bgo (?:with|left|right|sideways)\b|\bdrift\b|\bgoes (?:left|right|where)\b|\bsteps? (?:back|left|right|forward|aside|sideways|to)\b|\bsteers?\b|\bslides?\b|(?<!\bin )(?<!\byour )\bturns?\b|\bfl(?:y|ies)\b|\baccelerates?\b|\brotates?\b|\bducks?\b|\bwalks?\b|\bruns?\b|\bdrives?\b|\bswims?\b|\bscrolls?\b|\bthrusts?\b"}
COLORS = "red|orange|yellow|green|blue|purple|pink|white|black|cyan|grey|gray|brown|gold"
NAMED = r"(?:space(?:bar)?|enter|return|esc(?:ape)?|shift|ctrl|control|tab|backspace|wasd|arrow keys?|arrows|(?:left|right|up|down) arrows?)\b"
ONE_KEY = rf"(?:(?i:{NAMED})|(?-i:['\"]?[A-Z]['\"]?|[0-9])(?![a-z0-9]))"

class Brief:
    def __init__(self, description="", controls=""):
        self.goal, self.controls = description or "", controls or ""; self.text = f"{description} {controls}"; low = self.text.lower()
        self.dirs, self.fire_dirs, self.start, self.fire, self.jump, self.gas, self.other = {}, {}, [], None, None, None, []
        self.first, self.again, self.avoid, self.confirm, self.uses, self.point, self.ways, self.both = [], [], [], [], [], set(), {}, set()      # first and again: moves that start a game, and start one after a loss
        self.said = self.tidy(self.controls); self._read()
        for clause in re.split(r"[.;]|, (?=[a-z]+ (?:key|arrow|button|to\b))", self.said): self._clause(clause)
        if (re.search(r"\barrow keys?\b", (self.goal + " " + self.said).lower()) or re.search(r"(?<!shoot )(?<!fire )(?<!three )(?<!two )(?<!your )\barrows\b(?! (?:fly|hit|left|you have|per|a round|in the quiver))", self.said.lower())) and not self.dirs and not self.fire_dirs: self.dirs = dict(ARROWS)      # a bow has arrows, too
        if not self.dirs and re.search(r"\bWASD\b", self.said): self.dirs = dict(WASD)
        self._finish(low)
        self.mouse = bool(re.search(r"\bclicks?\b|\bmouse\b|\bdrag\b|\btap\b", low))
        self.click_start = any(u[0] == "click" and u[2] & {"start"} for u in self.uses); self.clicks_act = bool(re.search(r"(?:left[- ])?click(?:s|ing)? (?!play|start|replay|try|new)|\bto drop\b|button to fire|hold (?:the )?left", low)) and bool(self.point - {"move", "scroll"})
        self.start = list(dict.fromkeys(self.start)); spare = [k for k in self.other if k not in self.start + ["Escape", "Tab", "p", "m"]]
        self.act = self.fire or self.jump or ("Space" if "Space" in self.other else spare[0] if spare else None)      # the key to use when nobody says what it does
        self.mash = self.has(r"as fast as|\bmash|\brapid|\bin turn\b|\balternat|\brepeatedly|\bquickly\b"); self.types = (self.has(r"\btype\b") or self.has(r"\bletter keys\b") and not (self.act or self.fire or self.jump)) and not self.dirs
        self.likes = self._colors(r"\b(?:collect|eat|grab|catch|gather|pick up|take|touch|get|reach|follow|on)\b"); self.shuns = [c for c in self._colors(r"\b(?:avoid|dodge|not touch|don't touch|never touch|away from|beware of|escape)\b")]
        self.kind, self.others = kinds.choose(self)      # kinds.py weighs every sign in the text and the controls; `others` are worth trying when the first gets nowhere
        if self.kind == "flap" and not self.jump: self.jump = self.act if self.act and self.act[0] != "@" and "hold" not in self.point else "@click"

    @staticmethod
    def tidy(s):
        """The controls in one way of writing, so that the rules below need to know only one: 'W, A, S, D' and 'W/A/S/D' become WASD, 'Left/Right:'
        becomes 'left and right arrows', 'The Restart button' becomes 'Click the Restart button', and what a second player presses is left out."""
        two = r"\b(?:the other (?:bike|car|boxer|tank|side|snake|bat) can|second (?:player|person|boxer|driver|fighter|tank|snake|bat|paddle)|player (?:two|2)|for two people|other player|2nd player|two players|player 2)\b"
        s = re.sub(r"\bplayer (?:1|one)\b\W*(?:uses?\b|has\b|plays with\b|controls?\b|with\b)?", "", s, flags=re.I)
        for a, w in (("←\\W*→", "left and right arrows "), ("↑\\W*↓", "up and down arrows "), ("←", "left arrow "), ("→", "right arrow "), ("↑", "up arrow "), ("↓", "down arrow ")): s = re.sub(a, w, s)
        s = re.sub(rf"\([^()]*{two}[^()]*\)", "", s, flags=re.I); out = []
        for q in re.split(r"(?<=[.;!?])\s+", s):
            if re.search(two, q, re.I): q = ", ".join(c for c in re.split(r",\s*|\s+(?=(?:and|while|but) (?:the )?(?:second player|player (?:two|2)))", q) if not re.search(two, c, re.I)); q += "." * bool(q and q[-1] not in ".;!?")
            out.append(q)
        s = " ".join(q for q in out if q); s = re.sub(r"(^|[.;]\s+)([A-Z]) (?:and|or) ([A-Z])(?=\s*(?:[.;]|$))", r"\1\2 and \3 move", s)
        s = re.sub(r"\b(?:Ctrl|Control|Cmd|Alt)\s*(?:\+|-)\s*(?=[A-Z]\b)", "", s); s = re.sub(r"\b(?:cursor|direction(?:al)?) keys\b", "arrow keys", s, flags=re.I)
        for four in (r"W[,/ ]+A[,/ ]+S[,/ ]*(?:and |or )?D", r"A[,/ ]+D[,/ ]+W[,/ ]*(?:and |or )?S", r"A[,/ ]+W[,/ ]+S[,/ ]*(?:and |or )?D", r"W[,/ ]+S[,/ ]+A[,/ ]*(?:and |or )?D"): s = re.sub(rf"(?<![A-Za-z]){four}\b", "WASD", s)
        s = re.sub(r"\b([A-Z])/([A-Z])\b(?!/)", r"\1 and \2", s); s = re.sub(r"\b(?:the )?slash(?: key)? (?=(?:work|key|and|or))", "", s) if "flipper" in s else s
        s = re.sub(r"\bI(?=, ?J\b| and J\b)", "'I'", s); s = re.sub(r"\b(?:mouse only|mouse)\s*:\s*move it\b", "move the mouse", s, flags=re.I)
        s = re.sub(r"\b(aim|move|steer|turn|look)(?:ing)?\s*(?::|=|-)\s*(?:with |by )?(?:the )?mouse\b(?! button)", r"\1 with the mouse", s, flags=re.I); s = re.sub(r"\bmouse\s*(?::|=|-)\s*(aim|move|steer|turn|look)\b", r"\1 with the mouse", s, flags=re.I)
        s = re.sub(r"(?<![A-Za-z'])([A-Z])\s*(?::|=|-|for|is|goes)\s*(left|right|up|down)\b(?! (?:punch|kick|hand|paddle|flipper|mouse))", r"\1 moves \2", s)
        s = re.sub(r"\b(?:drag\w*|hold\w*) (?:with |down )?(?:the )?right (?:mouse )?button(?: \w+){0,2} to (?:move|scroll|pan|drag|turn) (?:the |your )?(?:view|map|camera|screen)\b", "", s, flags=re.I); s = re.sub(r"\b(?:is|are) (?:bought|chosen|picked|placed|selected|built) with (?:the |your )?mouse\b", "need a click", s, flags=re.I)
        s = re.sub(r"\b(?:left |mouse )?(?:mouse )?button is held\b|\bkeep (?:the |your )?(?:left |mouse )*button (?:pressed|down)\b", "hold the left mouse button", s, flags=re.I)
        s = re.sub(r"\b(?:the |a )?number keys?\b", "keys 1 to 9", s, flags=re.I); s = re.sub(r"\b(?:anti|counter)-?clockwise\b", "left", s, flags=re.I); s = re.sub(r"(?<=turn )clockwise\b|(?<=turns )clockwise\b", "right", s, flags=re.I)
        s = re.sub(r"\b(?:turn|go|move|steer|roll|lean|slide|step)s? (left|right|up|down) with (?:the )?([A-Z])\b", r"\2 moves \1", s, flags=re.I); s = re.sub(r"\b([A-Z])\s*-\s*(?:turns?|goes|go|moves?) (left|right|up|down)\b", r"\1 moves \2", s)
        s = re.sub(r"\b([A-Z]) (?:for|is|takes|leads)(?: \w+){1,4} (?:to|on) the (left|right)\b", r"\1 moves \2", s)
        def lists(m):
            ks, ws = re.findall(r"\b[A-Z]\b", m[1]), re.findall(r"\b(?:left|right|up|down)\b", m[2], re.I)
            return ", ".join(f"{k} moves {w.lower()}" for k, w in zip(ks, ws)) if len(ks) == len(ws) else m[0]
        s = re.sub(r"\b((?:[A-Z](?:, | and |, and )){1,3}[A-Z])\b(?! (?:arrow|key))[^.;,A-Z]{0,24}?\b((?:(?:left|right|up|down)(?:, | and |, and )){1,3}(?:left|right|up|down))\b", lists, s)
        s = re.sub(r"\b(click|press|tap) and hold\b(?! (?:Space|Enter|Shift|[A-Z]\b))(?: (?:down )?(?:the )?(?:left )?(?:mouse )?button)?", "hold the mouse button", s, flags=re.I); s = re.sub(r"\bclick and drag\b", "drag", s, flags=re.I)
        s = re.sub(r"\b(click|tap)( anywhere)? or ((?:press|hit) )?(any key|Space(?: ?bar)?|Enter)\b", r"press \4 or \1", s, flags=re.I); s = re.sub(r"[\"“]([^\"”]{2,24})[\"”] button (?=[a-z])", r'"\1" button ', s); s = re.sub(r'(^|[.;!?]\s+)(?:The )?"([^"]{2,24})" button (?=[a-z])', r"\1Click the \2 button and it ", s)
        qs = re.split(r"(?<=[.;!?])\s+", s)                                                            # "The same button restarts": say which
        for i, q in enumerate(qs):
            if i and re.search(r"\bthe same\b(?! \w+ again)(?: (?:button|key|thing|click|tap|control|again))?", q, re.I) and not re.search(r"\b(?:Space|Enter|click|tap)\b(?! again)", re.sub(r"\bthe same\b.*", "", q), re.I) and not re.search(r"\bthe same (?:colou?r|way|direction|time)\b", q, re.I):
                had = [w for w, z in (("Space", r"\bspace\b|\bspacebar\b|\bspace bar\b"), ("click", r"\bclick|\btap\b"), ("any key", r"\bany key\b"), ("Enter", r"\benter\b")) if re.search(z, qs[i - 1], re.I)]
                if had: qs[i] = "Press " + " or ".join(had) + ": " + re.sub(r"\bthe same(?: (?:button|key|thing|click|tap|control|again))?\b", "it", q, flags=re.I)
            elif re.match(r"(?:The|A|New)\b", q) and re.search(r"\brestarts?\b|\b(?:begins?|starts?|makes?|gives?) (?:a|an) (?:new|different|other)\b|\banother\b", q) and not re.search(r"\b(?:click|tap|key|space|enter|press|drag|button)\w*\b|\b[A-Z]\b(?!\w)", q[2:], re.I if False else 0) and not re.search(r"\b(?:by (?:it|them)sel|automatic)", q): qs[i] = "Click: " + q[0].lower() + q[1:]      # "The round arrow restarts": it wants a click
        s = " ".join(qs)
        s = re.sub(r"\b([A-Z]) (left|right|up|down)\b(?=\s*(?:[,.;]|and\b|$))", r"\1 moves \2", s); s = re.sub(r"\b[A-Z] button\s*=\s*", "", s); s = re.sub(r"\bclick (?:on )?(?:the |an )?arrows?\b", "click the sign", s, flags=re.I)
        if re.search(r"\barrow", s, re.I): s = re.sub(r"(?<!pick )\b(up|down) to (?=(?:jump|leap|hop|duck|climb|crouch|slide|drop|accelerate|brake|rotate|turn|thrust|fly|dig)\b)", r"\1 arrow to ", s, flags=re.I)
        s = re.sub(r'(^|[.;!?,]\s+)["“]([^"”]{2,24})["”] (?=(?:appears|starts|begins|puts|brings|loads|restarts|takes|gives|opens|goes)\b)', r"\1Click the \2 button and it ", s); s = re.sub(r"\bpress (?:the |a )?((?:\w+ )?button)\b", r"click the \1", s, flags=re.I)
        s = re.sub(r"\bperiod\b(?! of)|\bfull stop\b", "'.'", s, flags=re.I); s = re.sub(r"\bdone (?:with|by) (?:the |your )?mouse\b", "done by pointing", s, flags=re.I); s = re.sub(r"\barrow keys\W+(left and right|up and down)\b", r"\1 arrows", s, flags=re.I); s = re.sub(r"\bmouse\s*:\s*left (\w+), right (\w+)", r"left click \1, right click \2", s, flags=re.I)
        way = r"(?:left|right|up|down)"; many = rf"{way}(?:(?:\s*/\s*|, | and | or |, and ){way})*"
        def bare(m):
            ws = re.findall(way, m[0].lower()); before = s[:m.start()].rstrip(); after = s[m.end():]
            if re.match(r"(?:\s+(?:arrow|mouse|button|click|bat|paddle|hand|side|half|edge|bar|flipper|foot|corner)|[- ]click)", after, re.I): return m[0]
            first = not before or before[-1] in ".:;!?("; names = m[0][0].isupper() and (not first or after.lstrip()[:1] == ":" or re.match(r"\s*(?:key|=)", after) or len(ws) == 1 and re.match(r"\s+(?!is\b)[a-z]+s\b", after)) or "/" in m[0] and not re.search(r"(?:swipe|drag|mouse|flick)\W*$", before, re.I)
            if not names: return m[0]
            if set(ws) == set(WAYS): return "arrow keys"
            return ", ".join(w + (" and " + v if v else "") + (" arrows" if v else " arrow") for w, v in zip(ws[::2], ws[1::2] + [""])) if len(ws) > 1 else ws[0] + " arrow"
        s = re.sub(rf"\b{many}\b(?! arrows?)", bare, s, flags=re.I)
        s = re.sub(r"(^|[.;!?]\s+|, )(?:The |the )?(?:button )?[\"']?([A-Z]\w+(?: [A-Z]\w+)?)[\"']? (?:button )(?=[a-z])", r"\1Click the \2 button and it ", s); s = re.sub(r"(^|[.;!?]\s+)The button [\"']?(\w+)[\"']? ", r"\1Click the \2 button and it ", s)
        s = re.sub(r"\b(?:[Pp]ress|[Hh]it) (?:the )?[\"']?(?!Space|Enter|Return|Shift|Esc|Ctrl|Control|Tab|Backspace|WASD|Up|Down|Left|Right|Any)([A-Z][a-z]+(?: [A-Z][a-z]+)?|[A-Z]{3,}(?: [A-Z]{3,})?)\b", r"Click \1", s)
        s = re.sub(r"\b(pick|choose|select|buy|place)(s?) ([^,.;]{0,30}?)\b(?:with|by) (?:the |your )?mouse\b", r"click to \1 \3", s, flags=re.I); s = re.sub(r"^(pick|choose|select)\b(?=[^.;]*\bclick)", r"\1", s, flags=re.I)
        return re.sub(r"\bpull(s?) (?:the |your )?(\w+)(?: \w+)? back\b", r"pull\1 back the \2", s, flags=re.I)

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
            if "," not in m[0] and ":" not in m[0] and not re.match(rf"(?:also |then |you )?(?:(?:press|hold|tap|click|use|drag|swipe|release|scroll|draw|type|move the mouse|left[- ]click|right[- ]click|right mouse|left mouse|double|the mouse|the (?:up|down|left|right) arrow|the arrow keys|any key|a tap)\b|(?:shoot|fire|aim|attack|jump|dash|move|steer|rotate|drop|throw|go|turn|walk)\b[^,.;]{{0,14}}\b(?:with|using)\b|{ONE_KEY})", rest, re.I): continue
            if re.search(r"\b(left|right|up|down)\W*$", before, re.I) and re.match(r"(left|right|up|down)\b", rest, re.I): continue
            cut.append(m.end())
        bits = [s[a:b].strip(" ,:()") for a, b in zip(cut, cut[1:] + [len(s)])]; out, wait = [], ""
        for b in bits:
            if not b: continue
            has = bool(self._keys(b) or self._pointer(b) or re.search(r"\bany key\b", b, re.I) or wait and re.fullmatch(r"[0-9]", b)); words = re.sub(rf"\b{ONE_KEY}|\b(?:or|and|press|hold|use|the|key|keys|tap|either|then|click)\b|\W", "", b, flags=re.I)
            if has and not words and not self._pointer(b): wait += b + " or "
            elif has: out.append(wait + b); wait = ""
            elif out and not wait and not re.match(r"(?:to|after|when|once|if|in)\b", b, re.I): out[-1] += ", " + b
            else: wait += b + ", "
        if wait.strip(", "): out.append((out.pop() + (" or " if self._keys(wait) else ", ") if out else "") + wait)      # "Click Start or press Enter"
        return out

    def _pointer(self, c):
        """Pointer moves a piece asks for: click, right-click, hold, drag, swipe, draw, move, scroll; with the direction if it names one."""
        low = re.sub(r"\b(?:a|the|your|every|each|last) drawings?\b", "it", c.lower()); out = []; way = re.search(r"\b(?:drag|swip|flick|pull)\w*(?: \w+){0,3}? (left|right|up|down)\b(?! (?:mouse|button))", low); keys = bool(self._keys(c))
        if re.search(r"\bdraw(?:s|ing)?\b(?! (?:a |the |your |more |new |from |back |\d+ )*(?:cards?|deck|pile|bow|string|bowstring))|\btraces?\b|\bsketch", low): return [("draw", None)] + [("drag", None)] * bool(re.search(r"\bdrag", low))
        if re.search(r"\bswip(?:e|es|ing)\b|\bflicks?\b", low) or re.search(r"\bslic(?:e|es|ing) (?:the|a|it|them)\b", low) and not re.search(r"\bclick|\bkey\b|\bdrag", low): out.append(("swipe", way and way[1]))
        elif re.search(r"\bdrag(?:s|ged|ging)?\b|\bpull(?:s|ing)? back\b", low): out.append(("drag", way and way[1]))
        if re.search(r"\bright[- ]?(?:mouse )?(?:click\w*|button)\b", low): out.append(("right-click", None))
        rest = re.sub(r"\bright[- ]?(?:mouse )?(?:click\w*|button)\b", "", low)
        if re.search(r"\bscroll(?:s|ing)? (?:to|zooms)\b|\bmouse ?wheel\b|\bscroll ?wheel\b", low): out.append(("scroll", None))
        if out and out[0][0] in ("drag", "swipe"): return out
        if not keys and re.search(r"\bthe first press\b", low) and re.search(r"\bmouse|\bclick|\btap", self.controls.lower()): return out + [("click", None)]
        if re.search(r"\bhold(?:s|ing)? (?:down )?(?:the )?(?:left )?(?:mouse|button|click)(?=.*\b(?:space|enter)\b|)|\bclick and hold\b|\bpress and hold\b|^\W*hold(?:ing)? (?:to|longer|it|for)\b", rest) and (not keys or re.search(r"\bhold(?:s|ing)? (?:down )?(?:the )?(?:left )?mouse button\b", rest)) and re.search(r"\bclick|\btap|\bmouse|\btouch|\bfinger", self.controls.lower()): out.append(("hold", None))
        elif re.search(r"\b(?:double[- ])?click(?:s|ed|ing)?\b(?! and (?:hold|drag))|\b(?:left|mouse) (?:mouse )?button\b(?! on the)", rest) or re.search(r"\btap(?:s|ping)?\b", rest) and (not keys or re.search(r"\b(?:or|and|click|,) tap\b|\btap (?:or|to|anywhere|the (?:screen|page|canvas|window))\b", rest)): out.append(("click", None))
        if not re.search(r"\b(?:hold|holding|drag\w*|click|draw|swipe|pull|cut)\b[^,]*\bwith the mouse\b", rest) and re.search(r"\bmouse (?:moves|aims|steers|controls|turns|decides|sets|chooses|looks|to (?:aim|move|steer|look|turn|point))|\bwhere(?:ver)? (?:the |your )?(?:mouse|pointer|cursor) (?:is|points|goes)|\bmouse\W+direction\b|\bmouse left and right\b|\bmouse button and (?:move|slide|steer)\b|\b(?:points?|aims?|faces?|looks?|flies|runs?|moves?|turns?|goes|swims?) (?:at|towards?|to|under) (?:the |your )?(?:mouse(?: cursor| pointer)?|cursor|pointer)\b|\bmov(?:e|es|ing) (?:the |your )?(?:mouse|pointer|cursor)(?! (?:with|using|by) (?:the )?(?:arrow|wasd|key))|\b(?:follows?|with|using|use) (?:the |your )?(?:mouse|cursor|pointer)(?! button)(?! held)|^the mouse\W*$", rest): out.append(("move", None))
        return out

    def _read(self):
        """Fills uses with (how, control, roles, words), and from them the start moves, restarts and what to leave alone."""
        for s in re.split(r"(?<=[.;!?])\s+|[;\n]", self.said):
            for c in self._pieces(s.strip().rstrip(".;!?")):
                low = c.lower(); roles = {r for r, p in ROLES.items() if re.search(p, low)}; keys = self._keys(c); held = "hold" if re.search(r"\bhold", low) else "tap"
                again = bool(re.search(ROLES["again"], c) or "again" in roles)
                if "avoid" in roles and not re.search(r"\bmov|\bsteer|\bdrive|\bfl(?:y|ies)\b|\bwalk", low): roles -= {"move"}                      # "M turns the music off"
                if "avoid" in roles and re.search(r"\bback to\b|\bmenu\b|\bgoes back\b|\bleaves\b|\btakes?\b", low): roles -= {"start", "confirm"}
                if re.search(r"\b(?:tower|turret|unit|weapon|building|item|monkey|defender)s?\b", low) and not re.search(r"\bcontinue|\bnext\b", low): roles -= {"confirm"}      # "Click a tower in the menu" is play
                chooses = "confirm" in roles and bool(re.search(r"\b(?:pick|choose|select|open|enter)s? (?:a|an|the|your|one) (?:\w+ )?(?:level|song|stage|track|map|mode|difficulty|puzzle)\b", low))
                chooses = chooses or "confirm" in roles and bool(re.search(r"\blevel (?:list|menu|select\w*|map)\b|^\W*(?:then )?(?:click|tap|press)\b[^,;]*\b(?:to (?:continue|go on|proceed|advance)|(?:for|to) (?:the )?(?:next|following) \w+)\W*$|^next \w+", low))
                if again and not re.search(r"\bcontinue|\bconfirm|\bskip|\bnext\b", low): roles -= {"confirm"}
                if "avoid" in roles and re.search(r"\bundo|\bback\b", low): roles -= {"jump", "fire", "move"}
                if re.search(r"\bhyperspace|\brandom\b", low): roles -= {"jump"}
                if "start" in roles and re.search(r"\b(?:fires?|powers?) up the\b", low): roles -= {"fire"}
                play = re.search(r"\b(?:us(?:e|es)|potions?|submits?|checks?|opens?|drops?|places?|swaps?|picks?|holds?|turns?|shoots?|reloads?|sends?|calls?|serves?|throws?|bombs?|uncovers?|digs?|rotates?|releases?|talks?|acts?|interacts?|choose|chooses|selects?|lowers?)\b", low)
                if not roles and keys == ["Enter"] and not play: roles.add("start")                        # what Enter, Escape and R are for when nobody says it in words we know
                if not roles and keys == ["Escape"]: roles.add("avoid")
                if not roles and re.search(r"\bany key\b", low) and not play and not re.search(r"\bstops?\b|\bflips?\b|\blets?\b", low): roles.add("start")
                if not roles and not keys and re.search(r"^\W*click (?:on )?(?:(?:the )?[\"'“][^\"'”]+[\"'”]|[A-Z0-9]\w*(?: [A-Z]\w*)?)\W*(?:first)?\W*$", c, re.I if '"' in c else 0): roles.add("start")
                if again and re.search(r"\b(?:starts?|begins?)\b(?! (?:over|again))|\bto play\b(?! again)", low): roles.add("start")
                elif again and not re.search(r"\bstarts? a new\b|\bnew game\b(?!.*\b(?:after|when)\b)", low): roles.discard("start")
                moves = sorted([(m.start(), ("key", k)) for k in keys for m in [re.search(re.escape(k.lower()), low)] if m] + [(99, ("key", k)) for k in keys if k.lower() not in low], key=lambda q: q[0]); ptr = self._pointer(c)
                at = lambda g: next((m.start() for m in [re.search({"click": "click|tap", "hold": "hold", "drag": "drag|pull", "swipe": "swip|flick"}.get(g, g), low)] if m), 0)
                both = [m for _, m in sorted([(at(g[0]), g) for g in ptr if g[0] != "move"] + moves, key=lambda q: q[0])]
                if re.search(r"\b(?:any|a) key\b", low) and (roles & {"start", "confirm", "again"} or "any key" in low): both = [("key", "Space"), ("key", "Enter")] + both
                self.uses += [(held if m[0] == "key" else m[0], m[1], roles, low) for m in both + [g for g in ptr if g[0] == "move"]]
                go = [m for m in both if not (m[0] == "key" and "Arrow" in m[1]) and m[0] != "right-click"]; plain = re.search(r"\bclick (?:on )?(?:the )?(?:play|start|ok|new game|begin)\b", low)
                if plain and "again" not in roles: roles.add("start")
                if roles & {"start", "confirm"}: self.first += go
                if "again" in roles: self.again += go; self.both |= {k for k in keys if re.search(r"\bto\b.*\bto\b|\band\b", low)}      # "Space to place it, and to start again" has a use in play as well
                if roles <= {"avoid", "skip"} and "avoid" in roles or "avoid" in roles and not roles & {"fire", "jump", "move", "start"}: self.avoid += [k for k in keys if k not in ARROWS.values()]
                for g, w in ptr:
                    if w and roles & {"start", "confirm", "again", "avoid", "skip"}: self.ways[g, w] = self.ways.get((g, w), set()) | roles
                    if not roles & {"start", "again", "skip"} and not chooses or roles & {"fire", "jump", "move", "aim"} and not re.search(r"\bto \w+ again\W*$|\bto (?:start|begin|play)(?: \w+){0,3}\W*$", low): self.point.add(g)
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
            if how == "move" and not self.dirs and not re.search(r"\bto (?:choose|decide|set|pick)\b|\bcues?\b|\bcrosshair\b|\baims?\b|\bcamera\b|\blook\b", c) and re.search(r"\bgoes\b|\bruns to\b|\bdirection\b|\bleft (?:and|or) right\b|\bside to side\b|" + ROLES["move"] + r"|\bcontrols?\b|\bfollows?\b|left (?:and|or) right|sideways", re.sub(r"\bmov(?:e|es|ing) (?:the |your )?(?:mouse|pointer|cursor)", "", c)):
                side = re.search(r"left and right|sideways|\bside to side\b|\bleft or right\b|paddle|\bbat\b|basket|bucket|\bplate\b|\btray\b|\bnet\b|\bpan\b|\bracket\b", c + low); tall = re.search(r"up and down", c); self.dirs = {w: "@" + w for w in (("left", "right") if side and not tall and not re.search(r"\bin all directions\b|\beverywhere\b", c) else ("up", "down") if tall else WAYS)}
            if how == "swipe" and not self.dirs and not roles & {"start", "again", "skip"} and re.search(r"\bleft\b|\bup\b|\bdirections?\b|\bto (?:move|turn|steer|slide|change|switch|run)\b|\bways?\b|^\W*(?:or |and |on phones,? )*swipe\W*$|\bsideways\b", c) and not re.search(r"\btowards?\b|\bacross\b|\bneighbour|\bswap", c): self.dirs = {w: "@swipe-" + w for w in (("left", "right") if re.search(r"left (?:or|and) right|sideways", c) and not re.search(r"\bup\b", c) else WAYS)}
            if how in ("click", "hold") and "jump" in roles and not self.jump: self.jump = "@click"
            if how in ("click", "hold") and "fire" in roles and not self.fire and "move" not in self.point and self.dirs: self.fire = "@click"
        if self.fire_dirs: self.fire = None
        self.guesses = self._guess(low)
        keys = [m[1] for m in self.first + self.again if m[0] == "key"]; self.start = list(dict.fromkeys(self.start + keys))      # what other skills call start: every key that begins a game or begins it again
        firsts = [k for k in self.start if ("key", k) not in self.again]; self.start = firsts + [k for k in self.start if k not in firsts]

    def _guess(self, low):
        """Ways to begin that the text does not say outright, likeliest first: what serves the ball, the first press of a direction, keys and buttons whose
        job we did not understand, then what most games use. The agent tries them when the picture stands still and what the brief names does not help."""
        out = []; known = {k for k in (self.fire, self.jump, self.gas, *self.dirs.values(), *self.fire_dirs.values()) if k}
        for how, k, roles, c in self.uses:
            m = (("click" if how == "hold" else how), k) if k is None or how not in ("tap", "hold") else ("key", k)
            if re.search(r"\bserv(?:e|es|ing)\b|\breleases? the ball\b|\blaunch(?:es)? the ball\b|\bsends? the (?:first|next)\b|\bnext wave\b|\bonce you've lost\b", c): out.insert(0, m)
            elif m[0] == "key" and not roles and k not in known and k not in self.avoid and (k in ("Space", "Enter") or re.search(r"\bwhen\b|\bgo\b(?! faster)|\bnew\b|\ball\b|\bopens?\b|\bready\b", c)): out.append(m)
        if self.dirs and re.search(r"\b(?:first|either|any) (?:one|arrow|press|of them|move|turn|direction)\b", low): out += [("key", k) for k in self.dirs.values() if not k.startswith("@")][:4]
        out += [("key", "Space"), ("key", "Enter"), ("click", None)]
        return [m for m in dict.fromkeys(out) if m not in self.first and m not in self.again and m[1] not in self.avoid]

    def _keys(self, c):
        """Keys named in a clause, in order."""
        out = []; press = re.search(r"\b(?:press|keys?|hit|choose|select|use|tap|type|digit|start|coin)\b", c, re.I) or re.match(r"\W*[0-9]\b", c) or re.search(r"\b[0-9]\s?(?:-|–|to)\s?[0-9]\b", c)
        for m in re.finditer(r"\bspace(?:[ -]?bar)?\b(?! (?:ship|station|pirate|invader))|(?-i:\bControl\b)|\benter\b(?! (?:the|a|an)\b)|\breturn key\b|\bescape\b(?! (?:the|a|from)\b)|\besc\b|\bshift\b|\bctrl\b|\bcontrol key\b|\bbackspace\b|\btab\b|\bWASD\b|\bW/A/S/D\b|\b(left|right|up|down)(?:(?: and | or |/)(left|right|up|down))? arrows?\b|\barrow keys?\b|\barrows\b|\bF[0-9]{1,2}\b|\b[A-Z]\b|(?<!level )\b[0-9]\b|(?<=')\.(?=')", c, re.I):
            w = m[0]; l = w.lower()
            if w == ".": out.append(w); continue
            if w == "shift" and not re.search(r"(?:^|\b(?:hold|press|hit|or|and|with|tap|use|while)|[,/+])\s*$", c[:m.start()]) and not re.match(r" keys?\b", c[m.end():]): continue      # "begin your shift"
            if len(w) == 1 and w.islower() and w not in "ai" and re.search(r"\b(?:press|hit|key|hold)\s+$", c[:m.start()], re.I): out.append(w); continue
            if l.startswith("space"): out.append("Space")
            elif re.fullmatch(r"f[0-9]+", l): out.append(w.upper())
            elif l in ("return key",): out.append("Enter")
            elif l == "esc": out.append("Escape")
            elif l in ("ctrl", "control key", "control"): out.append("Control")
            elif l in ("enter", "escape", "shift", "tab", "backspace"): out.append(l.capitalize())
            elif l in ("wasd", "w/a/s/d"): out += list("wasd")
            elif m[1]: out += [ARROWS[x.lower()] for x in (m[1], m[2]) if x]
            elif "arrow" in l: out += list(ARROWS.values())
            elif w.isdigit():
                if press and out and out[-1].isdigit() and int(w) > int(out[-1]) and re.search(r"[0-9]\s*(?:to|-|–)\s*$", c[:m.start()]): out += [str(i) for i in range(int(out[-1]) + 1, int(w) + 1)]
                elif press and not re.search(r"\b(?:reaches|to|of|at|for|every|than|after|below|above|hits|or more)\s*$", c[:m.start()], re.I): out.append(l)
                elif press and out and out[-1].isdigit() and re.search(r"[0-9]\s*(?:to|-)\s*$", c[:m.start()]): out += [str(i) for i in range(int(out[-1]) + 1, int(w) + 1)]
            elif w.isupper() and (w != "I" or c[m.start() - 1:m.start()] == "'" or re.match(r" [a-z]+s\b", c[m.end():])) and not (w == "A" and re.match(r" [a-z]+", c[m.end():]) and not re.match(r" (?!bus\b|glass\b|class\b|press\b|cross\b|boss\b)[a-z]+s\b| (?:moves|turns|rotates|jumps|fires|shoots|steers|goes|attacks|walks|strafes|to|or|key|is|and)\b", c[m.end():])) and c[m.start() - 1:m.start()] not in ("'",) [w == "I":] + tuple("abcdefghijklmnopqrstuvwxyz-") or w.isupper() and re.match(r"['\"]", c[m.end():]) and re.search(r"['\"]$", c[:m.start()]): out.append(l)
        return list(dict.fromkeys(out))

    def _clause(self, c):
        low = c.lower(); keys = self._keys(c); mouse = self._pointer(c) and not keys
        if "arrow" in self.said.lower() and not mouse or not mouse and re.search(r"(?:^\s*|\b(?:press|hold|use|tap|with) (?:the )?)(?:left|right|up|down)\b(?! mouse)", low):      # "Up arrow accelerates, down brakes, left and right steer"
            for d in re.findall(r"\b(up|down|left|right)\b(?! (?:bat|racket|flipper|paddle|hand|side|mouse|button|click|edge|half))", re.sub(r"\b(?:build|charg|pick|speed|set|giv|blow|tak|put|slow|end|fir|fill|open|clean|us|warm|power)\w*(?: \w+)? (?:up|down)\b", "", low)): self.dirs.setdefault(d, ARROWS[d])
        if self.dirs.get("up") and re.search(r"\b(?:thrust|accelerat\w*|gas)\b[^,.;]{0,20}\bup\b", low): self.gas = self.dirs["up"]
        if re.search(r"\bup\b(?: arrow)?\W+(?:\w+ ){0,2}(?:accelerat|is (?:the )?gas|gas|throttle|speeds? up|(?:is )?(?:the )?thrust|(?:for |is |starts |burns |fires )?(?:the )?(?:\w+ )?engine|thrusts?)", low) and self.dirs.get("up"): self.gas = self.dirs["up"]
        if "any key" in low and not re.search(ROLES["start"] + "|" + ROLES["again"] + "|" + ROLES["confirm"], low): self.other += [k for k in ("Space", "Enter") if k not in self.other]
        if not keys: return
        arrows = [k for k in keys if k in ARROWS.values()]; pieces = self._pieces(c); wasd = {"w", "a", "s", "d"} <= set(keys)
        shooting = next((q for q in pieces if re.search(r"\b(?:shoot(?:s|ing)?|fir(?:es?|ing)|aim(?:s|ing)?|attacks?|casts?|throw(?:s|ing)?)\b", q, re.I) and not re.search(ROLES["move"] + r"|\bsteps?\b", q, re.I) and len(set(self._keys(q)) & set(ARROWS.values())) == 4), None)
        if wasd and shooting: self.fire_dirs = dict(ARROWS); self.dirs = dict(WASD); arrows = []
        elif shooting and re.search(r"\bWASD\b", self.said): self.fire_dirs = dict(ARROWS); arrows = []
        elif len(arrows) == 4 and next((q for q in pieces if re.search(r"\b(?:shoot(?:s|ing)?|fir(?:es?|ing)|aim(?:s|ing)?|casts?|throw(?:s|ing)?)\b", q, re.I) and not re.search(ROLES["move"], q, re.I) and wasd and "w" in self._keys(q)), None): self.fire_dirs = dict(WASD)
        ijkl = {"i", "j", "k", "l"}
        if ijkl <= set(keys) and self.dirs and re.search(ROLES["fire"], low): self.fire_dirs = dict(up="i", left="j", down="k", right="l"); keys = [k for k in keys if k not in ijkl]
        if wasd and not self.fire_dirs and re.search(r"\barrow", self.said, re.I) and any(re.search(r"\b(?:shoot(?:s|ing)?|fir(?:es?|ing)|aim(?:s|ing)?|casts?|throw(?:s|ing)?)\b", q, re.I) and not re.search(ROLES["move"], q, re.I) and "w" in self._keys(q) and len(self._keys(q)) == 4 for q in pieces):
            self.fire_dirs = dict(WASD); self.dirs = {w: k for w, k in self.dirs.items() if k not in "wasd"} or dict(ARROWS); return      # the arrows walk, WASD shoots
        if re.search(ROLES["move"], low) or re.search(r"\bmoves?\b|\bsteers?\b|\bslides?\b|\bturns?\b|\bfl(?:y|ies)\b|\baccelerates?\b|\brotates?\b|\bducks?\b|\bwalks?\b|\bdrives?\b|\bstrafes?\b|\bswims?\b|\bgo(?:es)?\b|\bruns?\b", low) or arrows:
            for d, k in ARROWS.items():
                if k in arrows: self.dirs[d] = k
            if wasd and not self.dirs: self.dirs = dict(WASD)
            for m in () if wasd or "WASD" in self.said else re.finditer(r"\b([A-Z])\b(?:(?!\b(?:give|pick|speed|set|pull|take|blow|wake|end)s? )[^,.;])*?\b(up|down|left|right)\b(?! (?:paddle|bat|racket|flipper|hand|side|mouse|button)| and (?:up|down|left|right))", c):      # "Q moves your left paddle up and A moves it down"
                if not self.dirs or self.dirs.get(m[2]) not in ARROWS.values(): self.dirs[m[2]] = m[1].lower()
            for q in [q for q in pieces if not re.search(r"\b(?:camera|view|map|flippers?)\b", q, re.I)]:                                                                   # "A and D move", "Z and X steer left and right"
                two = self._keys(q)
                if len(two) == 2 and all(len(k) == 1 and k.isalpha() for k in two) and re.search(ROLES["move"], q, re.I) and not {"left", "right"} <= set(self.dirs): self.dirs.update(zip(("up", "down") if set(two) == {"w", "s"} or re.search(r"\bup (?:and|or) down\b", q, re.I) else ("left", "right"), two if two != ["d", "a"] else ["a", "d"]))
        extra = [k for k in keys if k not in self.dirs.values() and k not in self.fire_dirs.values() and not (wasd and k in "wasd")]
        if re.search(r"(?<!de)accelerat|throttle|\bgas\b" + (r"|\bspeeds? up\b|\bfull speed\b|\bdrives? forward" if re.search(r"\b(?:cars?|road|highway|trucks?|race|racing|kart|drive|motorway)\b", self.goal.lower()) else ""), low): self.gas = self.dirs.get("up") or (extra or keys)[0]
        if re.search(START, low) and not self.first and not self.again: self.start += [k for k in extra or keys if k not in arrows]
        self.other += [k for k in extra if k not in self.other]
        for role in ("fire", "jump"):
            lone = [k for q in pieces if role == "fire" and re.search(r"\b(?:fires?|shoots?|attacks?)\b(?! up)", q, re.I) and not re.search(ROLES["move"] + r"|\bengine|\bjetpack|\bthrust", q, re.I) for k in [[z for z in self._keys(q)]] if len(k) == 1 and "Arrow" in k[0]]
            if lone and not self.fire: self.fire = lone[0][0]; self.dirs = {w: k for w, k in self.dirs.items() if k != self.fire}      # "the up arrow fires"
            mine = [k for q in pieces if not (role == "jump" and re.search(r"\bhyperspace|\brandom\b", q, re.I)) and not re.search(r"\bundo|\bback\b|\b(?:fires?|powers?) up\b", q, re.I) and re.search(ROLES[role], q, re.I) and not re.search(r"\bauto", q, re.I) for k in self._keys(q) if k in extra]
            if mine and (not getattr(self, role) or "Space" in mine): setattr(self, role, "Space" if "Space" in mine else mine[0])

    @property
    def axis(self):
        d = set(self.dirs); return "x" if d == {"left", "right"} else "y" if d == {"up", "down"} else "xy"

Brief("Collect gems and shoot foes.", "Click Start. Arrow keys or WASD move, Space jumps, X fires, move the mouse to aim, P pauses, R restarts.")      # the first brief takes ten times as long as the rest: do that while loading, not during a game
