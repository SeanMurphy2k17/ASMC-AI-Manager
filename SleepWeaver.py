"""SleepWeaver: weaving a mind's memory while it sleeps, and the dream that comes of it (2026-11-09, Sean's ideas).

ASMC links memories (linkedMemories, both ways) in two places: when written, to similar memories in the
short-term window (the last ~50); and in longTermMemory._stitch, which runs at recall time on what a recall
brings up, against the whole store. So a memory is woven to its recent neighbours, and to older related ones
only if some recall happens to bring it up. While the mind sleeps (and only then), this runs ASMC's own
_stitch, unchanged, over:
  1. the long-term memories written since the last time it ran, then
  2. older memories that have no links at all,
in small batches under the memory's lock, so waking is never held up.

It only ADDS: links (both ways) and the factual tags _stitch fills in where they are missing. It never
deletes, merges or rewrites a memory's words. Place records (scm anchors) are left as they are.

The dream: the links made tonight, walked by chance. Its length grows with the sleep (one memory per ten
minutes, 3 to 12); at each step it follows a link (tonight's new ones first, an older one now and then) or
jumps to another of tonight's memories; from each memory it takes a random run of a few words. It comes out
as nonsense by construction and says so. It is given once, on waking, and kept in the store as a memory marked as a dream (since 2026-11-10;
not with a NO_DREAM_MEMORY file in the mind's memory folder).
Each dream's seed and the memories it drew on are kept in sleep_weave.json, so any dream can be rebuilt.

Each part is off unless switched on, by a file in the mind's memory folder (made or removed while the MCO
runs): SLEEP_WEAVE for the weaving (or MCO_SLEEP_WEAVE=1), DREAM for the dream (or MCO_DREAM=1).
"""
import json
import os
import random
import time

BATCH = 20
SCAN = 400
DREAM_JUMP = 0.15          # chance, at each step, of a jump to another of tonight's memories (a scene cut)
DREAM_OLD_LINK = 0.30      # chance, when following a link, of taking an older one rather than tonight's
DREAM_MIN, DREAM_MAX = 3, 12
DREAM_MINUTES_PER = 10
DREAM_HEAD = ("[DREAM, while you slept: fragments of your own memories, joined by chance along links woven "
              "tonight; it has no meaning by design]")


class SleepWeaver:
    def __init__(self, memory, folder, log=print, report_dir=None, report_name=None):
        """report_dir: where each sleep's list of woven pairs is written (a folder the mind can read);
        report_name: how the waking line names that folder to the mind (e.g. 'desk/sleep')."""
        self.api, self.folder, self.log = memory, folder, log
        self.report_dir, self.report_name = report_dir, report_name
        self.mm = memory._mm
        self.ltm = self.mm._ltm
        self.state_path = os.path.join(folder, "sleep_weave.json")
        self.state = {"woven_upto": -1, "backfill_next": 0, "nights": 0, "links_total": 0, "dreams": []}
        try:
            with open(self.state_path) as f:
                self.state.update(json.load(f))
        except (OSError, ValueError):
            pass
        self.session = None

    @staticmethod
    def switched_on(folder) -> bool:
        return os.environ.get("MCO_SLEEP_WEAVE", "") == "1" or os.path.exists(os.path.join(folder, "SLEEP_WEAVE"))

    @staticmethod
    def dreaming_on(folder) -> bool:
        return os.environ.get("MCO_DREAM", "") == "1" or os.path.exists(os.path.join(folder, "DREAM"))

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.state_path)

    # ── positions and ids: ASMC links by position; a dream needs to know which memory a link reaches ──

    def _id_at(self, pos, not_id=None):
        """The memory a link reaches. A link holds a position: usually the response position of that memory
        (what the index holds), sometimes its input position, so the nearest few are checked for either.
        Several memories can share a position (the same words give the same place); not_id skips the memory
        the link belongs to, so the answer is another memory at that position."""
        try:
            D, I = self.ltm._index.search(self.ltm._encode(pos), 8)
        except Exception:
            return None
        want = [round(float(x), 6) for x in pos]
        for d, i in zip(D[0], I[0]):
            i = int(i)
            if i < 0 or i == not_id:
                continue
            if float(d) < 1e-6:
                return i
            m = self.ltm.fetchById(i) or {}
            for k in ("inputPos", "responsePos"):
                v = m.get(k)
                if v and [round(float(x), 6) for x in v] == want:
                    return i
        return None

    # ── weaving ─────────────────────────────────────────────────────────────

    def _batch(self):
        """-> (ids, phase, next). New memories first ("new"), then old ones with no links ("old");
        "done" when there is nothing left. One call looks at no more than SCAN entries."""
        top = int(getattr(self.ltm, "_next_id", 0)) - 1
        start = int(self.state["woven_upto"]) + 1
        if start <= top:
            end = min(top, start + BATCH - 1)
            return list(range(start, end + 1)), "new", end + 1
        ids, i, scanned = [], int(self.state["backfill_next"]), 0
        while i <= top and len(ids) < BATCH and scanned < SCAN:
            m = self.ltm.fetchById(i)
            if m and not m.get("linkedMemories") and (m.get("metaDataTag") or {}).get("type") != "scm_anchor":
                ids.append(i)
            i += 1
            scanned += 1
        return ids, ("old" if (ids or i <= top) else "done"), i

    def step(self) -> bool:
        """One batch. -> True if there was work, False when everything is woven."""
        if self.session is None:
            self.session = {"links": 0, "memories": 0, "started": time.time(), "edges": []}
            self.state["nights"] = int(self.state["nights"]) + 1
        ids, phase, nxt = self._batch()
        if phase == "done":
            return False
        mems = [m for m in (self.ltm.fetchById(i) for i in ids) if m]
        mems = [m for m in mems if (m.get("metaDataTag") or {}).get("type") != "scm_anchor"]
        n = 0
        if mems:
            before = {m["metaDataTag"]["ltm_id"]: {tuple(p) for p in (m.get("linkedMemories") or [])}
                      for m in mems if "ltm_id" in (m.get("metaDataTag") or {})}
            with self.mm._lock:
                n = self.ltm._stitch(mems)
            if n:
                for mid, had in before.items():
                    now = self.ltm.fetchById(mid) or {}
                    for p in (now.get("linkedMemories") or []):
                        if tuple(p) not in had:
                            other = self._id_at(p, not_id=mid)
                            if other is not None and other != mid:
                                self.session["edges"].append((mid, other))
        self.session["links"] += n
        self.session["memories"] += len(mems)
        self.state["links_total"] = int(self.state["links_total"]) + n
        if phase == "new":
            self.state["woven_upto"] = nxt - 1
        else:
            self.state["backfill_next"] = nxt
        self._save()
        return True

    def _head(self, mid):
        """The memory's situation, whole, on one line (2026-11-13: nothing a mind reads is shortened)."""
        m = self.ltm.fetchById(mid) or {}
        return " ".join(str(m.get("inputText") or "").split())

    def _write_pairs(self, edges):
        """-> the file's name as the mind would say it, or ''. One line per pair: ids, then each memory's start."""
        if not (self.report_dir and edges):
            return ""
        try:
            os.makedirs(self.report_dir, exist_ok=True)
            name = time.strftime("woven-%Y-%m-%d-%H%M.txt")
            seen, lines = set(), []
            for a, b in edges:
                key = (min(a, b), max(a, b))
                if key in seen:
                    continue
                seen.add(key)
                lines.append(f"{key[0]} <-> {key[1]} | {self._head(key[0])} | {self._head(key[1])}")
            with open(os.path.join(self.report_dir, name), "w", encoding="utf-8") as f:
                f.write(f"Links woven while asleep, {time.strftime('%Y-%m-%d %H:%M')}: {len(lines)} pairs of memory ids "
                        f"(long-term memory ids), each with the start of both memories. Nothing was removed.\n\n")
                f.write("\n".join(lines) + "\n")
            return f"{self.report_name}/{name}" if self.report_name else os.path.join(self.report_dir, name)
        except OSError as e:
            self.log(f"[SleepWeaver] pairs not written: {e}")
            return ""

    def morning_line(self) -> str:
        """Said once on waking. '' if it did not run this sleep. (dream() reads this sleep's links first.)"""
        s, self.session = self.session, None
        if not s:
            return ""
        if not s["links"]:
            return f"While you slept, {s['memories']} of your memories were looked over for links; no new links were made; nothing was removed."
        where = self._write_pairs(s.get("edges") or [])
        return (f"While you slept, {s['links']} new links were woven between {s['memories']} of your memories "
                f"and others in your store; nothing was removed."
                + (f" The pairs are listed in {where}." if where else ""))

    # ── the dream ───────────────────────────────────────────────────────────

    def _text(self, mid):
        """The memory's own words first: its response (what was thought and done), then what it was about.
        Lines that are tool chatter (letters to walk to, status bars, maps) are left out of a dream."""
        m = self.ltm.fetchById(mid) or {}
        lines = []
        for k in ("responseText", "inputText"):
            for line in str(m.get(k) or "").splitlines():
                line = line.strip()
                letters = sum(c.isalpha() for c in line)
                if len(line) < 12 or letters < 0.6 * len(line) or any(t in line for t in ("nT<", "nav>", "HP ", "->", "|")):
                    continue
                lines.append(line)
            if len(" ".join(lines).split()) >= 12:
                break
        return " ".join(lines).split()

    def _fragment(self, mid, rng, seen):
        words = self._text(mid)
        if not words:
            return ""
        for _ in range(4):                       # a run that is mostly a repeat of an earlier one is skipped
            n = rng.randint(3, 10)
            start = 0 if len(words) <= n else rng.randint(0, len(words) - n)
            run = words[start:start + n]
            key = {w.lower().strip(".,;:!?\"'") for w in run}
            if not any(len(key & k) >= 0.6 * max(1, len(key)) for k in seen):
                seen.append(key)
                return " ".join(run)
        return ""

    def _old_neighbours(self, mid):
        m = self.ltm.fetchById(mid) or {}
        out = []
        for p in (m.get("linkedMemories") or []):      # every link (2026-11-13)
            o = self._id_at(p, not_id=mid)
            if o is not None:
                out.append(o)
        return out

    def dream(self, slept_minutes, seed=None) -> str:
        """The dream of this sleep, from the links woven in it; '' when none were. Call before morning_line."""
        s = self.session
        edges = list((s or {}).get("edges") or [])
        if not edges:
            return ""
        seed = int(time.time() * 1000) % (2 ** 31) if seed is None else int(seed)
        rng = random.Random(seed)
        new_adj = {}
        for a, b in edges:
            new_adj.setdefault(a, set()).add(b)
            new_adj.setdefault(b, set()).add(a)
        nodes = sorted(new_adj)
        weight = {k: len(v) for k, v in new_adj.items()}        # the more tonight's links meet at a memory, the likelier a start

        def pick(pool):
            pool = [p for p in pool if p not in used]
            if not pool:
                return None
            return rng.choices(pool, weights=[weight.get(p, 1) for p in pool], k=1)[0]

        length = max(DREAM_MIN, min(DREAM_MAX, round(float(slept_minutes) / DREAM_MINUTES_PER)))
        used, walk = set(), []
        cur = pick(nodes)
        while cur is not None and len(walk) < length:
            used.add(cur)
            walk.append(cur)
            if rng.random() < DREAM_JUMP:
                cur = pick(nodes)
                continue
            if rng.random() < DREAM_OLD_LINK:
                nxt = pick(self._old_neighbours(cur)) or pick(sorted(new_adj.get(cur, ())))
            else:
                nxt = pick(sorted(new_adj.get(cur, ()))) or pick(self._old_neighbours(cur))
            cur = nxt if nxt is not None else pick(nodes)
        parts, seen = [], []
        for mid in walk:                     # every fragment of the walk; the dream is shown whole (2026-11-13)
            frag = self._fragment(mid, rng, seen)
            if frag:
                parts.append(f"…{frag}…")
        if not parts:
            return ""
        self.state.setdefault("dreams", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed,
                                                    "minutes": round(float(slept_minutes)), "memories": walk})
        self.state["dreams"] = self.state["dreams"][-30:]
        self._save()
        head = (f"[DREAM, produced by the sleep weaver at {time.strftime('%H:%M')} from {len(walk)} of your memories "
                f"along {len(edges)} links woven tonight (seed {seed}): fragments joined by chance; it has no meaning "
                f"by design" + ("; it is not written into your memory]" if os.path.exists(os.path.join(self.folder, "NO_DREAM_MEMORY"))
                      else "; it is kept in your memory, marked as a dream]"))
        return head + "\n" + " ".join(parts)
