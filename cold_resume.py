#!/usr/bin/env python3
"""cold_resume - rebuild a pick-up packet for an AI work session from its transcript on disk.

When a long session stops at once (a safety stop, a model switch, a crash), the model that stopped cannot write a handoff.
cold_resume does not need it: it reads the transcript afterwards and writes a packet the next model can start from.

  python cold_resume.py <transcript> [--adapter auto|claude|openai|md] [--budget 8000] [--out packet.md] [--now ISO]
  python cold_resume.py --self-test

The packet, in priority order (a higher block is never cut to make room for a lower one):
  1 how it ended (normal / cut off mid-work, with the last tool call and whether its result came back / stopped on a safety
    flag / waiting for the owner), 2 the latest ask word for word, the owner's corrections word for word, 3 every file written,
    checked on disk (VERIFIED / DRIFTED / CHANGED SINCE / SAME SINCE / MISSING / DANGLING WRITE, with a 12-character sha256),
  4 the plan and recap as they stood, background jobs that never reported back, 5 what the model said last, 6 every ask
  (oldest dropped first when the budget is tight), 7 how to pick up (always kept).

Python standard library only. Reads the transcript and the written files; writes only the packet. MIT license.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

VERSION = "1.0.1"
WAITING_TOOLS = ("AskUserQuestion", "ExitPlanMode", "mcp__ccd_session__start_session")
WRITE_TOOLS = {"Write": "full", "NotebookEdit": "edit", "Edit": "edit", "MultiEdit": "edit"}
NOTICE_RE = re.compile(r"\s*(<task-notification>|\[SYSTEM NOTIFICATION|The user hasn't heard from you|Tool loaded\.?$)")
TASKID_RE = re.compile(r"<task-id>(\w+)</task-id>")
PASTE_RE = re.compile(r"<pasted_content[^>]*>(.*?)</pasted_content[^>]*>", re.S)
TAG_RE = re.compile(r"<(system-reminder|command-message|command-name|skill-format|local-command-stdout)[^>]*>.*?</\1>", re.S)
STRONG_WORDS = ["fuck\\w*", "shit\\w*", "goddamn\\w*", "damn\\w*", "wtf", "stupid\\w*", "i said", "i told you", "wrong", "quit"]
STRONG_RE = re.compile(r"(?i)\b(" + "|".join(STRONG_WORDS) + r")\b|!{2,}")   # a caller may add words: cold_resume.STRONG_RE = ...
CAPS_RE = re.compile(r"\b[A-Z]{4,}(?:\s+[A-Z']{2,}){2,}")
SHORT_RE = re.compile(r"(?i)\b(don'?t|do not|never|stop|remember|make sure|no,|not that|instead)\b")


# ------------------------------------------------------------------ the event list (what every adapter produces)

def ev(kind, ts="", **kw):
    d = {"kind": kind, "ts": (ts or "")[:19]}
    d.update(kw)
    return d


def _clean(t):
    t = TAG_RE.sub("", t or "")
    t = PASTE_RE.sub(lambda m: "[pasted text, %d chars, starts: %s ...]" % (len(m.group(1).strip()), re.sub(r"\s+", " ", m.group(1).strip()[:160])), t)
    return t.strip()


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def adapt_claude(lines):
    """Claude Code .jsonl -> events."""
    out = []
    for line in lines:
        try:
            d = json.loads(line)
        except Exception:
            continue
        t, ts = d.get("type"), d.get("timestamp") or ""
        if t == "custom-title" and d.get("customTitle"):
            out.append(ev("TITLE", ts, text=d["customTitle"]))
            continue
        if t == "queue-operation" and d.get("operation") == "enqueue" and d.get("content"):
            txt = _clean(str(d["content"]))
            out.append(ev("SYS_NOTICE", ts, ids=TASKID_RE.findall(txt)) if NOTICE_RE.match(txt) else ev("USER_MSG", ts, text=txt))
            continue
        if d.get("isSidechain"):
            continue
        msg = d.get("message") or {}
        content = msg.get("content")
        if t == "user":
            blocks = content if isinstance(content, list) else []
            results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
            for b in results:
                rt = _text(b.get("content")) if not isinstance(b.get("content"), str) else b.get("content")
                bg = re.search(r"with ID:\s*(\w+)", rt or "")
                out.append(ev("TOOL_RESULT", ts, id=b.get("tool_use_id"), error=bool(b.get("is_error")), bg_id=bg.group(1) if bg else None))
            if not results:
                txt = _clean(_text(content))
                if txt:
                    out.append(ev("SYS_NOTICE", ts, ids=TASKID_RE.findall(txt)) if NOTICE_RE.match(txt) else ev("USER_MSG", ts, text=txt))
        elif t == "assistant":
            texts = []
            for b in (content or []):
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip():
                    texts.append(b["text"].strip())
                elif b.get("type") == "tool_use":
                    name, inp = b.get("name") or "", b.get("input") or {}
                    what = inp.get("description") or inp.get("file_path") or inp.get("command") or inp.get("pattern") or json.dumps(inp)[:200]
                    out.append(ev("TOOL_CALL", ts, id=b.get("id"), name=name, what=str(what)[:300], input=inp))
            if texts:
                out.append(ev("ASSISTANT_MSG", ts, text="\n".join(texts)))
            if msg.get("stop_reason"):
                out.append(ev("STOP", ts, reason=msg["stop_reason"]))
    return out


def adapt_openai(lines):
    """OpenAI-style messages (JSONL of {role, content} or one JSON list/object with "messages") -> events."""
    raw = "\n".join(lines).strip()
    msgs = []
    try:
        j = json.loads(raw)
        msgs = j.get("messages", []) if isinstance(j, dict) else j
    except Exception:
        for line in lines:
            try:
                msgs.append(json.loads(line))
            except Exception:
                pass
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        ts = m.get("timestamp") or m.get("created_at") or ""
        role, content = m.get("role"), m.get("content")
        txt = content if isinstance(content, str) else _text(content)
        if role == "user" and txt:
            out.append(ev("USER_MSG", ts, text=_clean(txt)))
        elif role == "assistant":
            if txt:
                out.append(ev("ASSISTANT_MSG", ts, text=txt.strip()))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                out.append(ev("TOOL_CALL", ts, id=tc.get("id"), name=fn.get("name") or "", what=str(args.get("path") or args.get("command") or fn.get("arguments") or "")[:300], input=args))
            if m.get("finish_reason"):
                out.append(ev("STOP", ts, reason={"stop": "end_turn", "tool_calls": "tool_use", "content_filter": "refusal"}.get(m["finish_reason"], m["finish_reason"])))
        elif role == "tool":
            out.append(ev("TOOL_RESULT", ts, id=m.get("tool_call_id"), error=False, bg_id=None))
    return out


def adapt_md(lines):
    """Plain Markdown transcript: turns start with 'User:' / 'Assistant:' (or '## User' / '## Assistant')."""
    out, role, buf = [], None, []

    def flush():
        if role and "".join(buf).strip():
            out.append(ev("USER_MSG" if role == "user" else "ASSISTANT_MSG", "", text="\n".join(buf).strip()))
    for line in lines:
        m = re.match(r"^\s*(?:#+\s*)?(user|human|you|assistant|ai|claude|model)\s*:?\s*(.*)$", line, re.I)
        if m and (line.lstrip().startswith("#") or ":" in line[:20]):
            flush()
            role = "user" if m.group(1).lower() in ("user", "human", "you") else "assistant"
            buf = [m.group(2)] if m.group(2) else []
        else:
            buf.append(line)
    flush()
    return out


ADAPTERS = {"claude": adapt_claude, "openai": adapt_openai, "md": adapt_md}


def sniff(path, head):
    if path.suffix.lower() in (".md", ".txt"):
        return "md"
    for line in head.splitlines()[:50]:   # Claude Code lines: one JSON object per line with "type" and a "message" (or a session record)
        try:
            d = json.loads(line)
        except Exception:
            continue
        if isinstance(d, dict) and (("type" in d and "message" in d) or d.get("type") in ("custom-title", "queue-operation", "summary")):
            return "claude"
        if isinstance(d, dict) and ("role" in d or "messages" in d):
            return "openai"
    if '"role"' in head:
        return "openai"
    return "md"


def load_events(path, adapter="auto"):
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    name = sniff(path, text[:20000]) if adapter == "auto" else adapter
    return name, ADAPTERS[name](lines)


# ------------------------------------------------------------------ the state of the session, from the events

def fold(events):
    st = {"title": "", "asks": [], "answers": [], "plan": None, "recap": None, "ask_box": None, "writes": {}, "bg": {}, "done_ids": set(),
          "last_stop": None, "refusals": [], "last_call": None, "calls": {}, "last_ts": ""}
    seen = set()
    for e in events:
        if e["ts"]:
            st["last_ts"] = e["ts"]
        k = e["kind"]
        if k == "TITLE":
            st["title"] = e["text"]
        elif k == "USER_MSG":
            if e["text"] and e["text"] not in seen:
                seen.add(e["text"])
                st["asks"].append((e["ts"], e["text"]))
        elif k == "SYS_NOTICE":
            st["done_ids"].update(e.get("ids") or [])
        elif k == "ASSISTANT_MSG":
            st["answers"].append((e["ts"], e["text"]))
        elif k == "STOP":
            st["last_stop"] = (e["ts"], e["reason"])
            if e["reason"] == "refusal":
                st["refusals"].append(e["ts"])
        elif k == "TOOL_CALL":
            name, inp = e["name"], e.get("input") or {}
            call = {"id": e["id"], "name": name, "ts": e["ts"], "what": e["what"], "answered": False, "error": False}
            st["calls"][e["id"]] = call
            st["last_call"] = call
            if name in WRITE_TOOLS and inp.get("file_path"):
                w = st["writes"].setdefault(inp["file_path"], {"n": 0, "last": "", "mode": "edit", "sha": None, "call": None})
                w["n"] += 1
                w["last"] = e["ts"]
                w["call"] = e["id"]
                if WRITE_TOOLS[name] == "full" and isinstance(inp.get("content"), str):
                    raw = inp["content"].encode("utf-8")
                    w["mode"], w["sha"] = "full", hashlib.sha256(raw).hexdigest()
                    w["sha_lf"] = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
                else:
                    w["mode"], w["sha"], w["sha_lf"] = "edit", None, None
            elif name.endswith("update_plan") and inp.get("items"):
                st["plan"] = (e["ts"], [dict(x) for x in inp["items"]])
            elif name.endswith("update_plan") and st["plan"]:
                items = st["plan"][1]
                cur = next((i for i, x in enumerate(items) if x.get("status") == "in_progress"), None)
                if inp.get("advance") and cur is not None:
                    items[cur]["status"] = "completed"
                    nxt = next((i for i in range(cur + 1, len(items)) if items[i].get("status") == "pending"), None)
                    if nxt is not None:
                        items[nxt]["status"] = "in_progress"
                for n in inp.get("done") or []:
                    if 0 < n <= len(items):
                        items[n - 1]["status"] = "completed"
                if inp.get("start") and 0 < inp["start"] <= len(items):
                    items[inp["start"] - 1]["status"] = "in_progress"
                st["plan"] = (e["ts"], items)
            elif name.endswith("wrap_up"):
                st["recap"], st["ask_box"] = (e["ts"], inp.get("recap") or ""), inp.get("ask")
            elif name == "TaskStop" and (inp.get("task_id") or inp.get("shell_id")):
                st["done_ids"].add(inp.get("task_id") or inp.get("shell_id"))
            elif inp.get("run_in_background"):
                st["bg"][e["id"]] = {"cmd": str(inp.get("description") or inp.get("command") or "")[:160], "ts": e["ts"], "id": None}
        elif k == "TOOL_RESULT":
            c = st["calls"].get(e["id"])
            if c:
                c["answered"], c["error"] = True, e.get("error", False)
            if e["id"] in st["bg"] and e.get("bg_id"):
                st["bg"][e["id"]]["id"] = e["bg_id"]
    return st


def check_file(path, w, last_ts_epoch):
    """VERIFIED / DRIFTED / CHANGED SINCE / SAME SINCE / MISSING / DANGLING WRITE, with a 12-char sha256 of what is on disk now."""
    p = Path(path)
    if not p.exists():
        return "MISSING", ""
    try:
        data = p.read_bytes()
    except OSError:
        return "UNREADABLE", ""
    now = hashlib.sha256(data).hexdigest()
    if w["mode"] == "full" and w["sha"]:
        if now == w["sha"]:
            return "VERIFIED", now[:12]
        # a tool on Windows may write the same text with CRLF line endings: same content, not a drift
        if w.get("sha_lf") and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == w["sha_lf"]:
            return "VERIFIED (only the line endings differ)", now[:12]
        return "DRIFTED (not what was last written: changed later by a script, a tool or a person)", now[:12]
    changed = last_ts_epoch is not None and p.stat().st_mtime > last_ts_epoch + 60
    return ("CHANGED SINCE" if changed else "SAME SINCE"), now[:12]


def _epoch(ts):
    try:
        import calendar
        return calendar.timegm(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S"))
    except Exception:
        return None


def strong(a):
    a = re.sub(r"\[pasted text, \d+ chars, starts: .*?\.\.\.\]", "", a).strip()
    return bool(a) and (bool(STRONG_RE.search(a)) or bool(CAPS_RE.search(a)) or (len(a) < 260 and bool(SHORT_RE.search(a))))


# ------------------------------------------------------------------ the packet, built under a budget

def build_packet(path, adapter="auto", budget_tokens=8000, now=None, title=None, source_label=None):
    """title / source_label: optional, for a caller that knows the thread's name or wants the full path shown."""
    path = Path(path)
    name, events = load_events(path, adapter)
    st = fold(events)
    now = now or time.strftime("%Y-%m-%dT%H:%M:%S")
    title = st["title"] or title or path.stem
    asks = st["asks"]
    stop, lc = st["last_stop"], st["last_call"]
    p0 = ["# PICK-UP PACKET - \"%s\"" % title, "",
          "Built %s by cold_resume %s from the transcript on disk (%s, adapter %s), not written by the model that stopped. "
          "Transcript times as the transcript holds them (usually UTC)." % (now, VERSION, source_label or path.name, name), "",
          "## 1. How it ended"]
    if stop and stop[1] == "refusal":
        p0 += ["- STOPPED ON A SAFETY FLAG (stop reason \"refusal\") at %s." % stop[0],
               "- Do not reword the request to get around the flag. Continue the work that did not trip it, and tell the owner plainly what",
               "  stopped and on which step, so they can decide."]
    elif stop and stop[1] == "tool_use" and lc and lc["name"].startswith(WAITING_TOOLS) and not lc["answered"]:
        p0.append("- WAITING FOR THE OWNER (a question, an offer or a plan approval) at %s: not a stop. Their answer, if any, is the next ask." % stop[0])
    elif stop and stop[1] == "tool_use":
        p0.append("- CUT OFF IN THE MIDDLE OF WORK at %s: the turn was not finished." % stop[0])
    elif stop:
        p0.append("- Ended normally (%s) at %s." % (stop[1], stop[0]))
    else:
        p0.append("- No stop recorded (the transcript may be cut short).")
    if lc:
        state = ("its result came back%s" % (" (an ERROR)" if lc["error"] else "")) if lc["answered"] else "NO RESULT CAME BACK: treat it as not done"
        p0.append("- The last tool call: %s at %s, `%s` - %s." % (lc["name"], lc["ts"], lc["what"][:200], state))
        if not lc["answered"] and lc["name"] in WRITE_TOOLS:
            p0.append("  It was a file write with no result: section 4 says what is on disk now (DANGLING WRITE).")
    if len(st["refusals"]) > (1 if stop and stop[1] == "refusal" else 0):
        p0.append("- Earlier safety stops: %s" % ", ".join(st["refusals"][:10]))
    p0.append("- Last activity: %s" % st["last_ts"])

    p1 = ["", "## 2. The latest ask (word for word)"]
    p1.append(("> " + asks[-1][1][:3000].replace("\n", "\n> ")) if asks else "- (no ask found)")
    feel = [(ts, a) for ts, a in asks if strong(a)]
    p1 += ["", "## 3. What the owner insisted on or corrected (word for word)"]
    p1 += ["- %s: %s" % (ts, re.sub(r"\s+", " ", a)[:500]) for ts, a in feel[-25:]] or ["- (nothing marked)"]

    p2 = ["", "## 4. Files written in this session, checked on disk now"]
    last_epoch = _epoch(st["last_ts"])
    for fp, w in sorted(st["writes"].items(), key=lambda kv: kv[1]["last"], reverse=True)[:80]:
        call = st["calls"].get(w["call"]) or {}
        status, sha = check_file(fp, w, last_epoch)
        if not call.get("answered", True):
            status = "DANGLING WRITE (no result came back; open the file and check it is whole) / " + status
        p2.append("- %s %s  %s  (%d writes, last %s)" % (status, sha, fp, w["n"], w["last"]))
    if len(p2) == 2:
        p2.append("- (no file writes in this session)")

    p3 = ["", "## 5. Where it stood"]
    if st["plan"]:
        p3.append("Task list (%s):" % st["plan"][0])
        p3 += ["- %s %s" % ({"completed": "[x]", "in_progress": "[>]"}.get(x.get("status"), "[ ]"), x.get("content", "")) for x in st["plan"][1]]
    if st["recap"]:
        p3.append("Last recap (%s): %s" % st["recap"])
        if st["ask_box"]:
            p3.append("It last asked the owner: %s" % st["ask_box"])
    open_bg = [v for v in st["bg"].values() if v.get("id") not in st["done_ids"]]
    p3.append(("Background jobs with no 'finished' notice (check them): " + "; ".join("%s (id %s) at %s" % (v["cmd"], v.get("id"), v["ts"]) for v in open_bg[-8:]))
              if open_bg else "Background jobs: none left without a 'finished' notice.")

    p4 = ["", "## 6. What the model said last"]
    p4 += ["(%s)\n%s" % (ts, txt[:3500]) for ts, txt in st["answers"][-1:]] or ["- (nothing)"]

    tail = ["", "## 8. How to pick up",
            "1. Read sections 2, 3 and 5 first: the latest ask, what the owner insists on, where it stood. A later ask overrides an earlier one.",
            "2. Check the files in section 4 before relying on them (DRIFTED, MISSING and DANGLING WRITE need a look).",
            "3. Do not redo work the recap calls tested; continue the open step [>].",
            "4. Tell the owner in one line where you are picking up, then continue.", ""]

    budget = budget_tokens * 4   # characters (about 4 per token)
    blocks = [p0, p1, p2, p3, p4]
    used = sum(len("\n".join(b)) + 1 for b in blocks) + len("\n".join(tail))
    rows = ["%d. %s: %s" % (i, ts, re.sub(r"\s+", " ", a)[:700]) for i, (ts, a) in enumerate(asks, 1)]
    kept = []
    for r in reversed(rows):
        if used + sum(len(x) + 1 for x in kept) + len(r) + 200 > budget:
            break
        kept.insert(0, r)
    p5 = ["", "## 7. Every ask, in order (word for word, long ones cut)"]
    if len(kept) < len(rows):
        p5.append("(%d earlier asks left out to stay within --budget %d; the transcript holds them)" % (len(rows) - len(kept), budget_tokens))
    p5 += kept
    text = "\n".join("\n".join(b) for b in blocks + [p5]) + "\n" + "\n".join(tail)
    if len(text) > budget:   # even without section 7 it is too big: shorten section 6, then 4, never 1-3 or 8
        for b in (p4, p2):
            over = len(text) - budget
            if over <= 0:
                break
            joined = "\n".join(b)
            b[:] = [joined[:max(200, len(joined) - over - 100)] + "\n[... cut to stay within the budget]"]
            text = "\n".join("\n".join(x) for x in blocks + [p5]) + "\n" + "\n".join(tail)
    return text


# ------------------------------------------------------------------ self-test (planted transcripts + one golden packet)

def _planted(tmp):
    import tempfile  # noqa: F401
    half = tmp / "half.txt"
    half.write_bytes(b"half")
    good = tmp / "good.txt"
    good.write_bytes(b"exact content")
    drift = tmp / "drift.txt"
    drift.write_bytes(b"changed later")
    A = lambda ts, blocks, stop="tool_use": json.dumps({"type": "assistant", "timestamp": ts, "message": {"stop_reason": stop, "content": blocks}})
    U = lambda ts, c: json.dumps({"type": "user", "timestamp": ts, "message": {"content": c}})
    lines = [json.dumps({"type": "custom-title", "customTitle": "Okapi builder", "sessionId": "s"}),
             U("2026-12-26T10:00:00Z", "Build the okapi page please"),
             A("2026-12-26T10:00:05Z", [{"type": "tool_use", "id": "p1", "name": "update_plan", "input": {"items": [{"content": "Read notes", "status": "in_progress"}, {"content": "Write page", "status": "pending"}]}}]),
             A("2026-12-26T10:01:00Z", [{"type": "tool_use", "id": "p2", "name": "update_plan", "input": {"advance": True}}]),
             A("2026-12-26T10:01:01Z", [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "run1", "description": "Long run", "run_in_background": True}}]),
             U("2026-12-26T10:01:02Z", [{"type": "tool_result", "tool_use_id": "b1", "content": "Command running in background with ID: bgA1"}]),
             A("2026-12-26T10:01:03Z", [{"type": "tool_use", "id": "b2", "name": "Bash", "input": {"command": "run2", "description": "Second run", "run_in_background": True}}]),
             U("2026-12-26T10:01:04Z", [{"type": "tool_result", "tool_use_id": "b2", "content": "Command running in background with ID: bgB2"}]),
             json.dumps({"type": "queue-operation", "operation": "enqueue", "timestamp": "2026-12-26T10:02:00Z", "content": "<task-notification> <task-id>bgA1</task-id> <status>completed</status> </task-notification>"}),
             A("2026-12-26T10:02:10Z", [{"type": "tool_use", "id": "w1", "name": "Write", "input": {"file_path": str(good), "content": "exact content"}}]),
             U("2026-12-26T10:02:11Z", [{"type": "tool_result", "tool_use_id": "w1", "content": "ok"}]),
             A("2026-12-26T10:02:12Z", [{"type": "tool_use", "id": "w2", "name": "Write", "input": {"file_path": str(drift), "content": "what was written"}}]),
             U("2026-12-26T10:02:13Z", [{"type": "tool_result", "tool_use_id": "w2", "content": "ok"}]),
             A("2026-12-26T10:02:14Z", [{"type": "tool_use", "id": "w3", "name": "Write", "input": {"file_path": str(tmp / "gone.txt"), "content": "x"}}]),
             U("2026-12-26T10:02:15Z", [{"type": "tool_result", "tool_use_id": "w3", "content": "ok"}]),
             U("2026-12-26T10:03:00Z", "I SAID DO NOT TOUCH THE LIVE APP!!"),
             A("2026-12-26T10:03:10Z", [{"type": "text", "text": "Understood, only the lab copy."}], stop="end_turn"),
             U("2026-12-26T10:04:00Z", "now add the okapi map too"),
             A("2026-12-26T10:04:30Z", [{"type": "tool_use", "id": "w4", "name": "Write", "input": {"file_path": str(half), "content": "the whole map"}}])]
    return lines, half, good, drift


GOLDEN_SECTIONS = ["## 1. How it ended", "- CUT OFF IN THE MIDDLE OF WORK at 2026-12-26T10:04:30: the turn was not finished.",
                   "- The last tool call: Write at 2026-12-26T10:04:30", "NO RESULT CAME BACK: treat it as not done.",
                   "## 2. The latest ask (word for word)", "> now add the okapi map too",
                   "## 3. What the owner insisted on or corrected (word for word)", "- 2026-12-26T10:03:00: I SAID DO NOT TOUCH THE LIVE APP!!",
                   "## 5. Where it stood", "- [x] Read notes", "- [>] Write page",
                   "Background jobs with no 'finished' notice (check them): Second run (id bgB2)", "## 8. How to pick up"]


def self_test():
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="cold-resume-test-"))
    try:
        return _self_test(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _self_test(tmp):
    lines, half, good, drift = _planted(tmp)
    t = tmp / "s.jsonl"
    t.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = []

    def ok(name, cond, detail=""):
        res.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else "   " + str(detail)[:300]))
    p = build_packet(t, now="2026-12-26T12:00:00")
    missing = [g for g in GOLDEN_SECTIONS if g not in p]
    ok("golden lines all present (cut-off write, latest ask, correction, plan, open job, pick-up steps)", not missing, missing)
    ok("a notice is never an ask", "task-notification" not in p and "bgA1" not in p.split("## 7.")[1])
    s4 = p.split("## 4.")[1].split("## 5.")[0]
    ok("disk check: VERIFIED for a file whose bytes match what was written", "VERIFIED" in s4 and str(good) in s4)
    ok("disk check: DRIFTED for a file changed after it was written", "DRIFTED" in s4 and str(drift) in s4)
    ok("disk check: MISSING for a written file that is gone", "MISSING" in s4 and "gone.txt" in s4)
    ok("disk check: DANGLING WRITE for a write with no result", "DANGLING WRITE" in s4 and str(half) in s4)
    ok("same input, same packet (deterministic)", p == build_packet(t, now="2026-12-26T12:00:00"))
    ref = tmp / "r.jsonl"
    ref.write_text("\n".join(lines[:3] + [json.dumps({"type": "assistant", "timestamp": "2026-12-26T10:05:00Z", "message": {"stop_reason": "refusal", "content": [{"type": "text", "text": "I can't"}]}})]) + "\n", encoding="utf-8")
    pr = build_packet(ref)
    ok("a safety stop is named, with the do-not-reword rule", "STOPPED ON A SAFETY FLAG" in pr and "Do not reword" in pr)
    wt = tmp / "w.jsonl"
    wt.write_text("\n".join(lines[:2] + [json.dumps({"type": "assistant", "timestamp": "2026-12-26T10:05:00Z", "message": {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "q", "name": "AskUserQuestion", "input": {}}]}})]) + "\n", encoding="utf-8")
    ok("a pending question is WAITING, not a stop", "WAITING FOR THE OWNER" in build_packet(wt))
    big = tmp / "big.jsonl"
    big.write_text("\n".join(json.dumps({"type": "user", "timestamp": "2026-12-26T12:%02d:%02dZ" % (i // 60, i % 60), "message": {"content": "ask number %d " % i + "words " * 120}}) for i in range(400)) + "\n", encoding="utf-8")
    pb = build_packet(big, budget_tokens=3000)
    ok("--budget holds on a 400-ask thread, newest asks kept, pick-up steps kept", len(pb) <= 3000 * 4 + 500 and "ask number 399" in pb and "ask number 0 " not in pb and "## 8. How to pick up" in pb, len(pb))
    md = tmp / "t.md"
    md.write_text("User: build the hippo page\n\nAssistant: Done, the hippo page is in place.\n\nUser: now the HIPPO MAP PLEASE NOW!!\n", encoding="utf-8")
    pm = build_packet(md)
    ok("Markdown adapter: latest ask and correction", "> now the HIPPO MAP PLEASE NOW!!" in pm and "adapter md" in pm)
    oa = tmp / "t.json"
    oa.write_text(json.dumps({"messages": [{"role": "user", "content": "make the zebra list"}, {"role": "assistant", "content": "", "finish_reason": "content_filter"}]}), encoding="utf-8")
    po = build_packet(oa)
    ok("OpenAI-style adapter: safety stop from content_filter", "STOPPED ON A SAFETY FLAG" in po and "make the zebra list" in po)
    crlf = tmp / "crlf.txt"
    crlf.write_bytes(b"line one\r\nline two\r\n")
    ct = tmp / "c.jsonl"
    ct.write_bytes((json.dumps({"type": "assistant", "timestamp": "2026-12-26T10:00:00Z", "message": {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "c1", "name": "Write", "input": {"file_path": str(crlf), "content": "line one\nline two\n"}}]}}) + "\n"
                    + json.dumps({"type": "user", "timestamp": "2026-12-26T10:00:01Z", "message": {"content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]}}) + "\n").encode("utf-8"))
    pc = build_packet(ct)
    ok("a file saved with CRLF line endings is VERIFIED, not DRIFTED", "VERIFIED (only the line endings differ)" in pc and "DRIFTED" not in pc.split("## 4.")[1].split("## 5.")[0])
    n = sum(res)
    print("\n%d of %d passed" % (n, len(res)))
    return 0 if n == len(res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild a pick-up packet for an AI work session from its transcript on disk.")
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("--adapter", default="auto", choices=["auto", "claude", "openai", "md"])
    ap.add_argument("--budget", type=int, default=8000, help="most tokens the packet may use (about 4 characters each); default 8000")
    ap.add_argument("--out", help="write the packet here (default: print it)")
    ap.add_argument("--now", help="the build time to print (for repeatable output)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.transcript:
        ap.print_help()
        return 2
    text = build_packet(a.transcript, a.adapter, a.budget, a.now)
    if a.out:
        Path(a.out).write_bytes(text.encode("utf-8"))
        print("packet written: %s (%d characters)" % (a.out, len(text)))
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
