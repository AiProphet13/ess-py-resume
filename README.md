# ess-py-resume (cold_resume)

**Pick an AI work session back up after it stopped at once - from the transcript on disk.**

A long session with an AI coding agent can end in the middle of work: a safety stop, a model switch, a crash, a closed window.
The model that stopped cannot write a handoff. `cold_resume` does not need one: it reads the transcript afterwards and writes a
short **pick-up packet** the next model (or you) can start from.

One file, Python 3.8+ standard library only, no network. It reads the transcript and the files it names; it writes only the packet.

```
python cold_resume.py <transcript> [--adapter auto|claude|openai|md] [--budget 8000] [--out packet.md] [--now ISO-TIME]
python cold_resume.py --self-test
```

## What the packet holds (in priority order)

| # | Section | Under a tight `--budget` |
|---|---------|--------------------------|
| 1 | **How it ended**: ended normally / CUT OFF IN THE MIDDLE OF WORK / STOPPED ON A SAFETY FLAG / WAITING FOR THE OWNER, and the last tool call with whether its result ever came back | always kept |
| 2 | **The latest ask**, word for word | always kept |
| 3 | **What the user insisted on or corrected**, word for word (strong words, shouting, short "don't / never / instead" lines) | always kept |
| 4 | **Every file written, checked on disk now**, with a 12-character sha256 | shortened last |
| 5 | **Where it stood**: the task list as it was, the last recap, background jobs that never reported back | kept |
| 6 | **What the model said last** | shortened first |
| 7 | **Every ask in order** | oldest asks dropped first |
| 8 | **How to pick up** | always kept |

The file check in section 4:

| Status | Meaning |
|--------|---------|
| `VERIFIED` | the file's bytes are exactly what the session last wrote in full (its sha256 is known from the write itself) |
| `VERIFIED (only the line endings differ)` | same text, saved with CRLF instead of LF (or the reverse), as some Windows tools do |
| `DRIFTED` | the file is not what was last written: something changed it later (a script, a tool, a person) |
| `CHANGED SINCE` / `SAME SINCE` | for files only edited in place (no full content to hash): changed or not after the session's last activity |
| `MISSING` | the session wrote it, it is not on disk now |
| `DANGLING WRITE` | the write call never got a result back: open the file and check it is whole |

Two things it deliberately does **not** do:
- It does not guess which earlier asks were "superseded". A wrong guess hides a live request; the packet keeps them all and tells the
  reader that a later ask overrides an earlier one.
- It does not tell the next model to rephrase around a safety stop. It says what stopped, and tells it to continue the work that did
  not trip the flag and to report plainly.

## Transcript formats (adapters)

Every adapter turns its format into one flat event list (`USER_MSG`, `ASSISTANT_MSG`, `TOOL_CALL`, `TOOL_RESULT`, `STOP`, `SYS_NOTICE`,
`TITLE`), and the packet is built from that list only.

- `claude` - Claude Code session files (`~/.claude/projects/<project>/<session>.jsonl`): tool calls and results, stop reasons, the
  task list, queued messages, background jobs and their "finished" notices (notices are never counted as the user's words).
- `openai` - OpenAI-style message lists (`{"messages": [...]}` or one message per line), with `tool_calls` and `finish_reason`
  (`content_filter` counts as a safety stop).
- `md` - plain Markdown or text with turns starting `User:` / `Assistant:` (or `## User` / `## Assistant`).

`--adapter auto` (the default) picks by looking at the file.

## Try it

```
python cold_resume.py --self-test
python cold_resume.py examples/planted_crash.jsonl --now 2026-12-26T12:00:00 --out my_packet.md
```

Run the second line from the repository folder: the example's file paths are relative to it. `my_packet.md` should then be byte for
byte the same as `examples/expected_packet.md` (a session cut off in the middle of a file write, with one VERIFIED, one DRIFTED,
one MISSING and one DANGLING WRITE file, a correction in capitals, and a background job that never finished).

`--self-test` builds 13 planted cases in a temporary folder (cut-off write, notices that must not become asks, all four disk states,
a CRLF-saved file that must not count as drifted, safety stop, a pending question that is not a stop, the budget on a 400-ask
session, the Markdown and OpenAI adapters, same input -> same packet), removes the folder, and exits 0 only if all pass.

## What this does NOT show or promise

- It is a reader. It cannot recover what the transcript does not hold, and it cannot tell why a model stopped beyond the stop reason
  written in the file.
- Token counts are estimates (about 4 characters per token).
- The `openai` and `md` adapters are tested on small planted files only; real exports from other tools may need a new adapter.
- Not reviewed by anyone outside the author's own tests.

## Where it comes from

Built by AiProphet13 as part of ESS (a local search shelf for AI agents working on one PC), where a start-up hook uses it to hand a
new session the packets of sessions that were cut off. MIT license.

## Changes

- 1.0.1 - a file saved with CRLF line endings no longer shows as DRIFTED; `--self-test` removes its temporary folder.
- 1.0.0 - first release.
