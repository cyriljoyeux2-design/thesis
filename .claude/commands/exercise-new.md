---
description: Design a new multi-step exercise for a goal, with my approval
argument-hint: "<what I need to do>"
allowed-tools: Read, Grep, Glob, Write(docs/EXERCISE.md), Write(docs/exercises/**), Edit(docs/EXERCISE.md)
---
My goal: $ARGUMENTS

## Step 1: context
Read `docs/STATUS.md`, `docs/EXERCISE.md` (if it exists) and the code files relevant
to the goal. Never read `~/work/thesis-data` or result files (.xml, .dat, .npy, .png,
fitted-parameter .json).

If `docs/EXERCISE.md` has unfinished goals, ask me first whether to:
(a) archive it as unfinished, (b) archive it as done, or (c) cancel.
Wait for my answer.

## Step 2: proposal
Design a guided exercise with 4–8 ordered goals (G1, G2, ...). Each goal must be:
- small enough for one work session or less;
- verifiable (by reading the code or by a unit test);
- in order, each building on the previous ones.
Include at least one goal about **understanding** (explain a physical or mathematical
point) and at least one **unit test with synthetic inputs** (never DFT data).
State the files to create/modify, the git branch it belongs to, and a reference
(paper or docs) for the theory. No solutions or code.

Show the full proposal in exactly the format below, then ask:
"Approve this exercise? Answer **yes**, or tell me what to change."
STOP and wait.

## Step 3: approval loop
- If I answer yes: archive the old exercise if needed (see below), then write the
  proposal to `docs/EXERCISE.md`. Show a one-line confirmation and remind me:
  `git add docs/ && git commit -m "New exercise: <title>"`.
- Otherwise: revise according to my suggestions, show the FULL revised proposal,
  and ask for approval again. Repeat until I say yes.

Archiving: move the old content to `docs/exercises/done/<YYYY-MM-DD>-<short-slug>.md`,
adding at the top "Status: done" or "Status: unfinished".

## Format of docs/EXERCISE.md
    # Current exercise
    *Last updated: <date>*

    ## Exercise: <title>
    **Context:** <one sentence: why, within the thesis>
    **Branch:** <branch>
    **Files:** <files>
    **Reference:** <reference>

    ## Goals
    - [ ] G1. ...

    ## Progress notes
    - (nothing yet)

    ## Open questions / stuck points
    - (none)

Never commit or push.
