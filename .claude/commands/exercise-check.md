---
description: Check progress on the current exercise, then update the goals with my approval
argument-hint: "[extra files to check]"
allowed-tools: Read, Grep, Glob, Bash(python -m pytest:*), Edit(docs/EXERCISE.md)
---
## Step 1: check
1. Read `docs/EXERCISE.md` for the goals and files, then read those files
   (plus these if given: $ARGUMENTS). Never read `~/work/thesis-data` or result
   files (.xml, .dat, .npy, .png, fitted-parameter .json).
2. You may run ONLY the exercise's own unit tests:
   `python -m pytest <test file listed in EXERCISE.md> -q`
   Never run scripts that load DFT data or produce results (`fit.py`,
   `calc_bands.py`, anything importing `qe_xml`). If unsure, ask me first.
   Report only pass/fail and the failing assertion.
3. For each goal: ✅ met / 🟡 partly met / ⬜ not met, with a one-line justification
   pointing to the code (function or line). Check physics and math (formulas, signs,
   conventions), not only that the code runs. Give hints, not solutions.

## Step 2: proposal
Propose the updated `docs/EXERCISE.md`:
- goals: tick met ones; turn partly met ones into precise remaining tasks; add
  sub-goals for any bug or missing concept you found;
- progress notes: 2–5 short bullets on what I implemented and understood;
- open questions / stuck points.
If all goals are met, say the exercise is complete and suggest archiving it with
`/exercise-new` for the next goal.

STRICT RULE: no numerical results of calculations in the file (energies, band values,
TB parameters, RMS, k-points). Describe progress in words only.

Show the full proposed file, then ask:
"Update `docs/EXERCISE.md` with this? Answer **yes**, or tell me what to change."
STOP and wait.

## Step 3: approval loop
- If yes: write it, show the diff, and remind me:
  `git add docs/EXERCISE.md && git commit -m "Exercise progress"`.
- Otherwise: revise per my suggestions, show the FULL revised version, ask again.
  Repeat until I say yes.

Never edit any other file. Never commit or push.
