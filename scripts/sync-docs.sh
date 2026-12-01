#!/bin/sh
# Copy the status docs from the current branch to main, commit and push.
set -e                                   # stop at the first error

DOCS="docs/STATUS.md docs/EXERCISE.md"
branch=$(git branch --show-current)
top=$(git rev-parse --show-toplevel)     # repo root, wherever you run it from
cd "$top"

# On main already: nothing to copy, just push
if [ "$branch" = "main" ]; then
    git push origin main
    exit 0
fi

# The docs must be committed on this branch first (checkout copies the committed version)
if ! git diff --quiet HEAD -- $DOCS; then
    echo "Uncommitted changes in $DOCS: commit them on '$branch' first." >&2
    exit 1
fi

# Temporary worktree on main
wt=$(mktemp -d)
git worktree add --quiet "$wt" main
trap 'git worktree remove --force "$wt"' EXIT    # always clean up, even on error

cd "$wt"
for f in $DOCS; do
    # copy each file only if it exists on the branch
    if git cat-file -e "$branch:$f" 2>/dev/null; then
        git checkout "$branch" -- "$f"
    fi
done

if git diff --cached --quiet; then
    echo "Docs already up to date on main."
else
    git commit --quiet -m "Sync docs from $branch"
    git push --quiet origin main
    echo "Docs synced from '$branch' to main and pushed."
fi
