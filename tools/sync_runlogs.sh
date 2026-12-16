#!/usr/bin/env bash
# Push ONLY runlogs/ to a separate branch (default: runlogs) so it can be read on GitHub.
# The code branch and working tree are never touched (a git worktree in .runlogs-worktree is used).
#
#   tools/sync_runlogs.sh             # push once
#   tools/sync_runlogs.sh --loop 10   # push every 10 minutes until killed
#
# Env: REMOTE (default origin), BRANCH (default runlogs), MAX_MB (skip files larger than this, default 5).
# Authentication comes from the server's own git setup (SSH key or a credential helper with a
# personal access token). Never put a password or token into this script or the repository.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
remote="${REMOTE:-origin}"
branch="${BRANCH:-runlogs}"
max_mb="${MAX_MB:-5}"
src="${RUNLOG_DIR:-$repo/runlogs}"
wt="$repo/.runlogs-worktree"

sync_once() {
    cd "$repo"
    if [[ ! -d "$wt/.git" && ! -f "$wt/.git" ]]; then
        git worktree prune
        if git fetch -q "$remote" "$branch" 2>/dev/null; then
            git worktree add -q -B "$branch" "$wt" "$remote/$branch"
        else
            git worktree add -q --detach "$wt"
            git -C "$wt" checkout -q --orphan "$branch"
            git -C "$wt" rm -rq --cached . 2>/dev/null || true
            find "$wt" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
        fi
    fi
    # copy small files only (sample images are already size-capped by the logger)
    (cd "$src" && find . -type f -size -"${max_mb}"M ! -name '*.tmp' -print0) |
        rsync -a --from0 --files-from=- "$src/" "$wt/"
    cd "$wt"
    git add -A
    if git diff --cached --quiet; then
        echo "[sync_runlogs] $(date '+%F %T') nothing new"
        return 0
    fi
    git -c user.name="${GIT_AUTHOR_NAME:-facehint-runlog}" -c user.email="${GIT_AUTHOR_EMAIL:-runlog@localhost}" \
        commit -qm "runlogs $(date '+%F %T') $(hostname)"
    for attempt in 1 2 3; do
        if git push -q "$remote" "HEAD:$branch"; then
            echo "[sync_runlogs] $(date '+%F %T') pushed to $remote/$branch"
            return 0
        fi
        git pull -q --rebase "$remote" "$branch" 2>/dev/null || true
        sleep $((attempt * 10))
    done
    echo "[sync_runlogs] push failed (check remote / credentials)" >&2
    return 1
}

if [[ "${1:-}" == "--loop" ]]; then
    minutes="${2:-10}"
    while true; do
        sync_once || true
        sleep "$((minutes * 60))"
    done
else
    sync_once
fi
