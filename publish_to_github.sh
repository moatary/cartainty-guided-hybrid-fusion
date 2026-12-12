#!/usr/bin/env bash
# One-command publication of this folder to GitHub, including a GitHub Pages site.
#
#   bash publish_to_github.sh <github-user> <repo-name> [public|private]
#
# Authentication (either one):
#   * GitHub CLI:   gh auth login            (recommended; the script then needs nothing else)
#   * Token:        export GITHUB_TOKEN=ghp_...   (classic token with "repo" scope, or fine-grained with
#                   Administration + Contents + Pages read/write)
# Dry run (no network, only local git commit):   DRY_RUN=1 bash publish_to_github.sh me my-repo
#
# What it does: fills the GitHub URL into the paper, commits everything, creates the repository,
# pushes, switches GitHub Pages to "GitHub Actions" and prints the repository and website URLs.
set -euo pipefail
USER_NAME="${1:?usage: bash publish_to_github.sh <github-user> <repo-name> [public|private]}"
REPO="${2:?repo name missing}"
VIS="${3:-public}"
cd "$(dirname "$0")"
URL="https://github.com/$USER_NAME/$REPO"
SITE="https://$USER_NAME.github.io/$REPO/"

command -v git >/dev/null || { echo "git is required"; exit 1; }

# 1. put the real repository URL into the paper (replaces the TODO placeholder)
if grep -q 'GitHub URL: \\texttt{TODO}' paper/main.tex 2>/dev/null; then
  sed -i "" "s#\[GitHub URL: \\\\texttt{TODO}\]#\\\\url{$URL}#" paper/main.tex
  echo "paper/main.tex: GitHub URL set to $URL"
fi
sed -i "" "s#^title:.*#&\nrepository-code: \"$URL\"#" CITATION.cff 2>/dev/null || true

# 2. local git repository
[ -d .git ] || git init -q -b main
git add -A
git -c user.name="${GIT_AUTHOR_NAME:-$(git config user.name || echo author)}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-$(git config user.email || echo author@example.com)}" \
    commit -q -m "Certainty-guided hybrid fusion: code, analysis, paper and GitHub Pages site" || echo "nothing new to commit"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "DRY RUN: local commit created, nothing was sent to GitHub."; git log --oneline | head -3; exit 0
fi

# 3. create the remote repository, push, enable Pages
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh repo view "$USER_NAME/$REPO" >/dev/null 2>&1 || gh repo create "$USER_NAME/$REPO" --"$VIS" --description "Certainty-guided hybrid fusion for multimodal emotion and sentiment recognition"
  git config --global http.postBuffer 524288000
  git remote remove origin 2>/dev/null || true
  git remote add origin "$URL.git"
  git push -u origin main
  gh api -X POST "repos/$USER_NAME/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 \
    || gh api -X PUT "repos/$USER_NAME/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 || true
elif [ -n "${GITHUB_TOKEN:-}" ]; then
  API="https://api.github.com"; AUTH=(-H "Authorization: Bearer $GITHUB_TOKEN" -H "Accept: application/vnd.github+json")
  PRIV=false; [ "$VIS" = "private" ] && PRIV=true
  code=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "$API/repos/$USER_NAME/$REPO")
  if [ "$code" != "200" ]; then
    curl -sf "${AUTH[@]}" -X POST "$API/user/repos" -d "{\"name\":\"$REPO\",\"private\":$PRIV,\"description\":\"Certainty-guided hybrid fusion for multimodal emotion and sentiment recognition\"}" >/dev/null
  fi
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://x-access-token:$GITHUB_TOKEN@github.com/$USER_NAME/$REPO.git"
  git push -u origin main
  git remote set-url origin "$URL.git"      # do not keep the token in .git/config
  curl -s "${AUTH[@]}" -X POST "$API/repos/$USER_NAME/$REPO/pages" -d '{"build_type":"workflow"}' >/dev/null || true
else
  echo "No authentication found. Run 'gh auth login' or export GITHUB_TOKEN, then run this script again."; exit 1
fi

echo
echo "Repository : $URL"
echo "Website    : $SITE   (first deployment takes 1-2 minutes: see the 'Actions' tab)"
echo "Paper PDF  : ${SITE}main.pdf"
