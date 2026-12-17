#!/usr/bin/env bash
# docs-pr.sh — Generate the docs changes for a released Docker image (data YAML
# file and README Release Highlights row) and open a PR via the GitHub CLI.
#
# Called by the step4-docs-pr job in _reusable.release-image.yml, once per
# released platform. The EC2 and SageMaker jobs share one branch and one PR.
# Main logic lives at the bottom (guarded by BASH_SOURCE check so tests
# can source the helper functions without triggering execution).
#
# Usage:
#   bash scripts/ci/autocurrency/docs-pr.sh <release-spec-yaml> [metadata-file]
#
# Arguments:
#   release-spec-yaml — Path to the release specification YAML file
#   metadata-file     — Path to the release metadata file (optional, for release notification)
#
# Required environment variables (set by the workflow):
#   GH_TOKEN                 — GitHub App token for push/PR operations
#   SLACK_WEBHOOK_URL        — Slack webhook URL (optional)
#   SLACK_RELEASE_WEBHOOK_URL — Slack release notification webhook URL (optional)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Script lives at scripts/ci/autocurrency/ — three levels below the repo root.
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
source "${SCRIPT_DIR}/utils.sh"

###############################################################################
# Helpers (pure functions — sourced by test harness)
###############################################################################

get_display_name() {
  local framework="$1"
  case "$framework" in
    vllm)   echo "vLLM" ;;
    sglang) echo "SGLang" ;;
    *)      echo "$framework" ;;
  esac
}

parse_major_minor() {
  local version="$1"
  echo "$version" | grep -oE '^[0-9]+\.[0-9]+'
}

# Generate 4 Docker image tags for a given platform.
# Usage: generate_tags <version> <device> <python> <cuda> <os> <platform>
# Outputs one tag per line.
generate_tags() {
  local version="$1" device="$2" python="$3" cuda="$4" os_ver="$5" platform="$6"
  local mm
  mm=$(parse_major_minor "$version")

  if [ "$platform" = "ec2" ]; then
    echo "${version}-${device}-${python}-${cuda}-${os_ver}-ec2"
    echo "${mm}-${device}-${python}-${cuda}-${os_ver}-ec2-v1"
    echo "${version}-${device}-${python}-ec2"
    echo "${mm}-${device}-${python}-ec2"
  elif [ "$platform" = "sagemaker" ]; then
    echo "${version}-${device}-${python}-${cuda}-${os_ver}-sagemaker"
    echo "${mm}-${device}-${python}-${cuda}-${os_ver}-sagemaker-v1"
    echo "${version}-${device}-${python}"
    echo "${mm}-${device}-${python}"
  fi
}

# Generate the git branch name for a docs-update PR. The EC2 and SageMaker
# release jobs share it, so one PR carries every docs change for a version.
# Usage: generate_branch_name <framework> <version>
generate_branch_name() {
  local framework="$1" version="$2"
  echo "docs/auto-update-${framework}-${version}"
}

# Generate the PR title.
# Usage: generate_pr_title <framework> <version>
generate_pr_title() {
  local framework="$1" version="$2"
  local display
  display=$(get_display_name "$framework")
  echo "[Docs Update] ${display} ${version}"
}

# Label for the README Release Highlights row, e.g. "vLLM 0.35.0 (Ubuntu)".
# Usage: generate_release_label <framework> <version> <os_version>
generate_release_label() {
  local framework="$1" version="$2" os_ver="$3"
  local os_label
  case "$os_ver" in
    ubuntu*)  os_label="Ubuntu" ;;
    amzn2023) os_label="AL2023" ;;
    *)        os_label="$os_ver" ;;
  esac
  echo "$(get_display_name "$framework") ${version} (${os_label})"
}

###############################################################################
# Main logic — only runs when executed directly (not when sourced for testing)
###############################################################################

if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  return 0
fi

RELEASE_SPEC="${1:?Usage: docs-pr.sh <release-spec-yaml> [metadata-file]}"
METADATA_FILE="${2:-}"

# -----------------------------------------------------------------
# Parse release spec
# -----------------------------------------------------------------
echo "Parsing release spec: ${RELEASE_SPEC}"
FRAMEWORK=$(yq '.framework' "$RELEASE_SPEC")
VERSION=$(yq '.version' "$RELEASE_SPEC")
PYTHON=$(yq '.python_version' "$RELEASE_SPEC")
CUDA=$(yq '.cuda_version' "$RELEASE_SPEC")
OS=$(yq '.os_version' "$RELEASE_SPEC")
PLATFORM=$(yq '.customer_type' "$RELEASE_SPEC")
DEVICE=$(yq '.device_type' "$RELEASE_SPEC")
PUBLIC_REGISTRY=$(yq '.public_registry' "$RELEASE_SPEC")

TRACKER="${REPO_ROOT}/${TRACKER_FILE:-".github/config/autocurrency-tracker.yml"}"

# -----------------------------------------------------------------
# Early exit: skip frameworks not in tracker config
# -----------------------------------------------------------------
if [[ "$(yq eval ".frameworks.${FRAMEWORK}" "$TRACKER")" == "null" ]]; then
  echo "${FRAMEWORK}: Not defined in tracker config. Skipping docs PR."
  exit 0
fi

# -----------------------------------------------------------------
# Early exit: check if docs data file already exists on main
# -----------------------------------------------------------------
# A patch release of a version whose docs already merged lands here too.
branch_name=$(generate_branch_name "$FRAMEWORK" "$VERSION")
OUTPUT_FILE="${REPO_ROOT}/docs/src/data/${FRAMEWORK}/${VERSION}-${DEVICE}-${PLATFORM}.yml"
README_FILE="${REPO_ROOT}/README.md"
if [ -f "$OUTPUT_FILE" ]; then
  echo "${FRAMEWORK}: Docs file '${OUTPUT_FILE}' already exists. Skipping."
  exit 0
fi

# -----------------------------------------------------------------
# Build IMAGE_URI and upstream release URL
# -----------------------------------------------------------------
GALLERY_REPO="$FRAMEWORK"
if [ -n "${METADATA_FILE}" ] && [ -f "${METADATA_FILE}" ]; then
  REGISTRY=$(jq -r '.target_ecr_public_registry' "$METADATA_FILE")
  REPO=$(jq -r '.target_ecr_repository' "$METADATA_FILE")
  TAG=$(jq -r '.tag_with_dlc_version' "$METADATA_FILE")
  IMAGE_URI="${REGISTRY}/${REPO}:${TAG}"
  GALLERY_REPO="$REPO"
else
  IMAGE_URI="public.ecr.aws/deep-learning-containers/${FRAMEWORK}:${VERSION}-${DEVICE}-${PYTHON}-${CUDA}-${OS}-${PLATFORM}"
  echo "::warning::Metadata file not available. Using constructed IMAGE_URI: ${IMAGE_URI}"
fi
echo "Image URI: ${IMAGE_URI}"

GITHUB_REPO=$(yq eval ".frameworks.${FRAMEWORK}.github_repo" "$TRACKER")
TAG_PREFIX=$(yq eval ".frameworks.${FRAMEWORK}.tag_prefix // \"\"" "$TRACKER")
UPSTREAM_RELEASE_URL="https://github.com/${GITHUB_REPO}/releases/tag/${TAG_PREFIX}${VERSION}"

display_name=$(get_display_name "$FRAMEWORK")
release_label=$(generate_release_label "$FRAMEWORK" "$VERSION" "$OS")
RELEASE_DATE=$(date -u +%Y/%m/%d)

tags=$(generate_tags "$VERSION" "$DEVICE" "$PYTHON" "$CUDA" "$OS" "$PLATFORM")
tag1=$(echo "$tags" | sed -n '1p')
tag2=$(echo "$tags" | sed -n '2p')
tag3=$(echo "$tags" | sed -n '3p')
tag4=$(echo "$tags" | sed -n '4p')

# Writes this platform's data file and the README row into the working tree.
# Idempotent, so it can be re-applied on top of the other platform's commit.
write_docs_changes() {
  mkdir -p "$(dirname "$OUTPUT_FILE")"
  cat > "$OUTPUT_FILE" <<EOF
framework: ${display_name}
version: "${VERSION}"
accelerator: ${DEVICE}
python: ${PYTHON}
cuda: ${CUDA}
os: ${OS}
platform: ${PLATFORM}
public_registry: ${PUBLIC_REGISTRY}

tags:
  - "${tag1}"
  - "${tag2}"
  - "${tag3}"
  - "${tag4}"
EOF

  python3 "${SCRIPT_DIR}/readme_highlights.py" \
    --readme "$README_FILE" \
    --date "$RELEASE_DATE" \
    --release "$release_label" \
    --repository "$GALLERY_REPO" \
    --public-registry "$PUBLIC_REGISTRY" \
    --python "$PYTHON" \
    --cuda "$CUDA"
}

# -----------------------------------------------------------------
# Step 1: Commit docs changes to the shared branch
# -----------------------------------------------------------------
echo ""
echo "============================================================"
echo "Step 1: Commit docs changes to ${branch_name}"
echo "============================================================"

pr_title=$(generate_pr_title "$FRAMEWORK" "$VERSION")

git config user.name "asimov-bot[bot]"
git config user.email "asimov-bot[bot]@users.noreply.github.com"

# The EC2 and SageMaker jobs run at the same time and push to one branch, so a
# rejected push means the other job got there first: rebuild on its tip and retry.
pushed=false
for attempt in 1 2 3 4 5; do
  if git fetch --quiet origin "+refs/heads/${branch_name}:refs/remotes/origin/${branch_name}" 2>/dev/null; then
    git checkout --quiet -B "$branch_name" "origin/${branch_name}"
  else
    git checkout --quiet -B "$branch_name" origin/main
  fi

  write_docs_changes
  git add "$OUTPUT_FILE" "$README_FILE"
  if git diff --cached --quiet; then
    echo "${branch_name} already has the ${PLATFORM^^} docs changes."
    break
  fi

  git commit --quiet -m "${pr_title} ${PLATFORM^^}"
  if git push --quiet origin "HEAD:refs/heads/${branch_name}"; then
    pushed=true
    echo "✅ Pushed ${PLATFORM^^} docs changes to ${branch_name}"
    cat "$OUTPUT_FILE"
    break
  fi
  echo "Push to ${branch_name} rejected (attempt ${attempt}). Retrying on the updated branch."
  sleep $((attempt * 5))
done

if [ "$pushed" != true ] && ! git diff --cached --quiet; then
  echo "::error::Could not push docs changes to ${branch_name}"
  exit 1
fi

# -----------------------------------------------------------------
# Step 2: Open the PR, or reuse the one the other platform's job opened
# -----------------------------------------------------------------
echo ""
echo "============================================================"
echo "Step 2: Open or reuse PR"
echo "============================================================"

pr_body=$(cat <<PRBODY
## Docs Update: ${display_name} ${VERSION}

**Framework**: ${display_name}
**Version**: ${VERSION}
**Upstream Release**: [${GITHUB_REPO} ${TAG_PREFIX}${VERSION}](${UPSTREAM_RELEASE_URL})

### Changes
- Data file per released platform under \`docs/src/data/${FRAMEWORK}/\`, one commit each
- README Release Highlights row for ${release_label}; rows older than a month are removed

### What to Review
- Verify the generated image tags match the released images
- Add notable upstream changes (new models, breaking changes) to the Highlights cell from the upstream release notes

### Auto-generated by
- [_reusable.release-image.yml](https://github.com/aws/deep-learning-containers/blob/main/.github/workflows/_reusable.release-image.yml) — step4-docs-pr
PRBODY
)

find_open_pr() {
  gh pr list --head "$branch_name" --state open --json url --jq '.[0].url // empty'
}

created_pr=false
PR_URL=$(find_open_pr)
if [ -z "$PR_URL" ] && [ "$pushed" = true ]; then
  echo "Creating PR..."
  if PR_URL=$(gh pr create --title "$pr_title" --body "$pr_body" --head "$branch_name" --base main); then
    created_pr=true
  else
    # The other job may have opened it between our lookup and create.
    PR_URL=$(find_open_pr)
    [ -n "$PR_URL" ] || { echo "::error::Could not create or find a PR for ${branch_name}"; exit 1; }
  fi
fi

if [ -n "$PR_URL" ]; then
  echo "✅ PR URL: ${PR_URL}"
else
  echo "::warning::No open PR for ${branch_name}; nothing was pushed."
fi

# -----------------------------------------------------------------
# Step 3: Send Slack notification
# -----------------------------------------------------------------
echo ""
echo "============================================================"
echo "Step 3: Send Slack notification"
echo "============================================================"

if [ "$created_pr" = true ]; then
  send_slack_notification \
    "${SLACK_WEBHOOK_URL:-}" \
    "docs_update" \
    "${FRAMEWORK}" \
    "${VERSION}" \
    "${PR_URL}" || true
else
  echo "PR was opened by the other platform's job, which sent the notification. Skipping."
fi

# -----------------------------------------------------------------
# Step 4: Send release notification
# -----------------------------------------------------------------
echo ""
echo "============================================================"
echo "Step 4: Send release notification"
echo "============================================================"

send_release_notification \
  "${SLACK_RELEASE_WEBHOOK_URL:-}" \
  "${FRAMEWORK}" \
  "${VERSION}" \
  "${PLATFORM}" \
  "${IMAGE_URI}" || true
