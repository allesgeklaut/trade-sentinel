#!/usr/bin/env bash
# Bump the OpenCode runtime pin to the newest released v2.x.
#
# Rewrites the version + checksum in runtime/Dockerfile and the version tag
# repeated in runtime/compose.example.yml, runtime/plugin/index.ts and
# docs/opencode-runtime.md, then leaves the diff uncommitted (repo policy).
#
# Verification is a SEPARATE explicit step: the e2e suite asserts the locally
# installed binary matches the pin, so
#   opencode upgrade && TS_OPENCODE_E2E=1 uv run pytest tests/test_opencode_runtime_e2e.py -q
# must be green before committing. GitHub's /releases/latest reports the 1.x
# line — this script lists releases and picks the newest v2.* tag instead.
set -euo pipefail
cd "$(dirname "$0")/.."

NEW_TAG=$(curl -fsSL "https://api.github.com/repos/anomalyco/opencode/releases?per_page=30" \
    | grep -o '"tag_name": "v2\.[0-9]*\.[0-9]*"' | head -1 | cut -d'"' -f4)
if [ -z "$NEW_TAG" ]; then
    echo "no v2.x release found via the releases API" >&2
    exit 1
fi
NEW_VERSION=${NEW_TAG#v}
OLD_VERSION=$(sed -n 's/^ARG OPENCODE_VERSION=//p' runtime/Dockerfile)

if [ "$NEW_VERSION" = "$OLD_VERSION" ]; then
    echo "already pinned to the newest release: $NEW_VERSION"
    exit 0
fi

TARBALL=$(mktemp /tmp/opencode-XXXXXX)
trap 'rm -f "$TARBALL"' EXIT
curl -fsSL "https://github.com/anomalyco/opencode/releases/download/${NEW_TAG}/opencode-linux-x64.tar.gz" -o "$TARBALL"
CHECKSUM=$(sha256sum "$TARBALL" | cut -d' ' -f1)

sed -i "s/^ARG OPENCODE_VERSION=.*/ARG OPENCODE_VERSION=${NEW_VERSION}/" runtime/Dockerfile runtime/e2e.Dockerfile
sed -i "s/\"\([0-9a-f]\{64\}\)  \/opencode.tar.gz\"/\"${CHECKSUM}  \/opencode.tar.gz\"/" runtime/Dockerfile runtime/e2e.Dockerfile
sed -i "s/trade-opencode:${OLD_VERSION}/trade-opencode:${NEW_VERSION}/g" runtime/compose.example.yml docs/opencode-runtime.md docker-compose.yml
sed -i "s/OpenCode V${OLD_VERSION} plugin/OpenCode V${NEW_VERSION} plugin/" runtime/plugin/index.ts

echo "pinned ${OLD_VERSION} -> ${NEW_VERSION} (sha256 ${CHECKSUM})"
git diff --stat
cat <<EOF

Next (before committing):
  opencode upgrade
  TS_OPENCODE_E2E=1 uv run pytest tests/test_opencode_runtime_e2e.py -q
  docker build -f runtime/Dockerfile --target download -t ts-pin-check . && docker rmi ts-pin-check
EOF
