# Real-binary e2e in a container: the same pinned OpenCode binary and the
# same slim-bookworm glibc base the runtime/app images use, plus dev deps.
# Code is bind-mounted at run time (tests/, runtime/, app/, static/,
# universes/), so iterating on Python never rebuilds this image. The suite
# is loopback-self-contained, so it runs with --network none:
#   docker build -f runtime/e2e.Dockerfile -t trade-sentinel-e2e .
#   docker run --rm --network none \
#     -v "$PWD/app:/app/app" -v "$PWD/tests:/app/tests" \
#     -v "$PWD/runtime:/app/runtime" -v "$PWD/static:/app/static" \
#     -v "$PWD/universes:/app/universes" trade-sentinel-e2e
# The download stage mirrors runtime/Dockerfile exactly; runtime/upgrade.sh
# rewrites the version + checksum in both files together.
FROM debian:bookworm-slim AS download
ARG OPENCODE_VERSION=2.4.2
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
RUN curl -fsSL "https://github.com/anomalyco/opencode/releases/download/v${OPENCODE_VERSION}/opencode-linux-x64.tar.gz" -o /opencode.tar.gz \
    && echo "452912288f934d1771bd5bd0d8611ba3a6adc3db3ac3333c37facf373770ba66  /opencode.tar.gz" | sha256sum -c - \
    && tar -xzf /opencode.tar.gz -C /usr/local/bin

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
COPY --from=download /usr/local/bin/opencode /usr/local/bin/opencode
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen
WORKDIR /app
ENV TS_OPENCODE_E2E=1 PYTHONDONTWRITEBYTECODE=1
CMD ["uv", "run", "pytest", "-q", "-s", "tests/test_opencode_runtime_e2e.py"]
