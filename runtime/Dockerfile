FROM debian:bookworm-slim AS download
ARG OPENCODE_VERSION=2.3.0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
RUN curl -fsSL "https://github.com/anomalyco/opencode/releases/download/v${OPENCODE_VERSION}/opencode-linux-x64.tar.gz" -o /opencode.tar.gz \
    && echo "fc0f81522aceeabac47693d88389efa2bc517ce74c2c38fd6967819fcc6e4d3b  /opencode.tar.gz" | sha256sum -c - \
    && tar -xzf /opencode.tar.gz -C /usr/local/bin

FROM python:3.13-slim-bookworm
COPY --from=download /usr/local/bin/opencode /usr/local/bin/opencode
COPY runtime/ /runtime/
RUN useradd --uid 10001 --create-home sentinel \
    && mkdir /state /workspace && chown sentinel:sentinel /state /workspace
USER 10001:10001
WORKDIR /workspace
ENTRYPOINT ["python", "/runtime/launch.py"]
