# Docker Build

Builds the native Zig + CUDA (`sm_121`) TensorFold server patched for Amazon-FMR/Ergo-1.1T-EXL3-2.5bpw (TP=4, Q5 Hadamard KV cache with opt-in FP8 KV).

Normally built and distributed across `spark1`..`spark4` automatically by `./scripts/prepare.sh` or `./start.sh`.

Manual build from repository root:
```bash
docker build -f docker/Dockerfile \
  --build-arg TF_REPO=https://github.com/ashhart/TensorFold.git \
  --build-arg TF_REF=bf1a2eb229fca83bda61125122b22c4edd5a5033 \
  --build-arg ZIG_VERSION=0.17.0 \
  --build-arg ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8 \
  --build-arg SM=121 \
  -t tensorfold-ergo-spark:local .
```
