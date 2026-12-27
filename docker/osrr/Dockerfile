# GATO (ICRA 2026) with prebuilt solver modules and a headless demo.
#
# The Dockerfile in the repository root is a prerequisites image: it holds the CUDA
# toolkit and builds nothing. This file starts from the same base, runs the
# repository's own tools/install.sh and tools/build.sh, and keeps only the results.
#
#   docker build -f docker/osrr/Dockerfile -t osrr/a2r-lab__gato:demo .
#   docker run --rm --gpus all osrr/a2r-lab__gato:demo                 # demo, prints RESULT
#   docker run --rm --gpus all osrr/a2r-lab__gato:demo fig3 --help     # one experiment
#
# Build arguments:
#   CUDA_ARCH    GPU architecture without the dot (86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx)
#   JOBS         parallel nvcc jobs; each needs 1-4 GB of memory
#   MODULES      solver modules of the current code (robot:horizons)
#   PAPER_KNOTS_INDY7, PAPER_KNOTS_IIWA14   horizons of the paper-branch modules
ARG CUDA_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
        libeigen3-dev liburdfdom-dev \
        python3 python3-dev python3-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*
ARG CUDA_ARCH=86
ARG JOBS=3
ENV PIP_NO_CACHE_DIR=1 PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=60

# --- current code -----------------------------------------------------------
WORKDIR /workspace
# docker/ is copied last, so that a change in the demo scripts does not rebuild the modules.
COPY *.py *.toml *.txt *.in *.md *.json LICENSE CITATION.cff ./
COPY gato gato
COPY python python
COPY tools tools
COPY test test
COPY examples examples
# The committed grid.cuh headers are used as they are (--no-regen).
RUN ./tools/install.sh --no-regen
COPY docker/osrr/requirements.txt /tmp/requirements.txt
RUN .venv/bin/pip install -r /tmp/requirements.txt
ARG MODULES="indy7:8,16,32,64,128;iiwa14:16,64"
RUN ARCH=${CUDA_ARCH} JOBS=${JOBS} MODULES="${MODULES}" ./tools/build.sh && rm -rf build

COPY docs docs

# --- paper branch (ICRA-26, API "bsqp") -------------------------------------
ARG PAPER_COMMIT=34a68e779
ARG PAPER_KNOTS_INDY7="64"
ARG PAPER_KNOTS_IIWA14="16;64"
RUN mkdir -p /paper && curl -fsSL --retry 10 --retry-all-errors \
        https://codeload.github.com/A2R-Lab/GATO/tar.gz/${PAPER_COMMIT} -o /tmp/paper.tgz \
    && tar xzf /tmp/paper.tgz -C /paper --strip-components=1 && rm /tmp/paper.tgz \
    # interface.py imports torch and never uses it
    && sed -i '/^import torch$/d' /paper/python/bsqp/interface.py
RUN cd /paper && for spec in "indy7=${PAPER_KNOTS_INDY7}" "iiwa14=${PAPER_KNOTS_IIWA14}"; do \
        /workspace/.venv/bin/cmake -S . -B build -DPython3_EXECUTABLE=/workspace/.venv/bin/python \
            -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} -DPLANT="${spec%%=*}" -DKNOTS="${spec#*=}" \
        && /workspace/.venv/bin/cmake --build build --parallel ${JOBS} || exit 1; \
    done && rm -rf build

# --- CPU baseline of Fig. 3 (OSQP with QDLDL, multi-threaded) ----------------
# build_cpu_baseline.sh fetches its submodule through git; there is no .git here, so
# the pinned commit is cloned first and that one line is skipped.
ARG SQPCPU_COMMIT=c8f8bc55434fa4a1ffbf033a3a58b952ec22158c
RUN rm -rf examples/benchmarks/baselines/sqpcpu \
    && git clone -q -b fig3-fair-sigma https://github.com/A2R-Lab/sqpcpu.git examples/benchmarks/baselines/sqpcpu \
    && git -C examples/benchmarks/baselines/sqpcpu checkout -q ${SQPCPU_COMMIT} \
    && python3 -m venv .venv-cpu-baseline \
    && .venv-cpu-baseline/bin/pip install -r examples/benchmarks/baselines/requirements.txt cmake==3.31.6 \
    && sed '/submodule update --init/d' examples/benchmarks/baselines/build_cpu_baseline.sh \
        > examples/benchmarks/baselines/build_cpu_nogit.sh \
    && PATH=/workspace/.venv-cpu-baseline/bin:$PATH JOBS=2 bash examples/benchmarks/baselines/build_cpu_nogit.sh \
    && rm -rf examples/benchmarks/baselines/sqpcpu/deps/*_src examples/benchmarks/baselines/sqpcpu/.git \
    && mkdir -p /cudart && cp -a /usr/local/cuda/lib64/libcudart.so* /cudart/

# --- runtime image: no CUDA toolkit -------------------------------------------
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 libpython3.12t64 libgomp1 git \
        liburdfdom-model4.0 liburdfdom-sensor4.0 liburdfdom-world4.0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home gato && mkdir /out && chown gato:gato /out
COPY --from=build /cudart/ /usr/local/lib/
COPY --from=build --chown=gato:gato /workspace /workspace
COPY --from=build --chown=gato:gato /paper /paper
COPY --chown=gato:gato docker/osrr/ /workspace/docker/osrr/
RUN ldconfig
ENV PATH=/workspace/.venv/bin:$PATH PYTHONUNBUFFERED=1 MPLBACKEND=Agg OUT_DIR=/out
WORKDIR /workspace
USER gato
ENTRYPOINT ["/workspace/docker/osrr/entrypoint.sh"]
CMD ["demo"]
