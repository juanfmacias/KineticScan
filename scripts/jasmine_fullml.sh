#!/bin/bash
# Jasmine 26.1.3 with every 6mA likelihood kept (Plan_Benchmark_Manuscript §10e): the default
# --6mA-min-probability 0.94 drops lower-likelihood sites, and the analyses need the full likelihoods, never calls.
# Drop-in for the jasmine binary in jasmine_roundtrip.sbatch: `jasmine_fullml.sh --version` passes through.
J=/home/juanfmacias/software/miniconda3/envs/jasmine/bin/jasmine
if [ "${1:-}" = "--version" ]; then exec "$J" --version; fi
exec "$J" --6mA-min-probability 0 "$@"
