# Copyright 2024 The NetKet Authors. - All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""
Benchmark for the fast (Sherman-Morrison) determinant-update sampler,
issue #2079.

Compares, for a generalized Slater determinant of increasing size N:

  * baseline: MetropolisFermionHop  (full O(N^3) determinant per move)
  * fast:     MetropolisFermionHopFast (cached O(N^2) rank-1 update per move)

and reports the sampling throughput speedup. Run with::

    python Benchmarks/fast_slater_det.py
"""

import time

import jax
import numpy as np

import netket as nk


def build(N, n_chains=64, seed=0):
    """Spinless fermions, half filling: Nf = N particles on 2N modes."""
    n_orbitals = 2 * N
    hi = nk.hilbert.SpinOrbitalFermions(n_orbitals, n_fermions=N)
    g = nk.graph.Chain(n_orbitals, pbc=True)

    ma = nk.models.Slater2nd(hi, generalized=True, param_dtype=complex)

    sa_base = nk.sampler.MetropolisFermionHop(
        hi, graph=g, n_chains=n_chains, sweep_size=n_orbitals
    )
    sa_fast = nk.sampler.MetropolisFermionHopFast(
        hi, graph=g, n_chains=n_chains, sweep_size=n_orbitals
    )

    params = ma.init(jax.random.PRNGKey(seed), hi.random_state(jax.random.PRNGKey(1), 1))
    return ma, params, sa_base, sa_fast


def timed_sample(sampler, ma, params, n_sweeps=50, n_repeat=5):
    state = sampler.reset(ma, params)
    # warmup / compile
    _, state = sampler.sample(ma, params, state=state, chain_length=2)
    jax.block_until_ready(state.σ)
    best = np.inf
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        samples, state = sampler.sample(
            ma, params, state=state, chain_length=n_sweeps
        )
        jax.block_until_ready(samples)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    print("Fast Slater determinant sampler benchmark (issue #2079)\n")
    print(f"{'N':>5} | {'baseline':>12} {'fast':>12} {'speedup':>9}")
    print("-" * 45)
    for N in [16, 32, 64, 128, 256]:
        ma, params, sa_base, sa_fast = build(N)
        tb = timed_sample(sa_base, ma, params)
        tf = timed_sample(sa_fast, ma, params)
        print(f"{N:>5} | {tb*1e3:>9.2f}ms {tf*1e3:>9.2f}ms {tb/tf:>8.2f}x")


if __name__ == "__main__":
    main()
