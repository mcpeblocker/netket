# Copyright 2024 The NetKet Authors - All rights reserved.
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
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the fast Sherman-Morrison determinant update (issue #2079)."""

import netket as nk
import numpy as np
import jax
import jax.numpy as jnp

import pytest


def _random_occupation(key, n_orbitals, n_fermions):
    modes = jax.random.permutation(key, n_orbitals)[:n_fermions]
    return jnp.zeros((n_orbitals,), dtype=jnp.int8).at[modes].set(1)


def _hop(key, n):
    """Move one particle from an occupied to an empty mode."""
    kp, kq = jax.random.split(key)
    p = jax.random.categorical(kp, jnp.where(n > 0, 0.0, -jnp.inf))
    q = jax.random.categorical(kq, jnp.where(n == 0, 0.0, -jnp.inf))
    return n.at[p].set(0).at[q].set(1)


@pytest.mark.parametrize("n_orbitals, n_fermions", [(8, 4), (12, 5)])
def test_slater_fast_log_ratio_matches_full(n_orbitals, n_fermions):
    """log_ratio (Sherman-Morrison) must match the full-recompute log-ratio
    (real part, which is the machine_pow=2 acceptance-relevant quantity)."""
    key = jax.random.PRNGKey(0)
    hi = nk.hilbert.SpinOrbitalFermions(n_orbitals, n_fermions=n_fermions)
    ma = nk.models.Slater2nd(hi, generalized=True, param_dtype=complex)

    n0 = _random_occupation(key, n_orbitals, n_fermions)
    pars = ma.init(key, n0)
    _, cache = ma.apply(pars, n0, method=ma.init_cache, mutable=["cache"])
    variables = {**pars, **cache}

    n = n0
    key_loop = jax.random.PRNGKey(1)
    for _ in range(50):
        key_loop, kk = jax.random.split(key_loop)
        n_prime = _hop(kk, n)

        full = ma.apply(pars, n_prime) - ma.apply(pars, n)
        fast, mutated = ma.apply(
            variables, n, n_prime, method=ma.log_ratio, mutable=["cache"]
        )
        np.testing.assert_allclose(
            jnp.real(fast), jnp.real(full), atol=1e-6, rtol=1e-6
        )
        # accept the move and continue from the updated cache
        variables = {**variables, **mutated}
        n = n_prime


@pytest.mark.parametrize("n_orbitals, n_fermions", [(8, 4), (12, 5)])
def test_slater_fast_inverse_stays_correct(n_orbitals, n_fermions):
    """The incrementally-updated cached inverse must track the true inverse of
    the occupied-orbital submatrix over many accepted hops (no drift blowup)."""
    key = jax.random.PRNGKey(2)
    hi = nk.hilbert.SpinOrbitalFermions(n_orbitals, n_fermions=n_fermions)
    ma = nk.models.Slater2nd(hi, generalized=True, param_dtype=complex)

    n0 = _random_occupation(key, n_orbitals, n_fermions)
    pars = ma.init(key, n0)
    _, cache = ma.apply(pars, n0, method=ma.init_cache, mutable=["cache"])
    variables = {**pars, **cache}
    M = np.asarray(pars["params"]["M"])

    n = n0
    key_loop = jax.random.PRNGKey(3)
    for _ in range(100):
        key_loop, kk = jax.random.split(key_loop)
        n_prime = _hop(kk, n)
        _, mutated = ma.apply(
            variables, n, n_prime, method=ma.log_ratio, mutable=["cache"]
        )
        variables = {**variables, **mutated}
        n = n_prime

        occ = np.asarray(variables["cache"]["occupied_modes"])
        inv_true = np.linalg.inv(M[occ, :])
        inv_cache = np.asarray(variables["cache"]["inv_matrix"])
        np.testing.assert_allclose(inv_cache, inv_true, atol=1e-6)


def test_slater_fast_requires_generalized():
    """The non-generalized (block-diagonal) ansatz is not supported yet."""
    hi = nk.hilbert.SpinOrbitalFermions(4, s=0.5, n_fermions_per_spin=(2, 2))
    ma = nk.models.Slater2nd(hi, generalized=False, param_dtype=complex)
    n0 = hi.random_state(jax.random.PRNGKey(0), 1)[0].astype(jnp.int8)
    pars = ma.init(jax.random.PRNGKey(0), n0)
    with pytest.raises(NotImplementedError):
        ma.apply(pars, n0, method=ma.init_cache, mutable=["cache"])
