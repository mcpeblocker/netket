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

"""
Fast Metropolis sampler using cached low-rank determinant updates (issue #2079).

Instead of evaluating the full O(N^3) log-amplitude of every proposed
configuration (as :class:`~netket.sampler.MetropolisSampler` does), this
sampler asks the model for an O(N^2) *log-ratio* computed by a Sherman-Morrison
rank-1 update, and carries the model's ``cache`` variable collection (the
inverse of the occupied-orbital submatrix) as part of the sampler state.

The model must be an :class:`flax.linen.Module` exposing:

* ``init_cache(self, n)``  -- build the full inverse for a config and store it
  in the ``cache`` collection (called once per chain per reset, O(N^3));
* ``log_ratio(self, n, n_prime)`` -- return ``log(psi(n')/psi(n))`` and write
  the *proposed* updated cache, using only O(N^2) work.

See :class:`netket.models.Slater2nd` (``generalized=True``) for a reference
implementation of those two methods.
"""

from functools import partial

import jax
from jax import numpy as jnp
from flax import linen as nn

from netket.utils import struct
from netket.utils.types import PyTree
from netket.jax.sharding import shard_along_axis

from .metropolis import MetropolisSampler, MetropolisSamplerState


class MetropolisFastSamplerState(MetropolisSamplerState):
    """Metropolis state that additionally carries the model ``cache`` collection
    (e.g. the inverse Slater matrix), batched along the chain axis."""

    model_state: PyTree = struct.field(sharded=True)
    """The model's ``cache`` collection for every chain (leading axis = chains)."""

    def __init__(self, σ, rng, rule_state, model_state, log_prob=None):
        self.model_state = model_state
        super().__init__(σ=σ, rng=rng, rule_state=rule_state, log_prob=log_prob)


def _cache_of(parameters, model_state):
    """Merge shared params with a single chain's cache into an apply-ready dict."""
    return {**parameters, "cache": model_state}


class MetropolisFastSampler(MetropolisSampler):
    r"""
    A :class:`~netket.sampler.MetropolisSampler` that computes acceptance ratios
    with cached low-rank (Sherman-Morrison) determinant updates.

    Per Markov-chain step it performs O(N^2) work per proposal instead of the
    O(N^3) full determinant, which is the dominant cost for determinant-based
    (Slater / Hartree-Fock) neural quantum states at large N.

    The ansatz must expose ``init_cache`` and ``log_ratio`` methods (see the
    module docstring). Currently intended for single-determinant ansaetze under
    particle-conserving local moves (:func:`~netket.sampler.MetropolisFermionHop`).
    """

    def _require_module(self, machine):
        if not isinstance(machine, nn.Module):
            raise TypeError(
                "MetropolisFastSampler requires the ansatz to be an "
                "flax.linen.Module exposing `init_cache` and `log_ratio` "
                f"methods, but got {type(machine)}."
            )
        for meth in ("init_cache", "log_ratio"):
            if not hasattr(machine, meth):
                raise TypeError(
                    f"The ansatz {type(machine).__name__} does not implement "
                    f"`{meth}`, required by MetropolisFastSampler."
                )

    def _build_cache(self, machine, parameters, σ):
        """Build the batched cache (one inverse per chain) via O(N^3) inversion."""
        init_cache = type(machine).init_cache

        def one(s):
            _, mutated = machine.apply(
                parameters, s, method=init_cache, mutable=["cache"]
            )
            return mutated["cache"]

        return jax.vmap(one)(σ)

    @partial(jax.jit, static_argnums=1)
    def _init_state(self, machine, parameters, key):
        self._require_module(machine)
        state = super()._init_state(machine, parameters, key)
        model_state = self._build_cache(machine, parameters, state.σ)
        return MetropolisFastSamplerState(
            σ=state.σ,
            rng=state.rng,
            rule_state=state.rule_state,
            model_state=model_state,
            log_prob=state.log_prob,
        )

    @partial(jax.jit, static_argnums=1)
    def _reset(self, machine, parameters, state):
        self._require_module(machine)
        base = super()._reset(machine, parameters, state)
        # rebuild the cache from scratch for the (possibly reset) configurations
        model_state = self._build_cache(machine, parameters, base.σ)
        return MetropolisFastSamplerState(
            σ=base.σ,
            rng=base.rng,
            rule_state=base.rule_state,
            model_state=model_state,
            log_prob=base.log_prob,
        )

    def _sample_next(self, machine, parameters, state):
        self._require_module(machine)
        log_ratio_fn = type(machine).log_ratio

        def one_chain(model_state, σ, σp):
            """Single chain: O(N^2) log-ratio + proposed updated cache."""
            log_ratio, mutated = machine.apply(
                _cache_of(parameters, model_state),
                σ,
                σp,
                method=log_ratio_fn,
                mutable=["cache"],
            )
            return log_ratio, mutated["cache"]

        def loop_body(i, state):
            new_rng, key1, key2 = jax.random.split(state.rng, 3)

            σp, log_prob_correction = self.rule.transition(
                self, machine, parameters, state, key1, state.σ
            )

            # O(N^2) per chain, vmapped over the batch of chains
            log_ratio, proposed_cache = jax.vmap(one_chain)(
                state.model_state, state.σ, σp
            )
            # log-acceptance: machine_pow * Re(log psi' - log psi) (+correction)
            delta_log_prob = self.machine_pow * jnp.real(log_ratio)
            log_prob_new = state.log_prob + delta_log_prob
            delta = delta_log_prob
            if log_prob_correction is not None:
                delta = delta + log_prob_correction

            uniform = jax.random.uniform(key2, shape=(self.n_batches,))
            do_accept = uniform < jnp.exp(delta)

            # commit configuration, log-prob AND cache together (revert on reject)
            acc_col = do_accept.reshape(-1, 1)
            new_model_state = jax.tree_util.tree_map(
                lambda new, old: jnp.where(
                    do_accept.reshape((-1,) + (1,) * (new.ndim - 1)), new, old
                ),
                proposed_cache,
                state.model_state,
            )

            return state.replace(
                σ=jnp.where(acc_col, σp, state.σ),
                log_prob=jnp.where(do_accept, log_prob_new, state.log_prob),
                model_state=new_model_state,
                rng=new_rng,
                n_accepted_proc=state.n_accepted_proc + do_accept,
                n_steps_proc=state.n_steps_proc + self.n_batches,
            )

        new_state = jax.lax.fori_loop(0, self.sweep_size, loop_body, state)
        return new_state, (new_state.σ, new_state.log_prob)


def MetropolisFermionHopFast(hilbert, **kwargs) -> MetropolisFastSampler:
    r"""
    Fast fermion-hop Metropolis sampler with cached Sherman-Morrison determinant
    updates. Drop-in analogue of :func:`~netket.sampler.MetropolisFermionHop`
    for determinant ansaetze exposing ``init_cache`` / ``log_ratio``.
    """
    from .rules import FermionHopRule

    rule = FermionHopRule(hilbert, **_pop_rule_kwargs(kwargs))
    return MetropolisFastSampler(hilbert, rule, **kwargs)


def _pop_rule_kwargs(kwargs):
    rule_keys = ("clusters", "graph", "d_max", "spin_symmetric")
    return {k: kwargs.pop(k) for k in rule_keys if k in kwargs}
