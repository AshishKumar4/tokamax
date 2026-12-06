# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tokamax's JAX trace-context state that no config option holds, importable alone.

JAX keys its trace and compile caches on every trace-context state registered
(a user context, a config state included in the trace context): a library that
registers one as a traced function first imports it changes the key of every
program traced before, which then traces again. A caller registers all of
Tokamax's first by importing this module with `tokamax._src.config`, neither of
which imports the rest of Tokamax: the overlay context its ops read, and the
Pallas states the JAX modules its ops import register (`pallas_grid_context`
and `pallas_dynamic_shapes_export` in jax._src.pallas.core,
`pallas_fuser_disable_nested_fuse` in jax._src.pallas.fuser.fusible).
"""

from typing import Any, Final

import jax
from jax._src.pallas import core as _pallas_core  # pylint: disable=unused-import
from jax._src.pallas.fuser import fusible as _pallas_fusible  # pylint: disable=unused-import

AUTOTUNING_CACHE_OVERLAY_JAX_CONFIG: Final[Any] = jax.make_user_context(())
