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
"""A library of accelerator kernels.

Its names import as they are first read (PEP 562), so importing a module of
Tokamax's (`tokamax._src.config`, `tokamax._src.contexts`) imports that module
alone, not the autotuner and every op.
"""

import importlib
from typing import TYPE_CHECKING

# pylint: disable=g-importing-member,useless-import-alias
from tokamax._src.version import TOKAMAX_GIT_REVISION as __git_revision__
from tokamax._src.version import TOKAMAX_VERSION as __version__
from tokamax._src.version import TOKAMAX_VERSION_INFO as __version_info__

if TYPE_CHECKING:
  from tokamax import autotuning as autotuning
  from tokamax import benchmarking as benchmarking
  from tokamax import config as config
  from tokamax._src.autotuning.api import autotune as autotune
  from tokamax._src.autotuning.api import AutotuningResult as AutotuningResult
  from tokamax._src.batching import BatchedShapeDtype as BatchedShapeDtype
  from tokamax._src.benchmarking import benchmark as benchmark
  from tokamax._src.benchmarking import BenchmarkData as BenchmarkData
  from tokamax._src.benchmarking import standardize_function as standardize_function
  from tokamax._src.hlo_utils import DISABLE_JAX_EXPORT_CHECKS as DISABLE_JAX_EXPORT_CHECKS
  from tokamax._src.ops.attention.api import dot_product_attention as dot_product_attention
  from tokamax._src.ops.attention.api import Implementation as DotProductAttentionImplementation
  from tokamax._src.ops.gated_linear_unit.api import gated_linear_unit as gated_linear_unit
  from tokamax._src.ops.linear_softmax_cross_entropy_loss.api import linear_softmax_cross_entropy_loss as linear_softmax_cross_entropy_loss
  from tokamax._src.ops.normalization.api import layer_norm as layer_norm
  from tokamax._src.ops.op import BoundArguments as BoundArguments
  from tokamax._src.ops.op import Op as Op
  from tokamax._src.ops.op import snake_case_name as snake_case_name
  from tokamax._src.ops.ragged_dot.api import ragged_dot as ragged_dot
  from tokamax._src.ops.ragged_dot.api import ragged_dot_general as ragged_dot_general
  from tokamax._src.ops.ragged_dot.base import generate_group_sizes as generate_ragged_dot_group_sizes
  from tokamax._src.ops.ragged_dot.base import GroupSizes as RaggedDotGroupSizes
  from tokamax._src.ops.triangle_multiplication.api import triangle_multiplication as triangle_multiplication
# pylint: enable=g-importing-member,useless-import-alias

_SUBMODULES = frozenset({"autotuning", "benchmarking", "config"})

_NAMES = {
    "autotune": ("tokamax._src.autotuning.api", "autotune"),
    "AutotuningResult": ("tokamax._src.autotuning.api", "AutotuningResult"),
    "BatchedShapeDtype": ("tokamax._src.batching", "BatchedShapeDtype"),
    "benchmark": ("tokamax._src.benchmarking", "benchmark"),
    "BenchmarkData": ("tokamax._src.benchmarking", "BenchmarkData"),
    "standardize_function": ("tokamax._src.benchmarking", "standardize_function"),
    "DISABLE_JAX_EXPORT_CHECKS": ("tokamax._src.hlo_utils", "DISABLE_JAX_EXPORT_CHECKS"),
    "dot_product_attention": ("tokamax._src.ops.attention.api", "dot_product_attention"),
    "DotProductAttentionImplementation": ("tokamax._src.ops.attention.api", "Implementation"),
    "gated_linear_unit": ("tokamax._src.ops.gated_linear_unit.api", "gated_linear_unit"),
    "linear_softmax_cross_entropy_loss": (
        "tokamax._src.ops.linear_softmax_cross_entropy_loss.api",
        "linear_softmax_cross_entropy_loss",
    ),
    "layer_norm": ("tokamax._src.ops.normalization.api", "layer_norm"),
    "BoundArguments": ("tokamax._src.ops.op", "BoundArguments"),
    "Op": ("tokamax._src.ops.op", "Op"),
    "snake_case_name": ("tokamax._src.ops.op", "snake_case_name"),
    "ragged_dot": ("tokamax._src.ops.ragged_dot.api", "ragged_dot"),
    "ragged_dot_general": ("tokamax._src.ops.ragged_dot.api", "ragged_dot_general"),
    "generate_ragged_dot_group_sizes": ("tokamax._src.ops.ragged_dot.base", "generate_group_sizes"),
    "RaggedDotGroupSizes": ("tokamax._src.ops.ragged_dot.base", "GroupSizes"),
    "triangle_multiplication": ("tokamax._src.ops.triangle_multiplication.api", "triangle_multiplication"),
}


def __getattr__(name: str):
  if name in _SUBMODULES:
    return importlib.import_module(f"tokamax.{name}")
  if name in _NAMES:
    module, attribute = _NAMES[name]
    value = getattr(importlib.import_module(module), attribute)
    globals()[name] = value
    return value
  raise AttributeError(f"module 'tokamax' has no attribute {name!r}")


def __dir__() -> list[str]:
  return sorted({*globals(), *_SUBMODULES, *_NAMES})
