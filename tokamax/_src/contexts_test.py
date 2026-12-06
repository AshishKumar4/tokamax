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
import subprocess
import sys

from absl.testing import absltest


class ContextsTest(absltest.TestCase):

  def test_contexts_import_without_the_ops(self):
    # Its JAX user contexts made, in a fresh interpreter, without the autotuner
    # or any op loaded; and the op module reads the same overlay context.
    probe = (
        "import sys; import tokamax._src.config, tokamax._src.contexts as c;"
        " loaded = sorted(m for m in sys.modules if m.startswith('tokamax._src.ops')"
        " or m.startswith('tokamax._src.autotuning'));"
        " assert not loaded, loaded;"
        " from tokamax._src.ops import op;"
        " assert op.AUTOTUNING_CACHE_OVERLAY_JAX_CONFIG is"
        " c.AUTOTUNING_CACHE_OVERLAY_JAX_CONFIG"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)

  def test_the_contexts_are_every_trace_context_state_the_ops_register(self):
    # The full package's import registers no trace-context state the light
    # modules did not: a program traced before it keeps its cache key.
    probe = (
        "from jax._src import config as c; import tokamax._src.config,"
        " tokamax._src.contexts; before = list(c.trace_context_names());"
        " import tokamax; [getattr(tokamax, n) for n in dir(tokamax)];"
        " after = list(c.trace_context_names()); assert after == before,"
        " [n for n in after if n not in before]"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)

  def test_the_package_names_load_as_read(self):
    probe = (
        "import tokamax; assert tokamax.Op is __import__("
        "'tokamax._src.ops.op', fromlist=['Op']).Op;"
        " assert 'ragged_dot' in dir(tokamax); tokamax.config.cross_compile"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


if __name__ == "__main__":
  absltest.main()
