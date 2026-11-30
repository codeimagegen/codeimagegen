"""Import stub for DPG-Bench scoring (bench/dpg_score.py): fairseq 0.12.2 does not import on Python 3.12. Put this
directory on PYTHONPATH; Python imports sitecustomize.py at startup.
Generic stub for `fairseq` AND modelscope's own OFA subsystem (any
submodule at any depth of either). modelscope's VQA/multi_modal preprocessor
code eagerly imports from OFA in multiple unrelated, scattered lines across
preprocessors/multi_modal.py (collate_fn, OFA_TASK_KEY_MAPPING, more may
exist -- discovered two so far, no guarantee that's the last), and OFA's own
tokenizer code separately imports from fairseq AND from a transformers
submodule path (BasicTokenizer) that no longer exists in the installed
transformers version. We only ever load the mplug checkpoint and never
touch OFA/ASR/speech/fairseq, so rather than chase each individual import
site (already proven not to converge), this stubs out BOTH `fairseq.*` and
`modelscope.preprocessors.ofa*` / `modelscope.models.multi_modal.ofa*`
wholesale: any attribute access on the stub returns another stub that
raises loudly only if actually CALLED, which never happens since we never
exercise OFA/ASR/speech."""
import sys
import types
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec

STUBBED_PREFIXES = (
    "fairseq",
    "modelscope.preprocessors.ofa",
    "modelscope.models.multi_modal.ofa",
    # modelscope 1.39 on py3.12 also needs the module that registers OfaForAllTasks stubbed (its registry
    # decorator received a stub instead of a task string); the VQA pipeline only does isinstance(model, OfaForAllTasks)
    "modelscope.models.multi_modal.ofa_for_all_tasks",
)


def _is_dunder(name):
    return name.startswith("__") and name.endswith("__")


class _DummyMeta(type):
    # Stub attributes are classes (not instances) so isinstance(x, Stub) works and is False
    def __call__(cls, *args, **kwargs):
        raise RuntimeError(
            "fairseq/OFA is stubbed out in this venv (see sitecustomize.py) -- "
            "this codepath is OFA/ASR/speech-related and should never be "
            "exercised for mplug-only VQA scoring")

    def __getattr__(cls, name):
        if _is_dunder(name):
            raise AttributeError(name)
        return _DummyCallable()


def _DummyCallable(name="Stub"):
    return _DummyMeta(name, (), {})


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if _is_dunder(name):
            raise AttributeError(name)
        return _DummyCallable()


class _StubLoader(Loader):
    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


class _StubFinder(MetaPathFinder):
    def find_spec(self, name, path, target=None):
        for prefix in STUBBED_PREFIXES:
            if name == prefix or name.startswith(prefix + "."):
                spec = ModuleSpec(name, _StubLoader())
                spec.submodule_search_locations = []  # marks it as a package, allows deeper submodule imports
                return spec
        return None


sys.meta_path.insert(0, _StubFinder())

# modelscope's bundled MPlug/BertModel code accesses self.all_tied_weights_keys,
# an internal transformers attribute that existed in old transformers versions
# (populated by PreTrainedModel.tie_weights()) but was removed in the version
# installed in this venv. Harmless no-op shim -- an empty tied-weights list is
# exactly what a fresh/never-tied model would have anyway.
import transformers
if not hasattr(transformers.PreTrainedModel, "all_tied_weights_keys"):
    transformers.PreTrainedModel.all_tied_weights_keys = property(lambda self: [])

