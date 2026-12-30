"""Exercise the optional AWQ binding without importing a tensor library."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jittor_ms_swift import awq_jittor_cpu as backend


@pytest.fixture
def modules(monkeypatch):
    def module(name, cls=ModuleType):
        parent, _, key = name.rpartition(".")
        if parent and parent not in created:
            module(parent)
        created[name] = obj = cls(name)
        monkeypatch.setitem(sys.modules, name, obj)
        if parent:
            setattr(created[parent], key, obj)
        return obj

    created = {}
    jt = module("jittor")
    jt.Var = type("Var", (), {})
    jt.flags = SimpleNamespace(use_cuda=False, use_acl=False)
    torch = module("torch", type("TorchNamespace", (ModuleType,), {}))
    torch.Tensor = type("Tensor", (jt.Var,), {})
    torch.device = type("device", (), {})
    torch.bfloat16 = object()

    class Quantizer:
        def __init__(self, version="gemm"):
            self.quantization_config = SimpleNamespace(version=version)

        def validate_environment(self, device_map, **kw):
            self.quantization_config.version = "ipex"
            if "fail" in kw:
                raise kw["fail"]
            return kw

    class GemmModule(ModuleType):
        fail = False

        def __setattr__(self, name, value):
            if self.fail is True and name == "WQLinear_GEMM":
                raise RuntimeError("replacement denied")
            super().__setattr__(name, value)
            if self.fail == "after" and name == "WQLinear_GEMM":
                self.fail = False
                raise RuntimeError("replacement denied after assignment")

    class Buffer:
        def to(self, dtype):
            self.dtype = dtype
            return self

    class Gemm:
        def __init__(self, *args):
            self.scales = Buffer()
            self.bias = Buffer()
            self.qweight, self.qzeros = packed

    packed = (object(), object())
    gemm = module("awq.modules.linear.gemm", GemmModule)
    gemm.WQLinear_GEMM = Gemm
    packing = module("awq.utils.packing_utils")
    packing.dequantize_gemm = object()
    peft = module("peft.tuners.lora.awq")
    hf = module("transformers.integrations.awq")
    quantizer = module("transformers.quantizers.quantizer_awq")
    quantizer.AwqQuantizer = Quantizer
    module("transformers.utils.quantization_config").AWQLinearVersion = SimpleNamespace(GEMM="gemm")
    for obj in (gemm, packing, peft, hf, quantizer):
        obj.torch = torch

    yield SimpleNamespace(quantizer=Quantizer, gemm=gemm, original=Gemm,
                          validate=Quantizer.validate_environment, flags=jt.flags,
                          packed=packed, torch=torch, peft=peft)
    gemm.fail = False
    if hasattr(backend, "uninstall_awq_jittor_cpu"):
        backend.uninstall_awq_jittor_cpu()


def test_validation_restores_gemm_after_failure_and_allows_retry(modules):
    assert backend.install_awq_jittor_cpu()["installed"]
    obj = modules.quantizer()
    error = ValueError("original validator")
    with pytest.raises(ValueError) as exc:
        obj.validate_environment({"": "cpu"}, fail=error)
    assert exc.value is error
    assert obj.quantization_config.version == "gemm"
    assert obj.validate_environment("cpu", flag=4) == {"flag": 4}
    assert obj.quantization_config.version == "gemm"
    other = modules.quantizer("gemv")
    other.validate_environment("cpu")
    assert other.quantization_config.version == "ipex"


@pytest.mark.parametrize("mapping", [None, {}, "npu", {"": "cpu", "layer": "cuda"}])
def test_only_explicit_cpu_mappings_are_accepted(modules, mapping):
    backend.install_awq_jittor_cpu()
    obj = modules.quantizer()
    with pytest.raises(RuntimeError, match="device_map"):
        obj.validate_environment(mapping)
    assert obj.quantization_config.version == "gemm"


def test_installation_is_reversible_and_keeps_packed_buffers(modules):
    for _ in range(2):
        backend.install_awq_jittor_cpu()
        installed = modules.gemm.WQLinear_GEMM
        backend.install_awq_jittor_cpu()
        assert installed is modules.gemm.WQLinear_GEMM
        layer = installed(4, 128, 128, 128, True, "cpu")
        assert (layer.qweight, layer.qzeros) == modules.packed
        assert layer.scales.dtype is layer.bias.dtype is modules.torch.bfloat16
        assert backend.uninstall_awq_jittor_cpu()
        assert modules.quantizer.validate_environment is modules.validate
        assert modules.gemm.WQLinear_GEMM is modules.original
        assert not backend.uninstall_awq_jittor_cpu()


@pytest.mark.parametrize("failure", [True, "after"])
def test_failure_of_second_replacement_rolls_back_both(modules, failure):
    modules.gemm.fail = failure
    with pytest.raises(RuntimeError, match="replacement denied"):
        backend.install_awq_jittor_cpu()
    assert modules.quantizer.validate_environment is modules.validate
    assert modules.gemm.WQLinear_GEMM is modules.original


def test_foreign_replacement_is_never_overwritten(modules):
    backend.install_awq_jittor_cpu()
    foreign = modules.gemm.WQLinear_GEMM = object()
    with pytest.raises(RuntimeError, match="ownership"):
        backend.install_awq_jittor_cpu()
    with pytest.raises(RuntimeError, match="ownership"):
        backend.uninstall_awq_jittor_cpu()
    assert modules.gemm.WQLinear_GEMM is foreign
    assert modules.quantizer.validate_environment is modules.validate


def test_repeated_install_rechecks_backend_and_participants(modules):
    backend.install_awq_jittor_cpu()
    modules.flags.use_acl = True
    assert not backend.install_awq_jittor_cpu()["installed"]
    modules.flags.use_acl = False
    modules.peft.torch = None
    with pytest.raises(RuntimeError, match="PEFT"):
        backend.install_awq_jittor_cpu()
