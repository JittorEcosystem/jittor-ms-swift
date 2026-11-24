"""Use a fixed cuBLASLt heuristic for CUDA BF16 linear in parity runs."""

from importlib import import_module

import jittor as jt


_lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
_linear = import_module("jittor.nn.functional.linear")
_original_linear_cuda = _linear._lt_linear_cuda
_WORKSPACE_BYTES = 1 << 20


def _replace_once(text, start, updated):
    if text.count(start) != 1:
        raise RuntimeError(f"Unexpected cuBLASLt source boundary: {start}")
    return text.replace(start, updated)


_header = _replace_once(
    _lt._HEADER,
    "out[i] = out[i] + bias[i % cout]",
    "out[i] = bias[i % cout]",
)
_header += """
static uint32_t jt_linear_pointer_alignment(const void* value) {
    uint32_t alignment = 256;
    auto address = reinterpret_cast<uintptr_t>(value);
    while (alignment > 1 && address % alignment != 0) alignment /= 2;
    return alignment;
}
"""


def _source(rows, columns_in, columns_out):
    source = _lt._source(rows, columns_in, columns_out, "bfloat16")
    source = source.replace(str(_lt._WORKSPACE), str(_WORKSPACE_BYTES))
    source = _replace_once(
        source,
        f"{_lt._CANDIDATES}, cand, &found);",
        "1, cand, &found);",
    )
    alignment = """
        const uint32_t a_align = jt_linear_pointer_alignment(in1_p);
        const uint32_t b_align = jt_linear_pointer_alignment(in0_p);
        const uint32_t c_align = jt_linear_pointer_alignment(out0_p);
        const uint32_t d_align = jt_linear_pointer_alignment(in2_p);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &a_align, sizeof(a_align));
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &b_align, sizeof(b_align));
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &c_align, sizeof(c_align));
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &d_align, sizeof(d_align));
"""
    boundary = "        cublasLtMatmulHeuristicResult_t cand["
    source = _replace_once(source, boundary, alignment + boundary)
    # When Lt has no usable plan, prefill C with the bias and use GEMM beta=1.
    # This keeps the bias in the FP32 GEMM sum until the BF16 output is stored.
    fallback = source.index("        cublasHandle_t h = jt_blas_handle();")
    source = source[:fallback] + """
        cublasHandle_t h = jt_blas_handle();
        cublasSetStream(h, cudaStreamPerThread);
        const int total = rows * cout;
        jt_lt_add_bias<__nv_bfloat16><<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            out0_p, in2_p, total, cout);
        const float bias_scale = 1.f;
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, cout, rows, cin, &alpha,
                     in1_p, CUDA_R_16BF, cin, in0_p, CUDA_R_16BF, cin, &bias_scale,
                     out0_p, CUDA_R_16BF, cout, compute, CUBLAS_GEMM_DEFAULT);
    }
"""
    return source


def _run(inputs, weight, bias):
    columns_out, columns_in = weight.shape
    rows = _lt._rows_of(inputs)
    return jt.code(
        list(inputs.shape[:-1]) + [columns_out], "bfloat16", [inputs, weight, bias],
        cuda_header=_header, cuda_src=_source(rows, columns_in, columns_out),
    )


class _BiasLinear(jt.Function):
    def execute(self, inputs, weight, bias):
        self.inputs, self.weight = inputs, weight
        self.wants_input = not inputs.is_stop_grad()
        self.wants_weight = not weight.is_stop_grad()
        self.wants_bias = not bias.is_stop_grad()
        return _run(inputs, weight, bias)

    def grad(self, gradient):
        if gradient is None:
            return None, None, None
        with jt.flag_scope(amp_reg=0):
            dx = jt.nn.matmul(gradient, self.weight) if self.wants_input else None
            rows = gradient.reshape((-1, gradient.shape[-1]))
            dw = (
                jt.nn.matmul(rows.transpose(), self.inputs.reshape((-1, self.inputs.shape[-1])))
                if self.wants_weight else None
            )
            db = rows.float32().sum(0).cast("bfloat16") if self.wants_bias else None
        return dx, dw, db


def _linear_cuda(inputs, weight, bias):
    if bias is None or _lt.compute_dtype_name(inputs, weight) != "bfloat16":
        return _original_linear_cuda(inputs, weight, bias)
    differentiable = _lt._output_requires_grad(inputs, weight, bias)
    with jt.no_grad():
        supported = _lt._supports(inputs, weight, bias)
    if not supported or _lt._rows_of(inputs) == 0 or not all(weight.shape):
        return _original_linear_cuda(inputs, weight, bias)
    with jt.flag_scope(amp_reg=0):
        inputs, weight, bias = (tensor.cast("bfloat16") for tensor in (inputs, weight, bias))
        return _BiasLinear.apply(inputs, weight, bias) if differentiable else _run(inputs, weight, bias)


_linear._lt_linear_cuda = _linear_cuda
