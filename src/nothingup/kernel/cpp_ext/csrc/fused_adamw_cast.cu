#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

__device__ __forceinline__ uint32_t hash_u32(uint32_t x, uint32_t seed) {
  uint32_t h = x ^ seed;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16_sr(float val, uint32_t idx, uint32_t seed) {
  uint32_t bits = __float_as_uint(val);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    return __float2bfloat16(val);
  }
  const uint32_t rand_u16 = hash_u32(idx, seed) & 0xFFFFu;
  const uint32_t rounded_bits = (bits + rand_u16) & 0xFFFF0000u;
  return __float2bfloat16(__uint_as_float(rounded_bits));
}

__device__ __forceinline__ float adamw_elem(
    float& p,
    float g,
    float& m,
    float& v,
    float klr,
    float decay,
    float b1,
    float one_m_b1,
    float b2,
    float one_m_b2,
    float eps) {
  // Exact Thorp/MLX AdamW: decoupled decay first, NO bias correction.
  p *= decay;
  m = b1 * m + one_m_b1 * g;
  v = b2 * v + one_m_b2 * (g * g);
  p -= klr * m / (sqrtf(v) + eps);
  return p;
}

template <int CP_MODE, bool STOCHASTIC_ROUNDING>
__global__ void fused_adamw_vec4_kernel(
    float* __restrict__ p_ptr,
    const float* __restrict__ g_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    void* __restrict__ cp_ptr,
    int64_t n,
    float klr,
    float decay,
    float b1,
    float one_m_b1,
    float b2,
    float one_m_b2,
    float eps,
    uint32_t seed) {
  const int64_t n4 = n >> 2;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  auto* p4 = reinterpret_cast<float4*>(p_ptr);
  const auto* g4 = reinterpret_cast<const float4*>(g_ptr);
  auto* m4 = reinterpret_cast<float4*>(m_ptr);
  auto* v4 = reinterpret_cast<float4*>(v_ptr);

  for (int64_t i = tid; i < n4; i += stride) {
    float4 pv = p4[i];
    float4 gv = g4[i];
    float4 mv = m4[i];
    float4 vv = v4[i];

    adamw_elem(pv.x, gv.x, mv.x, vv.x, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);
    adamw_elem(pv.y, gv.y, mv.y, vv.y, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);
    adamw_elem(pv.z, gv.z, mv.z, vv.z, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);
    adamw_elem(pv.w, gv.w, mv.w, vv.w, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);

    p4[i] = pv;
    m4[i] = mv;
    v4[i] = vv;

    if constexpr (CP_MODE == 1) {
      reinterpret_cast<float4*>(cp_ptr)[i] = pv;
    } else if constexpr (CP_MODE == 2) {
      auto* cp_bf = reinterpret_cast<__nv_bfloat16*>(cp_ptr);
      const int64_t base = i << 2;
      if constexpr (STOCHASTIC_ROUNDING) {
        cp_bf[base + 0] = float_to_bf16_sr(pv.x, static_cast<uint32_t>(base + 0), seed);
        cp_bf[base + 1] = float_to_bf16_sr(pv.y, static_cast<uint32_t>(base + 1), seed);
        cp_bf[base + 2] = float_to_bf16_sr(pv.z, static_cast<uint32_t>(base + 2), seed);
        cp_bf[base + 3] = float_to_bf16_sr(pv.w, static_cast<uint32_t>(base + 3), seed);
      } else {
        auto* cp_bf2 = reinterpret_cast<__nv_bfloat162*>(cp_ptr);
        const int64_t b2i = i << 1;
        cp_bf2[b2i + 0] = __float22bfloat162_rn(make_float2(pv.x, pv.y));
        cp_bf2[b2i + 1] = __float22bfloat162_rn(make_float2(pv.z, pv.w));
      }
    }
  }

  // Scalar tail for elements past the last aligned float4.
  const int64_t tail_start = n4 << 2;
  for (int64_t i = tail_start + tid; i < n; i += stride) {
    float p = p_ptr[i];
    const float g = g_ptr[i];
    float m = m_ptr[i];
    float v = v_ptr[i];
    adamw_elem(p, g, m, v, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);
    p_ptr[i] = p;
    m_ptr[i] = m;
    v_ptr[i] = v;
    if constexpr (CP_MODE == 1) {
      reinterpret_cast<float*>(cp_ptr)[i] = p;
    } else if constexpr (CP_MODE == 2) {
      auto* cp_bf = reinterpret_cast<__nv_bfloat16*>(cp_ptr);
      if constexpr (STOCHASTIC_ROUNDING) {
        cp_bf[i] = float_to_bf16_sr(p, static_cast<uint32_t>(i), seed);
      } else {
        cp_bf[i] = __float2bfloat16(p);
      }
    }
  }
}

template <int CP_MODE, bool STOCHASTIC_ROUNDING>
__global__ void fused_adamw_scalar_kernel(
    float* __restrict__ p_ptr,
    const float* __restrict__ g_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    void* __restrict__ cp_ptr,
    int64_t n,
    float klr,
    float decay,
    float b1,
    float one_m_b1,
    float b2,
    float one_m_b2,
    float eps,
    uint32_t seed) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = tid; i < n; i += stride) {
    float p = p_ptr[i];
    const float g = g_ptr[i];
    float m = m_ptr[i];
    float v = v_ptr[i];
    adamw_elem(p, g, m, v, klr, decay, b1, one_m_b1, b2, one_m_b2, eps);
    p_ptr[i] = p;
    m_ptr[i] = m;
    v_ptr[i] = v;
    if constexpr (CP_MODE == 1) {
      reinterpret_cast<float*>(cp_ptr)[i] = p;
    } else if constexpr (CP_MODE == 2) {
      auto* cp_bf = reinterpret_cast<__nv_bfloat16*>(cp_ptr);
      if constexpr (STOCHASTIC_ROUNDING) {
        cp_bf[i] = float_to_bf16_sr(p, static_cast<uint32_t>(i), seed);
      } else {
        cp_bf[i] = __float2bfloat16(p);
      }
    }
  }
}

inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xFu) == 0u;
}

}  // namespace

void launch_fused_adamw_cast_cuda(
    const std::vector<torch::Tensor>& params_fp32,
    const std::vector<torch::Tensor>& grads,
    const std::vector<torch::Tensor>& ms,
    const std::vector<torch::Tensor>& vs,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    const std::vector<double>& lr_scales,
    const std::vector<torch::Tensor>& compute_params,
    bool stochastic_rounding,
    int64_t seed) {
  const size_t num_tensors = params_fp32.size();
  TORCH_CHECK(grads.size() == num_tensors && ms.size() == num_tensors && vs.size() == num_tensors,
              "params_fp32, grads, ms, and vs must have matching lengths");
  TORCH_CHECK(lr_scales.size() == num_tensors, "lr_scales length mismatch");
  const bool has_cp_list = !compute_params.empty();
  TORCH_CHECK(!has_cp_list || compute_params.size() == num_tensors,
              "compute_params length mismatch");

  const float b1 = static_cast<float>(beta1);
  const float one_m_b1 = static_cast<float>(1.0 - beta1);
  const float b2 = static_cast<float>(beta2);
  const float one_m_b2 = static_cast<float>(1.0 - beta2);
  const float eps_f = static_cast<float>(eps);

  constexpr int kThreads = 256;

  for (size_t idx = 0; idx < num_tensors; ++idx) {
    const auto& p = params_fp32[idx];
    const auto& g = grads[idx];
    const auto& m = ms[idx];
    const auto& v = vs[idx];
    const int64_t n = p.numel();
    if (n == 0) {
      continue;
    }
    const c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(p.device().index()).stream();

    const float klr = static_cast<float>(lr * lr_scales[idx]);
    const float decay = static_cast<float>(1.0 - lr * lr_scales[idx] * weight_decay);
    const uint32_t tensor_seed = static_cast<uint32_t>(seed + static_cast<int64_t>(idx) * 1000003LL);

    float* p_ptr = p.data_ptr<float>();
    const float* g_ptr = g.data_ptr<float>();
    float* m_ptr = m.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();

    void* cp_ptr = nullptr;
    int cp_mode = 0;  // 0: none, 1: fp32, 2: bf16
    if (has_cp_list) {
      const auto& cp = compute_params[idx];
      if (!(cp.data_ptr() == p.data_ptr() && cp.scalar_type() == p.scalar_type())) {
        cp_ptr = cp.data_ptr();
        if (cp.scalar_type() == torch::kFloat32) {
          cp_mode = 1;
        } else if (cp.scalar_type() == torch::kBFloat16) {
          cp_mode = 2;
        } else {
          TORCH_CHECK(false, "fused_adamw_cast_cuda supports float32 or bfloat16 compute_params");
        }
      }
    }

    const bool aligned =
        is_aligned_16(p_ptr) && is_aligned_16(g_ptr) && is_aligned_16(m_ptr) && is_aligned_16(v_ptr) &&
        (cp_mode == 0 ||
         (cp_mode == 1 && is_aligned_16(cp_ptr)) ||
         (cp_mode == 2 && (reinterpret_cast<uintptr_t>(cp_ptr) & 0x7u) == 0u));

    const int64_t work = aligned ? ((n >> 2) > 0 ? (n >> 2) : n) : n;
    int blocks = static_cast<int>((work + kThreads - 1) / kThreads);
    if (blocks > 4096) {
      blocks = 4096;
    }

    if (aligned) {
      if (cp_mode == 0) {
        fused_adamw_vec4_kernel<0, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, nullptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else if (cp_mode == 1) {
        fused_adamw_vec4_kernel<1, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else if (stochastic_rounding) {
        fused_adamw_vec4_kernel<2, true><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else {
        fused_adamw_vec4_kernel<2, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      }
    } else {
      if (cp_mode == 0) {
        fused_adamw_scalar_kernel<0, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, nullptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else if (cp_mode == 1) {
        fused_adamw_scalar_kernel<1, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else if (stochastic_rounding) {
        fused_adamw_scalar_kernel<2, true><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      } else {
        fused_adamw_scalar_kernel<2, false><<<blocks, kThreads, 0, stream>>>(
            p_ptr, g_ptr, m_ptr, v_ptr, cp_ptr, n, klr, decay, b1, one_m_b1, b2, one_m_b2, eps_f, tensor_seed);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
