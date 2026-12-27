#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef NOTHINGUP_WITH_CUDA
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
    int64_t seed);
#endif

namespace nothingup_cpp {

std::tuple<torch::Tensor, int64_t, torch::Tensor, torch::Tensor> cu_seqlens_and_positions(
    torch::Tensor tokens_i64,
    int64_t eos_id,
    int64_t max_docs) {
  TORCH_CHECK(tokens_i64.dim() == 2, "tokens_i64 must be 2-D");
  TORCH_CHECK(!tokens_i64.is_cuda(), "cu_seqlens_and_positions expects a CPU tensor");
  auto toks = tokens_i64.to(torch::kInt64).contiguous();
  const int64_t B = toks.size(0);
  const int64_t T = toks.size(1);

  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
  auto doc_ids = torch::zeros({B, T}, opts_i32);
  auto pos_ids = torch::zeros({B, T}, opts_i32);

  if (B == 0 || T == 0) {
    const int64_t cu_len = (max_docs >= 0) ? (max_docs + 1) : 1;
    auto cu = torch::zeros({cu_len}, opts_i32);
    return {cu, T, doc_ids, pos_ids};
  }

  const int64_t* tok_ptr = toks.data_ptr<int64_t>();
  int32_t* doc_ptr = doc_ids.data_ptr<int32_t>();
  int32_t* pos_ptr = pos_ids.data_ptr<int32_t>();

  std::vector<int64_t> row_counts(static_cast<size_t>(B), 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (B >= 4)
#endif
  for (int64_t b = 0; b < B; ++b) {
    const int64_t row_off = b * T;
    int32_t doc = 0;
    int32_t pos = 0;
    int64_t segs = 0;
    for (int64_t t = 0; t < T; ++t) {
      const int64_t idx = row_off + t;
      doc_ptr[idx] = doc;
      pos_ptr[idx] = pos;
      const bool is_end = (tok_ptr[idx] == eos_id) || (t == T - 1);
      if (is_end) {
        ++segs;
        if (t < T - 1) {
          ++doc;
          pos = 0;
        }
      } else {
        ++pos;
      }
    }
    row_counts[static_cast<size_t>(b)] = segs;
  }

  std::vector<int64_t> row_offsets(static_cast<size_t>(B) + 1, 0);
  for (int64_t b = 0; b < B; ++b) {
    row_offsets[static_cast<size_t>(b) + 1] =
        row_offsets[static_cast<size_t>(b)] + row_counts[static_cast<size_t>(b)];
  }
  const int64_t total_segs = row_offsets[static_cast<size_t>(B)];
  const bool do_pad = (max_docs >= 0) && (total_segs <= max_docs);
  const int64_t cu_len = do_pad ? (max_docs + 1) : (total_segs + 1);
  auto cu = torch::empty({cu_len}, opts_i32);
  int32_t* cu_ptr = cu.data_ptr<int32_t>();
  cu_ptr[0] = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (B >= 4)
#endif
  for (int64_t b = 0; b < B; ++b) {
    const int64_t row_off = b * T;
    int64_t out_idx = row_offsets[static_cast<size_t>(b)] + 1;
    for (int64_t t = 0; t < T; ++t) {
      const int64_t idx = row_off + t;
      if (tok_ptr[idx] == eos_id || t == T - 1) {
        cu_ptr[out_idx++] = static_cast<int32_t>(idx + 1);
      }
    }
  }

  int64_t max_seqlen = 0;
  for (int64_t i = 0; i < total_segs; ++i) {
    const int64_t seg_len = static_cast<int64_t>(cu_ptr[i + 1] - cu_ptr[i]);
    if (seg_len > max_seqlen) {
      max_seqlen = seg_len;
    }
  }

  const int32_t total_tokens = static_cast<int32_t>(B * T);
  for (int64_t i = total_segs + 1; i < cu_len; ++i) {
    cu_ptr[i] = total_tokens;
  }

  return {cu, max_seqlen, doc_ids, pos_ids};
}

std::vector<std::vector<int64_t>> bfd_pack_indices(
    torch::Tensor lengths_i64,
    int64_t capacity) {
  TORCH_CHECK(lengths_i64.dim() == 1, "lengths_i64 must be 1-D");
  TORCH_CHECK(!lengths_i64.is_cuda(), "bfd_pack_indices expects a CPU tensor");
  TORCH_CHECK(capacity > 0, "capacity must be positive");

  auto lens = lengths_i64.to(torch::kInt64).contiguous();
  const int64_t n = lens.size(0);
  const int64_t* len_ptr = lens.data_ptr<int64_t>();

  std::vector<int64_t> order(static_cast<size_t>(n));
  std::iota(order.begin(), order.end(), int64_t{0});
  std::stable_sort(order.begin(), order.end(), [len_ptr](int64_t a, int64_t b) {
    return len_ptr[a] > len_ptr[b];
  });

  std::vector<std::vector<int64_t>> bins;
  // Map remaining capacity -> bin index for O(log C) tightest-fit lookup.
  std::multimap<int64_t, size_t> rem_to_bin;

  for (int64_t idx : order) {
    const int64_t item_len = len_ptr[idx];
    if (item_len <= 0) {
      continue;
    }
    if (item_len > capacity) {
      throw std::invalid_argument("item length exceeds bin capacity; split long spans first");
    }
    auto it = rem_to_bin.lower_bound(item_len);
    if (it != rem_to_bin.end()) {
      const size_t bin_id = it->second;
      const int64_t new_rem = it->first - item_len;
      rem_to_bin.erase(it);
      bins[bin_id].push_back(idx);
      if (new_rem > 0) {
        rem_to_bin.emplace(new_rem, bin_id);
      }
    } else {
      const size_t bin_id = bins.size();
      bins.emplace_back(1, idx);
      const int64_t new_rem = capacity - item_len;
      if (new_rem > 0) {
        rem_to_bin.emplace(new_rem, bin_id);
      }
    }
  }
  return bins;
}

}  // namespace nothingup_cpp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "NothingUp optional C++17/CUDA kernels (cu_seqlens, BFD packing, fused AdamW)";
  m.def(
      "cu_seqlens_and_positions",
      &nothingup_cpp::cu_seqlens_and_positions,
      "Compute (cu_seqlens, max_seqlen, doc_ids, position_ids) in one pass");
  m.def(
      "bfd_pack_indices",
      &nothingup_cpp::bfd_pack_indices,
      "O(N log C) Best-Fit Decreasing bin packer returning bin index lists");
#ifdef NOTHINGUP_WITH_CUDA
  m.def(
      "fused_adamw_cast_cuda",
      &launch_fused_adamw_cast_cuda,
      "Vectorized float4 CUDA fused AdamW with optional BF16/FP32 compute writeback");
#endif
}
