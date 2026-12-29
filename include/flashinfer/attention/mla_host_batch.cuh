/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_MLA_HOST_BATCH_CUH_
#define FLASHINFER_MLA_HOST_BATCH_CUH_

#include <cub/block/block_radix_sort.cuh>
#include <cstring>
#include <queue>
#include <vector>
#include "mla.cuh"
#include "mla_hopper.cuh"
#include "cap_flashpipe.cuh"
#include "far_link_emu.cuh"

namespace flashinfer {

// Batched sparse MLA decode over a KV cache whose pages at or above host_page_start live in
// mapped Host memory. Each row is one query token with its own selected pages.
//
// One cooperative launch runs these phases:
//  1. Every CTA lays out its rows with Host entries first and deduplicates Host pages across the
//     whole batch into HBM staging slots, rewriting staged entries as -(slot + 1).
//  2. After a grid barrier, Host entries get staging slots, numbered in row order. After a
//     second barrier, the last fetch_ctas CTAs copy staged pages in slot order and publish a
//     ready flag per 64 slots, then take attention items from the end of the list. The
//     other CTAs take items (row, 64-head tile, KV chunk) from the front. Each item computes its
//     HBM tiles first and only waits on the slots its Host tiles use.
//  3. Small batches split rows into KV chunks; after a third barrier the grid merges them.
//
// Deduplication is the main gain once PCIe is saturated: MTP tokens of one request select largely
// the same pages, and native direct reads move every reference separately. Pages beyond the
// staging capacity keep their Host page id and are read directly, so overflow stays correct.
// The cache must use the combined [page, 576] layout.
template <typename DTypeQ_, typename DTypeKV_, typename DTypeO_, typename IdType_>
struct MLAHostBatchParams {
  using DTypeQ = DTypeQ_;
  using DTypeKV = DTypeKV_;
  using DTypeO = DTypeO_;
  using IdType = IdType_;
  static constexpr bool fully_staged = false;
  static constexpr bool hopper_attention = false;
  static constexpr bool flashpipe_attention = false;
  static constexpr bool whole_rows = false;
  static constexpr bool shared_fetch_ids = false;
  static constexpr uint32_t opt_mask = 0;

  DTypeQ* q_nope;
  DTypeQ* q_pe;
  DTypeKV* ckv;            // combined cache [num_pages, 576]; kpe is ckv + 512
  DTypeO* final_o;
  float* final_lse;
  IdType* kv_indptr;
  IdType* kv_indices;

  IdType* remap;           // [nnz] rewritten indices, Host entries first within each row
  IdType* unique_pages;    // [nnz] Host page of each staging slot
  uint32_t* host_slot;     // [num_pages - host_page_start] 0 free, 1 claiming, slot + 2
  uint32_t* state;         // counters, per-row data, per-slot flags and claims, item claims
  DTypeKV* staging;        // [cache_slots + staging_capacity, 576]: LRU cache slots, then staging
  DTypeO* partial_o;       // [items, CTA_TILE_Q, HEAD_DIM_CKV] when rows are split
  float* partial_lse;      // [items, CTA_TILE_Q]

  // Cross-launch LRU cache of Host pages (all null and pool_capacity 0 when disabled). Each
  // persistent pool (a request slot, as SGLang's req_pool_idx) owns cache slots
  // [id * pool_capacity, (id + 1) * pool_capacity). A launch serves num_pools of them: batch pool
  // p is persistent pool pool_id[p] and covers the contiguous rows [pool_row_start[p],
  // pool_row_start[p + 1]), e.g. one request's MTP tokens, so requests keep their cache when the
  // batch is reordered or resized. Hits are global (resident maps any Host page to its slot);
  // only placement and eviction are per pool. Persistent state is per layer; stamps hold the
  // epoch + 1 of a slot's last use, 0 when empty.
  IdType* row_pool;        // [num_rows] batch pool of each row
  IdType* pool_row_start;  // [num_pools + 1]
  IdType* pool_id;         // [num_pools] persistent pool of each batch pool
  int32_t* resident;       // [num_pages - host_page_start] cache slot of a Host page, or -1
  int32_t* slot_page;      // [cache_slots] Host page in a cache slot, or -1
  uint32_t* slot_stamp;    // [cache_slots] 0 = empty
  int32_t* victim_of;      // [staging_capacity] cache slot a staged page is copied to, or -1
  int32_t* slot_pool;      // [staging_capacity] pool of the row that claimed a staged page
  int32_t* claim_entry;    // [nnz] in place: entry of each row's k-th claim, at kv_indptr[row] + k
  int32_t* entry_victim;   // [nnz] in place: LRU victim of a claiming entry, or -1
  uint32_t* row_slot_base; // [num_rows + 1] first staging slot of each row's claims
  uint32_t* pool_flags;    // [num_pools] epoch + 1 once the pool's victims are chosen

  uint_fastdiv num_heads;
  uint32_t num_rows;
  uint32_t num_head_tiles;
  uint32_t full_rows;       // rows [0, full_rows) run as one item per head tile
  uint32_t num_chunks;      // HBM chunks per later (tail) row
  uint32_t partial_capacity;
  uint32_t staging_capacity;
  uint32_t fetch_ctas;
  uint32_t num_pools;
  uint32_t pool_capacity;
  uint32_t cache_slots;    // persistent pools x pool_capacity
  uint32_t host_item_entries;  // smallest Host item of a tail row (see host_batch_host_chunks)
  bool host_split;             // tail rows put Host entries in separate items
  // false: attention reads uncached Host pages in place, in their original order, with no
  // staging or wait (fast far tiers such as NVLink); with the cache on, fetch CTAs only copy the
  // misses into their victims for later launches. Without the cache the launch skips prepare.
  bool stage;
  uint32_t prepare_parts;    // prepare units per row (see prepare_host_batch_rows)
  uint32_t prepare_segment;  // entries per prepare unit

  uint32_t q_nope_stride_n;
  uint32_t q_nope_stride_h;
  uint32_t q_pe_stride_n;
  uint32_t q_pe_stride_h;
  uint32_t o_stride_n;
  uint32_t o_stride_h;

  IdType host_page_start;
  float sm_scale;
  bool return_lse_base_on_e;
  uint32_t cap_lru_ctas = 0;
  bool cap_row_prep = false;
  bool cap_opt_zr = false;
  uint16_t cap_bstage_rows = 0;
  uint32_t cap_prefix_rows = 0;
  uint32_t cap_adaptive_fetch_limit = 0;
  uint32_t cap_warp_host = 0;
  bool cap_warp_early_packets = false;
  uint32_t cap_warp_pend = 1;
  bool cap_warp_rejoin = true;
  uint32_t cap_warp_movers = 0;
  bool cap_opt_rev_host = true;
  bool cap_opt_profile_phases = false;
  bool cap_warp_pcie_defer_attn = true;
  bool cache_only = false;
  static constexpr bool k_cache_only_static = false;
  static constexpr bool k_persist_prep_static = false;
  uint32_t order_bits = 0;

  bool cap_opt_direct_cache = false;
  bool cap_opt_pre_sync_lru = false;
  bool cap_opt_pooled_cache = false;
  bool cap_opt_prep_pipe = true;
  bool cap_opt_fast_lru = true;
  bool cap_opt_req_prep = false;
  bool cap_opt_persist_prep = true;
  uint32_t cap_opt_kv_policy = 0;
  uint32_t cap_meta_ctas = 32;
  uint32_t cap_meta_tail_rows = 128;
  uint32_t cap_warp_wave_w = 0;
  uint32_t cap_opt_wave0_w = 0;
  uint32_t cap_warp_wave_p = 4;
  bool cap_opt_early_avail = true;
  bool cap_opt_async_meta = false;
  bool cap_opt_exact_meta = false;
  bool cap_opt_all_cta_meta = false;
};

namespace mla {

// Staging slots copied and published together.
// A launch whose staging can hold every selected entry never reads far KV in attention.
// Specialize that invariant while retaining the generic overflow/in-place path.
template <typename Params>
struct FullyStagedHostBatchParams : Params {
  static constexpr bool stage = true;
  static constexpr bool fully_staged = true;
};

template <typename Params>
struct WholeRowHostBatchParams : FullyStagedHostBatchParams<Params> {
  static constexpr bool whole_rows = true;
  static constexpr bool host_split = false;
  static constexpr uint32_t num_chunks = 1;
};

template <typename Params>
struct HopperHostBatchParams : WholeRowHostBatchParams<Params> {
  static constexpr bool hopper_attention = true;
};

template <typename Params, uint32_t OPT_MASK = 0>
struct FlashPipeParams : HopperHostBatchParams<Params> {
  static constexpr bool flashpipe_attention = true;
  static constexpr uint32_t opt_mask = OPT_MASK;
  static constexpr bool k_cache_only_static = false;
  static constexpr bool k_persist_prep_static = false;
  static constexpr int k_pre_prep_mode = 0;
};
template <typename Base>
struct CacheOnlyWarpParams : FlashPipeParams<Base, 2239u> {
  static constexpr bool cache_only = true;
  static constexpr bool cap_opt_direct_cache = true;
  static constexpr bool cap_opt_pooled_cache = true;
  static constexpr bool cap_opt_pre_sync_lru = false;
  static constexpr bool k_cache_only_static = true;
};
template <typename Base, int PRE_PREP = 0>
struct PersistCacheOnlyParams : CacheOnlyWarpParams<Base> {
  static constexpr bool k_persist_prep_static = true;
  static constexpr int k_pre_prep_mode = PRE_PREP;
};
template <typename Base>
struct FlashPipeTraits : Base {
  static constexpr uint32_t NUM_THREADS = 384;
};

template <typename Params>
struct CachedSharedIdsHostBatchParams : WholeRowHostBatchParams<Params> {
  static constexpr bool shared_fetch_ids = true;
};

template <typename Q, typename KV, typename O, typename Id>
struct JointQKTraits : KernelTraits<false, 2, true, 512, 64, 64, 32, Q, KV, O, Id> {};

template <typename Params>
struct JointQKHostParams : CachedSharedIdsHostBatchParams<Params> {};

constexpr uint32_t kHostBatchFetchRows = 64;
// Smallest chunk; ready flags are allocated per this many staging slots.
constexpr uint32_t kHostBatchMinFetchRows = 16;
// Staged chunks a fetch CTA may set aside until the LRU victims are chosen (see the fetch loop).
constexpr uint32_t kHostBatchMaxDeferred = 64;
// state layout: counters; per row its Host entry count (the front placement cursor), its claimed
// page count, its HBM (back) placement cursor and its first Host item; the row of each Host item;
// one ready flag per kHostBatchMinFetchRows staging slots (one per fetch chunk is used); one claim
// per LRU and attention item; then one completion count per row for the small staged merge.
// Flags and claims hold epoch + 1, so they never need clearing.
// Nonzero once prepare dropped an invalid (negative) entry, so rows need compacting; cleared
// by the launch's last CTA.
constexpr uint32_t kHostBatchGaps = 0;
// Unique Host pages of the last launch, for diagnostics.
constexpr uint32_t kHostBatchUnique = 1;
constexpr uint32_t kHostBatchExit = 2;
constexpr uint32_t kHostBatchEpoch = 3;
constexpr uint32_t kHostBatchHostCounts = 4;
// Shared scratch slots used after the partition phase.
constexpr uint32_t kHostBatchScratchEpoch = 0;
constexpr uint32_t kHostBatchScratchClaimed = 1;
constexpr uint32_t kHostBatchScratchFetchRows = 2;
// host_slot packs the claiming row and the page's rank among that row's claims (see
// prepare_host_batch_rows); kv lengths and row counts are bounded accordingly.
constexpr uint32_t kHostBatchRankBits = 16;
// In place with the cache, the claiming row's entry of a missed Host page carries this bit; the
// LRU step stores its victim in entry_victim and the attention CTA that loads it copies it there
// (see writeback_host_batch_tile). Page ids stay below it (checked by the launcher).
constexpr int32_t kHostBatchOwnerBit = 1 << 30;
// Pads the passes of prepare_host_batch_rows; cached entries encode slot 0 as -1.
constexpr int32_t kHostBatchNoEntry = INT32_MIN;
// Largest LRU pool: victim selection keeps two scans of the pool's slots in shared memory.
constexpr uint32_t kHostBatchMaxPool = 16384;

template <typename Params>
__device__ __forceinline__ bool host_batch_caching(const Params& params) {
  if constexpr (Params::shared_fetch_ids) return true;
  else return params.pool_capacity != 0;
}

// In place with the cache: attention CTAs write missed pages into the cache as they load them.
template <typename Params>
__device__ __forceinline__ bool host_batch_writes_back(const Params& params) {
  return host_batch_caching(params) && !params.stage;
}

// One buffer holds the cache slots, then the staging slots: cache slot c is row c and staging
// slot s is row cache_slots + s, and an entry -(row + 1) reads that row, so the tile loads need no
// second base. Only rows at or past cache_slots wait for the fetch. Cache slots first keep their
// rows fixed when the staging part is resized for a different batch.
template <typename Params>
__device__ __forceinline__ typename Params::IdType host_batch_cached_entry(const Params& params,
                                                                           int32_t slot) {
  return -static_cast<typename Params::IdType>(slot) - 1;
}

template <typename Params>
__device__ __forceinline__ typename Params::IdType host_batch_staged_entry(const Params& params,
                                                                           uint32_t slot) {
  return -static_cast<typename Params::IdType>(params.cache_slots + slot) - 1;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_row_claims(const Params& params) {
  return params.state + kHostBatchHostCounts + params.num_rows;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_local_cursors(const Params& params) {
  return host_batch_row_claims(params) + params.num_rows;
}

// Valid entries of a row after prepare: negative entries of kv_indices (top-k padding, as SGLang
// emits -1) are dropped and the rest packed to the front, so this is the row's attention length.
// Without prepare (no staging, no cache) entries are used as given.
template <typename Params>
__device__ __forceinline__ uint32_t host_batch_row_len(const Params& params, uint32_t row) {
  if (!params.stage && !host_batch_caching(params)) {
    return params.kv_indptr[row + 1] - params.kv_indptr[row];
  }
  return params.state[kHostBatchHostCounts + row] + host_batch_local_cursors(params)[row];
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_host_items(const Params& params) {
  return host_batch_local_cursors(params) + params.num_rows;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_host_item_rows(const Params& params) {
  return host_batch_host_items(params) + params.num_rows + 1;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_flags(const Params& params) {
  return host_batch_host_item_rows(params) + params.partial_capacity;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_claims(const Params& params) {
  return host_batch_flags(params) + ceil_div(params.staging_capacity, kHostBatchMinFetchRows);
}

__device__ __forceinline__ uint32_t host_batch_ld_acquire(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

template <typename Params>
__device__ __forceinline__ uint32_t* host_batch_row_completed(const Params& params) {
  // Dedicated counters: claim counts are still being reset as workers leave the resolve barrier.
  return host_batch_claims(params) + params.num_rows * params.num_head_tiles +
         params.partial_capacity + params.num_pools;
}

template <bool ROW_MERGE, typename Params>
__device__ __forceinline__ void wait_host_batch_row(const Params& params, uint32_t row,
                                                    uint32_t states) {
  if constexpr (ROW_MERGE) {
    const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    if (tid == 0) {
      while (host_batch_ld_acquire(host_batch_row_completed(params) + row) <
             states * params.num_head_tiles)
        __nanosleep(64);
    }
    __syncthreads();
  }
}

// Tail rows (see BatchMLAHostBatchAttention) split their HBM entries into num_chunks items and
// their Host entries into Host items of at least `min_entries` (params.host_item_entries), at most
// `max_items` per head tile. HBM items come first in the item list and Host items follow in row
// order, matching the fetch order, so most Host work runs while later rows are still in flight
// and little is left once the last pages land. Placing Host entries in each row's leading KV
// chunk instead left a ~22-tile item per row for after its data arrived (64 rows: ~100 us tail);
// spreading them over every chunk made every item wait while holding its SM.
// Small items pay off only while the link is slow: each also loads Q and writes a partial state
// for the merge, so over PCIe 64 entries keep the tail short, but over NVLink (~10x the bandwidth)
// that overhead dominates. There the extra items also overflow the wave the HBM chunks were sized
// for, so host_split off, which leaves Host entries in the row's chunks, is faster still.
template <uint32_t CTA_TILE_KV>
__device__ __forceinline__ uint2 host_batch_host_chunks(uint32_t host, uint32_t max_items,
                                                        uint32_t min_entries) {
  if (host == 0) return make_uint2(0, 1);
  const uint32_t items = max(1u, min(max_items, ceil_div(host, min_entries)));
  const uint32_t length = round_up(ceil_div(host, items), CTA_TILE_KV);
  return make_uint2(ceil_div(host, length), length);
}

// Host entries a tail row splits off into Host items; with host_split off they stay in the row's
// chunks (see host_batch_host_chunks for when each wins).
template <typename Params>
__device__ __forceinline__ uint32_t host_batch_split_host(const Params& params, uint32_t row) {
  return params.host_split ? params.state[kHostBatchHostCounts + row] : 0;
}

template <typename Params>
__device__ __forceinline__ uint32_t host_batch_max_host_items(const Params& params) {
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  return tail_tiles ? params.partial_capacity / tail_tiles - params.num_chunks : 0;
}

#ifdef FLASHINFER_FAR_EMU
template <typename Params>
__device__ __forceinline__ uint32_t* fifo_window_state(const Params& params) {
  const uint32_t rows = params.num_rows;
  const uint32_t end = 4 + 4 * rows + 1 + 2 * params.partial_capacity +
                       ceil_div(params.staging_capacity, 16u) +
                       rows * params.num_head_tiles + params.num_pools + rows;
  return params.state + ((end + 1) & ~1u);
}
__device__ __forceinline__ uint32_t cap_descriptors_per_cta(uint32_t ctas) {
  return min(24u, 256u / ctas);
}

template <typename Params>
__device__ __forceinline__ bool cap_prefix_enabled(const Params& params) {
  using namespace ::flashinfer::far_emu;
  if (!params.cap_prefix_rows || !config.enabled || config.arrival || !config.ps_per_byte)
    return false;
  const uint64_t cost = (uint64_t(kHostBatchFetchRows) * 576 * sizeof(typename Params::DTypeKV) *
                        config.ps_per_byte + 999) / 1000;
  const uint64_t delay = config.jitter_steps ? latency_from_uniform(~uint32_t(0)) :
                                               config.latency_ns;
  return uint64_t(params.fetch_ctas * cap_descriptors_per_cta(params.fetch_ctas) - 1) * cost >= delay;
}

template <typename Params>
__device__ __forceinline__ uint32_t pick_host_batch_fetch_ctas(const Params& params,
                                                              uint32_t unique) {
  using namespace ::flashinfer::far_emu;
  constexpr uint32_t FEW = 12;
  if (params.fetch_ctas != 16 || unique > params.cap_adaptive_fetch_limit ||
      !cap_prefix_enabled(params)) {
    return params.fetch_ctas;
  }
  // Preserve the FIFO reservation contract with the smaller in-flight window.
  // If a packet can still be in flight when its slot is needed again, retain
  // the configured producer count and its existing reservation schedule.
  const uint64_t packet_ns = (uint64_t(kHostBatchFetchRows) * 576 *
                              sizeof(typename Params::DTypeKV) * config.ps_per_byte + 999) / 1000;
  const uint64_t delay = config.jitter_steps ? latency_from_uniform(~uint32_t(0)) :
                                              config.latency_ns;
  return uint64_t(FEW * cap_descriptors_per_cta(FEW) - 1) * packet_ns >= delay
             ? FEW : params.fetch_ctas;
}

template <typename Params>
__device__ __forceinline__ void cap_post_prefix(const Params& params, uint32_t epoch,
                                               uint32_t tid) {
  using namespace ::flashinfer::far_emu;
  if (tid >= 32) return;
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 128u) != 0) {
    const uint32_t prep_blocks = gridDim.y - 1u;
    const uint32_t limit = params.cap_prefix_rows;
    const uint64_t cost = (uint64_t(kHostBatchFetchRows) * 576 * sizeof(typename Params::DTypeKV) *
                          config.ps_per_byte + 999) / 1000;
    uint32_t posted = 0, carry = 0;
    uint64_t prefix_start = 0, cur_end = 0;
    for (uint32_t wbase = 0; wbase < limit; ) {
      const uint32_t wend = (wbase == 0u) ? min(64u, limit) :
                            (wbase == 64u && prep_blocks > 64u) ? min(prep_blocks, limit) :
                            min(wbase + prep_blocks, limit);
      uint32_t wave_sum = 0;
      for (uint32_t base = wbase; base < wend; base += 32) {
        const uint32_t row = base + tid;
        uint32_t n = 0;
        if (row < wend) {
          while (host_batch_ld_acquire(host_batch_row_completed(params) + row) != epoch + 1)
            __nanosleep(64);
          n = host_batch_row_claims(params)[row];
        }
        for (int delta = 16; delta > 0; delta /= 2) n += __shfl_down_sync(0xffffffff, n, delta);
        if (tid == 0) wave_sum += n;
      }
      bool stop = false;
      if (tid == 0) {
        const uint32_t tot = carry + wave_sum;
        const uint32_t pkts = tot / kHostBatchFetchRows;
        carry = tot % kHostBatchFetchRows;
        if (pkts > 0) {
          const uint64_t dur = uint64_t(pkts) * cost;
          const auto issue = now_ns();
          if (posted == 0) {
            auto old = atomicAdd(&link_clock, 0ull);
            for (;;) {
              const auto start = max(old, issue);
              const auto observed = atomicCAS(&link_clock, old, start + dur);
              if (observed == old) {
                prefix_start = start;
                cur_end = start + dur;
                posted = pkts;
                break;
              }
              old = observed;
            }
          } else if (issue <= cur_end) {
            if (atomicCAS(&link_clock, cur_end, cur_end + dur) == cur_end) {
              cur_end += dur;
              posted += pkts;
            } else {
              stop = true;
            }
          } else {
            stop = true;
          }
        }
      }
      if (__shfl_sync(0xffffffff, stop ? 1 : 0, 0)) break;
      wbase = wend;
    }
    if (tid == 0) {
      auto* marker = fifo_window_state(params);
      marker[6] = posted;
      if (posted) *reinterpret_cast<uint64_t*>(marker + 8) = prefix_start;
    }
    return;
  }
  uint32_t total = 0;
  for (uint32_t base = 0; base < params.cap_prefix_rows; base += 32) {
    const uint32_t row = base + tid;
    uint32_t n = 0;
    if (row < params.cap_prefix_rows) {
      while (host_batch_ld_acquire(host_batch_row_completed(params) + row) != epoch + 1)
        __nanosleep(64);
      n = host_batch_row_claims(params)[row];
    }
    for (int delta = 16; delta > 0; delta /= 2) n += __shfl_down_sync(0xffffffff, n, delta);
    if (tid == 0) total += n;
  }
  if (tid == 0) {
    const uint32_t packets = total / kHostBatchFetchRows;
    auto* marker = fifo_window_state(params);
    marker[6] = packets;
    if (packets) {
      const uint64_t cost = (uint64_t(kHostBatchFetchRows) * 576 * sizeof(typename Params::DTypeKV) *
                            config.ps_per_byte + 999) / 1000;
      const uint64_t duration = packets * cost;
      const auto issue = now_ns();
      auto old = atomicAdd(&link_clock, 0ull);
      for (;;) {
        const auto start = max(old, issue);
        const auto observed = atomicCAS(&link_clock, old, start + duration);
        if (observed == old) {
          *reinterpret_cast<uint64_t*>(marker + 8) = start;
          break;
        }
        old = observed;
      }
    }
  }
}

template <typename Params>
__device__ __forceinline__ bool can_post_fifo(const Params& params, uint32_t count, uint32_t rows) {
  using namespace ::flashinfer::far_emu;
  if (!Params::whole_rows || !Params::hopper_attention ||
      !config.enabled || config.arrival || !config.ps_per_byte || !count) {
    return false;
  }
  if (cap_prefix_enabled(params)) return true;
  const uint32_t packets = ceil_div(count, rows);
  if (params.num_rows == 128 && packets <= 256) return true;
  if (params.pool_capacity != 16384 && !(Params::flashpipe_attention && Params::opt_mask != 0 && (params.pool_capacity == 8192 || params.pool_capacity == 4096))) return false;
  constexpr uint32_t bytes_per_row = 576 * sizeof(typename Params::DTypeKV);
  const uint64_t packet_ns = (uint64_t(rows) * bytes_per_row * config.ps_per_byte + 999) / 1000;
  const uint32_t window = params.fetch_ctas * cap_descriptors_per_cta(params.fetch_ctas);
  const uint64_t max_delay = config.jitter_steps ? latency_from_uniform(~uint32_t(0)) :
                                                   config.latency_ns;
  // To start packet j+window, packet j must have left the in-flight window.
  // Enough full serialization slots have elapsed even for the worst delay.
  return packets <= window || (uint64_t(window - 1) * packet_ns >= max_delay);
}

template <typename Params>
__device__ __forceinline__ void post_marked_fifo(
    const Params& params, uint32_t rows, uint32_t count, uint32_t epoch) {
  using namespace ::flashinfer::far_emu;
  constexpr uint32_t bytes_per_row = 576 * sizeof(typename Params::DTypeKV);
  const uint32_t packets = ceil_div(count, rows);
  const unsigned long long item_bytes = rows * bytes_per_row;
  const unsigned long long full_cost = (item_bytes * config.ps_per_byte + 999) / 1000;
  const unsigned long long last_bytes = (count - (packets - 1) * rows) * bytes_per_row;
  const unsigned long long last_cost = (last_bytes * config.ps_per_byte + 999) / 1000;
  auto* marker = fifo_window_state(params);
  const uint32_t prefix = cap_prefix_enabled(params) ? marker[6] : 0;
  const unsigned long long duration = (packets - 1) * full_cost + last_cost - prefix * full_cost;
  const unsigned long long at = now_ns();
  unsigned long long old = atomicAdd(&link_clock, 0ull);
  for (;;) {
    const unsigned long long begin = max(old, at);
    const unsigned long long observed = atomicCAS(&link_clock, old, begin + duration);
    if (observed == old) {
      *reinterpret_cast<unsigned long long*>(marker + 2) = begin;
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(marker), "r"(epoch + 1)
                   : "memory");
      break;
    }
    old = observed;
  }
}
#endif

// Rewrites each row of kv_indices into remap with its Host entries first, as page ids for
// resolve_host_batch_slots, and its HBM entries after. The first row to CAS a page claims it and records (row,
// rank among the row's claims) in host_slot; after the grid barrier a page's staging slot is the
// claims of earlier rows plus its rank. Slots, and so the fetch order, then follow row order even
// though rows are prepared concurrently: slots in claim order made every item wait for the whole
// transfer at small batch, and per-row fetch units were sparse after dedup and slower (~21 vs
// ~26 GB/s). Each thread handles PER_THREAD entries per pass so its loads and CASes overlap, and
// each warp takes its ranks with one atomicAdd; per-entry claims serialized eight contended round
// trips per warp. Waiting here for another row's claim instead of resolving after the barrier took
// 20-30 us for one request's 8 MTP rows, which share half their pages.
// Host entries fill each row from the front and HBM entries from the back through two per-row
// cursors, so no pass has to count the Host entries first, and several CTAs can share a row: the
// work is (row, segment) units sized by the launcher to cover the grid, so a one-row launch no
// longer prepares its 2048 entries on a single CTA. The order within each part is arbitrary.
// The cursors start at zero; the launch's last CTA clears them.
// With the LRU cache, a Host entry whose page is resident becomes a cached entry, placed with the
// HBM entries (it needs no wait) and stamped with this launch's `stamp`; only misses are claimed.
// Nothing changes residency before the grid barrier, so every unit sees the same hits.
template <typename KTraits, typename Params>
__device__ __forceinline__ void prepare_host_batch_rows(const Params& params, uint32_t stamp) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t PER_THREAD = 8;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t lower = (1u << lane) - 1;
  const uint32_t units = params.num_rows * params.prepare_parts;
  uint32_t* host_cursors = params.state + kHostBatchHostCounts;
  uint32_t* local_cursors = host_batch_local_cursors(params);
#pragma unroll 1
  for (uint32_t unit = blockIdx.y; unit < units; unit += gridDim.y) {
    const uint32_t row = unit / params.prepare_parts;
    const IdType begin = params.kv_indptr[row];
    const uint32_t length = params.kv_indptr[row + 1] - begin;
    const uint32_t part_begin = unit % params.prepare_parts * params.prepare_segment;
    const uint32_t part_end = min(part_begin + params.prepare_segment, length);
#pragma unroll 1
    for (uint32_t offset = part_begin; offset < part_end; offset += PER_THREAD * THREADS) {
      IdType pages[PER_THREAD];
      uint32_t claimed[PER_THREAD];
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const uint32_t j = offset + i * THREADS + tid;
        pages[i] = j < part_end ? params.kv_indices[begin + j] : kHostBatchNoEntry;
      }
      // Negative entries (padding) are dropped; their positions leave a gap between the Host
      // part and the HBM part that resolve_host_batch_slots closes.
      bool dropped = false;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (pages[i] < 0 && pages[i] != kHostBatchNoEntry) {
          pages[i] = kHostBatchNoEntry;
          dropped = true;
        }
      }
      if (__any_sync(0xffffffff, dropped) && lane == 0) params.state[kHostBatchGaps] = 1;
      if (host_batch_caching(params)) {
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          if (pages[i] >= params.host_page_start) {
            const int32_t slot = params.resident[pages[i] - params.host_page_start];
            if (slot >= 0) {
              params.slot_stamp[slot] = stamp;
              pages[i] = host_batch_cached_entry(params, slot);
            }
          }
        }
      }
      // host_slot: 0 free, 1 claiming, (row << kHostBatchRankBits | rank) + 2 claimed.
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        claimed[i] = pages[i] >= params.host_page_start
                         ? atomicCAS(params.host_slot + (pages[i] - params.host_page_start), 0u, 1u)
                         : 2u;
      }
      uint32_t fresh_masks[PER_THREAD], host_masks[PER_THREAD], local_masks[PER_THREAD];
      uint32_t fresh_total = 0, host_total = 0, local_total = 0;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        fresh_masks[i] =
            __ballot_sync(0xffffffff, pages[i] >= params.host_page_start && claimed[i] == 0);
        host_masks[i] = __ballot_sync(0xffffffff, pages[i] >= params.host_page_start);
        // Cached entries are negative; kHostBatchNoEntry pads short passes.
        local_masks[i] = __ballot_sync(
            0xffffffff, pages[i] != kHostBatchNoEntry && pages[i] < params.host_page_start);
        fresh_total += __popc(fresh_masks[i]);
        host_total += __popc(host_masks[i]);
        local_total += __popc(local_masks[i]);
      }
      uint32_t first = 0, host_first = 0, local_first = 0;
      if (lane == 0) {
        if (fresh_total) first = atomicAdd(host_batch_row_claims(params) + row, fresh_total);
        if (host_total) host_first = atomicAdd(host_cursors + row, host_total);
        if (local_total) local_first = atomicAdd(local_cursors + row, local_total);
      }
      first = __shfl_sync(0xffffffff, first, 0);
      host_first = __shfl_sync(0xffffffff, host_first, 0);
      local_first = __shfl_sync(0xffffffff, local_first, 0);
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (fresh_masks[i] >> lane & 1) {
#ifdef FLASHINFER_FAR_EMU
          if (Params::whole_rows && Params::hopper_attention && params.num_rows == 128) {
            const auto sparse_base = params.kv_indptr[params.num_rows];
            const uint32_t rank = first + __popc(fresh_masks[i] & lower);
            params.unique_pages[sparse_base + begin + rank] = pages[i];
          }
#endif
          const uint32_t rank = first + __popc(fresh_masks[i] & lower);
          atomicExch(params.host_slot + (pages[i] - params.host_page_start),
                     (row << kHostBatchRankBits | rank) + 2);
        }
        if (pages[i] >= params.host_page_start) {
          params.remap[begin + host_first + __popc(host_masks[i] & lower)] = pages[i];
        } else if (pages[i] != kHostBatchNoEntry) {
          params.remap[begin + length - 1 - local_first - __popc(local_masks[i] & lower)] = pages[i];
        }
        first += __popc(fresh_masks[i]);
        host_first += __popc(host_masks[i]);
        local_first += __popc(local_masks[i]);
      }
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void prepare_host_batch_rows_hot(const Params& params, uint32_t stamp, uint8_t* smem,
                                                            uint32_t row_first_arg = 0xffffffffu, uint32_t row_end_arg = 0u, uint32_t row_stride_arg = 0u) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t PER_THREAD = Params::flashpipe_attention ? 6 : 8;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t lower = (1u << lane) - 1;
  const uint32_t units = (row_end_arg > 0u) ? row_end_arg : params.num_rows;
  __shared__ uint64_t warp_totals[THREADS / 32];
  __shared__ uint32_t s_counts[2];
  uint32_t* host_cursors = params.state + kHostBatchHostCounts;
  uint32_t* local_cursors = host_batch_local_cursors(params);
  const bool overlap = (row_stride_arg == 0u) && cap_prefix_enabled(params);
  const uint32_t prep_blocks = (row_stride_arg > 0u) ? row_stride_arg : (gridDim.y - (overlap ? 1u : 0u));
  const uint32_t row_first = (row_first_arg != 0xffffffffu) ? row_first_arg : blockIdx.y;
  const bool use_pipe = Params::flashpipe_attention && ((Params::opt_mask & 16u) != 0) &&
                        host_batch_caching(params) && params.cap_opt_prep_pipe;
  const uint32_t pool_key_shift = params.cap_opt_pooled_cache
      ? static_cast<uint32_t>(max(0, 26 - static_cast<int>(__clz(max(32u, params.cache_slots)))))
      : 0u;

  // P2: MTP8 Request-Grouped SMEM Dedup Prepare.
  // Assigns contiguous G rows (8 for B128, 4 for B64) of the same request to one CTA,
  // caching (page -> cached_entry/miss) in a 16K-slot 64-bit SMEM hash table (128 KB).
  // Eliminates ~75% of cold-L2 resident reads, slot_stamp writes, and host_slot atomicCAS.
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 16u) != 0) {
    if (params.cap_opt_req_prep && host_batch_caching(params) && units >= 512u) {
      using Sort = cub::BlockRadixSort<uint32_t, THREADS, PER_THREAD, IdType, 6>;
      constexpr uint32_t kSortBytes = (static_cast<uint32_t>(sizeof(typename Sort::TempStorage)) + 255u) & ~255u;
      constexpr uint32_t HT_SIZE = 16384u;
      constexpr uint32_t HT_MASK = HT_SIZE - 1u;
      constexpr uint64_t kHtEmpty = 0xffffffffffffffffULL;
      static_assert(kSortBytes + HT_SIZE * sizeof(uint64_t) <= 228000u, "SMEM overflow for req_prep HT");
      unsigned long long* ht = reinterpret_cast<unsigned long long*>(smem + kSortBytes);
      const uint32_t G = (units >= 1024u) ? 8u : 4u;
      const uint32_t warp = tid / 32u;

      auto load_kv_row = [&](uint32_t r, IdType& out_begin, uint32_t& out_len,
                             IdType (&out_raw)[PER_THREAD]) {
        out_begin = params.kv_indptr[r];
        out_len = params.kv_indptr[r + 1] - out_begin;
        bool dropped = false;
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          const uint32_t j = i * THREADS + tid;
          if (j < out_len) {
            int32_t v;
            asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(params.kv_indices + out_begin + j));
            if (v < 0) {
              v = kHostBatchNoEntry;
              dropped = true;
            }
            out_raw[i] = v;
          } else {
            out_raw[i] = kHostBatchNoEntry;
          }
        }
        if (__any_sync(0xffffffff, dropped) && lane == 0) params.state[kHostBatchGaps] = 1;
      };

#pragma unroll 1
      for (uint32_t grp = blockIdx.y; grp * G < units; grp += prep_blocks) {
        const uint32_t r_start = grp * G;
        const uint32_t r_end = min(r_start + G, units);
        // Clear 128 KB SMEM hash table (16K x 8B) in ~0.2 us
        uint4* ht4 = reinterpret_cast<uint4*>(ht);
        const uint4 empty4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        for (uint32_t idx = tid; idx < (HT_SIZE / 2u); idx += THREADS) ht4[idx] = empty4;
        __syncthreads();

        IdType cur_begin = 0;
        uint32_t cur_len = 0;
        IdType cur_raw[PER_THREAD];
        load_kv_row(r_start, cur_begin, cur_len, cur_raw);

#pragma unroll 1
        for (uint32_t row = r_start; row < r_end; ++row) {
          const IdType begin = cur_begin;
          const uint32_t length = cur_len;
          const bool not_first = (row > r_start);
          const bool not_last = (row + 1u < r_end);

          IdType pages[PER_THREAD];
          uint32_t claimed[PER_THREAD];
          uint32_t logical_bin[PER_THREAD];
          IdType raw_copy[PER_THREAD];
          uint32_t need_ins_mask = 0u;
          int32_t miss_slots[PER_THREAD];

          // Step B: Read-only SMEM HT probe (rows 1..G-1)
#pragma unroll
          for (uint32_t i = 0; i < PER_THREAD; ++i) {
            const IdType pg = cur_raw[i];
            raw_copy[i] = pg;
            pages[i] = pg;
            claimed[i] = 2u;
            miss_slots[i] = -2;
            logical_bin[i] = params.order_bits ? ((uint32_t(pg) >> (params.order_bits - 1u)) & 31u) : 0u;
            if (pg >= params.host_page_start) {
              bool hit = false;
              if (not_first) {
                const uint32_t key32 = static_cast<uint32_t>(pg);
                uint32_t h = ((key32 * 2654435761u) >> 18u) & HT_MASK;
#pragma unroll
                for (uint32_t pr = 0; pr < 4u; ++pr) {
                  const unsigned long long e = ht[(h + pr) & HT_MASK];
                  if (e == kHtEmpty) break;
                  if (static_cast<uint32_t>(e >> 32) == key32) {
                    pages[i] = static_cast<IdType>(static_cast<uint32_t>(e));
                    hit = true;
                    break;
                  }
                }
              }
              if (!hit) {
                need_ins_mask |= (1u << i);
                miss_slots[i] = __ldg(params.resident + (pg - params.host_page_start));
              }
            }
          }

          // Step C: Stamp resident hits & atomicCAS host misses ONLY for SMEM misses!
#pragma unroll
          for (uint32_t i = 0; i < PER_THREAD; ++i) {
            if ((need_ins_mask >> i) & 1u) {
              const int32_t cs = miss_slots[i];
              if (cs >= 0) {
                params.slot_stamp[cs] = stamp;
                pages[i] = host_batch_cached_entry(params, cs);
              } else {
                claimed[i] = atomicCAS(params.host_slot + (pages[i] - params.host_page_start), 0u, 1u);
              }
            }
          }

          uint32_t fresh_masks[PER_THREAD], host_masks[PER_THREAD], local_masks[PER_THREAD];
          uint32_t fresh_total = 0, host_total = 0, local_total = 0;
#pragma unroll
          for (uint32_t i = 0; i < PER_THREAD; ++i) {
            const bool is_host = pages[i] >= params.host_page_start;
            const bool is_fresh = is_host && claimed[i] == 0u;
            const bool is_local = !is_host && pages[i] != kHostBatchNoEntry;
            fresh_masks[i] = __ballot_sync(0xffffffff, is_fresh);
            host_masks[i] = __ballot_sync(0xffffffff, is_host);
            local_masks[i] = __ballot_sync(0xffffffff, is_local);
            fresh_total += __popc(fresh_masks[i]);
            host_total += __popc(host_masks[i]);
            local_total += __popc(local_masks[i]);
          }
          if (lane == 0) {
            warp_totals[warp] = uint64_t(fresh_total) | (uint64_t(host_total) << 16) |
                                (uint64_t(local_total) << 32);
          }
          __syncthreads();

          // Step D: Race-free SMEM HT insert (all threads finished Step B before __syncthreads above!)
          if (not_last && need_ins_mask) {
#pragma unroll
            for (uint32_t i = 0; i < PER_THREAD; ++i) {
              if ((need_ins_mask >> i) & 1u) {
                const uint32_t key32 = static_cast<uint32_t>(raw_copy[i]);
                const uint32_t val32 = static_cast<uint32_t>(pages[i]);
                const unsigned long long entry = (static_cast<unsigned long long>(key32) << 32) | val32;
                uint32_t h = ((key32 * 2654435761u) >> 18u) & HT_MASK;
#pragma unroll
                for (uint32_t pr = 0; pr < 4u; ++pr) {
                  const uint32_t slot_h = (h + pr) & HT_MASK;
                  const unsigned long long prev = atomicCAS(ht + slot_h, kHtEmpty, entry);
                  if (prev == kHtEmpty || static_cast<uint32_t>(prev >> 32) == key32) break;
                }
              }
            }
          }

          uint64_t prefix = 0;
#pragma unroll
          for (uint32_t w = 0; w < THREADS / 32; ++w) {
            if (w < warp) prefix += warp_totals[w];
          }
          if (tid == 0) {
            uint64_t total = 0;
#pragma unroll
            for (uint32_t w = 0; w < THREADS / 32; ++w) total += warp_totals[w];
            const uint32_t h_cnt = uint32_t((total >> 16) & 65535u);
            const uint32_t l_cnt = uint32_t(total >> 32);
            host_batch_row_claims(params)[row] = uint32_t(total & 65535u);
            host_cursors[row] = h_cnt;
            local_cursors[row] = l_cnt;
            s_counts[0] = h_cnt;
            s_counts[1] = h_cnt + l_cnt;
          }
          uint32_t first = uint32_t(prefix & 65535u);
#pragma unroll
          for (uint32_t i = 0; i < PER_THREAD; ++i) {
            if ((fresh_masks[i] >> lane) & 1u) {
              const uint32_t rank = first + __popc(fresh_masks[i] & lower);
              atomicExch(params.host_slot + (pages[i] - params.host_page_start),
                         (row << kHostBatchRankBits | rank) + 2);
              if (params.cap_opt_pooled_cache) pages[i] |= kHostBatchOwnerBit;
            }
            first += __popc(fresh_masks[i]);
          }
          __syncthreads();
          if (overlap && tid == 0 && row < params.cap_prefix_rows) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
              :: "l"(host_batch_row_completed(params) + row), "r"(stamp) : "memory");
          }

          // Overlap next row's kv_indices load with current row's radix sort!
          if (not_last) {
            load_kv_row(row + 1u, cur_begin, cur_len, cur_raw);
          }

          auto& workspace = *reinterpret_cast<typename Sort::TempStorage*>(smem);
          uint32_t keys[PER_THREAD];
#pragma unroll
          for (int i = 0; i < PER_THREAD; ++i) {
            const auto page = pages[i];
            if (page == kHostBatchNoEntry)
              keys[i] = 34;
            else if (page >= params.host_page_start)
              keys[i] = 0;
            else if (page < 0) {
              const uint32_t cslot = static_cast<uint32_t>(-page - 1);
              keys[i] = 1u + (params.order_bits ? logical_bin[i] : params.cap_opt_pooled_cache
                                  ? min(31u, cslot >> pool_key_shift)
                                  : ((cslot & (params.pool_capacity - 1u)) >> 9));
            } else
              keys[i] = 33;
          }
          Sort(workspace).SortBlockedToStriped(keys, pages, 0, 6);
          const uint32_t host = s_counts[0];
          const uint32_t live = s_counts[1];
#pragma unroll
          for (int i = 0; i < PER_THREAD; ++i) {
            const uint32_t pos = i * THREADS + tid;
            if (pos < live) {
              const uint32_t index = pos < host ? pos : pos + (length - live);
              params.remap[begin + index] = pages[i];
            }
          }
          __syncthreads();
        }
      }
      return;
    }
  }

  auto preload_row = [&](uint32_t r, IdType& out_begin, uint32_t& out_len,
                         IdType (&out_pages)[PER_THREAD], int32_t (&out_slots)[PER_THREAD]) {
    out_begin = params.kv_indptr[r];
    out_len = params.kv_indptr[r + 1] - out_begin;
    bool dropped = false;
#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      const uint32_t j = i * THREADS + tid;
      if (j < out_len) {
        int32_t v;
        asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(params.kv_indices + out_begin + j));
        if (v < 0) {
          v = kHostBatchNoEntry;
          dropped = true;
        }
        out_pages[i] = v;
      } else {
        out_pages[i] = kHostBatchNoEntry;
      }
    }
    if (__any_sync(0xffffffff, dropped) && lane == 0) params.state[kHostBatchGaps] = 1;
#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      out_slots[i] = out_pages[i] >= params.host_page_start
                         ? __ldg(params.resident + (out_pages[i] - params.host_page_start))
                         : -1;
    }
  };

  IdType cur_begin = 0;
  uint32_t cur_len = 0;
  IdType cur_pages[PER_THREAD];
  int32_t cur_slots[PER_THREAD];
  if (use_pipe && row_first < units) {
    preload_row(row_first, cur_begin, cur_len, cur_pages, cur_slots);
  }
#pragma unroll 1
  for (uint32_t row = row_first; row < units; row += prep_blocks) {
    const IdType begin = use_pipe ? cur_begin : params.kv_indptr[row];
    const uint32_t length = use_pipe ? cur_len : (params.kv_indptr[row + 1] - begin);
    const uint32_t part_end = length;
    const uint32_t offset = 0;
    {
      IdType pages[PER_THREAD];
      uint32_t claimed[PER_THREAD];
      uint32_t logical_bin[PER_THREAD];
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i)
        logical_bin[i] = use_pipe && params.order_bits ? (uint32_t(cur_pages[i]) >> (params.order_bits - 1u)) & 31u : 0u;
      if (use_pipe) {
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          pages[i] = cur_pages[i];
          if (cur_slots[i] >= 0) {
            pages[i] = host_batch_cached_entry(params, cur_slots[i]);
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          const uint32_t j = offset + i * THREADS + tid;
          pages[i] = j < part_end ? params.kv_indices[begin + j] : kHostBatchNoEntry;
        }
        bool dropped = false;
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          if (pages[i] < 0 && pages[i] != kHostBatchNoEntry) {
            pages[i] = kHostBatchNoEntry;
            dropped = true;
          }
        }
        if (__any_sync(0xffffffff, dropped) && lane == 0) params.state[kHostBatchGaps] = 1;
        if (host_batch_caching(params)) {
          if constexpr ((Params::opt_mask & 16u) != 0) {
            int32_t slots[PER_THREAD];
#pragma unroll
            for (uint32_t i = 0; i < PER_THREAD; ++i) {
              slots[i] = pages[i] >= params.host_page_start
                             ? __ldg(params.resident + (pages[i] - params.host_page_start))
                             : -1;
            }
#pragma unroll
            for (uint32_t i = 0; i < PER_THREAD; ++i) {
              if (slots[i] >= 0) {
                params.slot_stamp[slots[i]] = stamp;
                pages[i] = host_batch_cached_entry(params, slots[i]);
              }
            }
          } else {
#pragma unroll
            for (uint32_t i = 0; i < PER_THREAD; ++i) {
              if (pages[i] >= params.host_page_start) {
                const int32_t slot = params.resident[pages[i] - params.host_page_start];
                if (slot >= 0) {
                  params.slot_stamp[slot] = stamp;
                  pages[i] = host_batch_cached_entry(params, slot);
                }
              }
            }
          }
        }
      }
      // host_slot: 0 free, 1 claiming, (row << kHostBatchRankBits | rank) + 2 claimed.
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        claimed[i] = pages[i] >= params.host_page_start
                         ? atomicCAS(params.host_slot + (pages[i] - params.host_page_start), 0u, 1u)
                         : 2u;
      }
      uint32_t fresh_masks[PER_THREAD], host_masks[PER_THREAD], local_masks[PER_THREAD];
      uint32_t fresh_total = 0, host_total = 0, local_total = 0;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        fresh_masks[i] =
            __ballot_sync(0xffffffff, pages[i] >= params.host_page_start && claimed[i] == 0);
        host_masks[i] = __ballot_sync(0xffffffff, pages[i] >= params.host_page_start);
        // Cached entries are negative; kHostBatchNoEntry pads short passes.
        local_masks[i] = __ballot_sync(
            0xffffffff, pages[i] != kHostBatchNoEntry && pages[i] < params.host_page_start);
        fresh_total += __popc(fresh_masks[i]);
        host_total += __popc(host_masks[i]);
        local_total += __popc(local_masks[i]);
      }
      const uint32_t warp = tid / 32;
      if (lane == 0) {
        warp_totals[warp] = uint64_t(fresh_total) | (uint64_t(host_total) << 16) |
                            (uint64_t(local_total) << 32);
      }
      __syncthreads();
      uint64_t prefix = 0;
#pragma unroll
      for (uint32_t w = 0; w < THREADS / 32; ++w) {
        if (w < warp) prefix += warp_totals[w];
      }
      if (tid == 0) {
        uint64_t total = 0;
#pragma unroll
        for (uint32_t w = 0; w < THREADS / 32; ++w) total += warp_totals[w];
        const uint32_t h_cnt = uint32_t((total >> 16) & 65535u);
        const uint32_t l_cnt = uint32_t(total >> 32);
        host_batch_row_claims(params)[row] = uint32_t(total & 65535u);
        host_cursors[row] = h_cnt;
        local_cursors[row] = l_cnt;
        s_counts[0] = h_cnt;
        s_counts[1] = h_cnt + l_cnt;
      }
      uint32_t first = uint32_t(prefix & 65535u);
      uint32_t host_first = uint32_t((prefix >> 16) & 65535u);
      uint32_t local_first = uint32_t(prefix >> 32);
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (fresh_masks[i] >> lane & 1) {
#ifdef FLASHINFER_FAR_EMU
          if (Params::whole_rows && Params::hopper_attention && params.num_rows == 128) {
            const auto sparse_base = params.kv_indptr[params.num_rows];
            const uint32_t rank = first + __popc(fresh_masks[i] & lower);
            params.unique_pages[sparse_base + begin + rank] = pages[i];
          }
#endif
          const uint32_t rank = first + __popc(fresh_masks[i] & lower);
          atomicExch(params.host_slot + (pages[i] - params.host_page_start),
                     (row << kHostBatchRankBits | rank) + 2);
          if constexpr (Params::flashpipe_attention) {
            if (params.cap_opt_pooled_cache) pages[i] |= kHostBatchOwnerBit;
          }
        }
        if constexpr (!Params::flashpipe_attention) {
          if (pages[i] >= params.host_page_start) {
            params.remap[begin + host_first + __popc(host_masks[i] & lower)] = pages[i];
          } else if (pages[i] != kHostBatchNoEntry) {
            params.remap[begin + length - 1 - local_first - __popc(local_masks[i] & lower)] = pages[i];
          }
          host_first += __popc(host_masks[i]);
          local_first += __popc(local_masks[i]);
        }
        first += __popc(fresh_masks[i]);
      }
      __syncthreads();
      if (overlap && tid == 0 && row < params.cap_prefix_rows) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
          :: "l"(host_batch_row_completed(params) + row), "r"(stamp) : "memory");
      }
      if constexpr (Params::flashpipe_attention) {
        if (use_pipe && row + prep_blocks < units) {
          preload_row(row + prep_blocks, cur_begin, cur_len, cur_pages, cur_slots);
        }
        using Sort = cub::BlockRadixSort<uint32_t, THREADS, PER_THREAD, IdType, 5>;
        auto& workspace = *reinterpret_cast<typename Sort::TempStorage*>(smem);
        uint32_t keys[PER_THREAD];
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
          const auto page = pages[i];
          if (page == kHostBatchNoEntry)
            keys[i] = 31;
          else if (page >= params.host_page_start)
            keys[i] = 0;
          else if (page < 0) {
            const uint32_t cslot = static_cast<uint32_t>(-page - 1);
            keys[i] = 1u + min(28u, use_pipe && params.order_bits ? logical_bin[i] : params.cap_opt_pooled_cache
                                ? (cslot >> pool_key_shift)
                                : ((cslot & (params.pool_capacity - 1u)) >> 9));
          } else
            keys[i] = 30;
        }
        Sort(workspace).SortBlockedToStriped(keys, pages, 0, 5);
        const uint32_t host = s_counts[0];
        const uint32_t live = s_counts[1];
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
          const uint32_t pos = i * THREADS + tid;
          if (pos < live) {
            // Keep the original packing convention when the input has holes.
            const uint32_t index = pos < host ? pos : pos + (length - live);
            const auto pg = pages[i];
            params.remap[begin + index] = pg;
            if (use_pipe && pos >= host && pg < 0) {
              params.slot_stamp[static_cast<uint32_t>(-pg - 1)] = stamp;
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

// prepare_host_batch_rows without staging (params.stage false, cache on): valid entries are packed
// to the row's front, cached ones are rewritten and stamped, and uncached Host pages stay page ids
// for the attention to read in place. The entry that claims a page (first CAS) is marked with
// kHostBatchOwnerBit, and the row's k-th claim records its entry in claim_entry; the LRU step
// gives it a victim and the attention that loads it copies the page there
// (writeback_host_batch_tile), so no resolve pass over the entries is needed (it took ~100 us at
// 1024 rows of 2048). Eight entries per thread
// per pass overlap the dependent resident/CAS round trips (one per pass took ~225 us there).
template <typename KTraits, typename Params>
__device__ __forceinline__ void prepare_host_batch_rows_in_place(const Params& params,
                                                                 uint32_t stamp) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t PER_THREAD = 8;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t lower = (1u << lane) - 1;
  const uint32_t units = params.num_rows * params.prepare_parts;
#pragma unroll 1
  for (uint32_t unit = blockIdx.y; unit < units; unit += gridDim.y) {
    const uint32_t row = unit / params.prepare_parts;
    const IdType begin = params.kv_indptr[row];
    const uint32_t length = params.kv_indptr[row + 1] - begin;
    const uint32_t part_begin = unit % params.prepare_parts * params.prepare_segment;
    const uint32_t part_end = min(part_begin + params.prepare_segment, length);
#pragma unroll 1
    for (uint32_t offset = part_begin; offset < part_end; offset += PER_THREAD * THREADS) {
      IdType entries[PER_THREAD];
      int32_t slots[PER_THREAD];
      uint32_t valid_masks[PER_THREAD];
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const uint32_t j = offset + i * THREADS + tid;
        entries[i] = j < part_end ? params.kv_indices[begin + j] : -1;
        // Padding (negative input) is dropped. Decided before rewriting: cache slot 0 is -1.
        valid_masks[i] = __ballot_sync(0xffffffff, entries[i] >= 0);
      }
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        slots[i] = entries[i] >= params.host_page_start
                       ? params.resident[entries[i] - params.host_page_start]
                       : -1;
      }
      bool fresh[PER_THREAD];
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        fresh[i] = false;
        if (entries[i] >= params.host_page_start) {
          if (slots[i] >= 0) {
            params.slot_stamp[slots[i]] = stamp;
            entries[i] = host_batch_cached_entry(params, slots[i]);
          } else {
            fresh[i] =
                atomicCAS(params.host_slot + (entries[i] - params.host_page_start), 0u, 1u) == 0;
          }
        }
      }
      uint32_t fresh_masks[PER_THREAD], fresh_total = 0, valid_total = 0;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        fresh_masks[i] = __ballot_sync(0xffffffff, fresh[i]);
        fresh_total += __popc(fresh_masks[i]);
        valid_total += __popc(valid_masks[i]);
      }
      uint32_t first = 0, position = 0;
      if (lane == 0) {
        if (fresh_total) first = atomicAdd(host_batch_row_claims(params) + row, fresh_total);
        if (valid_total) position = atomicAdd(host_batch_local_cursors(params) + row, valid_total);
      }
      first = __shfl_sync(0xffffffff, first, 0);
      position = __shfl_sync(0xffffffff, position, 0);
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (valid_masks[i] >> lane & 1) {
          const uint32_t at = begin + position + __popc(valid_masks[i] & lower);
          if (fresh[i]) {
            params.remap[at] = entries[i] | kHostBatchOwnerBit;
            params.claim_entry[begin + first + __popc(fresh_masks[i] & lower)] = at;
          } else {
            params.remap[at] = entries[i];
          }
        }
        first += __popc(fresh_masks[i]);
        position += __popc(valid_masks[i]);
      }
    }
  }
}

// Exclusive scan of value(i) for i < n into out[i] by one CTA; returns the total.
template <uint32_t THREADS, typename Value>
__device__ __forceinline__ uint32_t host_batch_block_scan(uint32_t n, Value value, uint32_t* out) {
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // Each warp scans a contiguous group of 32 query rows. For at most 1024
  // rows one warp can then scan all group totals, including a partial group.
  if constexpr (THREADS == 384) {
    if (n <= 1024) {
      constexpr uint32_t waves = (1024 + THREADS - 1) / THREADS;
      __shared__ uint32_t group_sums[32], grand_total;
      const uint32_t lane = tid % 32;
      uint32_t local_prefix[waves];
#pragma unroll
      for (uint32_t wave = 0; wave < waves; ++wave) {
        const uint32_t i = wave * THREADS + tid;
        const uint32_t own = i < n ? value(i) : 0;
        uint32_t inc = own;
#pragma unroll
        for (uint32_t step = 1; step < 32; step *= 2) {
          const uint32_t v = __shfl_up_sync(0xffffffffu, inc, step);
          if (lane >= step) inc += v;
        }
        local_prefix[wave] = inc - own;
        if (lane == 31 && i < 1024) group_sums[i / 32] = inc;
      }
      __syncthreads();
      if (tid < 32) {
        const uint32_t own = group_sums[lane];
        uint32_t inc = own;
#pragma unroll
        for (uint32_t step = 1; step < 32; step *= 2) {
          const uint32_t v = __shfl_up_sync(0xffffffffu, inc, step);
          if (lane >= step) inc += v;
        }
        group_sums[lane] = inc - own;
        if (lane == 31) grand_total = inc;
      }
      __syncthreads();
#pragma unroll
      for (uint32_t wave = 0; wave < waves; ++wave) {
        const uint32_t i = wave * THREADS + tid;
        if (i < n) out[i] = group_sums[i / 32] + local_prefix[wave];
      }
      __syncthreads();
      return grand_total;
    }
  }
  __shared__ uint32_t warp_sums[THREADS / 32], carry;
  if (tid == 0) carry = 0;
#pragma unroll 1
  for (uint32_t base = 0; base < n; base += THREADS) {
    const uint32_t i = base + tid;
    const uint32_t count = i < n ? value(i) : 0;
    uint32_t sum = count;
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
      const uint32_t other = __shfl_up_sync(0xffffffff, sum, offset);
      if (tid % 32 >= offset) sum += other;
    }
    if (tid % 32 == 31) warp_sums[tid / 32] = sum;
    __syncthreads();
    uint32_t prefix = carry;
    for (uint32_t w = 0; w < tid / 32; ++w) prefix += warp_sums[w];
    if (i < n) out[i] = prefix + sum - count;
    __syncthreads();
    if (tid == THREADS - 1) carry = prefix + sum;
    __syncthreads();
  }
  return carry;
}

// Count slots available to this step after all resident hits have been protected.
// Fast path: when cold_cand[pid] is valid from the previous epoch, scanning only the <=2040
// cold candidates proves a lower bound >= need_per_pool in ~0.3 us (avoiding the 8 MB scan).
template <uint32_t Threads, typename Params>
__device__ __forceinline__ void count_available_slots(const Params& params, uint32_t epoch,
                                                       uint32_t unique, uint32_t tid,
                                                       uint32_t* scratch,
                                                       uint32_t blk_id = 0xffffffffu,
                                                       uint32_t blk_stride = 0u) {
  const uint32_t count = min(unique, params.staging_capacity);
  if (count == 0u) return;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t need_per_pool = ceil_div(count, params.num_pools);
  const uint32_t target_stamp = epoch + 1u;
  const bool vec4_ok = ((params.pool_capacity & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(params.slot_stamp) & 15u) == 0u);
  auto* const counts = reinterpret_cast<uint32_t*>(params.partial_lse);
  const uint32_t _b0 = (blk_id != 0xffffffffu) ? blk_id : blockIdx.y;
  const uint32_t _bs = (blk_stride > 0u) ? blk_stride : gridDim.y;
  for (uint32_t pool = _b0; pool < params.num_pools; pool += _bs) {
    const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
    const uint32_t base = pid * params.pool_capacity;
    if (params.cap_opt_early_avail && params.pool_capacity >= Threads * 4u) {
      uint32_t available = 0u;
      constexpr uint32_t kChunk = Threads * 4u;  // 384 * 4 = 1536 slots/iter
      const uint4* const st4 = reinterpret_cast<const uint4*>(params.slot_stamp + base);
      for (uint32_t base_i = 0u; base_i < params.pool_capacity; base_i += kChunk) {
        const uint32_t end_i = min(params.pool_capacity, base_i + kChunk);
        if (vec4_ok) {
          const uint32_t idx4 = (base_i >> 2u) + tid;
          if (idx4 < (end_i >> 2u)) {
            const uint4 v = __ldg(st4 + idx4);
            available += (v.x != target_stamp) + (v.y != target_stamp) +
                         (v.z != target_stamp) + (v.w != target_stamp);
          }
        } else {
          for (uint32_t i = base_i + tid; i < end_i; i += Threads) {
            available += (__ldg(params.slot_stamp + base + i) != target_stamp);
          }
        }
        uint32_t warp_a = available;
        for (int d = 16; d; d >>= 1) warp_a += __shfl_down_sync(0xffffffffu, warp_a, d);
        if (lane == 0u) scratch[warp] = warp_a;
        __syncthreads();
        if (tid == 0u) {
          uint32_t sum = 0u;
          for (uint32_t w = 0u; w < Threads / 32u; ++w) sum += scratch[w];
          scratch[Threads / 32u] = sum;
          if (sum >= need_per_pool || end_i >= params.pool_capacity) {
            counts[pool] = (end_i >= params.pool_capacity) ? sum : (sum | 0x80000000u);
            atomicMin(counts + params.num_pools, sum);
          }
        }
        __syncthreads();
        if (scratch[Threads / 32u] >= need_per_pool) break;
      }
      continue;
    }
    uint32_t available = 0u;
    if (vec4_ok) {
      const uint4* const st4 = reinterpret_cast<const uint4*>(params.slot_stamp + base);
      const uint32_t c4 = params.pool_capacity >> 2u;
      for (uint32_t i4 = tid; i4 < c4; i4 += Threads) {
        const uint4 v = __ldg(st4 + i4);
        available += (v.x != target_stamp) + (v.y != target_stamp) +
                     (v.z != target_stamp) + (v.w != target_stamp);
      }
    } else {
      for (uint32_t i = tid; i < params.pool_capacity; i += Threads) {
        available += (__ldg(params.slot_stamp + base + i) != target_stamp);
      }
    }
    for (int d = 16; d; d >>= 1) available += __shfl_down_sync(0xffffffffu, available, d);
    if (lane == 0u) scratch[warp] = available;
    __syncthreads();
    if (tid == 0u) {
      uint32_t sum = 0u;
      for (uint32_t w = 0u; w < Threads / 32u; ++w) sum += scratch[w];
      counts[pool] = sum;
      atomicMin(counts + params.num_pools, sum);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ int32_t await_cache_slot(const int32_t* ptr) {
  int32_t result;
  do {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(result) : "l"(ptr) : "memory");
    if (result == -2) __nanosleep(32);
  } while (result == -2);
  return result;
}

// After the grid barrier: turn each Host entry's page id into its staging slot, -(slot + 1), and
// let claiming rows record the page of each slot. Every CTA scans the per-row claim counts into
// shared memory itself, which saves a grid barrier. Returns the number of unique Host pages.
template <typename KTraits, typename Params>
__device__ __forceinline__ uint32_t resolve_host_batch_slots(const Params& params, uint8_t* smem,
                                                             uint32_t blk_id = 0xffffffffu, uint32_t blk_stride = 0u) {
  const uint32_t _rbid = (blk_id != 0xffffffffu) ? blk_id : blockIdx.y;
  const uint32_t _rstride = (blk_stride > 0u) ? blk_stride : gridDim.y;
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  uint32_t* row_base = reinterpret_cast<uint32_t*>(smem);
  const uint32_t* row_claims = host_batch_row_claims(params);
  const uint32_t unique = host_batch_block_scan<THREADS>(
      params.num_rows, [&](uint32_t row) { return row_claims[row]; }, row_base);
  // No Host page anywhere: nothing to rewrite, and no Host items to list. The caller then skips
  // the second grid barrier and the fetch entirely.
  if (unique == 0) return 0;
#ifdef FLASHINFER_FAR_EMU
  const uint32_t count = min(unique, params.staging_capacity);
  const uint32_t rounds = params.fetch_ctas <= 8 ? 3 : 1;
  const uint32_t packet_rows = cap_prefix_enabled(params) ? kHostBatchFetchRows :
      count < rounds * params.fetch_ctas * kHostBatchFetchRows ? kHostBatchMinFetchRows :
                                                               kHostBatchFetchRows;
  const bool preposted = can_post_fifo(params, count, packet_rows);
  if (preposted && _rbid == 0 && tid == 0) {
    // The prepare barrier made every source descriptor available in the sparse
    // per-row lists. Link reservations can start before rewriting query indices.
    post_marked_fifo(params, packet_rows, count, params.state[kHostBatchEpoch]);
  }
#endif
  // Same (row, segment) units as the prepare step, so a few rows still spread over the grid. In
  // place with the cache, prepare already marked the claiming entries (no page ids to resolve).
  // One CTA resolves and orders a small batch's row. The attention loop
  // walks rows backwards, so the first packets to arrive belong at the end.
  const bool order_arrivals = !params.cap_opt_pooled_cache && Params::whole_rows && params.num_rows <= 128 &&
                              unique <= params.staging_capacity;
  const uint32_t parts = order_arrivals ? 1 : params.prepare_parts;
  const uint32_t units = host_batch_writes_back(params) ? 0 : params.num_rows * parts;
  const bool par_res = Params::flashpipe_attention && (Params::opt_mask & 32u) != 0 &&
                       params.stage && !order_arrivals && parts == 1u &&
                       (params.cap_row_prep || cap_prefix_enabled(params));
  if (par_res && units > 0) {
    if constexpr (Params::flashpipe_attention && THREADS == 384) {
      constexpr uint32_t GTHREADS = 128;
      constexpr uint32_t NGROUPS = THREADS / GTHREADS;
      constexpr uint32_t UNROLL = 4;
      const uint32_t grp = tid / GTHREADS;
      const uint32_t gtid = tid % GTHREADS;
      const bool caching = host_batch_caching(params);
      for (uint32_t w = grp; ; w += NGROUPS) {
        const uint32_t row = _rbid + w * _rstride;
        if (row >= units) break;
        const uint32_t host = params.state[kHostBatchHostCounts + row];
        if (host == 0) continue;
        const IdType begin = params.kv_indptr[row];
        const uint32_t rpool = caching ? params.row_pool[row] : 0u;
        for (uint32_t base_j = 0; base_j < host; base_j += UNROLL * GTHREADS) {
          IdType pgs[UNROLL];
          uint32_t claims[UNROLL];
#pragma unroll
          for (uint32_t u = 0; u < UNROLL; ++u) {
            const uint32_t j = base_j + u * GTHREADS + gtid;
            pgs[u] = j < host ? __ldg(params.remap + begin + j) : 0;
          }
#pragma unroll
          for (uint32_t u = 0; u < UNROLL; ++u) {
            const uint32_t j = base_j + u * GTHREADS + gtid;
            const IdType clean_pg = pgs[u] & ~kHostBatchOwnerBit;
            claims[u] = j < host ? (__ldg(params.host_slot + (clean_pg - params.host_page_start)) - 2u) : 0u;
          }
#pragma unroll
          for (uint32_t u = 0; u < UNROLL; ++u) {
            const uint32_t j = base_j + u * GTHREADS + gtid;
            if (j < host) {
              const bool is_first_claim = (pgs[u] & kHostBatchOwnerBit) != 0;
              const IdType clean_pg = pgs[u] & ~kHostBatchOwnerBit;
              const uint32_t owner = claims[u] >> kHostBatchRankBits;
              const uint32_t slot = row_base[owner] + (claims[u] & ((1u << kHostBatchRankBits) - 1));
              if (owner == row) {
                params.unique_pages[slot] = clean_pg;
                if (caching && slot < params.staging_capacity) {
                  if (params.cache_only) {
                    // Only the lane which won the claim initializes the descriptor.
                    if (is_first_claim) params.victim_of[slot] = -2;
                  } else if (params.cap_opt_pooled_cache) {
                    if (is_first_claim) {
                      const uint32_t rel = static_cast<uint32_t>(clean_pg - params.host_page_start);
                      const uint32_t h = ((rel ^ (rel >> 16)) * 2654435761u) >> 16;
                      const uint32_t shard = (params.num_pools & (params.num_pools - 1u)) == 0u
                          ? (h & (params.num_pools - 1u)) : (h % params.num_pools);
                      params.slot_pool[slot] = static_cast<int32_t>(shard);
                      uint32_t* sc = reinterpret_cast<uint32_t*>(params.partial_lse);
                      uint32_t* ss = reinterpret_cast<uint32_t*>(params.partial_o);
                      const uint32_t max_sstride = (params.partial_capacity * 16384u) / max(1u, params.num_pools);
                      const uint32_t sstride = min(min(params.staging_capacity, max_sstride), 4096u);
                      const uint32_t srank = atomicAdd(sc + shard * 32u, 1u);
                      if (srank < sstride) {
                        ss[shard * sstride + srank] = slot;
                      } else {
                        params.victim_of[slot] = -1;
                      }
                    }
                  } else {
                    params.slot_pool[slot] = rpool;
                  }
                }
              }
              const IdType out_val = slot < params.staging_capacity
                                         ? host_batch_staged_entry(params, slot)
                                         : clean_pg;
              if (params.cap_opt_rev_host && host <= 2048u) {
                IdType* s_rev = reinterpret_cast<IdType*>(smem + 16384u) + grp * 2048u;
                s_rev[j] = out_val;
              } else if (slot < params.staging_capacity) {
                params.remap[begin + j] = out_val;
              }
            }
          }
        }
        if (params.cap_opt_rev_host && host <= 2048u) {
          const uint32_t bar_id = grp + 2u;
          asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
          const IdType* s_rev = reinterpret_cast<const IdType*>(smem + 16384u) + grp * 2048u;
          for (uint32_t j = gtid; j < host; j += GTHREADS) {
            params.remap[begin + j] = s_rev[host - 1u - j];
          }
          asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
        }
      }
    } else {
      constexpr uint32_t NUM_WARPS = THREADS / 32;
      const uint32_t warp = tid / 32;
      const uint32_t lane = tid % 32;
      for (uint32_t w = warp; ; w += NUM_WARPS) {
        const uint32_t row = blockIdx.y + w * gridDim.y;
        if (row >= units) break;
        const uint32_t host = params.state[kHostBatchHostCounts + row];
        if (host == 0) continue;
        const IdType begin = params.kv_indptr[row];
        for (uint32_t j = lane; j < host; j += 32) {
          const IdType page = __ldg(params.remap + begin + j);
          const uint32_t claim = __ldg(params.host_slot + (page - params.host_page_start)) - 2;
          const uint32_t owner = claim >> kHostBatchRankBits;
          const uint32_t slot = row_base[owner] + (claim & ((1u << kHostBatchRankBits) - 1));
          if (owner == row) {
            params.unique_pages[slot] = page;
            if (host_batch_caching(params) && slot < params.staging_capacity) {
              params.slot_pool[slot] = params.row_pool[row];
            }
          }
          if (slot < params.staging_capacity) {
            params.remap[begin + j] = host_batch_staged_entry(params, slot);
          }
        }
      }
    }
  }
#pragma unroll 1
  for (uint32_t unit = par_res ? units : blockIdx.y; unit < units; unit += gridDim.y) {
    const uint32_t row = unit / parts;
    const IdType begin = params.kv_indptr[row];
    // Host entries fill each row's leading positions, or anywhere when not staging.
    const uint32_t host = params.stage ? params.state[kHostBatchHostCounts + row]
                                       : host_batch_row_len(params, row);
    const uint32_t part_begin = unit % parts * params.prepare_segment;
    const uint32_t part_end = order_arrivals ? host : min(part_begin + params.prepare_segment, host);
#pragma unroll 1
    for (uint32_t j = part_begin + tid; j < part_end; j += THREADS) {
      const IdType page = params.remap[begin + j];
      if (!params.stage && page < params.host_page_start) continue;
      const uint32_t claim = params.host_slot[page - params.host_page_start] - 2;
      const uint32_t owner = claim >> kHostBatchRankBits;
      const uint32_t slot = row_base[owner] + (claim & ((1u << kHostBatchRankBits) - 1));
      if (owner == row) {
#ifdef FLASHINFER_FAR_EMU
        if (preposted && params.num_rows == 128) {
          const auto sparse_base = params.kv_indptr[params.num_rows];
          const uint32_t rank = claim & ((1u << kHostBatchRankBits) - 1);
          params.unique_pages[slot] = params.unique_pages[sparse_base + begin + rank];
        } else
#endif
        {
          params.unique_pages[slot] = page;
        }
        // (In place with the cache prepare already marked the claims; this loop does not run.)
        if (host_batch_caching(params) && slot < params.staging_capacity) {
          params.slot_pool[slot] = params.row_pool[row];
        }
      }
      if (params.stage && slot < params.staging_capacity) {
        params.remap[begin + j] = host_batch_staged_entry(params, slot);
      }
    }
    if constexpr (Params::flashpipe_attention) {
      // The row-per-CTA prepare path emits the buckets itself.
      if (!params.cap_row_prep && !cap_prefix_enabled(params)) {
        constexpr int ENTRIES = 6;
        using Sort = cub::BlockRadixSort<uint32_t, THREADS, ENTRIES, IdType>;
        using Mem = typename Sort::TempStorage;
        const uint32_t hot = host_batch_local_cursors(params)[row];
        const uint32_t hot_start = params.kv_indptr[row + 1] - hot;
        // The claim prefix is still needed by the subsequent rows.
        auto& workspace = *reinterpret_cast<Mem*>(
            smem + round_up(params.num_rows * sizeof(uint32_t), alignof(Mem)));
        uint32_t buckets[ENTRIES];
        IdType entries[ENTRIES];
  #pragma unroll
        for (int i = 0; i < ENTRIES; ++i) {
          const uint32_t pos = tid * ENTRIES + i;
          const IdType page = pos < hot ? params.remap[hot_start + pos] : 0;
          entries[i] = page;
          // Each request owns a contiguous set of cache slots. Keep nearby
          // 576 KiB runs close across its successive query positions.
          buckets[i] = pos >= hot ? 63u : page < 0 ? ((-page - 1) & 16383) >> 9 : 32u;
        }
        Sort(workspace).SortBlockedToStriped(buckets, entries, 0, 6);
  #pragma unroll
        for (int i = 0; i < ENTRIES; ++i) {
          const uint32_t pos = uint32_t(i) * THREADS + tid;
          if (pos < hot) params.remap[hot_start + pos] = entries[i];
        }
        __syncthreads();
      }
    }
    if constexpr (!Params::flashpipe_attention) if (order_arrivals && host > 1 && host <= 2048) {
      using Sort = cub::BlockRadixSort<uint32_t, Params::hopper_attention ? 256 : 32,
          8, cub::NullType, 4, true, cub::BLOCK_SCAN_WARP_SCANS,
          cudaSharedMemBankSizeFourByte, Params::hopper_attention ? 1 : 4,
          Params::hopper_attention ? 1 : 2>;
      auto& temp = *reinterpret_cast<typename Sort::TempStorage*>(
          smem + round_up(params.num_rows * 4u, 128u));
      const uint32_t ceiling = params.staging_capacity;
      uint32_t keys[8];
      __syncthreads();
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t j = tid * 8 + i;
        keys[i] = j < host ? ceiling - 1 -
            (static_cast<uint32_t>(-params.remap[begin + j] - 1) - params.cache_slots) : ceiling;
      }
      Sort(temp).Sort(keys, 0, 32 - __clz(ceiling));
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t j = tid * 8 + i;
        if (j < host) params.remap[begin + j] = host_batch_staged_entry(params, ceiling - 1 - keys[i]);
      }
      __syncthreads();
    }

  }
  if (params.cache_only) return unique;
  // CTA 0 lists the Host items of the tail rows, and publishes the row bases that delimit each
  // LRU pool's staged pages.
  if (blockIdx.y == 0) {
    if (host_batch_caching(params)) {
      for (uint32_t row = tid; row < params.num_rows; row += THREADS) {
        params.row_slot_base[row] = row_base[row];
      }
      if (tid == 0) params.row_slot_base[params.num_rows] = unique;
    }
    const uint32_t max_items = host_batch_max_host_items(params);
    const uint32_t tail_rows = params.num_rows - params.full_rows;
    uint32_t* host_items = host_batch_host_items(params) + params.full_rows;
    const auto items = [&](uint32_t t) {
      return host_batch_host_chunks<KTraits::CTA_TILE_KV>(
                 host_batch_split_host(params, params.full_rows + t), max_items,
                 params.host_item_entries)
                 .x *
             params.num_head_tiles;
    };
    const uint32_t total = host_batch_block_scan<THREADS>(tail_rows, items, host_items);
    if (tid == 0) host_batch_host_items(params)[params.num_rows] = total;
    __threadfence_block();
    __syncthreads();
    uint32_t* item_rows = host_batch_host_item_rows(params);
    // A warp per tail row.
#pragma unroll 1
    for (uint32_t t = tid / 32; t < tail_rows; t += THREADS / 32) {
      const uint32_t first = host_items[t], count = items(t);
      for (uint32_t k = tid % 32; k < count; k += 32) item_rows[first + k] = params.full_rows + t;
    }
  }
  return unique;
}

// After the grid barrier, when prepare dropped padding: a staged row holds its Host entries at
// [0, host), its HBM entries at [length - local, length) and a gap of dropped positions between.
// Move the HBM entries that lie at or past host + local into the gap, so the row's valid entries
// are [0, host + local) (see host_batch_row_len). Holes and movers are disjoint ranges of equal
// size, so the copy needs no ordering. Rows without padding have no gap and copy nothing.
template <typename KTraits, typename Params>
__device__ __forceinline__ void compact_host_batch_rows(const Params& params) {
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#pragma unroll 1
  for (uint32_t row = blockIdx.y; row < params.num_rows; row += gridDim.y) {
    const auto begin = params.kv_indptr[row];
    const uint32_t length = params.kv_indptr[row + 1] - begin;
    const uint32_t host = params.state[kHostBatchHostCounts + row];
    const uint32_t local = host_batch_local_cursors(params)[row];
    const uint32_t valid = host + local;
    if (valid == length) continue;
    const uint32_t local_begin = length - local;
    const uint32_t holes = min(valid, local_begin) - host;
    const uint32_t movers = max(valid, local_begin);
    for (uint32_t k = tid; k < holes; k += THREADS) {
      params.remap[begin + host + k] = params.remap[begin + movers + k];
    }
  }
}

// Staging slots per fetch chunk, the same on every CTA (unique is grid-uniform). With at most
// eight fetch CTAs, keep 16-row chunks below three rounds of 64-row chunks: this lets the first
// pages arrive early on PCIe. More fetch CTAs supply enough concurrent reads to use 64-row chunks
// after one round. Small batches with more than eight fetch CTAs switch as soon as 16-row chunks
// would take a second round: avoiding that extra dependent wait matters on high-latency links.
// Larger batches keep the 64-row-per-CTA threshold to sustain transfer/attention overlap.
template <bool ROW_MERGE, typename Params>
__device__ __forceinline__ uint32_t host_batch_fetch_rows(const Params& params, uint32_t unique) {
#ifdef FLASHINFER_FAR_EMU
  if (cap_prefix_enabled(params)) return kHostBatchFetchRows;
#endif
  const uint32_t count = params.stage ? min(unique, params.staging_capacity) : unique;
  const uint32_t rounds = params.fetch_ctas <= 8 ? 3 : 1;
  if constexpr (ROW_MERGE) {
    const uint32_t threshold = params.fetch_ctas <= 8
                                   ? rounds * params.fetch_ctas * kHostBatchFetchRows
                                   : params.fetch_ctas * kHostBatchMinFetchRows + 1;
    return count < threshold ? kHostBatchMinFetchRows : kHostBatchFetchRows;
  } else {
    return count < rounds * params.fetch_ctas * kHostBatchFetchRows ? kHostBatchMinFetchRows
                                                                 : kHostBatchFetchRows;
  }
}

// Prepare has finished every resident lookup before the fetch starts. The staging path may
// therefore bind a selected victim here, after releasing the staged bytes to attention, instead
// of putting these dependent map loads/stores on the LRU item's critical path.
template <typename Params>
__device__ __forceinline__ void bind_host_batch_staged_slot(const Params& params, uint32_t staged,
                                                           int32_t victim) {
  if (victim < 0) return;
  const auto page = params.unique_pages[staged];
  const int32_t evicted = params.slot_page[victim];
  if (evicted >= 0) params.resident[evicted - params.host_page_start] = -1;
  params.resident[page - params.host_page_start] = victim;
  params.slot_page[victim] = page;
}

#ifdef FLASHINFER_FAR_EMU
// Separate TMA helper so its state does not increase register pressure on the register path.

template <typename Params>
__device__ __forceinline__ bool host_batch_use_async_meta(const Params& params, uint32_t unique, uint32_t epoch) {
  if constexpr (!Params::k_cache_only_static || Params::k_persist_prep_static) {
    return false;
  } else {
    if (!params.cap_opt_async_meta || !params.cap_opt_fast_lru || params.cap_warp_host != 4 ||
        epoch == 0u || unique == 0u || params.state[kHostBatchGaps] != 0u) return false;
    const uint32_t count = min(unique, params.staging_capacity);
    const uint32_t need_per_pool = (count > 0u && params.num_pools > 0u) ? ceil_div(count, params.num_pools) : 0u;
    if (need_per_pool > 512u) return false;
    if (static_cast<uint64_t>(params.num_pools) * 4096u >
        static_cast<uint64_t>(params.partial_capacity) * 16384u) return false;
    const uint32_t min_rem = reinterpret_cast<const uint32_t*>(params.partial_lse)[256u + 14u];
    return min_rem >= need_per_pool + 256u;
  }
}

template <typename Params>
__device__ __forceinline__ void warp_async_meta_phase(const Params& params, uint32_t unique,
                                                      uint32_t epoch, uint32_t movers,
                                                      uint32_t mover_id, uint8_t* scratch) {
  if constexpr (!Params::k_cache_only_static) {
    return;
  } else {
    using IdType = typename Params::IdType;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t stamp = epoch + 1u;
    const uint32_t count = min(unique, params.staging_capacity);
    if (count == 0u) return;
    uint32_t* const ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
    uint32_t* const counts = reinterpret_cast<uint32_t*>(params.partial_lse);

    // Step 0: Wait for CTA 0 to publish row_slot_base[0..num_rows]
    if (lane == 0u) {
      while (host_batch_ld_acquire(ctrl + 0) != stamp) __nanosleep(16);
    }
    __syncwarp();

    // Step 1: Warp-parallel resolve + zero-SMEM two-ended reverse
    const uint32_t num_rows = params.num_rows;
    for (;;) {
      const uint32_t raw_r = (lane == 0u) ? atomicAdd(ctrl + 1, 1u) : 0u;
      const uint32_t row = __shfl_sync(0xffffffffu, raw_r, 0);
      if (row >= num_rows) break;
      const uint32_t host = params.state[kHostBatchHostCounts + row];
      if (host == 0u) continue;
      const IdType begin = params.kv_indptr[row];
      const bool rev = params.cap_opt_rev_host && host <= 2048u;
      if (rev) {
        const uint32_t half = (host + 1u) >> 1u;
        for (uint32_t j = lane; j < half; j += 32u) {
          const uint32_t k = host - 1u - j;
          const IdType pg_lo = params.remap[begin + j];
          const bool first_lo = (pg_lo & kHostBatchOwnerBit) != 0;
          const IdType clean_lo = pg_lo & ~kHostBatchOwnerBit;
          const uint32_t claim_lo = params.host_slot[clean_lo - params.host_page_start] - 2u;
          const uint32_t own_lo = claim_lo >> kHostBatchRankBits;
          const uint32_t slot_lo = params.row_slot_base[own_lo] + (claim_lo & ((1u << kHostBatchRankBits) - 1u));
          if (own_lo == row) {
            params.unique_pages[slot_lo] = clean_lo;
            if (first_lo && slot_lo < params.staging_capacity) params.victim_of[slot_lo] = -2;
          }
          const IdType out_lo = slot_lo < params.staging_capacity
                                    ? host_batch_staged_entry(params, slot_lo) : clean_lo;
          if (j < k) {
            const IdType pg_hi = params.remap[begin + k];
            const bool first_hi = (pg_hi & kHostBatchOwnerBit) != 0;
            const IdType clean_hi = pg_hi & ~kHostBatchOwnerBit;
            const uint32_t claim_hi = params.host_slot[clean_hi - params.host_page_start] - 2u;
            const uint32_t own_hi = claim_hi >> kHostBatchRankBits;
            const uint32_t slot_hi = params.row_slot_base[own_hi] + (claim_hi & ((1u << kHostBatchRankBits) - 1u));
            if (own_hi == row) {
              params.unique_pages[slot_hi] = clean_hi;
              if (first_hi && slot_hi < params.staging_capacity) params.victim_of[slot_hi] = -2;
            }
            const IdType out_hi = slot_hi < params.staging_capacity
                                      ? host_batch_staged_entry(params, slot_hi) : clean_hi;
            params.remap[begin + j] = out_hi;
            params.remap[begin + k] = out_lo;
          } else {
            params.remap[begin + j] = out_lo;
          }
        }
      } else {
        for (uint32_t j = lane; j < host; j += 32u) {
          const IdType pg = params.remap[begin + j];
          const bool is_first = (pg & kHostBatchOwnerBit) != 0;
          const IdType clean_pg = pg & ~kHostBatchOwnerBit;
          const uint32_t claim = params.host_slot[clean_pg - params.host_page_start] - 2u;
          const uint32_t owner = claim >> kHostBatchRankBits;
          const uint32_t slot = params.row_slot_base[owner] + (claim & ((1u << kHostBatchRankBits) - 1u));
          if (owner == row) {
            params.unique_pages[slot] = clean_pg;
            if (is_first && slot < params.staging_capacity) params.victim_of[slot] = -2;
          }
          const IdType out_val = slot < params.staging_capacity
                                     ? host_batch_staged_entry(params, slot) : clean_pg;
          if (slot < params.staging_capacity || is_first) params.remap[begin + j] = out_val;
        }
      }
    }
    // Signal resolve_done (ctrl[3] = stamp) when all M mover warps finish resolve
    __syncwarp();
    if (lane == 0u) {
      __threadfence();
      if (atomicAdd(ctrl + 2, 1u) + 1u == movers) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 3), "r"(stamp) : "memory");
      }
    }

    // Step 2: Warp-parallel count_available_slots
    const uint32_t num_pools = params.num_pools;
    const uint32_t capacity = params.pool_capacity;
    const uint32_t need_per_pool = ceil_div(count, num_pools);
    constexpr uint32_t kCandStride = 4096u;
    constexpr uint32_t kCandCap = 4088u;
    const bool cand_enabled = params.cap_opt_fast_lru &&
        (static_cast<uint64_t>(num_pools) * kCandStride <=
         static_cast<uint64_t>(params.partial_capacity) * 16384u);
    const bool cand_ok = cand_enabled && epoch > 0u;

    for (;;) {
      const uint32_t raw_p = (lane == 0u) ? atomicAdd(ctrl + 4, 1u) : 0u;
      const uint32_t pool = __shfl_sync(0xffffffffu, raw_p, 0);
      if (pool >= num_pools) break;
      const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
      const uint32_t base = pid * capacity;
      bool proved_fast = false;
      if (cand_ok) {
        uint32_t* rec = reinterpret_cast<uint32_t*>(params.partial_o) + pid * kCandStride;
        if (rec[0] == epoch) {
          const uint32_t head = rec[1];
          const uint32_t len = rec[2];
          const uint32_t t_hi = rec[3];
          const uint32_t rem = len > head ? (len - head) : 0u;
          if (rem >= need_per_pool) {
            uint32_t fast_avail = 0u;
            for (uint32_t j = lane; j < rem; j += 32u) {
              fast_avail += params.slot_stamp[base + rec[4u + head + j]] <= t_hi;
            }
            for (int d = 16; d; d >>= 1) fast_avail += __shfl_down_sync(0xffffffffu, fast_avail, d);
            fast_avail = __shfl_sync(0xffffffffu, fast_avail, 0);
            if (fast_avail >= need_per_pool) {
              if (lane == 0u) {
                counts[pool] = fast_avail;
                atomicMin(counts + num_pools, fast_avail);
              }
              proved_fast = true;
            } else {
              if (lane == 0u) rec[0] = 0u;
            }
          } else {
            if (lane == 0u) rec[0] = 0u;
          }
        }
      }
      if (proved_fast) continue;
      if (params.cap_opt_early_avail && capacity >= 512u) {
        uint32_t avail = 0u;
        constexpr uint32_t kChunk = 512u;
        for (uint32_t base_i = 0u; base_i < capacity; base_i += kChunk) {
          const uint32_t end_i = min(capacity, base_i + kChunk);
          for (uint32_t i = base_i + lane; i < end_i; i += 32u)
            avail += params.slot_stamp[base + i] != stamp;
          uint32_t sum = avail;
          for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
          sum = __shfl_sync(0xffffffffu, sum, 0);
          if (sum >= need_per_pool || end_i >= capacity) {
            if (lane == 0u) {
              counts[pool] = (end_i >= capacity) ? sum : (sum | 0x80000000u);
              atomicMin(counts + num_pools, sum);
            }
            break;
          }
        }
      } else {
        uint32_t avail = 0u;
        for (uint32_t i = lane; i < capacity; i += 32u)
          avail += params.slot_stamp[base + i] != stamp;
        for (int d = 16; d; d >>= 1) avail += __shfl_down_sync(0xffffffffu, avail, d);
        if (lane == 0u) {
          counts[pool] = avail;
          atomicMin(counts + num_pools, avail);
        }
      }
    }

    // Barrier avail_done (ctrl[6] = stamp) AND wait for resolve_done (ctrl[3] = stamp)
    __syncwarp();
    if (lane == 0u) {
      __threadfence();
      if (atomicAdd(ctrl + 5, 1u) + 1u == movers) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 6), "r"(stamp) : "memory");
      }
      while (host_batch_ld_acquire(ctrl + 6) != stamp) __nanosleep(16);
      while (host_batch_ld_acquire(ctrl + 3) != stamp) __nanosleep(16);
    }
    __syncwarp();

    // Overfull fallback: if early_avail triggered and min avail < need_per_pool, recount truncated pools
    const bool stripe = counts[num_pools] >= need_per_pool;
    if (params.cap_opt_early_avail && !stripe) {
      for (;;) {
        const uint32_t raw_p = (lane == 0u) ? atomicAdd(ctrl + 7, 1u) : 0u;
        const uint32_t pool = __shfl_sync(0xffffffffu, raw_p, 0);
        if (pool >= num_pools) break;
        if (counts[pool] & 0x80000000u) {
          const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
          const uint32_t base = pid * capacity;
          uint32_t avail = 0u;
          for (uint32_t i = lane; i < capacity; i += 32u)
            avail += params.slot_stamp[base + i] != stamp;
          for (int d = 16; d; d >>= 1) avail += __shfl_down_sync(0xffffffffu, avail, d);
          if (lane == 0u) counts[pool] = avail;
        }
      }
      __syncwarp();
      if (lane == 0u) {
        __threadfence();
        if (atomicAdd(ctrl + 8, 1u) + 1u == movers) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 9), "r"(stamp) : "memory");
        }
        while (host_batch_ld_acquire(ctrl + 9) != stamp) __nanosleep(16);
      }
      __syncwarp();
    }

    // Step 3: Warp-parallel exact LRU (Fast O(miss) cand_rec path + 512-bin SMEM fallback)
    uint32_t* const s_hist = reinterpret_cast<uint32_t*>(scratch + 384u);      // 512 * 4 = 2048 B
    uint32_t* const s_bin_cur = reinterpret_cast<uint32_t*>(scratch + 2432u); // 512 * 4 = 2048 B
    for (;;) {
      const uint32_t raw_p = (lane == 0u) ? atomicAdd(ctrl + 10, 1u) : 0u;
      const uint32_t pool = __shfl_sync(0xffffffffu, raw_p, 0);
      if (pool >= num_pools) break;
      const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
      const uint32_t base = pid * capacity;
      const uint32_t* stamps = params.slot_stamp + base;
      uint32_t* cand_rec = cand_enabled
          ? (reinterpret_cast<uint32_t*>(params.partial_o) + pid * kCandStride) : nullptr;

      uint32_t first, last;
      if (stripe) {
        first = 0u;
        last = count / num_pools + uint32_t(pool < count % num_pools);
      } else {
        uint32_t before = 0u, total = 0u;
        for (uint32_t p = lane; p < num_pools; p += 32u) {
          const uint32_t n = counts[p];
          total += n;
          if (p < pool) before += n;
        }
        for (int d = 16; d; d >>= 1) {
          total += __shfl_down_sync(0xffffffffu, total, d);
          before += __shfl_down_sync(0xffffffffu, before, d);
        }
        total = __shfl_sync(0xffffffffu, total, 0);
        before = __shfl_sync(0xffffffffu, before, 0);
        const uint32_t take = min(count, total);
        first = total ? static_cast<uint32_t>(uint64_t(before) * take / total) : 0u;
        last = total ? static_cast<uint32_t>(uint64_t(before + counts[pool]) * take / total) : 0u;
        for (uint32_t i = take + pool * 32u + lane; i < count; i += num_pools * 32u) {
          asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(params.victim_of + i), "r"(-1) : "memory");
        }
      }

      if (first == last) {
        if (lane == 0u) {
          if (cand_enabled && epoch > 0u && cand_rec[0] == epoch) cand_rec[0] = stamp;
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(params.pool_flags + pool), "r"(stamp) : "memory");
        }
        continue;
      }

      // Fast O(miss) exact LRU path (guaranteed >= need valid slots when cand_rec[0] == epoch)
      if (cand_enabled && stripe && epoch > 0u && cand_rec[0] == epoch) {
        const uint32_t need = last - first;
        const uint32_t head = cand_rec[1];
        const uint32_t len = cand_rec[2];
        const uint32_t t_hi = cand_rec[3];
        const uint32_t rem = len > head ? (len - head) : 0u;
        if (rem >= need) {
          uint32_t found = 0u;
          for (uint32_t j = 0u; j < rem && found < need; j += 32u) {
            const uint32_t jj = j + lane;
            const uint32_t idx = (jj < rem) ? cand_rec[4u + head + jj] : 0u;
            const bool ok = (jj < rem) && (stamps[idx] <= t_hi);
            const uint32_t mask = __ballot_sync(0xffffffffu, ok);
            const uint32_t pos = found + __popc(mask & ((1u << lane) - 1u));
            if (ok && pos < need) {
              const int32_t slot = static_cast<int32_t>(base + idx);
              params.slot_stamp[slot] = stamp;
              params.victim_of[(first + pos) * num_pools + pool] = slot;
              if (pos + 1u == need) {
                cand_rec[1] = head + jj + 1u;
                cand_rec[0] = stamp;
              }
            }
            found += __popc(mask);
          }
          __syncwarp();
          if (lane == 0u) {
            __threadfence();
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(params.pool_flags + pool), "r"(stamp) : "memory");
          }
          continue;
        }
      }

      // 512-bin exact LRU fallback (1 warp per pool, SMEM hist[512] + bin_cur[512])
#pragma unroll 4
      for (uint32_t b = lane; b < 512u; b += 32u) s_hist[b] = 0u;
      __syncwarp();

      auto hist_add = [&](uint32_t k) {
        uint32_t bin = 511u;
        if (k != ~0u) {
          if (k == 0u) bin = 0u;
          else if (k < stamp && (stamp - k) <= 509u) bin = 511u - (stamp - k);
          else bin = 1u;
        }
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (bin < 511u && lane == __ffs(peers) - 1) {
          s_hist[bin] += __popc(peers);
        }
      };

      if (((reinterpret_cast<uintptr_t>(stamps) & 15u) == 0u) && ((capacity & 3u) == 0u)) {
        const uint4* stamps4 = reinterpret_cast<const uint4*>(stamps);
        const uint32_t cap4 = capacity >> 2u;
        for (uint32_t b4 = 0u; b4 < cap4; b4 += 32u) {
          const uint32_t i4 = b4 + lane;
          uint32_t k0 = ~0u, k1 = ~0u, k2 = ~0u, k3 = ~0u;
          if (i4 < cap4) {
            const uint4 v = stamps4[i4];
            k0 = (v.x == stamp) ? ~0u : v.x;
            k1 = (v.y == stamp) ? ~0u : v.y;
            k2 = (v.z == stamp) ? ~0u : v.z;
            k3 = (v.w == stamp) ? ~0u : v.w;
          }
          hist_add(k0);
          hist_add(k1);
          hist_add(k2);
          hist_add(k3);
        }
      } else {
        for (uint32_t b0 = 0u; b0 < capacity; b0 += 32u) {
          const uint32_t i = b0 + lane;
          uint32_t k = ~0u;
          if (i < capacity) {
            const uint32_t v = stamps[i];
            k = (v == stamp) ? ~0u : v;
          }
          hist_add(k);
        }
      }
      __syncwarp();

      uint32_t sum = 0u;
#pragma unroll
      for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t b = lane * 16u + j;
        if (b < 511u) sum += s_hist[b];
      }
      uint32_t inc = sum;
#pragma unroll
      for (uint32_t d = 1u; d < 32u; d *= 2u) {
        const uint32_t other = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += other;
      }
      const uint32_t total_evictable = __shfl_sync(0xffffffffu, inc, 31);
      const uint32_t victims = min(last - first, total_evictable);
      if (victims > 0u) {
        const uint32_t owner = __ffs(__ballot_sync(0xffffffffu, inc >= victims)) - 1;
        uint32_t win_bin = 0u, rank = 0u;
        if (lane == owner) {
          uint32_t below = inc - sum, j = 0u;
          while (below + s_hist[lane * 16u + j] < victims) below += s_hist[lane * 16u + j++];
          win_bin = lane * 16u + j;
          rank = victims - below;
        }
        win_bin = __shfl_sync(0xffffffffu, win_bin, owner);
        rank = __shfl_sync(0xffffffffu, rank, owner);

        uint32_t raw_clen = 0u, hi_bin = 0u;
        if (cand_enabled && stripe && total_evictable > victims) {
          const uint32_t k_target = 1024u + ((pool & 15u) * 64u);
          const uint32_t want_hi = min(victims + k_target, total_evictable);
          const uint32_t hi_owner = __ffs(__ballot_sync(0xffffffffu, inc >= want_hi)) - 1;
          if (lane == hi_owner) {
            uint32_t below = inc - sum, j = 0u;
            while (below + s_hist[lane * 16u + j] < want_hi) below += s_hist[lane * 16u + j++];
            hi_bin = lane * 16u + j;
            raw_clen = min(want_hi - victims, kCandCap);
          }
          hi_bin = __shfl_sync(0xffffffffu, hi_bin, hi_owner);
          raw_clen = __shfl_sync(0xffffffffu, raw_clen, hi_owner);
        }

        uint32_t threshold = 0u;
        if (win_bin == 0u) {
          threshold = 0u;
        } else if (win_bin >= 2u) {
          threshold = stamp - (511u - win_bin);
        } else {
          // Exact 8-bit radix refinement for stamps older than 509 epochs
          uint32_t low = ~0u, high = 0u;
          for (uint32_t i = lane; i < capacity; i += 32u) {
            const uint32_t v = stamps[i];
            if (v != stamp) { low = min(low, v); high = max(high, v); }
          }
          for (uint32_t d = 16u; d > 0u; d >>= 1u) {
            low = min(low, __shfl_xor_sync(0xffffffffu, low, d));
            high = max(high, __shfl_xor_sync(0xffffffffu, high, d));
          }
          if (low == high) {
            threshold = low;
            rank = victims;
          } else {
            const uint32_t differ = low ^ high;
            int shift = (31 - __clz(differ)) / 8 * 8;
            uint32_t mask = shift >= 24 ? 0u : (~0u << (shift + 8));
            uint32_t prefix = low & mask;
            rank = victims;
            for (; shift >= 0; shift -= 8) {
              for (uint32_t b = lane; b < 256u; b += 32u) s_hist[b] = 0u;
              __syncwarp();
              for (uint32_t b0 = 0u; b0 < capacity; b0 += 32u) {
                const uint32_t i = b0 + lane;
                const uint32_t v = (i < capacity) ? stamps[i] : stamp;
                const bool counted = (v != stamp) && ((v & mask) == prefix);
                const uint32_t bin = counted ? ((v >> shift) & 255u) : (256u + lane);
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (counted && lane == __ffs(peers) - 1) s_hist[bin] += __popc(peers);
              }
              __syncwarp();
              uint32_t rsum = 0u;
#pragma unroll
              for (uint32_t b = 0u; b < 8u; ++b) rsum += s_hist[lane * 8u + b];
              uint32_t rinc = rsum;
              for (uint32_t d = 1u; d < 32u; d *= 2u) {
                const uint32_t o = __shfl_up_sync(0xffffffffu, rinc, d);
                if (lane >= d) rinc += o;
              }
              const uint32_t rowner = __ffs(__ballot_sync(0xffffffffu, rinc >= rank)) - 1;
              uint32_t next_p = 0u, next_r = 0u;
              if (lane == rowner) {
                uint32_t below = rinc - rsum, b = 0u;
                while (below + s_hist[lane * 8u + b] < rank) below += s_hist[lane * 8u + b++];
                next_p = prefix | ((lane * 8u + b) << shift);
                next_r = rank - below;
              }
              prefix = __shfl_sync(0xffffffffu, next_p, rowner);
              rank = __shfl_sync(0xffffffffu, next_r, rowner);
              mask |= (255u << shift);
            }
            threshold = prefix;
          }
        }

        uint32_t cand_len = 0u, t_hi_refill = 0u;
        const bool do_refill = cand_enabled && stripe && raw_clen > 0u &&
            (win_bin != 1u) && (hi_bin != 1u) &&
            !(win_bin == 0u && hi_bin >= 2u && s_hist[1] > 0u);
        if (do_refill) {
          cand_len = raw_clen;
          t_hi_refill = (hi_bin == 0u) ? 0u : (stamp - (511u - hi_bin));
          if (lane == 0u) {
            s_bin_cur[win_bin] = 0u;
            uint32_t acc = s_hist[win_bin] - rank;
            for (uint32_t b = win_bin + 1u; b <= hi_bin; ++b) {
              s_bin_cur[b] = acc;
              acc += s_hist[b];
            }
          }
          __syncwarp();
        } else if (cand_enabled && lane == 0u) {
          cand_rec[0] = 0u;
        }

        // Pass 2: Emit exact LRU victims in slot order + refill cand_rec
        uint32_t emitted = 0u;
        uint32_t eq_taken = 0u;
        for (uint32_t i0 = 0u; i0 < capacity; i0 += 32u) {
          const uint32_t i = i0 + lane;
          const uint32_t v = (i < capacity) ? stamps[i] : stamp;
          const uint32_t k = (v == stamp) ? ~0u : v;
          const bool is_less = (i < capacity) && (k < threshold);
          const bool is_eq = (i < capacity) && (k == threshold);
          const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
          const uint32_t eq_rank = __popc(eq_mask & ((1u << lane) - 1u));
          const bool take_eq = is_eq && (eq_taken + eq_rank < rank);
          const bool emit = is_less || take_eq;
          const uint32_t emit_mask = __ballot_sync(0xffffffffu, emit);
          if (emit) {
            const uint32_t pos = emitted + __popc(emit_mask & ((1u << lane) - 1u));
            const int32_t slot = static_cast<int32_t>(base + i);
            params.slot_stamp[slot] = stamp;
            const uint32_t idx_pos = first + pos;
            const uint32_t dst_staged = stripe ? (idx_pos * num_pools + pool) : idx_pos;
            if (!stripe)
              asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(params.victim_of + dst_staged), "r"(slot) : "memory");
            else
              params.victim_of[dst_staged] = slot;
          }
          emitted += __popc(emit_mask);
          eq_taken += __popc(eq_mask);

          if (cand_len > 0u) {
            const bool is_cand = (i < capacity) && !emit && (k != ~0u) && (k >= threshold) && (k <= t_hi_refill);
            const uint32_t b = is_cand ? ((k == 0u) ? 0u : (511u - (stamp - k))) : (512u + lane);
            const uint32_t peers = __match_any_sync(0xffffffffu, b);
            if (is_cand) {
              const uint32_t leader = __ffs(peers) - 1;
              const uint32_t rank_in_peer = __popc(peers & ((1u << lane) - 1u));
              uint32_t base_cpos = 0u;
              if (lane == leader) {
                base_cpos = s_bin_cur[b];
                s_bin_cur[b] = base_cpos + __popc(peers);
              }
              const uint32_t cpos = __shfl_sync(peers, base_cpos, leader) + rank_in_peer;
              if (cpos < cand_len) cand_rec[4u + cpos] = i;
            }
          }
        }
        if (cand_len > 0u && lane == 0u) {
          cand_rec[1] = 0u;
          cand_rec[2] = cand_len;
          cand_rec[3] = t_hi_refill;
          cand_rec[0] = stamp;
        }
      }
      __syncwarp();
      if (lane == 0u) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(params.pool_flags + pool), "r"(stamp) : "memory");
      }
    }
  }
}

template <typename Params>
__device__ __forceinline__ void warp_stage_host_batch_tma_impl(const Params& params, uint32_t unique,
                                                               uint32_t rows, uint32_t epoch,
                                                               uint8_t* scratch) {
  using namespace ::flashinfer::far_emu;
  constexpr int FEATURES = 576;
  constexpr int BYTES = FEATURES * sizeof(typename Params::DTypeKV);
  constexpr int VECTORS = BYTES / sizeof(uint4);
  constexpr int LANES_PER_ROW = 8;
  constexpr int ROWS_PER_WARP = 32 / LANES_PER_ROW;
  constexpr uint32_t MASK = 0xffffffffu;

  const uint32_t count = min(unique, params.staging_capacity);
  const uint32_t chunks = ceil_div(count, rows);
  const uint32_t lane = threadIdx.x % 32;
  if (count == 0) return;
  if (params.cap_warp_host == 4) {
    // 32-lane parallel metadata + 7-stage cp.async.cg.shared.global DMA + 4-entry pend queue!
    using IdType = typename Params::IdType;
    using DTypeKV = typename Params::DTypeKV;
    constexpr uint32_t STAGES = 6u;
    constexpr uint32_t MAX_PEND = Params::k_cache_only_static ? 16u : 4u;
    const uint32_t movers = params.cap_warp_movers
        ? min(params.cap_warp_movers, gridDim.y) : gridDim.y;
    const uint32_t start_block = gridDim.y - movers;
    const uint32_t block = blockIdx.y;
    if (block < start_block) return;
    const bool async_meta = host_batch_use_async_meta(params, unique, epoch);
    if (async_meta) {
      warp_async_meta_phase(params, unique, epoch, movers, block - start_block, scratch);
    }
    const uint32_t lru = params.cap_lru_ctas;
    const bool pre_sync_lru = params.cap_opt_pre_sync_lru;
    const uint32_t mover_rank = (!async_meta && params.cap_warp_early_packets && !pre_sync_lru && lru > start_block && lru < gridDim.y)
        ? (block >= lru ? (block - lru) : ((gridDim.y - lru) + (block - start_block)))
        : (block - start_block);

    const bool caching = host_batch_caching(params);
    const bool direct_cache = params.cap_opt_direct_cache && caching;
    constexpr bool kCacheOnly = Params::k_cache_only_static;
    const DTypeKV* const p_ckv = params.ckv;
    DTypeKV* const p_staging = params.staging;
    const IdType* const p_unique = params.unique_pages;
    const int32_t* const p_slot_pool = params.slot_pool;
    int32_t* const p_victim_of = params.victim_of;
    const uint32_t* const p_pool_flags = params.pool_flags;
    uint32_t* const p_host_slot = params.host_slot;
    int32_t* const p_resident = params.resident;
    int32_t* const p_slot_page = params.slot_page;
    const uint32_t p_cache_slots = params.cache_slots;
    const IdType p_host_start = params.host_page_start;
    uint32_t* const flags = host_batch_flags(params);

    const bool fifo = config.enabled && !config.arrival && config.ps_per_byte;
    const bool use_pend = config.enabled && params.cap_warp_pend > 0;
    const unsigned long long packet_ns =
        (static_cast<unsigned long long>(rows) * BYTES * config.ps_per_byte + 999) / 1000;
    const unsigned long long last_ns =
        (static_cast<unsigned long long>(count - (chunks - 1) * rows) * BYTES * config.ps_per_byte + 999) / 1000;
    unsigned long long begin_ns = 0, prefix_ns = 0;
    uint32_t prefix_count = 0;
    if (fifo && lane == 0) {
      const uint32_t* marker = fifo_window_state(params);
      while (host_batch_ld_acquire(marker) != epoch + 1) __nanosleep(64);
      begin_ns = *reinterpret_cast<const unsigned long long*>(marker + 2);
      if (cap_prefix_enabled(params)) {
        prefix_count = marker[6];
        prefix_ns = *reinterpret_cast<const unsigned long long*>(marker + 8);
      }
    }
    begin_ns = __shfl_sync(0xffffffff, begin_ns, 0);
    prefix_ns = __shfl_sync(0xffffffff, prefix_ns, 0);
    prefix_count = __shfl_sync(0xffffffff, prefix_count, 0);

    uint32_t* const s_def_chunks = reinterpret_cast<uint32_t*>(scratch);
    unsigned long long* const s_pend_ns = reinterpret_cast<unsigned long long*>(
        kCacheOnly ? scratch : (scratch + 256));
    uint32_t* const s_pend_chunk = reinterpret_cast<uint32_t*>(
        kCacheOnly ? (scratch + 128) : (scratch + 288));
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(scratch + 384));
    constexpr uint32_t MAX_DEF = 64u;
    uint32_t n_def = 0u;
    uint32_t p_head = 0u, p_cnt = 0u;
    uint64_t ready_lo = 0ull, ready_hi = 0ull;
  const bool cache_stripe = params.cache_only &&
      reinterpret_cast<const uint32_t*>(params.partial_lse)[params.num_pools] >= ceil_div(count, params.num_pools);

    auto pool_is_ready = [&](uint32_t pool) -> bool {
      if (pre_sync_lru) return true;
      if (pool < 64u && ((ready_lo >> pool) & 1ull)) return true;
      if (pool >= 64u && pool < 128u && ((ready_hi >> (pool - 64u)) & 1ull)) return true;
      const bool ok = host_batch_ld_acquire(p_pool_flags + pool) == epoch + 1;
      if (ok) {
        if (pool < 64u) ready_lo |= (1ull << pool);
        else if (pool < 128u) ready_hi |= (1ull << (pool - 64u));
      }
      return ok;
    };

    auto drain_pend_ready = [&]() {
      if (lane == 0 && p_cnt > 0u) {
        unsigned long long now_ns;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
        while (p_cnt > 0u && now_ns >= s_pend_ns[p_head]) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;"
                       :: "l"(flags + s_pend_chunk[p_head]), "r"(epoch + 1) : "memory");
          p_head = (p_head + 1u) & (MAX_PEND - 1u);
          --p_cnt;
        }
      }
    };

    auto drain_deferred_one = [&](uint32_t chunk_id) {
      const uint32_t cb = chunk_id * rows;
      const uint32_t ce = min(cb + rows, count);
      const uint32_t cn = ce - cb;
      for (uint32_t off = 0; off < cn; off += 32u) {
        const uint32_t bn = min(32u, cn - off);
        const uint32_t my_slot = cb + off + lane;
        const bool my_valid = lane < bn;
        int32_t my_vic = -1;
        IdType my_pg = 0;
        if (my_valid) {
          const uint32_t my_pool = static_cast<uint32_t>(p_slot_pool[my_slot]);
          if (!pool_is_ready(my_pool)) {
            while (host_batch_ld_acquire(p_pool_flags + my_pool) != epoch + 1) __nanosleep(64);
            if (my_pool < 64u) ready_lo |= (1ull << my_pool);
            else if (my_pool < 128u) ready_hi |= (1ull << (my_pool - 64u));
          }
          my_vic = p_victim_of[my_slot];
          if (my_vic >= 0) my_pg = p_unique[my_slot];
        }
        __syncwarp();
        for (uint32_t s = 0; s < bn; ++s) {
          const int32_t vic = __shfl_sync(0xffffffff, my_vic, s);
          if (vic < 0) continue;
          const uint32_t slot = cb + off + s;
          const uint4* src = reinterpret_cast<const uint4*>(
              p_staging + static_cast<int64_t>(p_cache_slots + slot) * 576);
          uint4* dst = reinterpret_cast<uint4*>(p_staging + static_cast<int64_t>(vic) * 576);
          const uint4 d0 = src[lane];
          const uint4 d1 = src[lane + 32u];
          uint4 d2;
          if (lane < 8u) d2 = src[lane + 64u];
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst + lane), "r"(d0.x), "r"(d0.y), "r"(d0.z), "r"(d0.w) : "memory");
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst + lane + 32u), "r"(d1.x), "r"(d1.y), "r"(d1.z), "r"(d1.w) : "memory");
          if (lane < 8u) {
            asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst + lane + 64u), "r"(d2.x), "r"(d2.y), "r"(d2.z), "r"(d2.w) : "memory");
          }
        }
        if (my_valid && my_vic >= 0) {
          const int32_t old = p_slot_page[my_vic];
          if (old >= 0) p_resident[old - p_host_start] = -1;
          p_resident[my_pg - p_host_start] = my_vic;
          p_slot_page[my_vic] = my_pg;
          p_victim_of[my_slot] = -2;
        }
      }
    };

    const uint32_t n_timers = (params.cap_opt_wave0_w & 1u) ? 2u : 1u;
    const uint32_t timer_off = (params.num_pools * 16384u + 31u) & ~31u;
    const uint32_t timer_ns_off = timer_off + 2048u;
    const bool use_decoupled_timer =
        fifo && use_pend && kCacheOnly && Params::k_persist_prep_static &&
        !(params.cap_opt_wave0_w & 4u) &&
        movers >= 16u && chunks <= 2048u &&
        (static_cast<uint64_t>(timer_ns_off) + static_cast<uint64_t>(chunks) * 2ull + 32ull <=
         static_cast<uint64_t>(params.partial_capacity) * 16384ull);

    if (use_decoupled_timer && mover_rank < n_timers) {
      uint32_t* const t_done = reinterpret_cast<uint32_t*>(params.partial_o) + timer_off;
      unsigned long long* const t_ns = reinterpret_cast<unsigned long long*>(
          reinterpret_cast<uint32_t*>(params.partial_o) + timer_ns_off);
      unsigned long long* const s_rns = reinterpret_cast<unsigned long long*>(scratch + 384u);
      const uint32_t c_step = 32u * n_timers;
      const uint32_t win_chunks = 24u * c_step;
      for (uint32_t win_base = 0u; win_base < chunks; win_base += win_chunks) {
        const uint32_t win_end = min(chunks, win_base + win_chunks);
        const uint32_t c_base = win_base + mover_rank + lane * n_timers;
        const uint32_t my_cnt = (win_end > c_base) ? ((win_end - 1u - c_base) / c_step + 1u) : 0u;
        const uint32_t all_mask = (my_cnt >= 32u) ? 0xffffffffu : ((1u << my_cnt) - 1u);
        uint32_t ready_mask = 0u;
        uint32_t done_mask = 0u;
        while (__any_sync(0xffffffffu, done_mask != all_mask)) {
          unsigned long long now_ns;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
          bool any_prog = false;
          uint32_t pend = all_mask & ~done_mask;
          while (pend) {
            const uint32_t k = __ffs(pend) - 1u;
            pend &= pend - 1u;
            const uint32_t c = c_base + k * c_step;
            if (!((ready_mask >> k) & 1u)) {
              uint32_t td;
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                           : "=r"(td) : "l"(t_done + c) : "memory");
              if (td == epoch + 1u) {
                unsigned long long rns;
                asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(rns) : "l"(t_ns + c));
                if (rns == 0ull || now_ns >= rns) {
                  if (rns != 0ull) {
                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                 :: "l"(flags + c), "r"(epoch + 1u) : "memory");
                  }
                  done_mask |= (1u << k);
                  any_prog = true;
                } else {
                  s_rns[k * 32u + lane] = rns;
                  ready_mask |= (1u << k);
                }
              }
            } else {
              if (now_ns >= s_rns[k * 32u + lane]) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(flags + c), "r"(epoch + 1u) : "memory");
                done_mask |= (1u << k);
                any_prog = true;
              }
            }
          }
          if (__all_sync(0xffffffffu, !any_prog) && __any_sync(0xffffffffu, done_mask != all_mask)) {
            __nanosleep(128);
          }
        }
      }
      __syncwarp();
      return;
    }

    const uint32_t dyn_rpm = (params.cap_opt_wave0_w >> 8u) & 0xffffu;
    const uint32_t eff_movers = (dyn_rpm > 0u)
        ? min(movers, max(use_decoupled_timer ? (n_timers + 16u) : 16u,
                          (use_decoupled_timer ? n_timers : 0u) + ceil_div(count, dyn_rpm)))
        : movers;
    if (mover_rank >= eff_movers) return;
    const uint32_t copy_rank = use_decoupled_timer ? (mover_rank - n_timers) : mover_rank;
    const uint32_t copy_stride = use_decoupled_timer ? (eff_movers - n_timers) : eff_movers;
    if (copy_rank >= chunks) return;

    constexpr uint32_t kBStageVicOffU32 = 2228224u;
    constexpr uint32_t kBStageDefOffU32 = 2260992u;
    constexpr uint32_t kMaxBDefPerMover = 1024u;
    if constexpr (kCacheOnly) {
      if (lane == 0u) *reinterpret_cast<uint32_t*>(scratch + 256) = 0u;
    }

    uint32_t def_done = 0u;
    for (uint32_t chunk = copy_rank; chunk < chunks; chunk += copy_stride) {
      const uint32_t c_begin = chunk * rows;
      const uint32_t c_end = min(c_begin + rows, count);
      const uint32_t n = c_end - c_begin;
      unsigned long long ready_ns = 0;
      if (lane == 0) {
        if (fifo) {
          const auto delay = config.jitter_steps
              ? sample_latency(config.jitter_seed, epoch % config.jitter_steps, chunk)
              : config.latency_ns;
          const auto start = chunk < prefix_count
              ? prefix_ns + static_cast<unsigned long long>(chunk) * packet_ns
              : begin_ns + static_cast<unsigned long long>(chunk - prefix_count) * packet_ns;
          ready_ns = start + (chunk + 1 < chunks ? packet_ns : last_ns) + delay;
        } else {
          ready_ns = token(static_cast<unsigned long long>(n) * BYTES, epoch, chunk);
        }
      }

      bool chunk_deferred = false;
      for (uint32_t off = 0; off < n; off += 32u) {
        const uint32_t bn = min(32u, n - off);
        const uint32_t my_slot = c_begin + off + lane;
        const bool my_valid = lane < bn;
        const IdType my_pg = my_valid ? p_unique[my_slot] : 0;
        int32_t my_vic = -1;
        bool my_def = false;
        uint32_t my_shard = 0u;
        bool my_ready = false;
        if (caching && my_valid) {
          if (params.cache_only) {
            if (cache_stripe) {
              my_shard = (params.num_pools & (params.num_pools - 1u)) == 0u
                  ? (my_slot & (params.num_pools - 1u)) : (my_slot % params.num_pools);
              my_ready = pool_is_ready(my_shard);
              if (my_ready) {
                my_vic = p_victim_of[my_slot];
              } else if (kCacheOnly && params.cap_bstage_rows > 0u && mover_rank < 64u &&
                         my_slot < params.cap_bstage_rows &&
                         (*reinterpret_cast<const uint32_t*>(scratch + 256) + 32u) <= kMaxBDefPerMover) {
                const int32_t prev = atomicCAS(p_victim_of + my_slot, -2, -3);
                my_vic = (prev == -2) ? -3 : prev;
                my_ready = true;
              }
            } else {
              my_vic = await_cache_slot(p_victim_of + my_slot);
            }
          } else if (pre_sync_lru) {
            my_vic = p_victim_of[my_slot];
          } else {
            const uint32_t my_pool = static_cast<uint32_t>(p_slot_pool[my_slot]);
            if (pool_is_ready(my_pool)) {
              my_vic = p_victim_of[my_slot];
            } else if (direct_cache || n_def >= MAX_DEF) {
              while (host_batch_ld_acquire(p_pool_flags + my_pool) != epoch + 1) __nanosleep(64);
              if (my_pool < 64u) ready_lo |= (1ull << my_pool);
              else if (my_pool < 128u) ready_hi |= (1ull << (my_pool - 64u));
              my_vic = p_victim_of[my_slot];
            } else {
              my_def = true;
            }
          }
        }
        if (__any_sync(0xffffffff, my_def)) chunk_deferred = true;

        auto issue_dma = [&](uint32_t s_idx, uint32_t st) {
          const IdType pg = __shfl_sync(0xffffffff, my_pg, s_idx);
          const uint4* src = reinterpret_cast<const uint4*>(p_ckv + static_cast<int64_t>(pg) * 576);
          if (params.cache_only && !cache_stripe) {
            const int32_t dest = __shfl_sync(0xffffffff, my_vic, s_idx);
            if (dest < 0) {
              asm volatile("cp.async.commit_group;" ::: "memory");
              return;
            }
          }
          const uint32_t dst_addr = smem_base + st * BYTES;
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                       :: "r"(dst_addr + lane * 16u), "l"(src + lane) : "memory");
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                       :: "r"(dst_addr + (lane + 32u) * 16u), "l"(src + lane + 32u) : "memory");
          if (lane < 8u) {
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                         :: "r"(dst_addr + (lane + 64u) * 16u), "l"(src + lane + 64u) : "memory");
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
        };

        const uint32_t preload = min(bn, STAGES - 1u);
        for (uint32_t s = 0; s < preload; ++s) {
          issue_dma(s, s);
        }
        if (params.cache_only && cache_stripe && my_valid && !my_ready) {
          while (host_batch_ld_acquire(p_pool_flags + my_shard) != epoch + 1) __nanosleep(32);
          if (my_shard < 64u) ready_lo |= (1ull << my_shard);
          else if (my_shard < 128u) ready_hi |= (1ull << (my_shard - 64u));
          my_vic = p_victim_of[my_slot];
        }
        uint32_t st = 0u;
        for (uint32_t s = 0; s < bn; ++s) {
          if (s + preload < bn) {
            const uint32_t next_st = (st + preload >= STAGES) ? (st + preload - STAGES) : (st + preload);
            issue_dma(s + preload, next_st);
            asm volatile("cp.async.wait_group 5;" ::: "memory");
          } else {
            const uint32_t rem = bn - 1u - s;
            if (rem == 0u) asm volatile("cp.async.wait_group 0;" ::: "memory");
            else if (rem == 1u) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else if (rem == 2u) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else if (rem == 3u) asm volatile("cp.async.wait_group 3;" ::: "memory");
            else asm volatile("cp.async.wait_group 4;" ::: "memory");
          }
          __syncwarp();
          const uint32_t s_addr = smem_base + st * BYTES;
          const uint32_t slot = c_begin + off + s;
          const int32_t vic = __shfl_sync(0xffffffff, my_vic, s);
          if (params.cache_only && vic == -1) {
            st = (st + 1u == STAGES) ? 0u : (st + 1u);
            continue;
          }
          const bool use_direct = direct_cache && vic >= 0;
          uint4* dst = reinterpret_cast<uint4*>(
              p_staging + static_cast<int64_t>(use_direct ? static_cast<uint32_t>(vic) : (p_cache_slots + slot)) * 576);
          uint4* cache_dst = (!direct_cache && vic >= 0)
              ? reinterpret_cast<uint4*>(p_staging + static_cast<int64_t>(vic) * 576)
              : nullptr;
          uint4 d0, d1, d2;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(d0.x), "=r"(d0.y), "=r"(d0.z), "=r"(d0.w)
                       : "r"(s_addr + lane * 16u));
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(d1.x), "=r"(d1.y), "=r"(d1.z), "=r"(d1.w)
                       : "r"(s_addr + (lane + 32u) * 16u));
          if (lane < 8u) {
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(d2.x), "=r"(d2.y), "=r"(d2.z), "=r"(d2.w)
                         : "r"(s_addr + (lane + 64u) * 16u));
          }
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst + lane), "r"(d0.x), "r"(d0.y), "r"(d0.z), "r"(d0.w) : "memory");
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst + lane + 32u), "r"(d1.x), "r"(d1.y), "r"(d1.z), "r"(d1.w) : "memory");
          if (lane < 8u) {
            asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst + lane + 64u), "r"(d2.x), "r"(d2.y), "r"(d2.z), "r"(d2.w) : "memory");
          }
          if constexpr (!kCacheOnly) if (cache_dst) {
            asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(cache_dst + lane), "r"(d0.x), "r"(d0.y), "r"(d0.z), "r"(d0.w) : "memory");
            asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(cache_dst + lane + 32u), "r"(d1.x), "r"(d1.y), "r"(d1.z), "r"(d1.w) : "memory");
            if (lane < 8u) {
              asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                           :: "l"(cache_dst + lane + 64u), "r"(d2.x), "r"(d2.y), "r"(d2.z), "r"(d2.w) : "memory");
            }
          }
          st = (st + 1u == STAGES) ? 0u : (st + 1u);
        }

        if constexpr (kCacheOnly) {
          const uint32_t bs_mask = __ballot_sync(0xffffffffu, my_valid && my_vic == -3);
          if (bs_mask) {
            const uint32_t cur_nb = *reinterpret_cast<const uint32_t*>(scratch + 256);
            if (my_valid && my_vic == -3) {
              const uint32_t bs_rank = __popc(bs_mask & ((1u << lane) - 1u));
              uint32_t* const bdef = reinterpret_cast<uint32_t*>(params.partial_o) + kBStageDefOffU32 +
                  (mover_rank & 63u) * kMaxBDefPerMover;
              bdef[cur_nb + bs_rank] = my_slot;
            }
            if (lane == 0u) *reinterpret_cast<uint32_t*>(scratch + 256) = cur_nb + __popc(bs_mask);
          }
        }
        if (my_valid) {
          asm volatile("st.weak.global.cs.u32 [%0], %1;"
                       :: "l"(p_host_slot + (my_pg - p_host_start)), "r"(0u) : "memory");
          if (my_vic >= 0) {
            const int32_t old = __ldg(p_slot_page + my_vic);
            if (old >= 0) {
              asm volatile("st.weak.global.cs.s32 [%0], %1;"
                           :: "l"(p_resident + (old - p_host_start)), "r"(-1) : "memory");
            }
            asm volatile("st.weak.global.cs.s32 [%0], %1;"
                         :: "l"(p_resident + (my_pg - p_host_start)), "r"(my_vic) : "memory");
            asm volatile("st.weak.global.cs.s32 [%0], %1;"
                         :: "l"(p_slot_page + my_vic), "r"(static_cast<int32_t>(my_pg)) : "memory");
            if (!direct_cache) p_victim_of[my_slot] = -2;
          }
        }
      }
      __syncwarp();
      if constexpr (!kCacheOnly) {
      if (chunk_deferred && n_def < MAX_DEF) {
        if (lane == 0) s_def_chunks[n_def] = chunk;
        ++n_def;
      }
      }
      if (use_decoupled_timer) {
        if (lane == 0) {
          __threadfence();
          unsigned long long now_ns;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
          uint32_t* const td_ptr = reinterpret_cast<uint32_t*>(params.partial_o) + timer_off;
          unsigned long long* const tns_ptr = reinterpret_cast<unsigned long long*>(
              reinterpret_cast<uint32_t*>(params.partial_o) + timer_ns_off);
          if (now_ns >= ready_ns) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(flags + chunk), "r"(epoch + 1) : "memory");
            tns_ptr[chunk] = 0ull;
          } else {
            tns_ptr[chunk] = ready_ns;
          }
          asm volatile("st.release.gpu.global.u32 [%0], %1;"
                       :: "l"(td_ptr + chunk), "r"(epoch + 1) : "memory");
        }
      } else if (use_pend) {
        if (lane == 0) {
          __threadfence();
          drain_pend_ready();
          if (p_cnt == MAX_PEND) {
            wait_token(s_pend_ns[p_head]);
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(flags + s_pend_chunk[p_head]), "r"(epoch + 1) : "memory");
            p_head = (p_head + 1u) & (MAX_PEND - 1u);
            --p_cnt;
          }
          unsigned long long now_ns;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
          if (p_cnt == 0u && now_ns >= ready_ns) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(flags + chunk), "r"(epoch + 1) : "memory");
          } else {
            const uint32_t tail = (p_head + p_cnt) & (MAX_PEND - 1u);
            s_pend_ns[tail] = ready_ns;
            s_pend_chunk[tail] = chunk;
            ++p_cnt;
          }
        }
      } else {
        if (lane == 0) {
          wait_token(ready_ns);
          __threadfence();
          asm volatile("st.release.gpu.global.u32 [%0], %1;"
                       :: "l"(flags + chunk), "r"(epoch + 1) : "memory");
        }
      }
    }
    if (use_pend && !use_decoupled_timer) {
      while (__shfl_sync(0xffffffff, p_cnt, 0) > 0u) {
        if constexpr (!kCacheOnly) if (caching && def_done < n_def) {
          const uint32_t dc = s_def_chunks[def_done];
          const uint32_t p0 = static_cast<uint32_t>(p_slot_pool[dc * rows]);
          if (__shfl_sync(0xffffffff, lane == 0 ? int(pool_is_ready(p0)) : 0, 0) != 0) {
            drain_deferred_one(dc);
            ++def_done;
            drain_pend_ready();
            continue;
          }
        }
        if (lane == 0) {
          wait_token(s_pend_ns[p_head]);
          asm volatile("st.release.gpu.global.u32 [%0], %1;"
                       :: "l"(flags + s_pend_chunk[p_head]), "r"(epoch + 1) : "memory");
          p_head = (p_head + 1u) & (MAX_PEND - 1u);
          --p_cnt;
        }
      }
    }
    if constexpr (!kCacheOnly) {
    if (caching && def_done < n_def) {
      for (uint32_t di = def_done; di < n_def; ++di) {
        drain_deferred_one(s_def_chunks[di]);
      }
      __threadfence();
    }
    }
    if constexpr (kCacheOnly) {
      const uint32_t n_bdef = *reinterpret_cast<const uint32_t*>(scratch + 256);
      if (n_bdef > 0u) {
#ifdef FLASHINFER_FAR_EMU
        if (params.cap_opt_profile_phases && lane == 0u) {
          atomicAdd(reinterpret_cast<uint32_t*>(params.partial_lse) + 280u, n_bdef);
        }
#endif
        const int32_t* const bstage_vic = reinterpret_cast<const int32_t*>(params.partial_o) + kBStageVicOffU32;
        const uint32_t* const bdef = reinterpret_cast<const uint32_t*>(params.partial_o) + kBStageDefOffU32 +
            (mover_rank & 63u) * kMaxBDefPerMover;
        for (uint32_t d_base = 0u; d_base < n_bdef; d_base += 32u) {
          const uint32_t bn = min(32u, n_bdef - d_base);
          const bool mv = (lane < bn);
          const uint32_t m_sl = mv ? bdef[d_base + lane] : 0u;
          int32_t m_vic = -1;
          IdType m_pg = 0;
          if (mv) {
            const uint32_t m_sh = (params.num_pools & (params.num_pools - 1u)) == 0u
                ? (m_sl & (params.num_pools - 1u)) : (m_sl % params.num_pools);
            if (!pool_is_ready(m_sh)) {
              while (host_batch_ld_acquire(p_pool_flags + m_sh) != epoch + 1) __nanosleep(32);
              if (m_sh < 64u) ready_lo |= (1ull << m_sh);
              else if (m_sh < 128u) ready_hi |= (1ull << (m_sh - 64u));
            }
            m_vic = bstage_vic[m_sl];
            m_pg = p_unique[m_sl];
          }
          auto issue_dr = [&](uint32_t s_idx, uint32_t st) {
            const int32_t dv = __shfl_sync(0xffffffffu, m_vic, s_idx);
            if (dv < 0) {
              asm volatile("cp.async.commit_group;" ::: "memory");
              return;
            }
            const uint32_t dsl = __shfl_sync(0xffffffffu, m_sl, s_idx);
            const uint4* src = reinterpret_cast<const uint4*>(p_staging + static_cast<int64_t>(p_cache_slots + dsl) * 576);
            const uint32_t dst_addr = smem_base + st * BYTES;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr + lane * 16u), "l"(src + lane) : "memory");
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr + (lane + 32u) * 16u), "l"(src + lane + 32u) : "memory");
            if (lane < 8u) {
              asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr + (lane + 64u) * 16u), "l"(src + lane + 64u) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
          };
          const uint32_t preload = min(bn, STAGES - 1u);
          for (uint32_t s = 0u; s < preload; ++s) issue_dr(s, s);
          uint32_t st = 0u;
          for (uint32_t s = 0u; s < bn; ++s) {
            if (s + preload < bn) {
              const uint32_t next_st = (st + preload >= STAGES) ? (st + preload - STAGES) : (st + preload);
              issue_dr(s + preload, next_st);
              asm volatile("cp.async.wait_group 5;" ::: "memory");
            } else {
              const uint32_t rem = bn - 1u - s;
              if (rem == 0u) asm volatile("cp.async.wait_group 0;" ::: "memory");
              else if (rem == 1u) asm volatile("cp.async.wait_group 1;" ::: "memory");
              else if (rem == 2u) asm volatile("cp.async.wait_group 2;" ::: "memory");
              else if (rem == 3u) asm volatile("cp.async.wait_group 3;" ::: "memory");
              else asm volatile("cp.async.wait_group 4;" ::: "memory");
            }
            __syncwarp();
            const int32_t dv = __shfl_sync(0xffffffffu, m_vic, s);
            if (dv >= 0) {
              const uint32_t s_addr = smem_base + st * BYTES;
              uint4* dst = reinterpret_cast<uint4*>(p_staging + static_cast<int64_t>(dv) * 576);
              uint4 d0, d1, d2;
              asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(d0.x), "=r"(d0.y), "=r"(d0.z), "=r"(d0.w) : "r"(s_addr + lane * 16u));
              asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(d1.x), "=r"(d1.y), "=r"(d1.z), "=r"(d1.w) : "r"(s_addr + (lane + 32u) * 16u));
              if (lane < 8u) {
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(d2.x), "=r"(d2.y), "=r"(d2.z), "=r"(d2.w) : "r"(s_addr + (lane + 64u) * 16u));
              }
              asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst + lane), "r"(d0.x), "r"(d0.y), "r"(d0.z), "r"(d0.w) : "memory");
              asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst + lane + 32u), "r"(d1.x), "r"(d1.y), "r"(d1.z), "r"(d1.w) : "memory");
              if (lane < 8u) {
                asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst + lane + 64u), "r"(d2.x), "r"(d2.y), "r"(d2.z), "r"(d2.w) : "memory");
              }
            }
            st = (st + 1u == STAGES) ? 0u : (st + 1u);
          }
          if (mv && m_vic >= 0) {
            const int32_t old = __ldg(p_slot_page + m_vic);
            if (old >= 0) {
              asm volatile("st.weak.global.cs.s32 [%0], %1;" :: "l"(p_resident + (old - p_host_start)), "r"(-1) : "memory");
            }
            asm volatile("st.weak.global.cs.s32 [%0], %1;" :: "l"(p_resident + (m_pg - p_host_start)), "r"(m_vic) : "memory");
            asm volatile("st.weak.global.cs.s32 [%0], %1;" :: "l"(p_slot_page + m_vic), "r"(static_cast<int32_t>(m_pg)) : "memory");
          }
        }
        __syncwarp();
        if (lane == 0u) __threadfence();
        __syncwarp();
        for (uint32_t d = lane; d < n_bdef; d += 32u) {
          const uint32_t sl = bdef[d];
          p_victim_of[sl] = bstage_vic[sl];
        }
        __syncwarp();
        if (lane == 0u) __threadfence();
      }
    }
#ifdef FLASHINFER_FAR_EMU
    if (params.cap_opt_profile_phases && lane == 0u) {
      const uint32_t expected_done = min(chunks, copy_stride);
      if (atomicAdd(reinterpret_cast<uint32_t*>(params.partial_lse) + 279u, 1u) + 1u == expected_done) {
        unsigned long long t5;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t5));
        reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[5] = t5;
        reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[6] =
            static_cast<unsigned long long>(reinterpret_cast<uint32_t*>(params.partial_lse)[280]);
      }
    }
#endif
    if (blockIdx.y == gridDim.y - 1) {
      for (uint32_t slot = count + lane; slot < unique; slot += 32u) {
        p_host_slot[p_unique[slot] - p_host_start] = 0;
      }
    }
    return;
  }
  const uint32_t row_lane = lane % LANES_PER_ROW;
  const uint32_t row_group = lane / LANES_PER_ROW;
  const uint32_t leader = row_group * LANES_PER_ROW;
  const bool tma_write_cache = params.cap_warp_host == 3;
  const uint32_t block = blockIdx.y;
  const uint32_t lru = params.cap_lru_ctas;
  const uint32_t movers = (params.cap_warp_movers && params.cap_warp_rejoin)
      ? min(params.cap_warp_movers, gridDim.y) : gridDim.y;
  const uint32_t start_block = gridDim.y - movers;
  if (block < start_block) return;
  const uint32_t first_chunk = (params.cap_warp_early_packets && lru > start_block && lru < gridDim.y)
      ? (block >= lru ? (block - lru) : ((gridDim.y - lru) + (block - start_block)))
      : (block - start_block);
  uint32_t* flags = host_batch_flags(params);
  const bool fifo = can_post_fifo(params, count, rows);
  const unsigned long long packet_ns =
      (static_cast<unsigned long long>(rows) * BYTES * config.ps_per_byte + 999) / 1000;
  const unsigned long long last_ns =
      (static_cast<unsigned long long>(count - (chunks - 1) * rows) * BYTES * config.ps_per_byte + 999) / 1000;
  unsigned long long begin_ns = 0, prefix_ns = 0;
  uint32_t prefix_count = 0;
  if (fifo && lane == 0) {
    const uint32_t* marker = fifo_window_state(params);
    while (host_batch_ld_acquire(marker) != epoch + 1) __nanosleep(64);
    begin_ns = *reinterpret_cast<const unsigned long long*>(marker + 2);
    if (cap_prefix_enabled(params)) {
      prefix_count = marker[6];
      if (prefix_count) prefix_ns = *reinterpret_cast<const unsigned long long*>(marker + 8);
    }
  }
  uint32_t bar = 0, buffer = 0, phase = 0;
  if (lane == 0) {
    buffer = static_cast<uint32_t>(__cvta_generic_to_shared(scratch));
    bar = buffer + BYTES;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  auto stage_row_tma = [&](const uint4* src, uint4* dst, uint4* cache) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];" :: "r"(buffer), "l"(src), "r"(BYTES), "r"(bar) : "memory");
    asm volatile("{ .reg .pred p; WAIT_TMA: "
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
                 "@!p bra WAIT_TMA; }" :: "r"(bar), "r"(phase) : "memory");
    phase ^= 1u;
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(dst), "r"(buffer), "r"(BYTES) : "memory");
    if (cache != nullptr) {
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                   :: "l"(cache), "r"(buffer), "r"(BYTES) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;" ::: "memory");
  };
  for (uint32_t chunk = first_chunk; chunk < chunks; chunk += movers) {
    const uint32_t first = chunk * rows;
    const uint32_t last = min(count, first + rows);
    unsigned long long ready_ns = 0;
    if (lane == 0) {
      if (fifo) {
        const auto delay = config.jitter_steps ? sample_latency(config.jitter_seed, epoch % config.jitter_steps, chunk)
                                               : config.latency_ns;
        const auto start = chunk < prefix_count ? prefix_ns + chunk * packet_ns
                                                : begin_ns + (chunk - prefix_count) * packet_ns;
        ready_ns = start + (chunk + 1 < chunks ? packet_ns : last_ns) + delay;
      } else {
        ready_ns = token(static_cast<unsigned long long>(last - first) * BYTES, epoch, chunk);
      }
      for (uint32_t slot = first; slot < last; ++slot) {
        const auto page = params.unique_pages[slot];
        const auto* src = reinterpret_cast<const uint4*>(params.ckv + int64_t(page) * FEATURES);
        auto* dst = reinterpret_cast<uint4*>(params.staging + int64_t(params.cache_slots + slot) * FEATURES);
        int32_t victim = -1;
        if (tma_write_cache) {
          const uint32_t pool = params.slot_pool[slot];
          if (host_batch_ld_acquire(params.pool_flags + pool) == epoch + 1) {
            victim = params.victim_of[slot];
          }
        }
        auto* cache = victim >= 0
            ? reinterpret_cast<uint4*>(params.staging + int64_t(victim) * FEATURES) : nullptr;
        stage_row_tma(src, dst, cache);
        if (victim >= 0) {
          bind_host_batch_staged_slot(params, slot, victim);
          params.victim_of[slot] = -2;
        }
        params.host_slot[page - params.host_page_start] = 0;
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      wait_token(ready_ns);
      asm volatile("st.release.gpu.global.u32 [%0], %1;"
                   :: "l"(flags + chunk), "r"(epoch + 1) : "memory");
    }
    __syncwarp();
  }
  for (uint32_t chunk = first_chunk; chunk < chunks; chunk += gridDim.y) {
    const uint32_t first = chunk * rows;
    const uint32_t last = min(count, first + rows);
    for (uint32_t base = first; base < last; base += ROWS_PER_WARP) {
      const uint32_t slot = base + row_group;
      int32_t victim = -1;
      if (row_lane == 0 && slot < last) {
        const uint32_t* pool_flag = params.pool_flags + params.slot_pool[slot];
        while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
        victim = params.victim_of[slot];
      }
      victim = __shfl_sync(MASK, victim, leader);
      if (victim >= 0) {
        const auto* src = reinterpret_cast<const uint4*>(
            params.staging + int64_t(params.cache_slots + slot) * FEATURES);
        auto* dst = reinterpret_cast<uint4*>(params.staging + int64_t(victim) * FEATURES);
#pragma unroll
        for (int i = 0; i < VECTORS / LANES_PER_ROW; ++i) {
          const int v = row_lane + i * LANES_PER_ROW;
          dst[v] = src[v];
        }
        if (row_lane == 0) bind_host_batch_staged_slot(params, slot, victim);
      }
    }
  }
}

template <typename Params>
__device__ __noinline__ void warp_stage_host_batch_tma(const Params& params, uint32_t unique,
                                                       uint32_t rows, uint32_t epoch,
                                                       uint8_t* scratch) {
  warp_stage_host_batch_tma_impl(params, unique, rows, epoch, scratch);
}

// One warp stages complete packets while the other warps run attention.
template <typename Params>
__device__ __noinline__ void warp_stage_host_batch(const Params& params, uint32_t unique,
                                                    uint32_t rows, uint32_t epoch,
                                                    uint8_t* scratch) {
  if (!unique) return;
  if (params.cap_warp_host >= 2) {
    warp_stage_host_batch_tma(params, unique, rows, epoch, scratch);
    return;
  }
  using namespace ::flashinfer::far_emu;
  constexpr int FEATURES = 576;
  constexpr int BYTES = FEATURES * sizeof(typename Params::DTypeKV);
  constexpr int VECTORS = BYTES / sizeof(uint4);
  constexpr int LANES_PER_ROW = 8;
  constexpr int ROWS_PER_WARP = 32 / LANES_PER_ROW;
  constexpr uint32_t MASK = 0xffffffffu;
  constexpr uint32_t MAX_PEND = 4;
  constexpr uint32_t MAX_DEF = 64;

  const uint32_t count = min(unique, params.staging_capacity);
  const uint32_t chunks = ceil_div(count, rows);
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t row_lane = lane % LANES_PER_ROW;
  const uint32_t row_group = lane / LANES_PER_ROW;
  const uint32_t leader = row_group * LANES_PER_ROW;
  const uint32_t block = blockIdx.y;
  const uint32_t lru = params.cap_lru_ctas;
  const bool direct_cache = params.cap_opt_direct_cache && host_batch_caching(params);
  const bool pre_sync_lru = params.cap_opt_pre_sync_lru;
  const uint32_t first_chunk = (params.cap_warp_early_packets && !pre_sync_lru)
      ? (block >= lru ? block - lru : block + gridDim.y - lru) : block;
  const uint32_t pend_limit = min(max(params.cap_warp_pend, 1u), MAX_PEND);
  uint32_t* flags = host_batch_flags(params);
  const bool fifo = can_post_fifo(params, count, rows);
  const unsigned long long packet_ns =
      (static_cast<unsigned long long>(rows) * BYTES * config.ps_per_byte + 999) / 1000;
  const unsigned long long last_ns =
      (static_cast<unsigned long long>(count - (chunks - 1) * rows) * BYTES * config.ps_per_byte + 999) / 1000;
  unsigned long long begin_ns = 0, prefix_ns = 0;
  uint32_t prefix_count = 0;
  if (fifo && lane == 0) {
    const uint32_t* marker = fifo_window_state(params);
    while (host_batch_ld_acquire(marker) != epoch + 1) __nanosleep(64);
    begin_ns = *reinterpret_cast<const unsigned long long*>(marker + 2);
    if (cap_prefix_enabled(params)) {
      prefix_count = marker[6];
      if (prefix_count) prefix_ns = *reinterpret_cast<const unsigned long long*>(marker + 8);
    }
  }

  auto* s_pend_ready = reinterpret_cast<unsigned long long*>(scratch);
  auto* s_pend_chunk = reinterpret_cast<uint32_t*>(scratch + 32);
  auto* s_def_chunks = reinterpret_cast<uint32_t*>(scratch + 48);

  uint32_t pend_mask = 0;
  uint32_t def_head = 0, def_tail = 0, def_base = 0;
  uint32_t ready_pools[4] = {0u, 0u, 0u, 0u};
  const bool cache_stripe = params.cache_only &&
      reinterpret_cast<const uint32_t*>(params.partial_lse)[params.num_pools] >= ceil_div(count, params.num_pools);

  auto is_pool_ready = [&](uint32_t pool) -> bool {
    if (pre_sync_lru) return true;
    if (pool < 128u) {
      const uint32_t word = pool >> 5u;
      const uint32_t bit = 1u << (pool & 31u);
      if (ready_pools[word] & bit) return true;
      if (host_batch_ld_acquire(params.pool_flags + pool) == epoch + 1) {
        ready_pools[word] |= bit;
        return true;
      }
      return false;
    }
    return host_batch_ld_acquire(params.pool_flags + pool) == epoch + 1;
  };

  auto try_publish_ready = [&]() {
    if (!pend_mask) return;
    const unsigned long long now = now_ns();
    uint32_t m = pend_mask;
    while (m) {
      const int k = __ffs(m) - 1;
      m &= m - 1;
      if (now >= s_pend_ready[k]) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(flags + s_pend_chunk[k]), "r"(epoch + 1) : "memory");
        pend_mask &= ~(1u << k);
      }
    }
  };

  auto drain_deferred_step = [&](bool must_wait) -> bool {
    if (def_head == def_tail) return false;
    const uint32_t dchunk = s_def_chunks[def_head & (MAX_DEF - 1)];
    const uint32_t first = dchunk * rows;
    const uint32_t last = min(count, first + rows);
    const uint32_t slot = first + def_base + row_group;
    bool ready = true;
    int32_t victim = -1;
    if (row_lane == 0 && slot < last) {
      const uint32_t pool = params.slot_pool[slot];
      ready = is_pool_ready(pool);
      if (!ready && must_wait) {
        const uint32_t* pool_flag = params.pool_flags + pool;
        while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
        if (pool < 128u) ready_pools[pool >> 5u] |= (1u << (pool & 31u));
        ready = true;
      }
      if (ready) victim = params.victim_of[slot];
    }
    if (__any_sync(MASK, !ready)) return false;
    victim = __shfl_sync(MASK, victim, leader);
    if (victim >= 0) {
      const auto* src = reinterpret_cast<const uint4*>(
          params.staging + int64_t(params.cache_slots + slot) * FEATURES);
      auto* dst = reinterpret_cast<uint4*>(params.staging + int64_t(victim) * FEATURES);
      uint4 data[VECTORS / LANES_PER_ROW];
#pragma unroll
      for (int i = 0; i < VECTORS / LANES_PER_ROW; ++i) {
        const auto* addr = src + row_lane + i * LANES_PER_ROW;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(data[i].x), "=r"(data[i].y), "=r"(data[i].z), "=r"(data[i].w) : "l"(addr));
      }
#pragma unroll
      for (int i = 0; i < VECTORS / LANES_PER_ROW; ++i) {
        const int v = row_lane + i * LANES_PER_ROW;
        asm volatile("st.weak.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst + v), "r"(data[i].x), "r"(data[i].y), "r"(data[i].z), "r"(data[i].w) : "memory");
      }
      if (row_lane == 0) {
        bind_host_batch_staged_slot(params, slot, victim);
        params.victim_of[slot] = -2;
      }
    }
    def_base += ROWS_PER_WARP;
    if (first + def_base >= last) {
      ++def_head;
      def_base = 0;
    }
    return true;
  };

  for (uint32_t chunk = first_chunk; chunk < chunks; chunk += gridDim.y) {
    while (__shfl_sync(MASK, __popc(pend_mask) >= static_cast<int>(pend_limit), 0)) {
      if (lane == 0) try_publish_ready();
      if (__shfl_sync(MASK, __popc(pend_mask) < static_cast<int>(pend_limit), 0)) break;
      if (!drain_deferred_step(false)) {
        if (lane == 0) __nanosleep(64);
      }
    }
    while (def_tail - def_head >= MAX_DEF) {
      drain_deferred_step(true);
      if (lane == 0) try_publish_ready();
    }

    const uint32_t first = chunk * rows;
    const uint32_t last = min(count, first + rows);
    unsigned long long ready_ns = 0;
    if (lane == 0) {
      if (fifo) {
        const auto delay = config.jitter_steps ? sample_latency(config.jitter_seed, epoch % config.jitter_steps, chunk)
                                               : config.latency_ns;
        const auto start = chunk < prefix_count ? prefix_ns + chunk * packet_ns
                                                : begin_ns + (chunk - prefix_count) * packet_ns;
        ready_ns = start + (chunk + 1 < chunks ? packet_ns : last_ns) + delay;
      } else {
        ready_ns = token(static_cast<unsigned long long>(last - first) * BYTES, epoch, chunk);
      }
    }

    bool chunk_has_deferred = false;
    uint32_t iter = 0;
    for (uint32_t base = first; base < last; base += ROWS_PER_WARP, ++iter) {
      if ((iter & 3u) == 3u && lane == 0) try_publish_ready();

      const uint32_t slot = base + row_group;
      const auto page = __shfl_sync(MASK,
          row_lane == 0 && slot < last ? params.unique_pages[slot] : 0, leader);
      bool row_deferred = false;
      if (slot < last) {
        const auto* src = reinterpret_cast<const uint4*>(params.ckv + int64_t(page) * FEATURES);
        auto* dst = reinterpret_cast<uint4*>(params.staging + int64_t(params.cache_slots + slot) * FEATURES);
        int32_t victim = -1;
        if (row_lane == 0) {
          if (params.cache_only) {
            if (cache_stripe) {
              const uint32_t shard = (params.num_pools & (params.num_pools - 1u)) == 0u
                  ? (slot & (params.num_pools - 1u)) : (slot % params.num_pools);
              if (!is_pool_ready(shard)) {
                while (host_batch_ld_acquire(params.pool_flags + shard) != epoch + 1) __nanosleep(32);
                if (shard < 128u) ready_pools[shard >> 5u] |= (1u << (shard & 31u));
              }
              victim = params.victim_of[slot];
            } else {
              victim = await_cache_slot(params.victim_of + slot);
            }
          } else if (pre_sync_lru) {
            victim = params.victim_of[slot];
          } else {
            const uint32_t pool = params.slot_pool[slot];
            if (is_pool_ready(pool)) {
              victim = params.victim_of[slot];
            } else if (direct_cache) {
              const uint32_t* pool_flag = params.pool_flags + pool;
              while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
              if (pool < 128u) ready_pools[pool >> 5u] |= (1u << (pool & 31u));
              victim = params.victim_of[slot];
            } else {
              row_deferred = true;
            }
          }
        }
        const uint32_t members = 0xffu << leader;
        victim = __shfl_sync(members, victim, leader);
        uint4 data[VECTORS / LANES_PER_ROW];
#pragma unroll
        for (int i = 0; i < VECTORS / LANES_PER_ROW; ++i) {
          if (params.cache_only && victim < 0) break;
          const auto* addr = src + row_lane + i * LANES_PER_ROW;
          asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(data[i].x), "=r"(data[i].y), "=r"(data[i].z), "=r"(data[i].w) : "l"(addr));
        }
        const bool use_direct = direct_cache && victim >= 0;
        auto* write0 = use_direct
            ? reinterpret_cast<uint4*>(params.staging + int64_t(victim) * FEATURES)
            : dst;
        auto* cache = reinterpret_cast<uint4*>(params.staging + int64_t(max(victim, 0)) * FEATURES);
#pragma unroll
        for (int i = 0; i < VECTORS / LANES_PER_ROW; ++i) {
          const auto v = row_lane + i * LANES_PER_ROW;
          if (params.cache_only && victim < 0) break;
          const uint4 d = data[i];
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                       :: "l"(write0 + v), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w) : "memory");
          if (!direct_cache && victim >= 0) {
            asm volatile("st.weak.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(cache + v), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w) : "memory");
          }
        }
        if (row_lane == 0) {
          params.host_slot[page - params.host_page_start] = 0;
          if (victim >= 0) {
            bind_host_batch_staged_slot(params, slot, victim);
            if (!direct_cache) params.victim_of[slot] = -2;
          }
        }
      }
      if (__any_sync(MASK, row_deferred)) chunk_has_deferred = true;
    }

    if (chunk_has_deferred) {
      if (lane == 0) s_def_chunks[def_tail & (MAX_DEF - 1)] = chunk;
      ++def_tail;
    }

    __threadfence();
    __syncwarp();
    if (lane == 0) {
      try_publish_ready();
      if (!ready_ns || now_ns() >= ready_ns) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(flags + chunk), "r"(epoch + 1) : "memory");
      } else {
        const int k = __ffs(~pend_mask) - 1;
        s_pend_chunk[k] = chunk;
        s_pend_ready[k] = ready_ns;
        pend_mask |= (1u << k);
      }
    }
    __syncwarp();
  }

  while (__shfl_sync(MASK, pend_mask != 0u, 0)) {
    if (lane == 0) try_publish_ready();
    if (__shfl_sync(MASK, pend_mask == 0u, 0)) break;
    if (!drain_deferred_step(false)) {
      if (lane == 0) __nanosleep(64);
    }
  }

  while (def_head < def_tail) {
    drain_deferred_step(true);
  }
}
#endif  // FLASHINFER_FAR_EMU


#ifdef FLASHINFER_FAR_EMU
template <typename Params>
__device__ __forceinline__ void warp_post_prefix_fifo(const Params& params) {
  using namespace ::flashinfer::far_emu;
  const uint32_t lane = threadIdx.x & 31u;
  uint32_t total = 0u;
  const uint32_t p_rows = min(params.cap_prefix_rows, params.num_rows);
  for (uint32_t base = 0u; base < p_rows; base += 32u) {
    const uint32_t r = base + lane;
    uint32_t n = (r < p_rows) ? host_batch_row_claims(params)[r] : 0u;
    for (int d = 16; d > 0; d >>= 1) n += __shfl_down_sync(0xffffffffu, n, d);
    if (lane == 0u) total += n;
  }
  if (lane == 0u) {
    const uint32_t packets = total / kHostBatchFetchRows;
    auto* marker = fifo_window_state(params);
    marker[6] = packets;
    if (packets) {
      const uint64_t cost = (uint64_t(kHostBatchFetchRows) * 576 * sizeof(typename Params::DTypeKV) *
                            config.ps_per_byte + 999) / 1000;
      const uint64_t duration = packets * cost;
      const auto issue = now_ns();
      auto old = atomicAdd(&link_clock, 0ull);
      for (;;) {
        const auto start = max(old, issue);
        const auto observed = atomicCAS(&link_clock, old, start + duration);
        if (observed == old) {
          *reinterpret_cast<uint64_t*>(marker + 8) = start;
          break;
        }
        old = observed;
      }
    }
    __threadfence();
  }
  __syncwarp();
}
#endif

template <typename KTraits, typename Params>
__device__ __forceinline__ void prepare_rows_range_persist(const Params& params, uint32_t stamp,
                                                           uint8_t* smem, uint32_t first_row,
                                                           uint32_t end_row, uint32_t stride) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t NUM_WARPS = THREADS / 32u;
  constexpr uint32_t PER_THREAD = 6u;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t lower = (1u << lane) - 1u;

  __shared__ uint64_t warp_totals[NUM_WARPS];
  __shared__ uint32_t s_counts[2];
  __shared__ uint32_t s_row;
  __shared__ IdType s_rbegin[4];
  __shared__ uint32_t s_rlen[4];

  // SMEM layout (peak 160 KB << 229 KB):
  //   0..30719:       3x 10240-byte per-warpgroup sort workspaces (for Pass 2: Rows 1, 2, 3 in parallel!)
  //                   Pass 1 (Row 0, 384 threads) reuses 0..11263 cleanly!
  //   32768..163839:  hit_cache[16384] (uint64_t, 128 KB, shared across all 3 WGs!)
  uint32_t* const s_wbin = reinterpret_cast<uint32_t*>(smem);
  uint32_t* const s_bin_base = reinterpret_cast<uint32_t*>(smem + 1600u);
  IdType* const s_out = reinterpret_cast<IdType*>(smem + 2048u);
  constexpr uint32_t kCacheSets = 4096u;
  uint4* const hc4 = reinterpret_cast<uint4*>(smem + 32768u);
  unsigned long long* const hc64 = reinterpret_cast<unsigned long long*>(smem + 32768u);

  uint32_t* const ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
  uint32_t* const row_done = reinterpret_cast<uint32_t*>(params.partial_lse) + 512u;
  const uint32_t pool_key_shift =
      static_cast<uint32_t>(max(0, 26 - static_cast<int>(__clz(max(32u, params.cache_slots)))));
  const IdType host_start = params.host_page_start;
  const uint32_t order_bits = params.order_bits;
  const bool allow_wg3 = (order_bits == 0u) && ((params.cap_opt_wave0_w & 2u) == 0u);

  const uint32_t chunk_rows =
      (stride == 0u) ? ((end_row >= 512u) ? 4u : ((end_row >= 256u) ? 2u : 1u)) : 1u;
  const bool use_tail2 = (stride == 0u) && (end_row >= 1024u) && !(params.cap_opt_wave0_w & 16u);
  const uint32_t split4 = use_tail2 ? (end_row - 128u) : end_row;
  const bool use_cache = (chunk_rows >= 2u);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint32_t chunk_start;
  if (stride == 0u) {
    if (tid == 0u) s_row = atomicAdd(ctrl + 15, chunk_rows);
    __syncthreads();
    chunk_start = s_row;
  } else {
    chunk_start = first_row;
  }

  bool cache_warm = false;

  auto run_row_384 = [&](uint32_t row, bool update_cache) {
    const IdType begin = params.kv_indptr[row];
    const uint32_t len = params.kv_indptr[row + 1] - begin;
    IdType pages[PER_THREAD];
    IdType orig_pages[PER_THREAD];
    const IdType* const src_kv = params.kv_indices + begin;
    if ((((reinterpret_cast<uintptr_t>(src_kv)) & 15u) == 0u) && ((len & 3u) == 0u) && (len <= THREADS * PER_THREAD)) {
      const uint32_t len4 = len >> 2u;
      const uint4* const src4 = reinterpret_cast<const uint4*>(src_kv);
      uint4 v0, v1;
      if (tid < len4) {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(src4 + tid));
      }
      if (tid + THREADS < len4) {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(src4 + tid + THREADS));
      }
      uint4* const stmp4 = reinterpret_cast<uint4*>(s_out);
      if (tid < len4) stmp4[tid] = v0;
      if (tid + THREADS < len4) stmp4[tid + THREADS] = v1;
      __syncthreads();
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const uint32_t j = i * THREADS + tid;
        IdType pg = (j < len) ? s_out[j] : kHostBatchNoEntry;
        if (pg < 0) pg = kHostBatchNoEntry;
        pages[i] = pg;
        orig_pages[i] = pg;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const uint32_t j = i * THREADS + tid;
        IdType pg = kHostBatchNoEntry;
        if (j < len) {
          asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(pg) : "l"(src_kv + j));
          if (pg < 0) pg = kHostBatchNoEntry;
        }
        pages[i] = pg;
        orig_pages[i] = pg;
      }
    }

    int32_t cur_slots[PER_THREAD];
    uint32_t claimed[PER_THREAD];
    uint32_t logical_bin[PER_THREAD];
    uint8_t cached_mask = 0u;

    if (use_cache && cache_warm) {
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const IdType pg = pages[i];
        if (pg >= host_start) {
          const uint32_t pg_u = static_cast<uint32_t>(pg);
          const uint32_t s = (pg_u * 2654435761u) >> 20;
          const uint4 e = hc4[s];
          const uint32_t tag = pg_u + 1u;
          if (e.x == tag) {
            cur_slots[i] = static_cast<int32_t>(e.y);
            cached_mask |= static_cast<uint8_t>(1u << i);
          } else if (e.z == tag) {
            cur_slots[i] = static_cast<int32_t>(e.w);
            cached_mask |= static_cast<uint8_t>(1u << i);
          } else {
            cur_slots[i] = __ldg(params.resident + (pg - host_start));
          }
        } else {
          cur_slots[i] = -1;
        }
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const IdType pg = pages[i];
        cur_slots[i] = pg >= host_start ? __ldg(params.resident + (pg - host_start)) : -1;
      }
    }

#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      const IdType pg = pages[i];
      logical_bin[i] = order_bits ? (uint32_t(pg) >> (order_bits - 1u)) & 31u : 0u;
      const int32_t cs = cur_slots[i];
      if (cs >= 0) {
        if (!((cached_mask >> i) & 1u)) {
          asm volatile("st.weak.global.cs.u32 [%0], %1;"
                       :: "l"(params.slot_stamp + static_cast<uint32_t>(cs)), "r"(stamp) : "memory");
        }
        pages[i] = host_batch_cached_entry(params, cs);
        claimed[i] = 2u;
      } else if (pg >= host_start) {
        if ((cached_mask >> i) & 1u) {
          claimed[i] = 1u;
        } else {
          claimed[i] = atomicCAS(params.host_slot + (pg - host_start), 0u, 1u);
        }
      } else {
        claimed[i] = 2u;
      }
    }

    s_wbin[warp * 33u + lane] = 0u;
    __syncwarp();

    uint8_t bins[PER_THREAD];
    uint16_t local_rank[PER_THREAD];
    uint32_t fresh_masks[PER_THREAD];
    uint32_t fresh_total = 0u;
    uint32_t w_cnt0 = 0u;
    uint32_t w_cnt30 = 0u;
    uint32_t local_total = 0u;

#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      const IdType pg = pages[i];
      uint8_t b;
      if (pg == kHostBatchNoEntry) b = 31u;
      else if (pg >= host_start) b = 0u;
      else if (pg < 0) {
        const uint32_t cslot = static_cast<uint32_t>(-pg - 1);
        b = static_cast<uint8_t>(1u + min(28u, order_bits ? logical_bin[i] : (cslot >> pool_key_shift)));
      } else b = 30u;
      bins[i] = b;

      const uint32_t fm = __ballot_sync(0xffffffffu, b == 0u && claimed[i] == 0u);
      const uint32_t m0 = __ballot_sync(0xffffffffu, b == 0u);
      const uint32_t m30 = __ballot_sync(0xffffffffu, b == 30u);
      const uint32_t ml = __ballot_sync(0xffffffffu, b >= 1u && b <= 30u);
      fresh_masks[i] = fm;
      fresh_total += __popc(fm);
      local_total += __popc(ml);

      if (b == 0u) local_rank[i] = static_cast<uint16_t>(w_cnt0 + __popc(m0 & lower));
      else if (b == 30u) local_rank[i] = static_cast<uint16_t>(w_cnt30 + __popc(m30 & lower));
      else if (b <= 29u) local_rank[i] = static_cast<uint16_t>(atomicAdd(s_wbin + warp * 33u + b, 1u));
      else local_rank[i] = 0u;
      w_cnt0 += __popc(m0);
      w_cnt30 += __popc(m30);
    }

    if (lane == 0u) {
      s_wbin[warp * 33u + 0u] = w_cnt0;
      s_wbin[warp * 33u + 30u] = w_cnt30;
      warp_totals[warp] = uint64_t(fresh_total) | (uint64_t(w_cnt0) << 16) |
                          (uint64_t(local_total) << 32);
    }
    __syncthreads();

    if (warp == 0u) {
      uint32_t run = 0u;
      if (lane <= 30u) {
#pragma unroll
        for (uint32_t w = 0u; w < NUM_WARPS; ++w) {
          const uint32_t c = s_wbin[w * 33u + lane];
          s_wbin[w * 33u + lane] = run;
          run += c;
        }
      }
      uint32_t inc = run;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= static_cast<uint32_t>(off)) inc += n;
      }
      s_bin_base[lane] = inc - run;
      if (lane == 0u) {
        uint64_t total = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < NUM_WARPS; ++w) total += warp_totals[w];
        const uint32_t h_cnt = uint32_t((total >> 16) & 65535u);
        const uint32_t l_cnt = uint32_t(total >> 32);
        host_batch_row_claims(params)[row] = uint32_t(total & 65535u);
        params.state[kHostBatchHostCounts + row] = h_cnt;
        host_batch_local_cursors(params)[row] = l_cnt;
        s_counts[0] = h_cnt;
        s_counts[1] = h_cnt + l_cnt;
      }
    }

    uint64_t prefix = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < NUM_WARPS; ++w) {
      if (w < warp) prefix += warp_totals[w];
    }
    uint32_t first = uint32_t(prefix & 65535u);
#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      if ((fresh_masks[i] >> lane) & 1u) {
        const uint32_t rank = first + __popc(fresh_masks[i] & lower);
        const uint32_t hs_val = (row << kHostBatchRankBits | rank) + 2u;
        asm volatile("st.weak.global.cs.u32 [%0], %1;"
                     :: "l"(params.host_slot + (orig_pages[i] - host_start)), "r"(hs_val) : "memory");
        pages[i] |= kHostBatchOwnerBit;
      }
      first += __popc(fresh_masks[i]);
    }

    if (update_cache) {
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const IdType opg = orig_pages[i];
        if (opg >= host_start && !((cached_mask >> i) & 1u)) {
          const uint32_t pg_u = static_cast<uint32_t>(opg);
          const uint32_t s = (pg_u * 2654435761u) >> 20;
          const uint32_t tag = pg_u + 1u;
          const unsigned long long val64 =
              (static_cast<unsigned long long>(static_cast<uint32_t>(cur_slots[i])) << 32) |
              static_cast<unsigned long long>(tag);
          const unsigned long long prev0 = atomicCAS(hc64 + s * 2u + 0u, 0ULL, val64);
          if (prev0 != 0ULL && static_cast<uint32_t>(prev0) != tag) {
            atomicCAS(hc64 + s * 2u + 1u, 0ULL, val64);
          }
        }
      }
      cache_warm = true;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < PER_THREAD; ++i) {
      const uint8_t b = bins[i];
      if (b <= 30u) {
        const uint32_t dst = s_bin_base[b] + s_wbin[warp * 33u + b] + local_rank[i];
        s_out[dst] = pages[i];
      }
    }
    __syncthreads();

    const uint32_t live = s_counts[1];
    IdType* const dst_remap = params.remap + begin;
    if ((((reinterpret_cast<uintptr_t>(dst_remap)) & 15u) == 0u) && (live >= 4u)) {
      const uint32_t live4 = live >> 2u;
      const uint4* const s_out4 = reinterpret_cast<const uint4*>(s_out);
      uint4* const dst4 = reinterpret_cast<uint4*>(dst_remap);
      for (uint32_t pos4 = tid; pos4 < live4; pos4 += THREADS) {
        const uint4 v = s_out4[pos4];
        asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst4 + pos4), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      const uint32_t tail_base = live4 << 2u;
      if (tid < (live - tail_base)) dst_remap[tail_base + tid] = s_out[tail_base + tid];
    } else {
      for (uint32_t pos = tid; pos < live; pos += THREADS) dst_remap[pos] = s_out[pos];
    }
    __syncthreads();

    if (tid < 32u) {
      if (lane == 0u) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(row_done + row), "r"(stamp) : "memory");
      }
#ifdef FLASHINFER_FAR_EMU
      if (cap_prefix_enabled(params) && row < params.cap_prefix_rows) {
        const uint32_t p_rows = min(params.cap_prefix_rows, params.num_rows);
        const uint32_t prev = (lane == 0u) ? atomicAdd(ctrl + 8, 1u) : 0u;
        if (__shfl_sync(0xffffffffu, prev + 1u == p_rows ? 1 : 0, 0)) {
          warp_post_prefix_fifo(params);
        }
      }
#endif
      if (lane == 0u) atomicAdd(ctrl + 1, 1u);
    }
  };

#pragma unroll 1
  while (chunk_start < split4) {
    if (use_cache) {
      for (uint32_t idx = tid; idx < kCacheSets; idx += THREADS) hc4[idx] = z4;
      cache_warm = false;
      __syncthreads();
    }
    const uint32_t chunk_end = min(chunk_start + chunk_rows, split4);
    const uint32_t C = chunk_end - chunk_start;
    bool use_wg3 = allow_wg3 && use_cache && (C == 4u);
    if (use_wg3) {
      if (tid < 4u) {
        const IdType b = params.kv_indptr[chunk_start + tid];
        s_rbegin[tid] = b;
        s_rlen[tid] = params.kv_indptr[chunk_start + tid + 1u] - b;
      }
      __syncthreads();
      if (s_rlen[1] > 2048u || s_rlen[2] > 2048u || s_rlen[3] > 2048u) use_wg3 = false;
    }

    if (use_wg3) {
      // Pass 1: Row 0 on all 384 threads -> warms hit_cache with hits + misses!
      run_row_384(chunk_start, true);
      __syncthreads();

      // Pass 2: Rows 1, 2, 3 IN PARALLEL across 3 independent 128-thread warpgroups!
      // hit_cache is 100% read-only -> zero races, 3x latency hiding, 4-warp bar.sync 128!
      const uint32_t wg = tid >> 7u;       // 0..2
      const uint32_t wtid = tid & 127u;    // 0..127
      const uint32_t wwarp = wtid >> 5u;   // 0..3
      const uint32_t bar_id = 2u + wg;     // 2, 3, 4
      const uint32_t row = chunk_start + 1u + wg;
      const IdType begin = s_rbegin[1u + wg];
      const uint32_t len = s_rlen[1u + wg];

      uint8_t* const wg_smem = smem + wg * 10240u;
      uint32_t* const wg_wbin = reinterpret_cast<uint32_t*>(wg_smem);
      uint32_t* const wg_bin_base = reinterpret_cast<uint32_t*>(wg_smem + 576u);
      uint64_t* const wg_wtotals = reinterpret_cast<uint64_t*>(wg_smem + 704u);
      uint32_t* const wg_counts = reinterpret_cast<uint32_t*>(wg_smem + 736u);
      IdType* const wg_out = reinterpret_cast<IdType*>(wg_smem + 1024u);

      // Direct-to-register 4x uint4 coalesced kv_indices load (128 * 16 = 2048 exact, 0 SMEM bounce!)
      IdType p[16];
      const IdType* const src_kv = params.kv_indices + begin;
      if ((((reinterpret_cast<uintptr_t>(src_kv)) & 15u) == 0u) && ((len & 3u) == 0u)) {
        const uint32_t len4 = len >> 2u;
        const uint4* const src4 = reinterpret_cast<const uint4*>(src_kv);
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
          const uint32_t j4 = k * 128u + wtid;
          if (j4 < len4) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src4 + j4));
            IdType v0 = static_cast<IdType>(v.x);
            IdType v1 = static_cast<IdType>(v.y);
            IdType v2 = static_cast<IdType>(v.z);
            IdType v3 = static_cast<IdType>(v.w);
            p[k * 4u + 0u] = v0 < 0 ? kHostBatchNoEntry : v0;
            p[k * 4u + 1u] = v1 < 0 ? kHostBatchNoEntry : v1;
            p[k * 4u + 2u] = v2 < 0 ? kHostBatchNoEntry : v2;
            p[k * 4u + 3u] = v3 < 0 ? kHostBatchNoEntry : v3;
          } else {
            p[k * 4u + 0u] = kHostBatchNoEntry;
            p[k * 4u + 1u] = kHostBatchNoEntry;
            p[k * 4u + 2u] = kHostBatchNoEntry;
            p[k * 4u + 3u] = kHostBatchNoEntry;
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
          const uint32_t j = i * 128u + wtid;
          IdType pg = kHostBatchNoEntry;
          if (j < len) {
            asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(pg) : "l"(src_kv + j));
            if (pg < 0) pg = kHostBatchNoEntry;
          }
          p[i] = pg;
        }
      }

      // Read-only hit_cache lookup + resident/stamp/CAS only on ~15% cache misses!
      uint16_t fresh_bits = 0u;
#pragma unroll
      for (uint32_t i = 0u; i < 16u; ++i) {
        const IdType pg = p[i];
        if (pg >= host_start) {
          const uint32_t pg_u = static_cast<uint32_t>(pg);
          const uint32_t s = (pg_u * 2654435761u) >> 20;
          const uint4 e = hc4[s];
          const uint32_t tag = pg_u + 1u;
          int32_t cs;
          bool hit = false;
          if (e.x == tag) { cs = static_cast<int32_t>(e.y); hit = true; }
          else if (e.z == tag) { cs = static_cast<int32_t>(e.w); hit = true; }
          else { cs = __ldg(params.resident + (pg - host_start)); }
          if (cs >= 0) {
            if (!hit) {
              asm volatile("st.weak.global.cs.u32 [%0], %1;"
                           :: "l"(params.slot_stamp + static_cast<uint32_t>(cs)), "r"(stamp) : "memory");
            }
            p[i] = host_batch_cached_entry(params, cs);
          } else if (!hit) {
            if (atomicCAS(params.host_slot + (pg - host_start), 0u, 1u) == 0u) {
              fresh_bits |= static_cast<uint16_t>(1u << i);
            }
          }
        }
      }

      // 4-warp 32-bin counting sort
      wg_wbin[wwarp * 33u + lane] = 0u;
      __syncwarp();

      uint8_t bins[16];
      uint16_t lrank[16];
      uint32_t fresh_total = 0u;
      uint32_t w_cnt0 = 0u;
      uint32_t w_cnt30 = 0u;
      uint32_t local_total = 0u;

#pragma unroll
      for (uint32_t i = 0u; i < 16u; ++i) {
        const IdType pg = p[i];
        uint8_t b;
        if (pg == kHostBatchNoEntry) b = 31u;
        else if (pg >= host_start) b = 0u;
        else if (pg < 0) {
          const uint32_t cslot = static_cast<uint32_t>(-pg - 1);
          b = static_cast<uint8_t>(1u + min(28u, cslot >> pool_key_shift));
        } else b = 30u;
        bins[i] = b;

        const uint32_t fm = __ballot_sync(0xffffffffu, (fresh_bits >> i) & 1u);
        const uint32_t m0 = __ballot_sync(0xffffffffu, b == 0u);
        const uint32_t m30 = __ballot_sync(0xffffffffu, b == 30u);
        const uint32_t ml = __ballot_sync(0xffffffffu, b >= 1u && b <= 30u);
        fresh_total += __popc(fm);
        local_total += __popc(ml);

        if (b == 0u) lrank[i] = static_cast<uint16_t>(w_cnt0 + __popc(m0 & lower));
        else if (b == 30u) lrank[i] = static_cast<uint16_t>(w_cnt30 + __popc(m30 & lower));
        else if (b <= 29u) lrank[i] = static_cast<uint16_t>(atomicAdd(wg_wbin + wwarp * 33u + b, 1u));
        else lrank[i] = 0u;
        w_cnt0 += __popc(m0);
        w_cnt30 += __popc(m30);
      }

      if (lane == 0u) {
        wg_wbin[wwarp * 33u + 0u] = w_cnt0;
        wg_wbin[wwarp * 33u + 30u] = w_cnt30;
        wg_wtotals[wwarp] = uint64_t(fresh_total) | (uint64_t(w_cnt0) << 16) |
                            (uint64_t(local_total) << 32);
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

      if (wwarp == 0u) {
        uint32_t run = 0u;
        if (lane <= 30u) {
#pragma unroll
          for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t c = wg_wbin[w * 33u + lane];
            wg_wbin[w * 33u + lane] = run;
            run += c;
          }
        }
        uint32_t inc = run;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
          if (lane >= static_cast<uint32_t>(off)) inc += n;
        }
        wg_bin_base[lane] = inc - run;
        if (lane == 0u) {
          const uint64_t total = wg_wtotals[0] + wg_wtotals[1] + wg_wtotals[2] + wg_wtotals[3];
          const uint32_t h_cnt = uint32_t((total >> 16) & 65535u);
          const uint32_t l_cnt = uint32_t(total >> 32);
          host_batch_row_claims(params)[row] = uint32_t(total & 65535u);
          params.state[kHostBatchHostCounts + row] = h_cnt;
          host_batch_local_cursors(params)[row] = l_cnt;
          wg_counts[0] = h_cnt;
          wg_counts[1] = h_cnt + l_cnt;
        }
      }

      if (__any_sync(0xffffffffu, fresh_bits != 0u)) {
        uint64_t prefix = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
          if (w < wwarp) prefix += wg_wtotals[w];
        }
        uint32_t first = uint32_t(prefix & 65535u);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
          const uint32_t fm = __ballot_sync(0xffffffffu, (fresh_bits >> i) & 1u);
          if ((fresh_bits >> i) & 1u) {
            const uint32_t rank = first + __popc(fm & lower);
            const uint32_t hs_val = (row << kHostBatchRankBits | rank) + 2u;
            asm volatile("st.weak.global.cs.u32 [%0], %1;"
                         :: "l"(params.host_slot + (p[i] - host_start)), "r"(hs_val) : "memory");
            p[i] |= kHostBatchOwnerBit;
          }
          first += __popc(fm);
        }
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

#pragma unroll
      for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t b = bins[i];
        if (b <= 30u) {
          const uint32_t dst = wg_bin_base[b] + wg_wbin[wwarp * 33u + b] + lrank[i];
          wg_out[dst] = p[i];
        }
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

      const uint32_t live = wg_counts[1];
      IdType* const dst_remap = params.remap + begin;
      if ((((reinterpret_cast<uintptr_t>(dst_remap)) & 15u) == 0u) && (live >= 4u)) {
        const uint32_t live4 = live >> 2u;
        const uint4* const out4 = reinterpret_cast<const uint4*>(wg_out);
        uint4* const dst4 = reinterpret_cast<uint4*>(dst_remap);
        for (uint32_t pos4 = wtid; pos4 < live4; pos4 += 128u) {
          const uint4 v = out4[pos4];
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst4 + pos4), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        const uint32_t tail_base = live4 << 2u;
        if (wtid < (live - tail_base)) dst_remap[tail_base + wtid] = wg_out[tail_base + wtid];
      } else {
        for (uint32_t pos = wtid; pos < live; pos += 128u) dst_remap[pos] = wg_out[pos];
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

      if (wwarp == 0u) {
        if (lane == 0u) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(row_done + row), "r"(stamp) : "memory");
        }
#ifdef FLASHINFER_FAR_EMU
        if (cap_prefix_enabled(params) && row < params.cap_prefix_rows) {
          const uint32_t p_rows = min(params.cap_prefix_rows, params.num_rows);
          const uint32_t prev = (lane == 0u) ? atomicAdd(ctrl + 8, 1u) : 0u;
          if (__shfl_sync(0xffffffffu, prev + 1u == p_rows ? 1 : 0, 0)) {
            warp_post_prefix_fifo(params);
          }
        }
#endif
        if (lane == 0u) atomicAdd(ctrl + 1, 1u);
      }
      __syncthreads();
    } else {
#pragma unroll 1
      for (uint32_t row = chunk_start; row < chunk_end; ++row) {
        run_row_384(row, use_cache);
      }
    }

    if (stride == 0u) {
      if (tid == 0u) s_row = atomicAdd(ctrl + 15, chunk_rows);
      __syncthreads();
      chunk_start = s_row;
    } else {
      chunk_start += stride;
    }
  }
  if (use_tail2) {
    for (;;) {
      if (tid == 0u) s_row = atomicAdd(ctrl + 16, 2u);
      __syncthreads();
      const uint32_t r0 = split4 + s_row;
      if (r0 >= end_row) break;
      if (use_cache) {
        for (uint32_t idx = tid; idx < kCacheSets; idx += THREADS) hc4[idx] = z4;
        cache_warm = false;
        __syncthreads();
      }
      run_row_384(r0, true);
      if (r0 + 1u < end_row) {
        __syncthreads();
        run_row_384(r0 + 1u, false);
      }
      __syncthreads();
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void resolve_rows_persist(const Params& params, uint8_t* smem,
                                                     uint32_t* ctrl,
                                                     bool write_victim_sentinel = true) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t units = params.num_rows;
  const IdType host_start = params.host_page_start;
  const uint32_t stg_cap = params.staging_capacity;
  constexpr uint32_t kRankMask = (1u << kHostBatchRankBits) - 1u;

  const bool use_smem_base = (units < 4096u);
  uint32_t* const s_base = reinterpret_cast<uint32_t*>(smem);
  if (use_smem_base) {
    for (uint32_t r = tid; r <= units; r += THREADS) {
      s_base[r] = __ldg(params.row_slot_base + r);
    }
    __syncthreads();
  }
  auto get_base = [&](uint32_t owner) -> uint32_t {
    return use_smem_base ? s_base[owner] : __ldg(params.row_slot_base + owner);
  };

  // 1-warp-per-row dynamic claiming (12 warps/CTA, ZERO bar.sync!)
  for (;;) {
    const uint32_t row = __shfl_sync(0xffffffffu, (lane == 0u) ? atomicAdd(ctrl + 13, 1u) : 0u, 0);
    if (row >= units) break;
    const uint32_t host = params.state[kHostBatchHostCounts + row];
    if (host == 0u) continue;
    const IdType begin = params.kv_indptr[row];
    const bool rev = params.cap_opt_rev_host && host <= 2048u;
    if (rev) {
      const uint32_t half = (host + 1u) >> 1u;
      for (uint32_t j0 = lane; j0 < half; j0 += 64u) {
        const uint32_t j1 = j0 + 32u;
        const bool v1 = (j1 < half);
        const uint32_t k0 = host - 1u - j0;
        const uint32_t k1 = host - 1u - j1;
        const bool vr0 = (j0 < k0);
        const bool vr1 = v1 && (j1 < k1);

        const IdType pg_l0 = params.remap[begin + j0];
        const IdType pg_r0 = vr0 ? params.remap[begin + k0] : 0;
        const IdType pg_l1 = v1 ? params.remap[begin + j1] : 0;
        const IdType pg_r1 = vr1 ? params.remap[begin + k1] : 0;

        const bool fl0 = (pg_l0 & kHostBatchOwnerBit) != 0;
        const bool fr0 = vr0 && ((pg_r0 & kHostBatchOwnerBit) != 0);
        const bool fl1 = v1 && ((pg_l1 & kHostBatchOwnerBit) != 0);
        const bool fr1 = vr1 && ((pg_r1 & kHostBatchOwnerBit) != 0);

        const IdType cl0 = pg_l0 & ~kHostBatchOwnerBit;
        const IdType cr0 = pg_r0 & ~kHostBatchOwnerBit;
        const IdType cl1 = pg_l1 & ~kHostBatchOwnerBit;
        const IdType cr1 = pg_r1 & ~kHostBatchOwnerBit;

        const uint32_t dm_l0 = __ldg(params.host_slot + (cl0 - host_start)) - 2u;
        const uint32_t dm_r0 = vr0 ? (__ldg(params.host_slot + (cr0 - host_start)) - 2u) : 0u;
        const uint32_t dm_l1 = v1 ? (__ldg(params.host_slot + (cl1 - host_start)) - 2u) : 0u;
        const uint32_t dm_r1 = vr1 ? (__ldg(params.host_slot + (cr1 - host_start)) - 2u) : 0u;

        const uint32_t ow_l0 = dm_l0 >> kHostBatchRankBits;
        const uint32_t sl_l0 = get_base(ow_l0) + (dm_l0 & kRankMask);
        const uint32_t ow_r0 = dm_r0 >> kHostBatchRankBits;
        const uint32_t sl_r0 = vr0 ? (get_base(ow_r0) + (dm_r0 & kRankMask)) : 0u;
        const uint32_t ow_l1 = dm_l1 >> kHostBatchRankBits;
        const uint32_t sl_l1 = v1 ? (get_base(ow_l1) + (dm_l1 & kRankMask)) : 0u;
        const uint32_t ow_r1 = dm_r1 >> kHostBatchRankBits;
        const uint32_t sl_r1 = vr1 ? (get_base(ow_r1) + (dm_r1 & kRankMask)) : 0u;

        if (ow_l0 == row) {
          params.unique_pages[sl_l0] = cl0;
          if (write_victim_sentinel && fl0 && sl_l0 < stg_cap) params.victim_of[sl_l0] = -2;
        }
        if (vr0 && ow_r0 == row) {
          params.unique_pages[sl_r0] = cr0;
          if (write_victim_sentinel && fr0 && sl_r0 < stg_cap) params.victim_of[sl_r0] = -2;
        }
        if (v1 && ow_l1 == row) {
          params.unique_pages[sl_l1] = cl1;
          if (write_victim_sentinel && fl1 && sl_l1 < stg_cap) params.victim_of[sl_l1] = -2;
        }
        if (vr1 && ow_r1 == row) {
          params.unique_pages[sl_r1] = cr1;
          if (write_victim_sentinel && fr1 && sl_r1 < stg_cap) params.victim_of[sl_r1] = -2;
        }

        const IdType out_l0 = sl_l0 < stg_cap ? host_batch_staged_entry(params, sl_l0) : cl0;
        const IdType out_r0 = sl_r0 < stg_cap ? host_batch_staged_entry(params, sl_r0) : cr0;
        const IdType out_l1 = sl_l1 < stg_cap ? host_batch_staged_entry(params, sl_l1) : cl1;
        const IdType out_r1 = sl_r1 < stg_cap ? host_batch_staged_entry(params, sl_r1) : cr1;

        params.remap[begin + k0] = out_l0;
        if (vr0) params.remap[begin + j0] = out_r0;
        if (v1) params.remap[begin + k1] = out_l1;
        if (vr1) params.remap[begin + j1] = out_r1;
      }
    } else {
      for (uint32_t j = lane; j < host; j += 32u) {
        const IdType pg = params.remap[begin + j];
        const bool is_first = (pg & kHostBatchOwnerBit) != 0;
        const IdType clean_pg = pg & ~kHostBatchOwnerBit;
        const uint32_t claim = __ldg(params.host_slot + (clean_pg - host_start)) - 2u;
        const uint32_t owner = claim >> kHostBatchRankBits;
        const uint32_t slot = get_base(owner) + (claim & kRankMask);
        if (owner == row) {
          params.unique_pages[slot] = clean_pg;
          if (write_victim_sentinel && is_first && slot < stg_cap) params.victim_of[slot] = -2;
        }
        const IdType out_val = slot < stg_cap ? host_batch_staged_entry(params, slot) : clean_pg;
        if (slot < stg_cap || is_first) params.remap[begin + j] = out_val;
      }
    }
  }
}

template <uint32_t Threads, typename Params>
__device__ __forceinline__ void count_available_slots_dyn(const Params& params, uint32_t epoch,
                                                          uint32_t unique, uint32_t tid,
                                                          uint32_t* scratch, uint32_t* ctrl) {
  const uint32_t count = min(unique, params.staging_capacity);
  if (count == 0u) return;
  const uint32_t lane = tid & 31u;
  const uint32_t need_per_pool = ceil_div(count, params.num_pools);
  const uint32_t target_stamp = epoch + 1u;
  auto* const counts = reinterpret_cast<uint32_t*>(params.partial_lse);
  const bool cand_enabled = Params::k_cache_only_static && params.cap_opt_fast_lru &&
      (static_cast<uint64_t>(params.num_pools) * 16384u <=
       static_cast<uint64_t>(params.partial_capacity) * 16384u);

  for (;;) {
    const uint32_t pool = __shfl_sync(0xffffffffu, (lane == 0u) ? atomicAdd(ctrl + 11, 1u) : 0u, 0);
    if (pool >= params.num_pools) break;
    const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
    if (lane == 0u && params.num_pools <= 256u) {
      bool is_fast = false;
      if (cand_enabled && epoch > 0u) {
        const uint32_t* rec = reinterpret_cast<const uint32_t*>(params.partial_o) + pid * 16384u;
        if (rec[0] == epoch) {
          const uint32_t head = rec[1], len = rec[2];
          const bool stagger = (params.cap_opt_wave0_w & 64u) != 0u;
          const uint32_t min_rem = stagger
              ? max(need_per_pool + 64u, 512u)
              : max(need_per_pool + 64u, min(len >> 2u, 3072u));
          if (len > head && (len - head) >= min_rem) is_fast = true;
          else if (!stagger) atomicAdd(ctrl + 17, 1u);
        }
      }
      uint32_t* const lru_order = reinterpret_cast<uint32_t*>(params.partial_lse) + 1600u;
      if (!is_fast) lru_order[atomicAdd(ctrl + 7, 1u)] = pool;
      else lru_order[params.num_pools - 1u - atomicAdd(ctrl + 9, 1u)] = pool;
    }
    const uint32_t base = pid * params.pool_capacity;
    uint32_t av = 0u;
    bool early = false;
    if (params.cap_opt_early_avail && params.pool_capacity >= 512u) {
      const uint32_t* const st1 = params.slot_stamp + base;
      const bool vec2_ok = ((params.pool_capacity & 1u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(st1) & 7u) == 0u);
      const uint2* const st2 = reinterpret_cast<const uint2*>(st1);
      for (uint32_t base_i = 0u; base_i < params.pool_capacity; base_i += 512u) {
        const uint32_t end_i = min(params.pool_capacity, base_i + 512u);
        uint32_t la = 0u;
        if (vec2_ok) {
          const uint32_t b2 = base_i >> 1u;
          const uint32_t e2 = end_i >> 1u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t idx2 = b2 + lane + k * 32u;
            if (idx2 < e2) {
              const uint2 v = __ldg(st2 + idx2);
              la += (v.x != target_stamp) + (v.y != target_stamp);
            }
          }
        } else {
          for (uint32_t i = base_i + lane; i < end_i; i += 32u) {
            la += (__ldg(st1 + i) != target_stamp);
          }
        }
        for (int d = 16; d; d >>= 1) la += __shfl_down_sync(0xffffffffu, la, d);
        av += __shfl_sync(0xffffffffu, la, 0);
        if (av >= need_per_pool) { early = true; break; }
      }
    } else {
      uint32_t la = 0u;
      for (uint32_t i = lane; i < params.pool_capacity; i += 32u) {
        la += (__ldg(params.slot_stamp + base + i) != target_stamp);
      }
      for (int d = 16; d; d >>= 1) la += __shfl_down_sync(0xffffffffu, la, d);
      av = __shfl_sync(0xffffffffu, la, 0);
    }
    if (lane == 0u) {
      counts[pool] = early ? (av | 0x80000000u) : av;
      atomicMin(counts + params.num_pools, av);
    }
  }
}

template <typename Params>
__device__ __forceinline__ void warp_persistent_meta_and_move(const Params& params, uint32_t epoch,
                                                              uint8_t* scratch) {
  if constexpr (!Params::k_persist_prep_static) {
    return;
  } else {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t stamp = epoch + 1u;
    const uint32_t* ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
    const bool par_meta = false;
    if (lane == 0u) {
      while (host_batch_ld_acquire(ctrl + 6) != stamp) __nanosleep(32);
      if (par_meta && params.state[kHostBatchUnique] > 0u) {
        while (host_batch_ld_acquire(ctrl + 21) != stamp) __nanosleep(16);
      }
    }
    __syncwarp();
    const uint32_t unique = params.state[kHostBatchUnique];
    if (unique == 0u) return;
    const uint32_t fetch_rows = ctrl[10];
    warp_stage_host_batch_tma_impl(params, unique, fetch_rows, epoch, scratch);
  }
}


// Copy staged pages Host -> HBM in slot order, `rows` slots per chunk (host_batch_fetch_rows),
// publishing a ready flag per chunk. Slots follow row order (see prepare_host_batch_rows), as do attention
// items. cp.async into shared memory keeps enough PCIe reads in flight: register loads
// (ld.global.cg) reached only ~15 GB/s on sparse 1152-byte rows, cp.async ~26 GB/s. Two buffers
// overlap the next chunk's reads with the copy-out of the current one when shared memory allows.
template <typename KTraits, typename Params>
__device__ __forceinline__ void fetch_host_batch_pages(const Params& params, uint8_t* smem,
                                                       uint32_t epoch, uint32_t unique,
                                                       uint32_t rows, uint32_t active_ctas = 0) {
  using DTypeKV = typename Params::DTypeKV;
  if (active_ctas == 0) active_ctas = params.fetch_ctas;
  constexpr uint32_t ROW = KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE;
  constexpr uint32_t VECS_PER_ROW = ROW * sizeof(DTypeKV) / 16;
  constexpr uint32_t CHUNK_VECS = kHostBatchFetchRows * VECS_PER_ROW;
  constexpr uint32_t BUFFER_FIT = false ? 3u :
      sizeof(typename KTraits::SharedStorage) / (CHUNK_VECS * 16);
  constexpr uint32_t BUFFERS = BUFFER_FIT >= 3 ? 3 : BUFFER_FIT;
  static_assert(sizeof(typename KTraits::SharedStorage) >= CHUNK_VECS * 16);
  static_assert(CHUNK_VECS % KTraits::NUM_THREADS == 0);
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t fetch_id = blockIdx.y - (gridDim.y - active_ctas);
  const uint32_t count = params.stage ? min(unique, params.staging_capacity) : unique;
  uint32_t* flags = host_batch_flags(params);
  uint4* buffer = reinterpret_cast<uint4*>(smem);

  const uint32_t chunk_vecs = rows * VECS_PER_ROW;
  __shared__ int32_t cache_rows[kHostBatchFetchRows];
  __shared__ typename Params::IdType page_ids[BUFFERS][kHostBatchFetchRows];
  __shared__ uint32_t deferred[kHostBatchMaxDeferred], deferred_count;
  if (tid == 0) deferred_count = 0;
#ifdef FLASHINFER_FAR_EMU
  constexpr uint32_t POSTED = 24;
  const uint32_t depth = cap_descriptors_per_cta(active_ctas);
  __shared__ unsigned long long ready[POSTED];
  using namespace ::flashinfer::far_emu;
  const uint32_t chunks = ceil_div(count, rows);
  // Within the request-window budget, all packet descriptors can be posted at
  // once. Reserve the same serialized link time in one operation, in slot order.
  const bool fifo = can_post_fifo(params, count, rows);
  const unsigned long long full_cost =
      (static_cast<unsigned long long>(rows) * ROW * sizeof(DTypeKV) * config.ps_per_byte + 999) / 1000;
  const unsigned long long last_cost =
      (static_cast<unsigned long long>(count - (chunks - 1) * rows) *
       ROW * sizeof(DTypeKV) * config.ps_per_byte + 999) / 1000;
  unsigned long long fifo_start = 0, prefix_start = 0;
  uint32_t prefix = 0;
  if (fifo) {
    auto* signal = fifo_window_state(params);
    auto* start = reinterpret_cast<unsigned long long*>(signal + 2);
    if (tid == 0) {
      while (host_batch_ld_acquire(signal) != epoch + 1) __nanosleep(64);
    }
    __syncthreads();
    fifo_start = *start;
    if (cap_prefix_enabled(params)) {
      prefix = signal[6];
      if (prefix) prefix_start = *reinterpret_cast<const uint64_t*>(signal + 8);
    }
  }
  auto post_request = [&](uint32_t chunk, uint32_t index) {
    if (tid == 0 && chunk * rows < count) {
      const uint32_t rows_here = min(rows, count - chunk * rows);
      ready[index % depth] = token(
          static_cast<unsigned long long>(rows_here) * ROW * sizeof(DTypeKV), epoch, chunk);
    }
  };
  if (!fifo) {
#pragma unroll 1
    for (uint32_t i = 0; i < depth; ++i) {
      post_request(fetch_id + i * active_ctas, i);
    }
  }
#endif
  int64_t ef_policy = 0;
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 4u) != 0) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_policy));
  }
  auto issue = [&](uint32_t chunk, uint32_t buf) {
    if constexpr (Params::shared_fetch_ids) {
      if (tid < rows && chunk * rows + tid < count) {
        page_ids[buf][tid] = params.unique_pages[chunk * rows + tid];
      }
      // This synchronizes the ordinary ID stores without draining the other buffer's
      // outstanding KV cp.async group. Every thread then reuses one shared ID per row.
      __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
      const uint32_t v = i * KTraits::NUM_THREADS + tid;
      const uint32_t slot = chunk * rows + v / VECS_PER_ROW;
      if (v < chunk_vecs && slot < count) {
        const auto page = [&]() {
          if constexpr (Params::shared_fetch_ids)
            return page_ids[buf][v / VECS_PER_ROW];
          else return params.unique_pages[slot];
        }();
        const auto* source = reinterpret_cast<const uint4*>(
            params.ckv + static_cast<int64_t>(page) * ROW);
        if constexpr (Params::flashpipe_attention && (Params::opt_mask & 4u) != 0) {
          uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(buffer + buf * CHUNK_VECS + v));
          asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                       :: "r"(smem_dst), "l"(source + v % VECS_PER_ROW), "l"(ef_policy) : "memory");
        } else {
          cp_async::load_128b<PrefetchMode::kNoPrefetch>(buffer + buf * CHUNK_VECS + v,
                                                         source + v % VECS_PER_ROW);
        }
      }
    }
    cp_async::commit_group();
  };

  uint32_t chunk = fetch_id;
#pragma unroll
  for (uint32_t i = 0; i + 1 < BUFFERS; ++i) {
    const uint32_t initial = fetch_id + i * active_ctas;
    if (initial * rows < count) issue(initial, i);
  }
#pragma unroll 1
  for (uint32_t k = 0; chunk * rows < count; ++k, chunk += active_ctas) {
    const uint32_t next = chunk + (BUFFERS - 1) * active_ctas;
    if (next * rows < count) issue(next, (k + BUFFERS - 1) % BUFFERS);
    if constexpr (BUFFERS == 3) {
      if (next * rows < count) {
        cp_async::wait_group<2>();
      } else if ((chunk + active_ctas) * rows < count) {
        cp_async::wait_group<1>();
      } else {
        cp_async::wait_group<0>();
      }
    } else if constexpr (BUFFERS == 2) {
      if (next * rows < count) {
        cp_async::wait_group<1>();
      } else {
        cp_async::wait_group<0>();
      }
    } else {
      cp_async::wait_group<0>();
    }
    const uint32_t buf = k % BUFFERS;
#ifdef FLASHINFER_FAR_EMU
    if (tid == 0) {
      if (fifo) {
        const auto delay = config.jitter_steps ?
            sample_latency(config.jitter_seed, epoch % config.jitter_steps, chunk) : config.latency_ns;
        const auto cost = chunk + 1 < chunks ? full_cost : last_cost;
        const auto sent = chunk < prefix ? prefix_start + chunk * full_cost :
                                          fifo_start + (chunk - prefix) * full_cost;
        wait_token(sent + cost + delay);
      } else {
        wait_token(ready[k % depth]);
        post_request(chunk + depth * active_ctas, k);
      }
    }
#endif
    __syncthreads();
    auto* destination = reinterpret_cast<uint4*>(
        params.staging +
        (params.cache_slots + static_cast<int64_t>(chunk) * rows) * ROW);
#pragma unroll
    for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
      const uint32_t v = i * KTraits::NUM_THREADS + tid;
      if (params.stage && v < chunk_vecs && chunk * rows + v / VECS_PER_ROW < count) {
        destination[v] = buffer[buf * CHUNK_VECS + v];
      }
    }
    // The resolve step is done, so the dedup entries can be cleared for the next launch.
    if (tid < rows && chunk * rows + tid < count) {
      const auto page = [&]() {
        if constexpr (Params::shared_fetch_ids)
          return page_ids[buf][tid];
        else return params.unique_pages[chunk * rows + tid];
      }();
      params.host_slot[page - params.host_page_start] = 0;
    }
    if (params.stage) {
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flags + chunk), "r"(epoch + 1)
                     : "memory");
      }
    }
    // Fill the LRU cache from the same shared-memory copy, after the attention items waiting on
    // this chunk were released: one more HBM write per page, and no reread. The victims come from
    // the pools' LRU items, which workers run first (see run_host_batch_items). A staged chunk
    // that lands before its victims are chosen is not waited for: blocking here put the LRU
    // selection (~20 us at 4096 slots) on the PCIe stream's critical path at small batch. Its
    // index is kept and it is copied from staging after the loop. In place there is no staged
    // copy, so the loop waits (nothing in this launch waits on these copies).
    if (host_batch_caching(params)) {
      bool ready = true;
      if (tid < rows && chunk * rows + tid < count) {
        const uint32_t* pool_flag = params.pool_flags + params.slot_pool[chunk * rows + tid];
        ready = host_batch_ld_acquire(pool_flag) == epoch + 1;
      }
      const bool defer = params.stage && !__syncthreads_and(ready) &&
                         deferred_count < kHostBatchMaxDeferred;
      if (defer) {
        __syncthreads();
        if (tid == 0) deferred[deferred_count++] = chunk;
      } else {
        if (tid < rows) {
          const uint32_t slot = chunk * rows + tid;
          int32_t victim = -1;
          if (slot < count) {
            const uint32_t* pool_flag = params.pool_flags + params.slot_pool[slot];
            while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
            victim = params.victim_of[slot];
          }
          cache_rows[tid] = victim;
          if constexpr (Params::shared_fetch_ids) {
            if (victim >= 0) {
              const auto page = page_ids[buf][tid];
              const int32_t evicted = params.slot_page[victim];
              if (evicted >= 0) params.resident[evicted - params.host_page_start] = -1;
              params.resident[page - params.host_page_start] = victim;
              params.slot_page[victim] = page;
            }
          } else {
            bind_host_batch_staged_slot(params, slot, victim);
          }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
          const uint32_t v = i * KTraits::NUM_THREADS + tid;
          const int32_t victim = v < chunk_vecs ? cache_rows[v / VECS_PER_ROW] : -1;
          if (victim >= 0) {
            auto* dst_v = reinterpret_cast<uint4*>(
                params.staging + static_cast<int64_t>(victim) * ROW) + (v % VECS_PER_ROW);
            const uint4 val = buffer[buf * CHUNK_VECS + v];
            if constexpr (Params::flashpipe_attention && (Params::opt_mask & 4u) != 0) {
              asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                           :: "l"(dst_v), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
            } else {
              *dst_v = val;
            }
          }
        }
      }
      // The buffer is refilled next.
      __syncthreads();
    }
  }
  // Deferred staged chunks: their victims are chosen by now; copy staging -> cache, HBM to HBM,
  // the whole CTA over each chunk.
  __syncthreads();
#pragma unroll 1
  for (uint32_t d = 0; d < deferred_count; ++d) {
    const uint32_t chunk = deferred[d];
    if (tid < rows) {
      const uint32_t slot = chunk * rows + tid;
      int32_t victim = -1;
      if (slot < count) {
        const uint32_t* pool_flag = params.pool_flags + params.slot_pool[slot];
        while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
        victim = params.victim_of[slot];
      }
      cache_rows[tid] = victim;
      bind_host_batch_staged_slot(params, slot, victim);
    }
    __syncthreads();
    const auto* source = reinterpret_cast<const uint4*>(
        params.staging + (params.cache_slots + static_cast<int64_t>(chunk) * rows) * ROW);
#pragma unroll 4
    for (uint32_t v = tid; v < chunk_vecs; v += KTraits::NUM_THREADS) {
      const int32_t victim = cache_rows[v / VECS_PER_ROW];
      if (victim >= 0) {
        auto* dst_v = reinterpret_cast<uint4*>(params.staging + static_cast<int64_t>(victim) * ROW) + (v % VECS_PER_ROW);
        if constexpr (Params::flashpipe_attention && (Params::opt_mask & 4u) != 0) {
          uint4 val;
          asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(source + v));
          asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                       :: "l"(dst_v), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
        } else {
          *dst_v = source[v];
        }
      }
    }
    __syncthreads();
  }
  // Overflow pages were never staged; clear their dedup entries too.
#pragma unroll 1
  for (uint32_t slot = count + fetch_id * KTraits::NUM_THREADS + tid; slot < unique;
       slot += active_ctas * KTraits::NUM_THREADS) {
    params.host_slot[params.unique_pages[slot] - params.host_page_start] = 0;
  }
}

// Requires the combined [page, 576] layout (kpe right after ckv), so one base select and one
// 64-bit offset serve both parts.
template <typename KTraits, typename Params>
__device__ __forceinline__ void resolve_host_batch_row(const Params& params,
                                                       typename KTraits::IdType page,
                                                       typename KTraits::DTypeKV*& ckv_ptr,
                                                       typename KTraits::DTypeKV*& kpe_ptr) {
  constexpr uint32_t ROW = KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE;
  const bool staged = page < 0;
  const int64_t row = staged ? -static_cast<int64_t>(page) - 1 : (page & ~kHostBatchOwnerBit);
  ckv_ptr = (staged ? params.staging : params.ckv) + row * ROW +
            (threadIdx.x % 8) * upcast_size<typename KTraits::DTypeKV>();
  kpe_ptr = ckv_ptr + KTraits::HEAD_DIM_CKV;
}

// Warp 0 waits until every staged entry of a KV tile has landed; the barrier that precedes each
// tile load then releases the CTA. Keeping the wait out of the per-thread load path and out of a
// second copy of the tile loop avoids spilling the loop's shared-memory offsets.
template <typename KTraits, typename Params>
__device__ __forceinline__ void wait_host_batch_tile(const Params& params, const uint32_t* scratch,
                                                     uint32_t index_base, uint32_t kv_len,
                                                     uint32_t kv_base) {
  static_assert(KTraits::CTA_TILE_KV <= 64);
  if (threadIdx.y != 0 || threadIdx.z != 0) return;
#pragma unroll
  for (uint32_t i = 0; i < KTraits::CTA_TILE_KV; i += 32) {
    const uint32_t kv_idx = kv_base + i + threadIdx.x;
    const typename KTraits::IdType page = kv_idx < kv_len ? params.remap[index_base + kv_idx] : 0;
    // Cached entries (rows below cache_slots) are resident already.
    const uint32_t row = static_cast<uint32_t>(-(page + 1));
    if (page < 0 && row >= params.cache_slots) {
      const uint32_t* flag = host_batch_flags(params) +
                             (row - params.cache_slots) / scratch[kHostBatchScratchFetchRows];
      while (host_batch_ld_acquire(flag) != scratch[kHostBatchScratchEpoch] + 1) __nanosleep(64);
    }
  }
}

// Rows of a KV tile one thread loads, following load_kv's thread layout.
template <typename KTraits>
constexpr uint32_t kHostBatchTileRows = KTraits::NUM_MMA_KV == 1 ? 1 : KTraits::NUM_MMA_KV / 2;

template <typename KTraits>
__device__ __forceinline__ uint32_t host_batch_tile_row(uint32_t j) {
  const uint32_t row = threadIdx.x / 8 + threadIdx.y * 4;
  return KTraits::NUM_MMA_KV == 1 ? row : row + (threadIdx.z + j * 2) * 16;
}

// Page ids are read one tile ahead (see attend_host_batch_tiles), so the load below does not
// wait on them.
template <typename KTraits, typename Params>
__device__ __forceinline__ void read_host_batch_pages(const Params& params, uint32_t index_base,
                                                      uint32_t kv_len, uint32_t kv_base,
                                                      typename KTraits::IdType* pages) {
#pragma unroll
  for (uint32_t j = 0; j < kHostBatchTileRows<KTraits>; ++j) {
    const uint32_t kv_idx = kv_base + host_batch_tile_row<KTraits>(j);
    pages[j] = kv_idx < kv_len ? params.remap[index_base + kv_idx] : 0;
  }
}

// LRU victims of the rows of each pipeline stage (see load_host_batch_kv).
template <typename KTraits>
__device__ __forceinline__ int32_t* host_batch_tile_victims() {
  __shared__ int32_t victims[KTraits::NUM_STAGES * KTraits::CTA_TILE_KV];
  return victims;
}

// load_kv for page size one with staged entries resolved per row.
template <typename KTraits, typename Params>
__device__ __forceinline__ void load_host_batch_kv(typename KTraits::SharedStorage* smem_storage,
                                                   const Params& params,
                                                   const typename KTraits::IdType* pages,
                                                   const uint32_t kv_len, const uint32_t kv_base,
                                                   const uint32_t stage_idx,
                                                   const uint32_t index_base) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  constexpr uint32_t UPCAST_STRIDE_KPE = KTraits::UPCAST_STRIDE_KPE;
  const uint32_t lane_idx = threadIdx.x;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpe_smem(smem_storage->kpe_p_smem[stage_idx]);
  if (KTraits::NUM_MMA_KV == 1 && threadIdx.z != 0) return;
#pragma unroll
  for (uint32_t j = 0; j < kHostBatchTileRows<KTraits>; ++j) {
    const uint32_t smem_row = host_batch_tile_row<KTraits>(j);
    const bool valid = kv_base + smem_row < kv_len;
    DTypeKV *ckv_ptr, *kpe_ptr;
    resolve_host_batch_row<KTraits>(params, pages[j], ckv_ptr, kpe_ptr);
    // In place with the cache, a claiming entry's victim travels with its tile, so the writeback
    // reads no global memory after the tile lands.
    if (host_batch_writes_back(params) && lane_idx % 8 == 0) {
      int32_t* victim = host_batch_tile_victims<KTraits>() + stage_idx * KTraits::CTA_TILE_KV + smem_row;
      if (valid && pages[j] >= 0 && (pages[j] & kHostBatchOwnerBit)) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(
                         static_cast<uint32_t>(__cvta_generic_to_shared(victim))),
                     "l"(params.entry_victim + index_base + kv_base + smem_row));
      } else {
        *victim = -1;
      }
    }
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_CKV / 4; ++mma_d) {
      uint32_t ckv_smem_offset_w = ckv_smem.template get_permuted_offset<UPCAST_STRIDE_CKV>(
          smem_row, 8 * mma_d + lane_idx % 8);
      ckv_smem.load_128b_async<SharedMemFillMode::kFillZero>(ckv_smem_offset_w, ckv_ptr, valid);
      ckv_ptr += 8 * upcast_size<DTypeKV>();
    }
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_KPE / 4; ++mma_d) {
      uint32_t kpe_smem_offset_w = kpe_smem.template get_permuted_offset<UPCAST_STRIDE_KPE>(
          smem_row, 8 * mma_d + lane_idx % 8);
      kpe_smem.load_128b_async<SharedMemFillMode::kFillZero>(kpe_smem_offset_w, kpe_ptr, valid);
      kpe_ptr += 8 * upcast_size<DTypeKV>();
    }
    if constexpr (!Params::fully_staged) FAR_EMU_TILE(KTraits::NUM_STAGES, stage_idx,
                 lane_idx % 8 == 0 && valid && pages[j] >= 0 &&
                     (pages[j] & ~kHostBatchOwnerBit) >= params.host_page_start,
                 (KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE) * sizeof(DTypeKV));
  }
}

// Merge the tail rows' item states after the grid barrier; every CTA takes (row tile, head) units
// so the partial reads spread over all SMs. Loads are batched because each state is an independent
// L2 read. Partial states: HBM item c of tail row tile t at t * num_chunks + c, Host items after
// all HBM states in item order.
// A single query has too few merge heads to fill the grid at several heads per CTA. Give
// each head one CTA, reduce disjoint state subsets in parallel, then combine those float states
// in shared memory. Larger batches use the existing wider merge to avoid extra CTA rounds.
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void merge_host_batch_single_query(const Params& params,
                                                                uint8_t* smem) {
  using DTypeO = typename KTraits::DTypeO;
  constexpr uint32_t VEC = 8;
  constexpr uint32_t BATCH = 4;
  constexpr uint32_t WIDTH = KTraits::HEAD_DIM_CKV / VEC;
  constexpr uint32_t PARTS = KTraits::NUM_THREADS / WIDTH;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t part = tid / WIDTH, feature = tid % WIDTH * VEC;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t max_items = host_batch_max_host_items(params);
  auto* values = reinterpret_cast<float*>(smem);
  auto* maxima = values + PARTS * KTraits::HEAD_DIM_CKV;
  auto* denominators = maxima + PARTS;
#pragma unroll 1
  for (uint32_t unit = blockIdx.y; unit < tail_tiles * KTraits::CTA_TILE_Q; unit += gridDim.y) {
    const uint32_t tile = unit / KTraits::CTA_TILE_Q, h = unit % KTraits::CTA_TILE_Q;
    const uint32_t row = params.full_rows + tile / params.num_head_tiles;
    const uint32_t head_tile = tile % params.num_head_tiles;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk = round_up(ceil_div(length - host, params.num_chunks), KTraits::CTA_TILE_KV);
    const uint32_t hbm_items = chunk ? ceil_div(length - host, chunk) : 0;
    const uint32_t host_items =
        host_batch_host_chunks<KTraits::CTA_TILE_KV>(host, max_items, params.host_item_entries).x;
    const uint32_t host_first = tail_tiles * params.num_chunks +
                               host_batch_host_items(params)[row] + head_tile * host_items;
    const uint32_t states = hbm_items + host_items;
    wait_host_batch_row<ROW_MERGE>(params, row, states);
    state_t<VEC> local;
#pragma unroll 1
    for (uint32_t base = part; base < states; base += PARTS * BATCH) {
      uint4 raw[BATCH];
      float lse[BATCH];
#pragma unroll
      for (uint32_t i = 0; i < BATCH; ++i) {
        const uint32_t k = min(base + i * PARTS, states - 1);
        const uint32_t partial = (k < hbm_items ? tile * params.num_chunks + k
                                               : host_first + k - hbm_items) * KTraits::CTA_TILE_Q + h;
        raw[i] = __ldcg(reinterpret_cast<const uint4*>(
            params.partial_o + static_cast<int64_t>(partial) * KTraits::HEAD_DIM_CKV + feature));
        lse[i] = __ldcg(params.partial_lse + partial);
      }
#pragma unroll
      for (uint32_t i = 0; i < BATCH; ++i) {
        if (base + i * PARTS < states) {
          vec_t<float, VEC> value;
#pragma unroll
          for (uint32_t j = 0; j < VEC; ++j) value[j] = float(reinterpret_cast<const DTypeO*>(&raw[i])[j]);
          local.merge(value, lse[i], 1.f);
        }
      }
    }
    local.o.store(values + part * KTraits::HEAD_DIM_CKV + feature);
    if (tid % WIDTH == 0) {
      maxima[part] = local.m;
      denominators[part] = local.d;
    }
    __syncthreads();
    if (part == 0) {
      state_t<VEC> merged;
#pragma unroll
      for (uint32_t p = 0; p < PARTS; ++p) {
        if (p < states) {
          vec_t<float, VEC> value;
          value.load(values + p * KTraits::HEAD_DIM_CKV + feature);
          merged.merge(value, maxima[p], denominators[p]);
        }
      }
      merged.normalize();
      const uint32_t head = head_tile * KTraits::CTA_TILE_Q + h;
      merged.o.cast_store(params.final_o + row * params.o_stride_n + head * params.o_stride_h + feature);
      if (params.final_lse && tid == 0) {
        params.final_lse[row * params.num_heads + head] =
            merged.get_lse() * (params.return_lse_base_on_e ? math::loge2 : 1.f);
      }
    }
    __syncthreads();
  }
}

template <typename KTraits, uint32_t VEC_SIZE, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void merge_host_batch_chunks(const Params& params) {
  using DTypeO = typename KTraits::DTypeO;
  // Features per thread (see the caller): every pass pays a chain of dependent metadata loads, so
  // fewer, wider passes are faster when there are many units, and narrower ones spread a small
  // merge over more SMs.
  constexpr uint32_t BATCH = 8;
  constexpr uint32_t THREADS_PER_HEAD = KTraits::HEAD_DIM_CKV / VEC_SIZE;
  constexpr uint32_t HEADS_PER_PASS = KTraits::NUM_THREADS / THREADS_PER_HEAD;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t feature = (tid % THREADS_PER_HEAD) * VEC_SIZE;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t max_items = host_batch_max_host_items(params);
  const uint32_t units = tail_tiles * KTraits::CTA_TILE_Q;
#pragma unroll 1
  for (uint32_t unit = blockIdx.y * HEADS_PER_PASS + tid / THREADS_PER_HEAD; unit < units;
       unit += gridDim.y * HEADS_PER_PASS) {
    const uint32_t tile = unit / KTraits::CTA_TILE_Q, h = unit % KTraits::CTA_TILE_Q;
    const uint32_t row = params.full_rows + tile / params.num_head_tiles;
    const uint32_t head_tile = tile % params.num_head_tiles;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t hbm_chunk = round_up(ceil_div(length - host, params.num_chunks), KTraits::CTA_TILE_KV);
    const uint32_t hbm_items = hbm_chunk ? ceil_div(length - host, hbm_chunk) : 0;
    const uint32_t host_items =
        host_batch_host_chunks<KTraits::CTA_TILE_KV>(host, max_items, params.host_item_entries).x;
    const uint32_t host_first = tail_tiles * params.num_chunks +
                                host_batch_host_items(params)[row] + head_tile * host_items;
    const uint32_t states = hbm_items + host_items;
    wait_host_batch_row<ROW_MERGE>(params, row, states);
    state_t<VEC_SIZE> st;
#pragma unroll 1
    for (uint32_t base = 0; base < states; base += BATCH) {
      constexpr uint32_t VECS = VEC_SIZE * sizeof(DTypeO) / 16;
      uint4 raw[BATCH][VECS];
      float lse[BATCH];
#pragma unroll
      for (uint32_t i = 0; i < BATCH; ++i) {
        const uint32_t k = min(base + i, states - 1);
        const uint32_t partial =
            (k < hbm_items ? tile * params.num_chunks + k : host_first + k - hbm_items) *
                KTraits::CTA_TILE_Q + h;
        const auto* source = reinterpret_cast<const uint4*>(
            params.partial_o + static_cast<int64_t>(partial) * KTraits::HEAD_DIM_CKV + feature);
#pragma unroll
        for (uint32_t v = 0; v < VECS; ++v) raw[i][v] = __ldcg(source + v);
        lse[i] = __ldcg(params.partial_lse + partial);
      }
#pragma unroll
      for (uint32_t i = 0; i < BATCH; ++i) {
        if (base + i < states) {
          vec_t<float, VEC_SIZE> o;
#pragma unroll
          for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            o[j] = float(reinterpret_cast<const DTypeO*>(raw[i])[j]);
          }
          st.merge(o, lse[i], 1.f);
        }
      }
    }
    st.normalize();
    const uint32_t head = head_tile * KTraits::CTA_TILE_Q + h;
    st.o.cast_store(params.final_o + row * params.o_stride_n + head * params.o_stride_h + feature);
    if (params.final_lse && tid % THREADS_PER_HEAD == 0) {
      params.final_lse[row * params.num_heads + head] =
          st.get_lse() * (params.return_lse_base_on_e ? math::loge2 : 1.f);
    }
  }
}

// In place with the cache: once a KV tile has landed in shared memory, copy the rows of missed
// Host pages that this row claimed into their LRU victims (the LRU step chose, stamped and bound
// them before the second grid barrier; their slots came with the tile). Metadata loads here
// stalled the tile loop: ~370 us over 85k misses at 256 rows, even with the far tier in HBM. Each page is read over the link once, by
// the attention that needs it, and written back from on-chip memory, so no SM is set aside to
// fetch: a fetch CTA moves at most ~21 GB/s (about 40 KB of far reads in flight per SM), so
// filling the cache from fetch CTAs took 12+ of 108 SMs to keep up with NVLink and still read
// each miss twice. Mirrors load_host_batch_kv's thread layout, so every thread reads back the
// shared-memory chunks it loaded.
template <typename KTraits, typename Params>
__device__ __forceinline__ void writeback_host_batch_tile(const Params& params,
                                                          typename KTraits::SharedStorage& storage,
                                                          uint32_t index_base, uint32_t kv_len,
                                                          uint32_t kv_base, uint32_t stage_idx) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t ROW = KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  constexpr uint32_t UPCAST_STRIDE_KPE = KTraits::UPCAST_STRIDE_KPE;
  if (!host_batch_writes_back(params)) return;
  if (KTraits::NUM_MMA_KV == 1 && threadIdx.z != 0) return;
  const uint32_t lane_idx = threadIdx.x;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(storage.ckv_smem[stage_idx]);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpe_smem(storage.kpe_p_smem[stage_idx]);
#pragma unroll
  for (uint32_t j = 0; j < kHostBatchTileRows<KTraits>; ++j) {
    const uint32_t smem_row = host_batch_tile_row<KTraits>(j);
    const uint32_t kv_idx = kv_base + smem_row;
    if (kv_idx >= kv_len) continue;
    const int32_t victim =
        host_batch_tile_victims<KTraits>()[stage_idx * KTraits::CTA_TILE_KV + smem_row];
    if (victim < 0) continue;
    DTypeKV* destination = params.staging + static_cast<int64_t>(victim) * ROW +
                           (lane_idx % 8) * upcast_size<DTypeKV>();
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_CKV / 4; ++mma_d) {
      *reinterpret_cast<b128_t*>(destination + mma_d * 8 * upcast_size<DTypeKV>()) =
          ckv_smem.base[ckv_smem.template get_permuted_offset<UPCAST_STRIDE_CKV>(
              smem_row, 8 * mma_d + lane_idx % 8)];
    }
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_KPE / 4; ++mma_d) {
      *reinterpret_cast<b128_t*>(destination + KTraits::HEAD_DIM_CKV +
                                 mma_d * 8 * upcast_size<DTypeKV>()) =
          kpe_smem.base[kpe_smem.template get_permuted_offset<UPCAST_STRIDE_KPE>(
              smem_row, 8 * mma_d + lane_idx % 8)];
    }
  }
}

// The native MLA tile loop over the KV tiles of one item, last tile first. Tiles below
// host_tiles hold Host entries; HBM tiles therefore run before any wait on PCIe. The next tile's
// page ids are read at the top of each iteration: native load_kv hides that latency behind the
// PV MMAs it schedules past the barrier, which the conditional Host wait here prevents.
template <typename KTraits, typename Params>
__device__ __forceinline__ void attend_host_batch_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, int host_tiles, float (*s_frag)[8], float (*o_frag)[8], float* m, float* d) {
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr int32_t NUM_STAGES = KTraits::NUM_STAGES;
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  int kv_tile_idx = ceil_div(kv_len, CTA_TILE_KV) - 1;
  const int mask_tile_idx = kv_len / CTA_TILE_KV;
#ifdef FLASHINFER_FAR_EMU
  ::flashinfer::far_emu::State far_emu_state{0, 0, -1};
  if constexpr (!Params::fully_staged) ::flashinfer::far_emu::init<NUM_STAGES>();
#endif
#pragma unroll
  for (int stage_idx = 0; stage_idx < NUM_STAGES; ++stage_idx) {
    if (kv_tile_idx - stage_idx >= 0 && kv_tile_idx - stage_idx < host_tiles) {
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len,
                                    (kv_tile_idx - stage_idx) * CTA_TILE_KV);
    }
  }
  __syncthreads();
#pragma unroll
  for (int stage_idx = 0; stage_idx < NUM_STAGES; ++stage_idx) {
    if (kv_tile_idx - stage_idx >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len,
                                     (kv_tile_idx - stage_idx) * CTA_TILE_KV, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len,
                                  (kv_tile_idx - stage_idx) * CTA_TILE_KV,
                                  (kv_tile_idx - stage_idx) % NUM_STAGES, index_base);
      cp_async::commit_group();
    }
  }

  // The noncausal mask only depends on the KV position, so no query offset is passed.
#pragma unroll 1
  for (; kv_tile_idx >= mask_tile_idx && kv_tile_idx > 0; --kv_tile_idx) {
    const int next = kv_tile_idx - NUM_STAGES;
    if (next >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next * CTA_TILE_KV, pages);
    cp_async::wait_group<NUM_STAGES - 1>();
    if constexpr (!Params::fully_staged) FAR_EMU_WAIT(NUM_STAGES, kv_tile_idx % NUM_STAGES);
    __syncthreads();
    if constexpr (!Params::fully_staged) FAR_EMU_PREFETCH(NUM_STAGES, (kv_tile_idx + NUM_STAGES - 1) % NUM_STAGES);
    writeback_host_batch_tile<KTraits>(params, storage, index_base, kv_len,
                                       kv_tile_idx * CTA_TILE_KV, kv_tile_idx % NUM_STAGES);
    compute_mla_qk<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag);
    logits_mask_<KTraits>(0, kv_tile_idx * CTA_TILE_KV, 1, kv_len, kv_len, params.num_heads,
                          s_frag);
    update_mdo_states_<KTraits>(&storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag, m, d);
    compute_mla_pv<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag);
    if (next >= 0) {
      if (next < host_tiles) {
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next * CTA_TILE_KV);
      }
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next * CTA_TILE_KV,
                                  next % NUM_STAGES, index_base);
      cp_async::commit_group();
    }
  }

#pragma unroll 1
  for (; kv_tile_idx + 1 > NUM_STAGES; --kv_tile_idx) {
    const int next = kv_tile_idx - NUM_STAGES;
    read_host_batch_pages<KTraits>(params, index_base, kv_len, next * CTA_TILE_KV, pages);
    cp_async::wait_group<NUM_STAGES - 1>();
    if constexpr (!Params::fully_staged) FAR_EMU_WAIT(NUM_STAGES, kv_tile_idx % NUM_STAGES);
    __syncthreads();
    if constexpr (!Params::fully_staged) FAR_EMU_PREFETCH(NUM_STAGES, (kv_tile_idx + NUM_STAGES - 1) % NUM_STAGES);
    writeback_host_batch_tile<KTraits>(params, storage, index_base, kv_len,
                                       kv_tile_idx * CTA_TILE_KV, kv_tile_idx % NUM_STAGES);
    compute_mla_qk<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag);
    update_mdo_states_<KTraits>(&storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag, m, d);
    compute_mla_pv<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag);
    if (next < host_tiles) {
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next * CTA_TILE_KV);
    }
    __syncthreads();
    load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next * CTA_TILE_KV,
                                next % NUM_STAGES, index_base);
    cp_async::commit_group();
  }
  cp_async::wait_group<0>();
  if constexpr (!Params::fully_staged) FAR_EMU_WAIT_ALL(NUM_STAGES);
  __syncthreads();

#pragma unroll
  for (; kv_tile_idx >= 0; --kv_tile_idx) {
    writeback_host_batch_tile<KTraits>(params, storage, index_base, kv_len,
                                       kv_tile_idx * CTA_TILE_KV, kv_tile_idx % NUM_STAGES);
    compute_mla_qk<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag);
    logits_mask_<KTraits>(0, kv_tile_idx * CTA_TILE_KV, 1, kv_len, kv_len, params.num_heads,
                          s_frag);
    update_mdo_states_<KTraits>(&storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag, m, d);
    compute_mla_pv<KTraits>(&storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag);
  }
}

// Exclusive scan of one value per thread over the CTA; returns (prefix, total). Two barriers.
template <uint32_t THREADS>
__device__ __forceinline__ uint2 host_batch_thread_scan(uint32_t value, uint32_t* warp_sums) {
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32, warp = tid / 32;
  uint32_t sum = value;
#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset *= 2) {
    const uint32_t other = __shfl_up_sync(0xffffffff, sum, offset);
    if (lane >= offset) sum += other;
  }
  if (lane == 31) warp_sums[warp] = sum;
  __syncthreads();
  uint32_t prefix = sum - value, total = 0;
#pragma unroll
  for (uint32_t w = 0; w < THREADS / 32; ++w) {
    if (w < warp) prefix += warp_sums[w];
    total += warp_sums[w];
  }
  __syncthreads();
  return make_uint2(prefix, total);
}

// In place: the claiming entry of the pool's staged-th miss, from the row bases of the claims.
template <typename Params>
__device__ __forceinline__ int32_t host_batch_claim_entry(const Params& params, uint32_t pool,
                                                          const uint32_t* row_base,
                                                          uint32_t staged) {
  uint32_t low = params.pool_row_start[pool], high = params.pool_row_start[pool + 1] - 1;
  while (low < high) {
    const uint32_t mid = (low + high + 1) / 2;
    if (row_base[mid] <= staged) low = mid; else high = mid - 1;
  }
  return params.claim_entry[params.kv_indptr[low] + staged - row_base[low]];
}

// LRU item of one pool: give each page the pool's rows missed this launch a cache slot, taking
// the least recently used slots that no entry of this launch hits, and publish the pool's flag
// for the fetch loop, which copies the pages in (see fetch_host_batch_pages). Runs after the
// second grid barrier, when every hit of this launch is stamped and every missed page has its
// slot. Stamps are launch epochs, so this is exact LRU at launch granularity: entries hit in the
// same launch are equally recent, as in a per-step LRU list.
// At small batch this item sits on the critical path (the fetch loop waits for its victims), so
// it is built for latency. The stamps are read once, coalesced, into shared memory; a radix
// select over only the bytes in which the keys differ finds the m-th oldest (stamps are small
// epochs, so usually one pass), with warp-aggregated histogram atomics since most keys share a
// value; the victims are listed in shared memory, and every thread then binds a share of them.
// Victims pair with missed pages in any order. Reading the stamps per thread in contiguous runs,
// and binding victims in the thread that found them, serialized dependent global round trips:
// ~23 us for 4096 slots and 150 victims.
// Not inlined: the tile loop that shares this item loop must keep its registers.
// In place (host_batch_writes_back) it runs between the grid barriers instead, from each CTA's
// own scan of the row claims (`row_base`), and only chooses and stamps victims: the attention
// CTAs that load the pages bind them (see writeback_host_batch_tile), so it never waits for or
// re-reads a page.
template <typename KTraits, typename Params>
__device__ __noinline__ void run_host_batch_lru(const Params& params, uint8_t* smem,
                                                uint32_t pool, uint32_t epoch, uint32_t unique,
                                                const uint32_t* row_base = nullptr,
                                                uint32_t explicit_first = 0xffffffffu,
                                                uint32_t explicit_last = 0xffffffffu,
                                                bool force_refill = false) {
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t stamp = epoch + 1;
  const uint32_t capacity = params.pool_capacity;
  const uint32_t count = params.stage ? min(unique, params.staging_capacity) : unique;
  const auto slot_base = [&](uint32_t row) {
    return row_base ? (row < params.num_rows ? row_base[row] : unique) : params.row_slot_base[row];
  };
  const bool pooled = params.cap_opt_pooled_cache && !params.cache_only;
  const uint32_t* shard_slots = reinterpret_cast<const uint32_t*>(params.partial_o);
  const uint32_t max_sstride = pooled ? (params.partial_capacity * 16384u) / max(1u, params.num_pools) : 0u;
  const uint32_t shard_stride = pooled
      ? min(min(params.staging_capacity, max_sstride), 4096u)
      : 0u;
  uint32_t first, last;
  const bool stripe = params.cache_only && reinterpret_cast<const uint32_t*>(params.partial_lse)[params.num_pools] >= ceil_div(count, params.num_pools);
  if (stripe) {
    first = 0;
    last = count / params.num_pools + uint32_t(pool < count % params.num_pools);
  } else if (params.cache_only) {
    // Each shard takes a contiguous range proportional to its available slots.
    // floor differences exhaust the entire pool and never exceed local capacity.
    auto* bounds = reinterpret_cast<uint32_t*>(smem);
    if (tid < 32) {
      uint32_t before = 0, total = 0;
      const auto* counts = reinterpret_cast<const uint32_t*>(params.partial_lse);
      for (uint32_t p = lane; p < params.num_pools; p += 32) {
        const uint32_t n = counts[p];
        total += n;
        if (p < pool) before += n;
      }
      for (int d = 16; d; d >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, d);
        before += __shfl_down_sync(0xffffffffu, before, d);
      }
      if (lane == 0) {
        const uint32_t take = min(count, total);
        bounds[0] = total ? uint64_t(before) * take / total : 0;
        bounds[1] = total ? uint64_t(before + counts[pool]) * take / total : 0;
        bounds[2] = take;
      }
    }
    __syncthreads();
    first = bounds[0];
    last = bounds[1];
    const uint32_t admitted = bounds[2];
    __syncthreads();
    // Only when every available slot is used: read remaining pages directly from host.
    for (uint32_t i = admitted + pool * THREADS + tid; i < count; i += params.num_pools * THREADS)
      asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(params.victim_of + i), "r"(-1) : "memory");
  } else {
    first = pooled ? 0u : (explicit_first != 0xffffffffu
      ? explicit_first : min(slot_base(params.pool_row_start[pool]), count));
    last = pooled
      ? min(reinterpret_cast<const uint32_t*>(params.partial_lse)[pool * 32u], shard_stride)
      : (explicit_last != 0xffffffffu
          ? explicit_last : min(slot_base(params.pool_row_start[pool + 1]), count));
  }
  constexpr uint32_t kCandStride = 16384u;
  constexpr uint32_t kCandCap = 16376u;
  const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
  const bool cand_enabled = Params::k_cache_only_static && params.cap_opt_fast_lru &&
      (static_cast<uint64_t>(params.num_pools) * kCandStride <=
       static_cast<uint64_t>(params.partial_capacity) * 16384u);
  uint32_t* cand_rec = cand_enabled
      ? (reinterpret_cast<uint32_t*>(params.partial_o) + pid * kCandStride) : nullptr;
  const uint32_t bstage_cap = (Params::k_cache_only_static && stripe) ? params.cap_bstage_rows : 0u;
  int32_t* const bstage_vic = reinterpret_cast<int32_t*>(params.partial_o) + 2228224u;
  auto emit_stripe_victim = [&](uint32_t dst_idx, int32_t vslot) {
    if (bstage_cap > 0u && dst_idx < bstage_cap) {
      if (atomicCAS(params.victim_of + dst_idx, -2, vslot) == -3) {
        bstage_vic[dst_idx] = vslot;
      }
    } else {
      params.victim_of[dst_idx] = vslot;
    }
  };
  if (first == last) {
    if (tid == 0) {
      if (cand_enabled && epoch > 0u && cand_rec[0] == epoch) cand_rec[0] = epoch + 1u;
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                   "r"(epoch + 1) : "memory");
    }
    return;
  }
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 8u) != 0) {
    if (row_base == nullptr) {
      constexpr uint32_t NUM_WARPS = THREADS / 32;
      constexpr uint32_t BINS = 512;
      uint32_t* keys = reinterpret_cast<uint32_t*>(smem);
      uint32_t* warp_hist = keys + capacity;
      uint32_t* hist = warp_hist + NUM_WARPS * BINS;
      uint32_t* warp_sums = hist + BINS;
      uint32_t* selected = warp_sums + NUM_WARPS;
      const uint32_t base = pid * capacity;
      const uint32_t* stamps = params.slot_stamp + base;

      // Fast O(miss) exact LRU path using previous step's sorted cold candidates.
      if constexpr (Params::k_cache_only_static) {
        if (!force_refill && cand_enabled && stripe && epoch > 0u && cand_rec[0] == epoch) {
          const uint32_t need = last - first;
          const uint32_t head = cand_rec[1];
          const uint32_t len = cand_rec[2];
          const uint32_t t_hi = cand_rec[3];
          const uint32_t rem = len > head ? (len - head) : 0u;
          if (rem >= need) {
            // Ultra-fast 1-item/thread pass (384 candidates -> 50% fewer random loads for need <= 280!)
            if (need <= 280u) {
              const uint32_t win1 = min(rem, THREADS);
              uint32_t c0 = 0u;
              uint32_t ok = 0u;
              if (tid < win1) {
                c0 = __ldg(cand_rec + 4u + head + tid);
                ok = (__ldg(stamps + c0) <= t_hi) ? 1u : 0u;
              }
              const uint2 scan1 = host_batch_thread_scan<THREADS>(ok, warp_sums);
              if (scan1.y >= need) {
                if (ok && scan1.x < need) {
                  const int32_t slot = static_cast<int32_t>(base + c0);
                  params.slot_stamp[slot] = stamp;
                  emit_stripe_victim((first + scan1.x) * params.num_pools + pool, slot);
                  if (scan1.x + 1u == need) {
                    cand_rec[1] = head + tid + 1u;
                    cand_rec[0] = epoch + 1u;
                  }
                }
                __syncthreads();
                if (tid == 0) {
                  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                               "r"(epoch + 1) : "memory");
                }
                return;
              }
              __syncthreads();
            }
            // Fast 4-item/thread windowed scan over first <= 1536 candidates (covers up to 98K misses/step!)
            const uint32_t win = min(rem, max(need * 3u, THREADS * 2u));
            if (win <= THREADS * 4u) {
              uint32_t cs[4] = {0u, 0u, 0u, 0u};
              uint32_t ok_mask = 0u;
              const uint32_t items = (win <= THREADS * 2u) ? 2u : 4u;
              const uint32_t t_base = tid * items;
#pragma unroll
              for (uint32_t k = 0u; k < 4u; ++k) {
                if (k < items && t_base + k < win) {
                  cs[k] = __ldg(cand_rec + 4u + head + t_base + k);
                  if (__ldg(stamps + cs[k]) <= t_hi) ok_mask |= (1u << k);
                }
              }
              const uint2 scan = host_batch_thread_scan<THREADS>(__popc(ok_mask), warp_sums);
              if (scan.y >= need) {
                uint32_t pos = scan.x;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                  if ((ok_mask >> k) & 1u) {
                    if (pos < need) {
                      const int32_t slot = static_cast<int32_t>(base + cs[k]);
                      params.slot_stamp[slot] = stamp;
                      emit_stripe_victim((first + pos) * params.num_pools + pool, slot);
                      if (pos + 1u == need) {
                        cand_rec[1] = head + t_base + k + 1u;
                        cand_rec[0] = epoch + 1u;
                      }
                    }
                    ++pos;
                  }
                }
                __syncthreads();
                if (tid == 0) {
                  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                               "r"(epoch + 1) : "memory");
                }
                return;
              }
              __syncthreads();
            }
            // Fallback: scan up to min(rem, THREADS * 16u) (= 6144 candidates, always >> need!)
            {
              const uint32_t scan_lim = min(rem, THREADS * 16u);
              uint32_t ok_mask = 0u;
              const uint32_t t_base = tid * 16u;
#pragma unroll
              for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t j = t_base + k;
                if (j < scan_lim) {
                  const uint32_t idx = __ldg(cand_rec + 4u + head + j);
                  if (__ldg(stamps + idx) <= t_hi) ok_mask |= (1u << k);
                }
              }
              const uint2 scan = host_batch_thread_scan<THREADS>(__popc(ok_mask), warp_sums);
              if (scan.y >= need) {
                uint32_t pos = scan.x;
#pragma unroll
                for (uint32_t k = 0; k < 16u; ++k) {
                  if ((ok_mask >> k) & 1u) {
                    if (pos < need) {
                      const uint32_t idx = __ldg(cand_rec + 4u + head + t_base + k);
                      const int32_t slot = static_cast<int32_t>(base + idx);
                      params.slot_stamp[slot] = stamp;
                      emit_stripe_victim((first + pos) * params.num_pools + pool, slot);
                      if (pos + 1u == need) {
                        cand_rec[1] = head + t_base + k + 1u;
                        cand_rec[0] = epoch + 1u;
                      }
                    }
                    ++pos;
                  }
                }
                __syncthreads();
                if (tid == 0) {
                  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                               "r"(epoch + 1) : "memory");
                }
                return;
              }
              __syncthreads();
            }
          }
        }
      }
      const uint32_t warp = tid / 32;
      uint32_t* my_hist = warp_hist + warp * BINS;

#pragma unroll 4
      for (uint32_t b = lane; b < BINS; b += 32u) {
        my_hist[b] = 0u;
      }
      __syncwarp();

      auto hist_add = [&](uint32_t k) {
        uint32_t bin = 511u;
        if (k != ~0u) {
          if (k == 0u) bin = 0u;
          else if (k < stamp && (stamp - k) <= 509u) bin = 511u - (stamp - k);
          else bin = 1u;
        }
        if (__all_sync(0xffffffff, bin == __shfl_sync(0xffffffff, bin, 0))) {
          if (lane == 0 && bin < 511u) my_hist[bin] += 32u;
        } else if (bin < 511u) {
          atomicAdd(my_hist + bin, 1u);
        }
      };

      if (((reinterpret_cast<uintptr_t>(stamps) & 15u) == 0u) && ((capacity & 3u) == 0u)) {
        const uint4* stamps4 = reinterpret_cast<const uint4*>(stamps);
        uint4* keys4 = reinterpret_cast<uint4*>(keys);
        const uint32_t cap4 = capacity >> 2u;
        for (uint32_t base4 = 0; base4 < cap4; base4 += THREADS) {
          const uint32_t i4 = base4 + tid;
          uint32_t k0 = ~0u, k1 = ~0u, k2 = ~0u, k3 = ~0u;
          if (i4 < cap4) {
            const uint4 v = __ldg(stamps4 + i4);
            k0 = (v.x == stamp) ? ~0u : v.x;
            k1 = (v.y == stamp) ? ~0u : v.y;
            k2 = (v.z == stamp) ? ~0u : v.z;
            k3 = (v.w == stamp) ? ~0u : v.w;
            keys4[i4] = make_uint4(k0, k1, k2, k3);
          }
          hist_add(k0);
          hist_add(k1);
          hist_add(k2);
          hist_add(k3);
        }
      } else {
        for (uint32_t base0 = 0; base0 < capacity; base0 += THREADS) {
          const uint32_t i = base0 + tid;
          uint32_t k = ~0u;
          if (i < capacity) {
            const uint32_t val = __ldg(stamps + i);
            k = (val == stamp) ? ~0u : val;
            keys[i] = k;
          }
          hist_add(k);
        }
      }
      __syncthreads();

      for (uint32_t b = tid; b < 511u; b += THREADS) {
        uint32_t sum = 0u;
#pragma unroll
        for (uint32_t w = 0; w < NUM_WARPS; ++w) sum += warp_hist[w * BINS + b];
        hist[b] = sum;
      }
      __syncthreads();

      if (tid < 32u) {
        uint32_t sum = 0u;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
          const uint32_t b = lane * 16u + j;
          if (b < 511u) sum += hist[b];
        }
        uint32_t inc = sum;
#pragma unroll
        for (uint32_t d = 1; d < 32; d *= 2) {
          const uint32_t other = __shfl_up_sync(0xffffffff, inc, d);
          if (lane >= d) inc += other;
        }
        const uint32_t total_evictable = __shfl_sync(0xffffffff, inc, 31);
        const uint32_t need = min(last - first, total_evictable);
        if (lane == 0) {
          selected[2] = need;
          selected[3] = 0u; // cand_len (0 = disabled)
          selected[4] = 0u; // hi_bin
        }
        if (need > 0u) {
          const uint32_t owner = __ffs(__ballot_sync(0xffffffff, inc >= need)) - 1;
          if (lane == owner) {
            uint32_t below = inc - sum, j = 0;
            while (below + hist[lane * 16u + j] < need) below += hist[lane * 16u + j++];
            selected[0] = lane * 16u + j;
            selected[1] = need - below;
          }
          if constexpr (Params::k_cache_only_static) {
            if (cand_enabled && stripe && total_evictable > need) {
              const uint32_t k_target = (params.cap_opt_wave0_w & 64u)
                  ? (11264u + ((pool & 31u) * 128u))
                  : ((params.cap_opt_wave0_w & 8u) ? (3400u + ((pool & 31u) * 20u)) : 15360u);
              const uint32_t want_hi = min(need + k_target, total_evictable);
              const uint32_t hi_owner = __ffs(__ballot_sync(0xffffffff, inc >= want_hi)) - 1;
              if (lane == hi_owner) {
                uint32_t below = inc - sum, j = 0;
                while (below + hist[lane * 16u + j] < want_hi) below += hist[lane * 16u + j++];
                selected[4] = lane * 16u + j;
                selected[3] = min(want_hi - need, kCandCap);
              }
            }
          }
        }
      }
      __syncthreads();

      const uint32_t victims = selected[2];
      if (victims > 0u) {
        const uint32_t win_bin = selected[0];
        uint32_t rank = selected[1];
        uint32_t threshold = 0u;
        if (win_bin == 0u) {
          threshold = 0u;
        } else if (win_bin >= 2u) {
          threshold = stamp - (511u - win_bin);
        } else {
          uint32_t low = ~0u, high = 0u;
          for (uint32_t i = tid; i < capacity; i += THREADS) {
            const uint32_t k = keys[i];
            if (k != ~0u) { low = min(low, k); high = max(high, k); }
          }
#pragma unroll
          for (uint32_t offset = 16; offset > 0; offset /= 2) {
            low = min(low, __shfl_xor_sync(0xffffffff, low, offset));
            high = max(high, __shfl_xor_sync(0xffffffff, high, offset));
          }
          if (tid == 0) { selected[0] = ~0u; selected[1] = 0u; }
          __syncthreads();
          if (lane == 0) { atomicMin(selected + 0, low); atomicMax(selected + 1, high); }
          __syncthreads();
          low = selected[0];
          high = selected[1];
          __syncthreads();
          if (low == high) {
            threshold = low;
            rank = victims;
          } else {
            const uint32_t differ = low ^ high;
            int shift = (31 - __clz(differ)) / 8 * 8;
            uint32_t mask = shift >= 24 ? 0u : ~0u << (shift + 8);
            uint32_t prefix = low & mask;
            rank = victims;
#pragma unroll 1
            for (; shift >= 0; shift -= 8) {
              for (uint32_t b = tid; b < 256u; b += THREADS) hist[b] = 0u;
              __syncthreads();
              for (uint32_t b0 = 0; b0 < capacity; b0 += THREADS) {
                const uint32_t i = b0 + tid;
                const uint32_t key = i < capacity ? keys[i] : ~0u;
                const bool counted = key != ~0u && (key & mask) == prefix;
                const uint32_t bin = counted ? (key >> shift & 255u) : 256u + lane;
                const uint32_t peers = __match_any_sync(0xffffffff, bin);
                if (counted && lane == __ffs(peers) - 1) atomicAdd(hist + bin, __popc(peers));
              }
              __syncthreads();
              if (tid < 32u) {
                uint32_t sum = 0u;
#pragma unroll
                for (uint32_t b = 0; b < 8u; ++b) sum += hist[lane * 8u + b];
                uint32_t inc = sum;
#pragma unroll
                for (uint32_t d = 1; d < 32; d *= 2) {
                  const uint32_t other = __shfl_up_sync(0xffffffff, inc, d);
                  if (lane >= d) inc += other;
                }
                const uint32_t owner = __ffs(__ballot_sync(0xffffffff, inc >= rank)) - 1;
                if (lane == owner) {
                  uint32_t below = inc - sum, b = 0;
                  while (below + hist[lane * 8u + b] < rank) below += hist[lane * 8u + b++];
                  selected[0] = prefix | (lane * 8u + b) << shift;
                  selected[1] = rank - below;
                }
              }
              __syncthreads();
              prefix = selected[0];
              rank = selected[1];
              mask |= 255u << shift;
              __syncthreads();
            }
            threshold = prefix;
          }
        }

        uint32_t cand_len = 0u;
        uint32_t t_hi_refill = 0u;
        uint32_t* s_bin_cur = hist;
        if constexpr (Params::k_cache_only_static) {
          const uint32_t raw_clen = selected[3];
          const uint32_t hi_bin = selected[4];
          const bool do_refill = cand_enabled && stripe && raw_clen > 0u &&
              (win_bin != 1u) && (hi_bin != 1u) &&
              !(win_bin == 0u && hi_bin >= 2u && hist[1] > 0u);
          if (do_refill) {
            cand_len = raw_clen;
            t_hi_refill = (hi_bin == 0u) ? 0u : (stamp - (511u - hi_bin));
            if (tid == 0u) {
              uint32_t acc = hist[win_bin] - rank;
              s_bin_cur[win_bin] = 0u;
              for (uint32_t b = win_bin + 1u; b <= hi_bin; ++b) {
                const uint32_t c = hist[b];
                s_bin_cur[b] = acc;
                acc += c;
              }
            }
            __syncthreads();
            for (uint32_t b = win_bin + 1u + tid; b <= hi_bin; b += THREADS) {
              uint32_t cur = s_bin_cur[b];
#pragma unroll
              for (uint32_t w = 0u; w < NUM_WARPS; ++w) {
                const uint32_t wc = warp_hist[w * BINS + b];
                warp_hist[w * BINS + b] = cur;
                cur += wc;
              }
            }
            __syncthreads();
          } else if (cand_enabled && tid == 0u) {
            cand_rec[0] = 0u;
          }
        }
        if (capacity <= THREADS * 64u) {
          uint64_t less_mask = 0ull, eq_mask = 0ull;
          uint32_t bit = 0u;
#pragma unroll 4
          for (uint32_t i = tid; i < capacity; i += THREADS, ++bit) {
            const uint32_t k = keys[i];
            if (k < threshold) less_mask |= (1ull << bit);
            else if (k == threshold) eq_mask |= (1ull << bit);
          }
          const uint32_t less = __popcll(less_mask);
          const uint32_t equal = __popcll(eq_mask);
          const uint32_t packed = host_batch_thread_scan<THREADS>(less | (equal << 16), warp_sums).x;
          const uint32_t equal_before = packed >> 16;
          uint32_t take_equal = min(equal, rank > equal_before ? rank - equal_before : 0u);
          uint32_t position = (packed & 65535u) + min(equal_before, rank);
          uint64_t emit_mask = less_mask;
          uint64_t em = eq_mask;
          while (take_equal && em) {
            const uint64_t lsb = em & (~em + 1ull);
            emit_mask |= lsb;
            em ^= lsb;
            --take_equal;
          }
          const uint64_t emitted_copy = emit_mask;
          while (emit_mask) {
            const uint32_t b = __ffsll(emit_mask) - 1;
            emit_mask &= emit_mask - 1ull;
            const int32_t slot = static_cast<int32_t>(base + tid + b * THREADS);
            params.slot_stamp[slot] = stamp;
            const uint32_t idx_pos = first + position++;
            const uint32_t dst_staged = stripe ? idx_pos * params.num_pools + pool : (pooled ? shard_slots[pool * shard_stride + idx_pos] : idx_pos);
            if (params.cache_only && !stripe)
              asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(params.victim_of + dst_staged), "r"(slot) : "memory");
            else if (stripe) emit_stripe_victim(dst_staged, slot);
            else params.victim_of[dst_staged] = slot;
          }
          if constexpr (Params::k_cache_only_static) {
            if (cand_len > 0u) {
              if (victims == (last - first)) {
                __syncthreads();
                if (tid == 0u) {
                  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                               "r"(epoch + 1) : "memory");
                }
              }
              uint32_t cbit = 0u;
              const uint32_t cap_round = round_up(capacity, THREADS);
              const uint32_t lane_mask_lt = (1u << lane) - 1u;
#pragma unroll 4
              for (uint32_t i = tid; i < cap_round; i += THREADS, ++cbit) {
                const bool in_b = (i < capacity);
                const bool skip = !in_b || (((emitted_copy >> cbit) & 1ull) != 0ull);
                const uint32_t k = skip ? ~0u : keys[i];
                const bool want = (k != ~0u && k >= threshold && k <= t_hi_refill);
                const uint32_t bin = want ? ((k == 0u) ? 0u : (511u - (stamp - k))) : 511u;
                const uint32_t m_win = __ballot_sync(0xffffffffu, want && bin == win_bin);
                uint32_t win_base = 0u;
                if (m_win) {
                  if (lane == 0u) win_base = atomicAdd(s_bin_cur + win_bin, __popc(m_win));
                  win_base = __shfl_sync(0xffffffffu, win_base, 0);
                }
                if (want) {
                  uint32_t cpos;
                  if (bin == win_bin) {
                    cpos = win_base + __popc(m_win & lane_mask_lt);
                  } else {
                    const uint32_t peers = __match_any_sync(__activemask(), bin);
                    const uint32_t leader = __ffs(peers) - 1u;
                    uint32_t b_base = 0u;
                    if (lane == leader) {
                      b_base = warp_hist[warp * BINS + bin];
                      warp_hist[warp * BINS + bin] = b_base + __popc(peers);
                    }
                    b_base = __shfl_sync(peers, b_base, leader);
                    cpos = b_base + __popc(peers & lane_mask_lt);
                  }
                  if (cpos < cand_len) {
                    cand_rec[4u + cpos] = i;
                  }
                }
              }
              __syncthreads();
              if (tid == 0u) {
                cand_rec[0] = epoch + 1u;
                cand_rec[1] = 0u;
                cand_rec[2] = cand_len;
                cand_rec[3] = t_hi_refill;
              }
              if (victims == (last - first)) return;
            }
          }
        } else {
          uint32_t less = 0u, equal = 0u;
#pragma unroll 4
          for (uint32_t i = tid; i < capacity; i += THREADS) {
            const uint32_t k = keys[i];
            less += k < threshold;
            equal += k == threshold;
          }
          const uint32_t packed = host_batch_thread_scan<THREADS>(less | (equal << 16), warp_sums).x;
          const uint32_t equal_before = packed >> 16;
          uint32_t take_equal = min(equal, rank > equal_before ? rank - equal_before : 0u);
          uint32_t position = (packed & 65535u) + min(equal_before, rank);
#pragma unroll 4
          for (uint32_t i = tid; i < capacity; i += THREADS) {
            const uint32_t k = keys[i];
            if (k < threshold || (k == threshold && take_equal && take_equal--)) {
              const int32_t slot = static_cast<int32_t>(base + i);
              params.slot_stamp[slot] = stamp;
              const uint32_t idx_pos = first + position++;
              const uint32_t dst_staged = stripe ? idx_pos * params.num_pools + pool : (pooled ? shard_slots[pool * shard_stride + idx_pos] : idx_pos);
              if (params.cache_only && !stripe)
              asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(params.victim_of + dst_staged), "r"(slot) : "memory");
            else if (stripe) emit_stripe_victim(dst_staged, slot);
            else params.victim_of[dst_staged] = slot;
            }
          }
        }
      }
      for (uint32_t staged = first + victims + tid; staged < last; staged += THREADS) {
        const uint32_t dst_staged = pooled ? shard_slots[pool * shard_stride + staged] : staged;
        params.victim_of[dst_staged] = -1;
      }
      __syncthreads();
      if (tid == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                     "r"(epoch + 1) : "memory");
      }
      return;
    }
  }
  __shared__ uint32_t default_histogram[Params::flashpipe_attention ? 1 : 256];
  __shared__ uint32_t default_sums[Params::flashpipe_attention ? 1 : THREADS / 32];
  __shared__ uint32_t default_selected[Params::flashpipe_attention ? 1 : 4];
  auto* aux = reinterpret_cast<uint32_t*>(smem) + (row_base ? round_up(params.num_rows, 32u) : 0u)
              + 2 * capacity;
  uint32_t* histogram = Params::flashpipe_attention ? aux : default_histogram;
  uint32_t* warp_sums = Params::flashpipe_attention ? aux + 256 : default_sums;
  uint32_t* selected = Params::flashpipe_attention ? warp_sums + THREADS / 32 : default_selected;
  // In place, the row bases occupy the start of the shared memory.
  uint32_t* keys = reinterpret_cast<uint32_t*>(smem) + (row_base ? round_up(params.num_rows, 32u) : 0u);
  uint32_t* victim_slots = keys + capacity;
  const uint32_t base = static_cast<uint32_t>(params.pool_id[pool]) * capacity;
  const uint32_t* stamps = params.slot_stamp + base;

  // Slots hit this launch sort last and are never taken.
  uint32_t evictable = 0, low = ~0u, high = 0;
#pragma unroll 8
  for (uint32_t i = tid; i < capacity; i += THREADS) {
    const uint32_t value = stamps[i];
    const uint32_t key = value == stamp ? ~0u : value;
    keys[i] = key;
    if (key != ~0u) {
      ++evictable;
      low = min(low, key);
      high = max(high, key);
    }
  }
#pragma unroll
  for (uint32_t offset = 16; offset > 0; offset /= 2) {
    evictable += __shfl_xor_sync(0xffffffff, evictable, offset);
    low = min(low, __shfl_xor_sync(0xffffffff, low, offset));
    high = max(high, __shfl_xor_sync(0xffffffff, high, offset));
  }
  if (tid == 0) {
    selected[0] = 0;
    selected[1] = ~0u;
    selected[2] = 0;
  }
  __syncthreads();
  if (lane == 0) {
    atomicAdd(selected, evictable);
    atomicMin(selected + 1, low);
    atomicMax(selected + 2, high);
  }
  __syncthreads();
  const uint32_t victims = min(last - first, selected[0]);
  low = selected[1];
  high = selected[2];
  __syncthreads();

  if (victims > 0) {
    // The victims-th smallest evictable key: bytes above the highest one in which keys differ
    // are the common prefix already.
    const uint32_t differ = low ^ high;
    int shift = differ == 0 ? -8 : (31 - __clz(differ)) / 8 * 8;
    uint32_t mask = shift >= 24 ? 0u : ~0u << (shift + 8);
    uint32_t prefix = low & mask, rank = victims;
#pragma unroll 1
    for (; shift >= 0; shift -= 8) {
      for (uint32_t b = tid; b < 256; b += THREADS) histogram[b] = 0;
      __syncthreads();
      for (uint32_t base = 0; base < capacity; base += THREADS) {
        const uint32_t i = base + tid;
        const uint32_t key = i < capacity ? keys[i] : ~0u;
        const bool counted = key != ~0u && (key & mask) == prefix;
        const uint32_t bin = counted ? key >> shift & 255 : 256 + lane;
        // Slots filled in the same launch are adjacent, so whole warps often share a bin.
        if (__all_sync(0xffffffff, bin == __shfl_sync(0xffffffff, bin, 0))) {
          if (lane == 0 && counted) atomicAdd(histogram + bin, 32u);
        } else {
          const uint32_t peers = __match_any_sync(0xffffffff, bin);
          if (counted && lane == __ffs(peers) - 1) atomicAdd(histogram + bin, __popc(peers));
        }
      }
      __syncthreads();
      // Warp 0 finds the bin holding the rank-th key: a scan over lanes of eight bins each.
      // A serial scan of the 256 bins by one thread took ~5 us.
      if (tid < 32) {
        uint32_t bins[8], sum = 0;
#pragma unroll
        for (uint32_t b = 0; b < 8; ++b) sum += bins[b] = histogram[lane * 8 + b];
        uint32_t inclusive = sum;
#pragma unroll
        for (uint32_t offset = 1; offset < 32; offset *= 2) {
          const uint32_t other = __shfl_up_sync(0xffffffff, inclusive, offset);
          if (lane >= offset) inclusive += other;
        }
        const uint32_t owner = __ffs(__ballot_sync(0xffffffff, inclusive >= rank)) - 1;
        if (lane == owner) {
          // Rescan from shared memory: a dynamic index into bins[] would put it on the stack.
          uint32_t below = inclusive - sum, b = 0;
          while (below + histogram[lane * 8 + b] < rank) below += histogram[lane * 8 + b++];
          selected[0] = prefix | (lane * 8 + b) << shift;
          selected[1] = rank - below;
        }
      }
      __syncthreads();
      prefix = selected[0];
      rank = selected[1];
      mask |= 255u << shift;
      __syncthreads();
    }
    // List every evictable key below the threshold, then the first `rank` keys equal to it.
    const uint32_t threshold = prefix;
    uint32_t less = 0, equal = 0;
    for (uint32_t i = tid; i < capacity; i += THREADS) {
      less += keys[i] < threshold;
      equal += keys[i] == threshold;
    }
    // Counts in either half stay below 2^16 (pool capacity <= 16384), so one scan gives both
    // prefixes without a carry between them. Equal-key victims consume the first `rank` ties.
    const uint32_t packed = host_batch_thread_scan<THREADS>(less | (equal << 16), warp_sums).x;
    const uint32_t equal_before = packed >> 16;
    uint32_t take_equal = min(equal, rank > equal_before ? rank - equal_before : 0u);
    uint32_t position = (packed & 65535u) + min(equal_before, rank);
    for (uint32_t i = tid; i < capacity; i += THREADS) {
      const uint32_t key = keys[i];
      if (key < threshold || (key == threshold && take_equal && take_equal--)) {
        victim_slots[position++] = i;
      }
    }
    __syncthreads();
#pragma unroll 1
    for (uint32_t r = tid; r < victims; r += THREADS) {
      const uint32_t staged = first + r;
      const int32_t slot = base + victim_slots[r];
      params.slot_stamp[slot] = stamp;
      if (row_base) {
        // In place: bind here, so the attention only copies the bytes. The page's claiming entry
        // is the rank-th claim of the pool row whose slot range holds `staged`.
        const int32_t entry = host_batch_claim_entry(params, pool, row_base, staged);
        const auto page = params.remap[entry] & ~kHostBatchOwnerBit;
        params.entry_victim[entry] = slot;
        params.host_slot[page - params.host_page_start] = 0;
        const int32_t evicted = params.slot_page[slot];
        if (evicted >= 0) params.resident[evicted - params.host_page_start] = -1;
        params.resident[page - params.host_page_start] = slot;
        params.slot_page[slot] = page;
      } else {
        params.victim_of[staged] = slot;
      }
    }
  }
  // Pages beyond the pool's free slots stay uncached.
  for (uint32_t staged = first + victims + tid; staged < last; staged += THREADS) {
    if (row_base) {
      const int32_t entry = host_batch_claim_entry(params, pool, row_base, staged);
      params.entry_victim[entry] = -1;
      params.host_slot[(params.remap[entry] & ~kHostBatchOwnerBit) - params.host_page_start] = 0;
    } else {
      params.victim_of[staged] = -1;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(params.pool_flags + pool),
                 "r"(epoch + 1)
                 : "memory");
  }
}

// Claims an item for this CTA; workers and stealing fetch CTAs may both reach it.
template <typename Params>
__device__ __forceinline__ bool claim_host_batch_item(const Params& params, uint32_t* scratch,
                                                      uint32_t item) {
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  if (tid == 0) {
    const uint32_t mark = scratch[kHostBatchScratchEpoch] + 1;
    scratch[kHostBatchScratchClaimed] = atomicExch(host_batch_claims(params) + item, mark) != mark;
  }
  __syncthreads();
  const bool claimed = scratch[kHostBatchScratchClaimed];
  // tid 0 rewrites the slot on the next claim.
  __syncthreads();
  return claimed;
}

// Whole-row adapter for the existing Hopper MLA inner loop. The producer
// reads the staged entry only after its acquire of the fetcher's ready flag.
template <typename KTraits, typename Params>
__device__ __forceinline__ void hopper_host_prefetch(
    const Params& params, const uint32_t* scratch, uint32_t start, uint32_t bound,
    typename KTraits::DTypeKV* (*latent)[2], typename KTraits::DTypeKV* (*rotary)[2],
    const uint32_t* (*ready)[2]) {
  using DTypeKV = typename KTraits::DTypeKV;
  const uint32_t lane = cutlass::canonical_lane_idx();
  const uint32_t warp = cutlass::canonical_warp_idx() % 4;
#pragma unroll
  for (uint32_t tile = 0; tile < KTraits::NUM_MMA_KV / 2; ++tile) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      const uint32_t at = start + lane / 8 + (j + tile * 2) * 16 + warp * 4;
      const auto page = at < bound ? params.remap[at] : 0;
      const uint32_t row = page < 0 ? -(page + 1) : page;
      auto* base = page < 0 ? params.staging : params.ckv;
      const uint32_t features = KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE;
      latent[tile][j] = base + static_cast<int64_t>(row) * features +
                         (lane % 8) * upcast_size<DTypeKV>();
      rotary[tile][j] = latent[tile][j] + KTraits::HEAD_DIM_CKV;
      ready[tile][j] = page < 0 && row >= params.cache_slots ?
          host_batch_flags(params) + (row - params.cache_slots) / scratch[kHostBatchScratchFetchRows] :
          nullptr;
    }
  }
}

template <bool predicate, typename KTraits>
__device__ __forceinline__ void hopper_host_load(typename KTraits::SharedStorage* smem_storage,
                                        const uint32_t packed_kv_bound,
                                        const uint32_t packed_block_iter_base,
                                        const uint32_t stage_idx, typename KTraits::DTypeKV* (*latent)[2],
                                        typename KTraits::DTypeKV* (*rotary)[2],
                                        const uint32_t* (*ready)[2], uint32_t epoch) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  constexpr uint32_t UPCAST_STRIDE_KPE = KTraits::UPCAST_STRIDE_KPE;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t NUM_MMA_D_KPE = KTraits::NUM_MMA_D_KPE;
  const uint32_t lane_idx = cutlass::canonical_lane_idx();
  const uint32_t warp_idx_in_wg = cutlass::canonical_warp_idx() % 4;

  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->kv_o_smem[stage_idx].ckv);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpe_smem(smem_storage->kv_o_smem[stage_idx].kpe);

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV / 2; ++mma_kv) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      uint32_t packed_block_iter =
          packed_block_iter_base + lane_idx / 8 + (j + mma_kv * 2) * 16 + warp_idx_in_wg * 4;


      const uint32_t* flag = ready[mma_kv][j];
      if (flag != nullptr) {
        while (host_batch_ld_acquire(flag) != epoch + 1) __nanosleep(64);
      }
      DTypeKV* ckv_ptr = latent[mma_kv][j];
      DTypeKV* kpe_ptr = rotary[mma_kv][j];
      uint32_t ckv_smem_offset_w = get_swizzle_offset<KTraits::SWIZZLE_MODE_CKV, UPCAST_STRIDE_CKV>(
          32 * mma_kv + j * 16 + warp_idx_in_wg * 4 + lane_idx / 8, 8 * 0 + lane_idx % 8);
      uint32_t kpe_smem_offset_w = get_swizzle_offset<KTraits::SWIZZLE_MODE_KPE, UPCAST_STRIDE_KPE>(
          32 * mma_kv + j * 16 + warp_idx_in_wg * 4 + lane_idx / 8, 8 * 0 + lane_idx % 8);

#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_CKV / 4; ++mma_d) {
        if constexpr (predicate) {
          ckv_smem.load_128b_async<SharedMemFillMode::kFillZero>(
              ckv_smem_offset_w, ckv_ptr, packed_block_iter < packed_kv_bound);
        } else {
          ckv_smem.load_128b_async(ckv_smem_offset_w, ckv_ptr);
        }
        ckv_smem_offset_w += 64;
        ckv_ptr += 8 * upcast_size<DTypeKV>();
      }

#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_KPE / 4; ++mma_d) {
        if constexpr (predicate) {
          kpe_smem.load_128b_async<SharedMemFillMode::kFillZero>(
              kpe_smem_offset_w, kpe_ptr, packed_block_iter < packed_kv_bound);
        } else {
          kpe_smem.load_128b_async(kpe_smem_offset_w, kpe_ptr);
        }
        kpe_smem_offset_w += 64;
        kpe_ptr += 8 * upcast_size<DTypeKV>();
      }
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void hopper_attend_host_batch_row(
    const Params& params, uint8_t* smem, const uint32_t* scratch, uint32_t row) {
  using DTypeKV = typename KTraits::DTypeKV;
  const uint32_t q_indptr = row;
  const uint32_t q_len = 1;
  const uint32_t kv_len = host_batch_row_len(params, row);
  const uint32_t kv_start = 0;
  const uint32_t kv_end = kv_len;
  const uint32_t packed_qo_start = 0;
  constexpr bool CAUSAL = false;
  constexpr int32_t NUM_STAGES = KTraits::NUM_STAGES;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t cluster_tile_q = CTA_TILE_Q;
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  typename KTraits::AttentionVariant variant(params, row, smem);
  const auto& num_heads = params.num_heads;
  auto* q_nope = params.q_nope;
  auto* q_pe = params.q_pe;
  auto* final_o = params.final_o;
  auto* final_lse = params.final_lse;
  const auto q_nope_stride_n = params.q_nope_stride_n;
  const auto q_nope_stride_h = params.q_nope_stride_h;
  const auto q_pe_stride_n = params.q_pe_stride_n;
  const auto q_pe_stride_h = params.q_pe_stride_h;
  const auto o_stride_n = params.o_stride_n;
  const auto o_stride_h = params.o_stride_h;
  const auto warp_group_idx = cutlass::canonical_warp_group_idx();
  const auto lane_idx = cutlass::canonical_lane_idx();
  const auto warp_idx_in_wg = cutlass::canonical_warp_idx() % 4;

  using hopper::NamedBarriers;
  using hopper::barrier_sync;
  using hopper::barrier_arrive;
  using MainloopPipeline = typename KTraits::MainloopPipeline;
  using PipelineParams = typename MainloopPipeline::Params;
  using PipelineState = typename MainloopPipeline::PipelineState;
  PipelineParams pipeline_params;
  pipeline_params.role = warp_group_idx == 0 ? MainloopPipeline::ThreadCategory::Producer
                                             : MainloopPipeline::ThreadCategory::Consumer;
  pipeline_params.producer_arv_count = 128;
  pipeline_params.consumer_arv_count = 128;
  MainloopPipeline pipeline_q(smem_storage.pipeline_q, pipeline_params);
  pipeline_params.role = warp_group_idx == 0 ? MainloopPipeline::ThreadCategory::ProducerConsumer
                                             : MainloopPipeline::ThreadCategory::Consumer;
  pipeline_params.producer_arv_count = 128;
  pipeline_params.consumer_arv_count = 256;
  MainloopPipeline pipeline_kv(smem_storage.pipeline_kv, pipeline_params);

  __syncthreads();
  alignas(16) float o_frag[KTraits::NUM_REGS_O_FRAG];
  float m[2];
  float d[2];
  float o_scale[2];
  auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
    auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
    pipeline.consumer_wait(smem_pipe_read, barrier_token);
  };

  if (warp_group_idx == 0) {
    // load q & kv, compute pv1
    PipelineState smem_pipe_write_q = cutlass::make_producer_start_state<MainloopPipeline>();
    PipelineState smem_pipe_write_kv = cutlass::make_producer_start_state<MainloopPipeline>();
    PipelineState smem_pipe_read_kv;

    DTypeKV* latent[KTraits::NUM_MMA_KV / 2][2];
    DTypeKV* rotary[KTraits::NUM_MMA_KV / 2][2];
    const uint32_t* ready[KTraits::NUM_MMA_KV / 2][2];

    {

      hopper::init_states_<KTraits>(o_frag, m, d, o_scale);

      const uint32_t qo_packed_idx_base = packed_qo_start + blockIdx.x * KTraits::CTA_TILE_Q;
      const uint32_t qo_upperbound =
          min(q_len, ceil_div(qo_packed_idx_base + KTraits::CTA_TILE_Q, num_heads));

      uint32_t packed_kv_bound = params.kv_indptr[row] + kv_len;
      int kv_tile_idx =
          ceil_div(
              (CAUSAL ? min(kv_end, kv_len - q_len + (packed_qo_start + cluster_tile_q) / num_heads)
                      : kv_end),
              CTA_TILE_KV) -
          1 - (kv_start / CTA_TILE_KV);

      bool has_kv = kv_tile_idx >= 0;

      const uint32_t block_iter_base = params.kv_indptr[row] + kv_start;

      hopper_host_prefetch<KTraits>(params, scratch, block_iter_base + kv_tile_idx * CTA_TILE_KV, packed_kv_bound,
                               latent, rotary, ready);
      if (has_kv) {
        pipeline_kv.producer_acquire(smem_pipe_write_kv);
        hopper_host_load<true, KTraits>(&smem_storage, packed_kv_bound,
                               block_iter_base + kv_tile_idx * CTA_TILE_KV,
                               smem_pipe_write_kv.index(), latent, rotary, ready,
                               scratch[kHostBatchScratchEpoch]);
        pipeline_kv.producer_commit(smem_pipe_write_kv, cutlass::arch::cpasync_barrier_arrive);
        kv_tile_idx -= 1;
        ++smem_pipe_write_kv;
        hopper_host_prefetch<KTraits>(params, scratch, block_iter_base + kv_tile_idx * CTA_TILE_KV, packed_kv_bound,
                               latent, rotary, ready);
      }

      pipeline_q.producer_acquire(smem_pipe_write_q);
      hopper::load_q<KTraits>(&smem_storage, q_nope + q_indptr * q_nope_stride_n,
                      q_pe + q_indptr * q_pe_stride_n, q_nope_stride_n, q_nope_stride_h,
                      q_pe_stride_n, q_pe_stride_h, qo_upperbound, qo_packed_idx_base,
                      params.num_heads);
      pipeline_q.producer_commit(smem_pipe_write_q, cutlass::arch::cpasync_barrier_arrive);
      ++smem_pipe_write_q;

#pragma unroll 1
      for (; kv_tile_idx >= 0; --kv_tile_idx) {
        pipeline_kv.producer_acquire(smem_pipe_write_kv);
        hopper_host_load<false, KTraits>(&smem_storage, packed_kv_bound,
                               block_iter_base + kv_tile_idx * CTA_TILE_KV,
                               smem_pipe_write_kv.index(), latent, rotary, ready,
                               scratch[kHostBatchScratchEpoch]);
        if (kv_tile_idx > 0) {
          hopper_host_prefetch<KTraits>(params, scratch, block_iter_base + (kv_tile_idx - 1) * CTA_TILE_KV, packed_kv_bound,
                               latent, rotary, ready);
        }
        pipeline_kv.producer_commit(smem_pipe_write_kv, cutlass::arch::cpasync_barrier_arrive);
        ++smem_pipe_write_kv;

        barrier_sync(KTraits::NUM_THREADS, NamedBarriers::kOScaleReady);
        hopper::load_o_scale_smem<KTraits>(&smem_storage, o_scale);
        hopper::rescale_o_<KTraits>(o_scale, o_frag);
        consumer_wait(pipeline_kv, smem_pipe_read_kv);
        __syncthreads();
        hopper::compute_mla_pv<KTraits>(&smem_storage, smem_pipe_read_kv.index(), o_frag);
        warpgroup_wait<0>();
        pipeline_kv.consumer_release(smem_pipe_read_kv);
        ++smem_pipe_read_kv;
      }

      if (has_kv) {
        barrier_sync(KTraits::NUM_THREADS, NamedBarriers::kOScaleReady);
        hopper::load_o_scale_smem<KTraits>(&smem_storage, o_scale);
        hopper::rescale_o_<KTraits>(o_scale, o_frag);
        consumer_wait(pipeline_kv, smem_pipe_read_kv);
        __syncthreads();
        hopper::compute_mla_pv<KTraits>(&smem_storage, smem_pipe_read_kv.index(), o_frag);
        warpgroup_wait<0>();
        pipeline_kv.consumer_release(smem_pipe_read_kv);
        ++smem_pipe_read_kv;
      }

      barrier_sync(KTraits::NUM_THREADS, NamedBarriers::kMDReady);
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        m[j] = smem_storage.m[warp_idx_in_wg * 16 + j * 8 + lane_idx / 4];
        d[j] = smem_storage.d[warp_idx_in_wg * 16 + j * 8 + lane_idx / 4];
      }
      hopper::normalize_d_<KTraits>(&smem_storage, o_frag, m, d);
      finalize_m_<KTraits>(variant, m);
      hopper::write_o<false, KTraits>(
          &smem_storage, smem_pipe_write_kv.index(), final_o + q_indptr * o_stride_n,
          final_lse ? final_lse + q_indptr * num_heads : nullptr,
          nullptr, nullptr, o_frag, m, d, o_stride_n,
          o_stride_h, qo_upperbound, qo_packed_idx_base, num_heads, params.return_lse_base_on_e);
      __syncthreads();
    }
  } else {
    // compute qk, pv2
    PipelineState smem_pipe_read_q;
    PipelineState smem_pipe_read_kv;
    float s_frag[KTraits::NUM_REGS_S_FRAG];
    uint32_t p_frag[KTraits::NUM_REGS_P_FRAG];

    {
      const uint32_t qo_packed_idx_base = packed_qo_start + blockIdx.x * KTraits::CTA_TILE_Q;
      const uint32_t qo_upperbound =
          min(q_len, ceil_div(qo_packed_idx_base + KTraits::CTA_TILE_Q, num_heads));

      hopper::init_states_<KTraits>(o_frag, m, d, o_scale);

      int kv_tile_idx =
          ceil_div(
              (CAUSAL ? min(kv_end, kv_len - q_len + (packed_qo_start + cluster_tile_q) / num_heads)
                      : kv_end),
              CTA_TILE_KV) -
          1 - (kv_start / CTA_TILE_KV);

      int mask_tile_idx =
          (CAUSAL ? min(kv_end, kv_len - q_len + static_cast<uint32_t>(packed_qo_start) / num_heads)
                  : kv_end) /
              CTA_TILE_KV -
          (kv_start / CTA_TILE_KV);

      consumer_wait(pipeline_q, smem_pipe_read_q);
#pragma unroll 1
      for (; kv_tile_idx >= mask_tile_idx && kv_tile_idx > 0; --kv_tile_idx) {
        consumer_wait(pipeline_kv, smem_pipe_read_kv);
        hopper::compute_mla_qk<KTraits>(&smem_storage, smem_pipe_read_kv.index(), s_frag);
        warpgroup_wait<0>();
        hopper::logits_mask_<KTraits>(qo_packed_idx_base, kv_start + kv_tile_idx * CTA_TILE_KV, q_len,
                              kv_len, kv_end, num_heads, s_frag);
        hopper::update_md_<KTraits>(&smem_storage, variant, s_frag, m, d, o_scale);
        hopper::write_o_scale_smem<KTraits>(&smem_storage, o_scale);

        hopper::convert_s_to_p<KTraits>(s_frag, p_frag);
        hopper::write_p_rmem_smem<KTraits>(&smem_storage, smem_pipe_read_kv.index(), p_frag);
        barrier_arrive(KTraits::NUM_THREADS, NamedBarriers::kOScaleReady);
        hopper::rescale_o_<KTraits>(o_scale, o_frag);
        __syncthreads();
        hopper::compute_mla_pv<KTraits>(&smem_storage, smem_pipe_read_kv.index(), o_frag);
        warpgroup_wait<0>();
        pipeline_kv.consumer_release(smem_pipe_read_kv);
        ++smem_pipe_read_kv;
      }

#pragma unroll 1
      for (; kv_tile_idx + 1 > NUM_STAGES; --kv_tile_idx) {
        consumer_wait(pipeline_kv, smem_pipe_read_kv);
        hopper::compute_mla_qk<KTraits>(&smem_storage, smem_pipe_read_kv.index(), s_frag);
        warpgroup_wait<0>();
        hopper::update_md_<KTraits>(&smem_storage, variant, s_frag, m, d, o_scale);
        hopper::write_o_scale_smem<KTraits>(&smem_storage, o_scale);
        hopper::convert_s_to_p<KTraits>(s_frag, p_frag);
        hopper::write_p_rmem_smem<KTraits>(&smem_storage, smem_pipe_read_kv.index(), p_frag);
        barrier_arrive(KTraits::NUM_THREADS, NamedBarriers::kOScaleReady);
        hopper::rescale_o_<KTraits>(o_scale, o_frag);
        __syncthreads();
        hopper::compute_mla_pv<KTraits>(&smem_storage, smem_pipe_read_kv.index(), o_frag);
        warpgroup_wait<0>();
        pipeline_kv.consumer_release(smem_pipe_read_kv);
        ++smem_pipe_read_kv;
      }

#pragma unroll 1
      for (; kv_tile_idx >= 0; --kv_tile_idx) {
        consumer_wait(pipeline_kv, smem_pipe_read_kv);
        hopper::compute_mla_qk<KTraits>(&smem_storage, smem_pipe_read_kv.index(), s_frag);
        warpgroup_wait<0>();
        hopper::logits_mask_<KTraits>(qo_packed_idx_base, kv_start + kv_tile_idx * CTA_TILE_KV, q_len,
                              kv_len, kv_end, num_heads, s_frag);
        hopper::update_md_<KTraits>(&smem_storage, variant, s_frag, m, d, o_scale);
        hopper::write_o_scale_smem<KTraits>(&smem_storage, o_scale);
        hopper::convert_s_to_p<KTraits>(s_frag, p_frag);
        hopper::write_p_rmem_smem<KTraits>(&smem_storage, smem_pipe_read_kv.index(), p_frag);
        barrier_arrive(KTraits::NUM_THREADS, NamedBarriers::kOScaleReady);
        hopper::rescale_o_<KTraits>(o_scale, o_frag);
        __syncthreads();
        hopper::compute_mla_pv<KTraits>(&smem_storage, smem_pipe_read_kv.index(), o_frag);
        warpgroup_wait<0>();
        pipeline_kv.consumer_release(smem_pipe_read_kv);
        ++smem_pipe_read_kv;
      }

      pipeline_q.consumer_release(smem_pipe_read_q);
      ++smem_pipe_read_q;

#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        d[j] += __shfl_xor_sync(0x11111111, d[j], 0x2);
        d[j] += __shfl_xor_sync(0x11111111, d[j], 0x1);
        if (lane_idx % 4 == 0) {
          smem_storage.m[warp_idx_in_wg * 16 + j * 8 + lane_idx / 4] = m[j];
          smem_storage.d[warp_idx_in_wg * 16 + j * 8 + lane_idx / 4] = d[j];
        }
      }
      hopper::normalize_d_<KTraits>(&smem_storage, o_frag, m, d);
      finalize_m_<KTraits>(variant, m);
      barrier_arrive(KTraits::NUM_THREADS, NamedBarriers::kMDReady);
      hopper::write_o<true, KTraits>(
          &smem_storage, smem_pipe_read_kv.index(), final_o + q_indptr * o_stride_n,
          final_lse ? final_lse + q_indptr * num_heads : nullptr,
          nullptr, nullptr, o_frag, m, d, o_stride_n,
          o_stride_h, qo_upperbound, qo_packed_idx_base, num_heads, params.return_lse_base_on_e);
      __syncthreads();
    }
  }
}

// Items: [full rows: one per row tile | tail HBM chunks | tail Host chunks]. Full items cover a
// whole row and wait only in their leading (Host) tiles.
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void run_host_batch_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    attend_host_batch_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}

// Worker CTAs walk the items in a static round robin from the front; fetch CTAs, once their
// copies are done, walk from the back and stop at the first item a worker already claimed. The
// launcher sizes the full part one item short of an even share, so the two walks meet among the
// small tail items. Both walks derive from
// blockIdx and the loop counter, which keeps the item warp-uniform for the compiler: a
// shared-memory work queue, or a second inlined copy of the item, spilled the tile loop's
// shared-memory offsets (~11% slower on HBM pages).
// With the LRU cache, one item per pool precedes the attention items when any page is staged.
// Each worker reaches its LRU items before any attention item and they never wait, so the fetch
// loop, which waits on the pools' flags, cannot deadlock with them.
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void run_host_batch_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
#ifdef FLASHINFER_FAR_EMU
  if constexpr (Params::hopper_attention) {
    if (params.cap_lru_ctas) {
      const uint32_t block = blockIdx.y;
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      const uint32_t lru_ctas = params.cap_lru_ctas;
      const uint32_t _w0_lru_end = min(gridDim.y, params.cap_opt_wave0_w + lru_ctas);
      const bool _w0_lru_ok = (params.cap_opt_wave0_w > 0u && scratch[kHostBatchScratchEpoch] > 0u)
          ? (block >= params.cap_opt_wave0_w && block < _w0_lru_end)
          : (block < lru_ctas);
      if constexpr (!Params::k_persist_prep_static) if (unique && _w0_lru_ok && !params.cap_opt_pre_sync_lru && !host_batch_use_async_meta(params, unique, scratch[kHostBatchScratchEpoch])) {
        uint32_t* pool_queue = fifo_window_state(params) + 5;
        for (;;) {
          if (tid == 0) scratch[kHostBatchScratchClaimed] = atomicAdd(pool_queue, 1u);
          __syncthreads();
          const uint32_t pool = scratch[kHostBatchScratchClaimed];
          __syncthreads();
          if (pool >= params.num_pools) break;
          run_host_batch_lru<KTraits>(params, smem, pool, scratch[kHostBatchScratchEpoch], unique);
          __syncthreads();
        }
      }
      // All blocks can advance the row queue, including movers after the
      // final stage publication. LRU may run independently because a
      // selected resident row is stamped before eviction begins.
      uint32_t* queue = fifo_window_state(params) + 4;
      if constexpr (Params::flashpipe_attention && (Params::opt_mask & 1u) != 0) {
        using Pipe = ::sm90::prefill::sparse_fwd::KernelTemplate<576, true>;
        constexpr bool HTG = (Params::opt_mask & 2u) != 0;
        Pipe::template devfunc_persistent<HTG>(params, smem, queue, host_batch_flags(params),
                                               scratch[kHostBatchScratchFetchRows],
                                               scratch[kHostBatchScratchEpoch], scratch,
                                               unique);
      } else {
        for (;;) {
          if (tid == 0) scratch[kHostBatchScratchClaimed] = atomicAdd(queue, 1u);
          __syncthreads();
          const uint32_t row = scratch[kHostBatchScratchClaimed];
          __syncthreads();
          if (row >= params.num_rows) break;
          if constexpr (Params::flashpipe_attention) {
            using Pipe = ::sm90::prefill::sparse_fwd::KernelTemplate<576, true>;
            Pipe::devfunc(params, row, smem, params.remap + params.kv_indptr[row],
                          host_batch_row_len(params, row), host_batch_flags(params),
                          scratch[kHostBatchScratchFetchRows], scratch[kHostBatchScratchEpoch]);
          } else {
            using HopperTraits = hopper::HopperKernelTraits<false, 2, 512, 64, 64, 64,
                typename KTraits::DTypeQ, typename KTraits::DTypeKV, typename KTraits::DTypeO,
                typename KTraits::IdType>;
            hopper_attend_host_batch_row<HopperTraits>(params, smem, scratch, row);
          }
        }
      }
      return;
    }
  }
#endif
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[KTraits::QK_SHARD ? NUM_MMA_KV / 2 : NUM_MMA_KV][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

#pragma unroll 1
  for (int item = first; item >= 0 && item < items; item += step) {
    if (!claim_host_batch_item(params, scratch, item)) {
      if (fetcher) break;
      continue;
    }
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      // The next item reuses the shared memory the selection scanned into.
      __syncthreads();
      continue;
    }
    if constexpr (Params::flashpipe_attention) {
      const uint32_t row = item - lru_items;
      using Pipe = ::sm90::prefill::sparse_fwd::KernelTemplate<576, true>;
      Pipe::devfunc(params, row, smem, params.remap + params.kv_indptr[row],
                    host_batch_row_len(params, row), host_batch_flags(params),
                    scratch[kHostBatchScratchFetchRows], scratch[kHostBatchScratchEpoch]);
    } else if constexpr (Params::hopper_attention) {
      using HopperTraits = hopper::HopperKernelTraits<false, 2, 512, 64, 64, 64,
          typename KTraits::DTypeQ, typename KTraits::DTypeKV, typename KTraits::DTypeO,
          typename KTraits::IdType>;
      hopper_attend_host_batch_row<HopperTraits>(params, smem, scratch, item - lru_items);
    } else {
      run_host_batch_item<KTraits, Params, ROW_MERGE>(
          params, storage, smem, scratch, item - lru_items, s_frag, o_frag, m, d);
    }
  }
}

// Optional short-segment prepare and single-warp scans for high-latency tuning.
// Keep the default translation unit identical to the measured baseline.
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
template <typename KTraits, typename Params>
__device__ __forceinline__ void prepare_host_batch_small_rows(const Params& params, uint32_t stamp) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  // Small launches already split each row into short segments. Avoid expanding seven padded
  // entries per thread when a segment fits in one CTA; the original path keeps wider loads.
  constexpr uint32_t PER_THREAD = 1;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t lower = (1u << lane) - 1;
  const uint32_t units = params.num_rows * params.prepare_parts;
  uint32_t* host_cursors = params.state + kHostBatchHostCounts;
  uint32_t* local_cursors = host_batch_local_cursors(params);
#pragma unroll 1
  for (uint32_t unit = blockIdx.y; unit < units; unit += gridDim.y) {
    const uint32_t row = unit / params.prepare_parts;
    const IdType begin = params.kv_indptr[row];
    const uint32_t length = params.kv_indptr[row + 1] - begin;
    const uint32_t part_begin = unit % params.prepare_parts * params.prepare_segment;
    const uint32_t part_end = min(part_begin + params.prepare_segment, length);
#pragma unroll 1
    for (uint32_t offset = part_begin; offset < part_end; offset += PER_THREAD * THREADS) {
      IdType pages[PER_THREAD];
      uint32_t claimed[PER_THREAD];
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        const uint32_t j = offset + i * THREADS + tid;
        pages[i] = j < part_end ? params.kv_indices[begin + j] : kHostBatchNoEntry;
      }
      // Negative entries (padding) are dropped; their positions leave a gap between the Host
      // part and the HBM part that resolve_host_batch_slots closes.
      bool dropped = false;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (pages[i] < 0 && pages[i] != kHostBatchNoEntry) {
          pages[i] = kHostBatchNoEntry;
          dropped = true;
        }
      }
      if (__any_sync(0xffffffff, dropped) && lane == 0) params.state[kHostBatchGaps] = 1;
      if (host_batch_caching(params)) {
#pragma unroll
        for (uint32_t i = 0; i < PER_THREAD; ++i) {
          if (pages[i] >= params.host_page_start) {
            const int32_t slot = params.resident[pages[i] - params.host_page_start];
            if (slot >= 0) {
              params.slot_stamp[slot] = stamp;
              pages[i] = host_batch_cached_entry(params, slot);
            }
          }
        }
      }
      // host_slot: 0 free, 1 claiming, (row << kHostBatchRankBits | rank) + 2 claimed.
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        claimed[i] = pages[i] >= params.host_page_start
                         ? atomicCAS(params.host_slot + (pages[i] - params.host_page_start), 0u, 1u)
                         : 2u;
      }
      uint32_t fresh_masks[PER_THREAD], host_masks[PER_THREAD], local_masks[PER_THREAD];
      uint32_t fresh_total = 0, host_total = 0, local_total = 0;
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        fresh_masks[i] =
            __ballot_sync(0xffffffff, pages[i] >= params.host_page_start && claimed[i] == 0);
        host_masks[i] = __ballot_sync(0xffffffff, pages[i] >= params.host_page_start);
        // Cached entries are negative; kHostBatchNoEntry pads short passes.
        local_masks[i] = __ballot_sync(
            0xffffffff, pages[i] != kHostBatchNoEntry && pages[i] < params.host_page_start);
        fresh_total += __popc(fresh_masks[i]);
        host_total += __popc(host_masks[i]);
        local_total += __popc(local_masks[i]);
      }
      uint32_t first = 0, host_first = 0, local_first = 0;
      if (lane == 0) {
        if (fresh_total) first = atomicAdd(host_batch_row_claims(params) + row, fresh_total);
        if (host_total) host_first = atomicAdd(host_cursors + row, host_total);
        if (local_total) local_first = atomicAdd(local_cursors + row, local_total);
      }
      first = __shfl_sync(0xffffffff, first, 0);
      host_first = __shfl_sync(0xffffffff, host_first, 0);
      local_first = __shfl_sync(0xffffffff, local_first, 0);
#pragma unroll
      for (uint32_t i = 0; i < PER_THREAD; ++i) {
        if (fresh_masks[i] >> lane & 1) {
          const uint32_t rank = first + __popc(fresh_masks[i] & lower);
          atomicExch(params.host_slot + (pages[i] - params.host_page_start),
                     (row << kHostBatchRankBits | rank) + 2);
        }
        if (pages[i] >= params.host_page_start) {
          params.remap[begin + host_first + __popc(host_masks[i] & lower)] = pages[i];
        } else if (pages[i] != kHostBatchNoEntry) {
          params.remap[begin + length - 1 - local_first - __popc(local_masks[i] & lower)] = pages[i];
        }
        first += __popc(fresh_masks[i]);
        host_first += __popc(host_masks[i]);
        local_first += __popc(local_masks[i]);
      }
    }
  }
}

template <uint32_t THREADS, typename Value>
__device__ __forceinline__ uint32_t host_batch_small_scan(uint32_t n, Value value, uint32_t* out) {
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  __shared__ uint32_t warp_sums[THREADS / 32], carry;
    // The launch dispatch guarantees at most 32 rows. One warp publishes every prefix and
    // the total before the CTA reads them, without the multi-warp carry barriers.
    if (tid < 32) {
      const uint32_t count = tid < n ? value(tid) : 0;
      uint32_t sum = count;
#pragma unroll
      for (uint32_t offset = 1; offset < 32; offset *= 2) {
        const uint32_t other = __shfl_up_sync(0xffffffff, sum, offset);
        if (tid >= offset) sum += other;
      }
      if (tid < n) out[tid] = sum - count;
      if (tid == 31) carry = sum;
    }
    __syncthreads();
    return carry;
}

template <typename KTraits, typename Params>
__device__ __forceinline__ uint32_t resolve_host_batch_small_slots(const Params& params, uint8_t* smem) {
  using IdType = typename Params::IdType;
  constexpr uint32_t THREADS = KTraits::NUM_THREADS;
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  uint32_t* row_base = reinterpret_cast<uint32_t*>(smem);
  const uint32_t* row_claims = host_batch_row_claims(params);
  const uint32_t unique = host_batch_small_scan<THREADS>(
      params.num_rows, [&](uint32_t row) { return row_claims[row]; }, row_base);
  // No Host page anywhere: nothing to rewrite, and no Host items to list. The caller then skips
  // the second grid barrier and the fetch entirely.
  if (unique == 0) return 0;
  // Same (row, segment) units as the prepare step, so a few rows still spread over the grid. In
  // place with the cache, prepare already marked the claiming entries (no page ids to resolve).
  const uint32_t units = host_batch_writes_back(params) ? 0 : params.num_rows * params.prepare_parts;
#pragma unroll 1
  for (uint32_t unit = blockIdx.y; unit < units; unit += gridDim.y) {
    const uint32_t row = unit / params.prepare_parts;
    const IdType begin = params.kv_indptr[row];
    // Host entries fill each row's leading positions, or anywhere when not staging.
    const uint32_t host = params.stage ? params.state[kHostBatchHostCounts + row]
                                       : host_batch_row_len(params, row);
    const uint32_t part_begin = unit % params.prepare_parts * params.prepare_segment;
    const uint32_t part_end = min(part_begin + params.prepare_segment, host);
#pragma unroll 1
    for (uint32_t j = part_begin + tid; j < part_end; j += THREADS) {
      const IdType page = params.remap[begin + j];
      if (!params.stage && page < params.host_page_start) continue;
      const uint32_t claim = params.host_slot[page - params.host_page_start] - 2;
      const uint32_t owner = claim >> kHostBatchRankBits;
      const uint32_t slot = row_base[owner] + (claim & ((1u << kHostBatchRankBits) - 1));
      if (owner == row) {
        params.unique_pages[slot] = page;
        // (In place with the cache prepare already marked the claims; this loop does not run.)
        if (host_batch_caching(params) && slot < params.staging_capacity) {
          params.slot_pool[slot] = params.row_pool[row];
        }
      }
      if (params.stage && slot < params.staging_capacity) {
        params.remap[begin + j] = host_batch_staged_entry(params, slot);
      }
    }
  }
  // CTA 0 lists the Host items of the tail rows, and publishes the row bases that delimit each
  // LRU pool's staged pages.
  if (blockIdx.y == 0) {
    if (host_batch_caching(params)) {
      for (uint32_t row = tid; row < params.num_rows; row += THREADS) {
        params.row_slot_base[row] = row_base[row];
      }
      if (tid == 0) params.row_slot_base[params.num_rows] = unique;
    }
    const uint32_t max_items = host_batch_max_host_items(params);
    const uint32_t tail_rows = params.num_rows - params.full_rows;
    uint32_t* host_items = host_batch_host_items(params) + params.full_rows;
    const auto items = [&](uint32_t t) {
      return host_batch_host_chunks<KTraits::CTA_TILE_KV>(
                 host_batch_split_host(params, params.full_rows + t), max_items,
                 params.host_item_entries)
                 .x *
             params.num_head_tiles;
    };
    const uint32_t total = host_batch_small_scan<THREADS>(tail_rows, items, host_items);
    if (tid == 0) host_batch_host_items(params)[params.num_rows] = total;
    __threadfence_block();
    __syncthreads();
    uint32_t* item_rows = host_batch_host_item_rows(params);
    // A warp per tail row.
#pragma unroll 1
    for (uint32_t t = tid / 32; t < tail_rows; t += THREADS / 32) {
      const uint32_t first = host_items[t], count = items(t);
      for (uint32_t k = tid % 32; k < count; k += 32) item_rows[first + k] = params.full_rows + t;
    }
  }
  return unique;
}

#endif

template <typename KTraits, typename Params>
__device__ __noinline__ void run_warp_fast_lru_phase(
    const Params& params, uint8_t* smem, uint32_t* ctrl, uint32_t stamp,
    uint32_t epoch, uint32_t unique) {
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t cnt_ea = min(unique, params.staging_capacity);
  uint32_t* const s_fb = reinterpret_cast<uint32_t*>(smem);
  if (tid == 0u) s_fb[0] = 0u;
  __syncthreads();

  uint32_t* const w_sel = reinterpret_cast<uint32_t*>(smem) + 64u + wid * 512u;
  const uint32_t lower = (1u << lane) - 1u;
  const uint32_t bstage_cap = params.cap_bstage_rows;
  int32_t* const bstage_vic = reinterpret_cast<int32_t*>(params.partial_o) + 2228224u;

  for (;;) {
    const uint32_t pool = __shfl_sync(0xffffffffu, (lane == 0u) ? atomicAdd(ctrl + 12, 1u) : 0u, 0);
    if (pool >= params.num_pools) break;
    const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
    const uint32_t need = (cnt_ea > pool) ? ((cnt_ea - 1u - pool) / params.num_pools + 1u) : 0u;
    uint32_t* const cand_rec = reinterpret_cast<uint32_t*>(params.partial_o) + pid * 16384u;
    if (need == 0u) {
      if (lane == 0u) {
        if (cand_rec[0] == epoch) cand_rec[0] = epoch + 1u;
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(params.pool_flags + pool), "r"(epoch + 1u) : "memory");
#ifdef FLASHINFER_FAR_EMU
        if (params.cap_opt_profile_phases && atomicAdd(ctrl + 14, 1u) + 1u == params.num_pools) {
          unsigned long long t2;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
          reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
        }
#endif
      }
      continue;
    }
    bool ok_fast = false;
    if (need <= 512u && cand_rec[0] == epoch) {
      const uint32_t head = cand_rec[1];
      const uint32_t len = cand_rec[2];
      const uint32_t t_hi = cand_rec[3];
      const uint32_t rem = len > head ? (len - head) : 0u;
      if (rem >= need) {
        const uint32_t base = pid * params.pool_capacity;
        const uint32_t* stamps = params.slot_stamp + base;
        uint32_t found = 0u;
        uint32_t off = 0u;
        uint32_t last_idx = 0u;
        while (found < need && off < rem) {
          const uint32_t idx0 = off + lane;
          const uint32_t idx1 = off + 32u + lane;
          uint32_t c0 = 0u, c1 = 0u;
          bool ok0 = false, ok1 = false;
          if (idx0 < rem) {
            c0 = __ldg(cand_rec + 4u + head + idx0);
            ok0 = (__ldg(stamps + c0) <= t_hi);
          }
          if (idx1 < rem) {
            c1 = __ldg(cand_rec + 4u + head + idx1);
            ok1 = (__ldg(stamps + c1) <= t_hi);
          }
          const uint32_t m0 = __ballot_sync(0xffffffffu, ok0);
          const uint32_t r0 = __popc(m0 & lower);
          if (ok0 && (found + r0) < need) {
            w_sel[found + r0] = c0;
            if (found + r0 + 1u == need) last_idx = idx0 + 1u;
          }
          found += __popc(m0);
          if (found < need) {
            const uint32_t m1 = __ballot_sync(0xffffffffu, ok1);
            const uint32_t r1 = __popc(m1 & lower);
            if (ok1 && (found + r1) < need) {
              w_sel[found + r1] = c1;
              if (found + r1 + 1u == need) last_idx = idx1 + 1u;
            }
            found += __popc(m1);
          }
          off += 64u;
        }
        if (found >= need) {
          ok_fast = true;
          const uint32_t next_head = head + __reduce_max_sync(0xffffffffu, last_idx);
          for (uint32_t i = lane; i < need; i += 32u) {
            const int32_t slot = static_cast<int32_t>(base + w_sel[i]);
            params.slot_stamp[slot] = stamp;
            const uint32_t dst_idx = i * params.num_pools + pool;
            if (bstage_cap > 0u && dst_idx < bstage_cap) {
              if (atomicCAS(params.victim_of + dst_idx, -2, slot) == -3) {
                bstage_vic[dst_idx] = slot;
              }
            } else {
              params.victim_of[dst_idx] = slot;
            }
          }
          __syncwarp();
          if (lane == 0u) {
            cand_rec[1] = next_head;
            cand_rec[0] = epoch + 1u;
            __threadfence();
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(params.pool_flags + pool), "r"(epoch + 1u) : "memory");
#ifdef FLASHINFER_FAR_EMU
            if (params.cap_opt_profile_phases && atomicAdd(ctrl + 14, 1u) + 1u == params.num_pools) {
              unsigned long long t2;
              asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
              reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
            }
#endif
          }
        }
      }
    }
    if (!ok_fast && lane == 0u) {
      const uint32_t pos = atomicAdd(&s_fb[0], 1u);
      s_fb[1u + pos] = pool;
    }
  }
  __syncthreads();
  const uint32_t n_fb = s_fb[0];
  if (n_fb > 0u) {
    uint32_t fb_local[16];
    const uint32_t cap_fb = min(n_fb, 16u);
    for (uint32_t k = 0u; k < cap_fb; ++k) fb_local[k] = s_fb[1u + k];
    __syncthreads();
    for (uint32_t k = 0u; k < cap_fb; ++k) {
      run_host_batch_lru<KTraits>(params, smem, fb_local[k], epoch, unique, nullptr, 0xffffffffu, 0xffffffffu, false);
      __syncthreads();
#ifdef FLASHINFER_FAR_EMU
      if (tid == 0u && params.cap_opt_profile_phases && atomicAdd(ctrl + 14, 1u) + 1u == params.num_pools) {
        unsigned long long t2;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
        reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
      }
#endif
    }
  }
}

template <typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAPersistKernel(
    const __grid_constant__ Params params) {
  extern __shared__ __align__(1024) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t epoch = params.state[kHostBatchEpoch];
  const uint32_t stamp = epoch + 1u;
  uint32_t* const ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
#ifdef FLASHINFER_FAR_EMU
  if (params.cap_opt_profile_phases && blockIdx.y == 0u && tid == 0u) {
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[0] = t0;
  }
#endif
  if (epoch == 0u) {
    if (blockIdx.y == 0u) {
      if (tid < 32u) ctrl[tid] = 0u;
      uint32_t* rd = reinterpret_cast<uint32_t*>(params.partial_lse) + 512u;
      for (uint32_t r = tid; r < params.num_rows; r += KTraits::NUM_THREADS) rd[r] = 0u;
      const uint32_t td_off = (params.num_pools * 16384u + 31u) & ~31u;
      if (static_cast<uint64_t>(td_off) + 2048ull <= static_cast<uint64_t>(params.partial_capacity) * 16384ull) {
        uint32_t* td = reinterpret_cast<uint32_t*>(params.partial_o) + td_off;
        for (uint32_t i = tid; i < 2048u; i += KTraits::NUM_THREADS) td[i] = 0u;
      }
      if (tid == 0u) reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = params.pool_capacity;
    }
    cg::this_grid().sync();
  }

  const uint32_t movers_cfg = params.cap_warp_movers ? min(params.cap_warp_movers, gridDim.y) : gridDim.y;
  uint32_t meta_cfg = params.cap_meta_ctas;
  if (!params.cap_opt_exact_meta && !(params.cap_opt_wave0_w & 32u) && params.cap_meta_tail_rows == 0u &&
      meta_cfg > 0u && meta_cfg + movers_cfg < gridDim.y) {
    meta_cfg = gridDim.y - movers_cfg;
  }
  const bool all_cta_meta = (Params::k_pre_prep_mode == 2) && params.cap_opt_all_cta_meta;
  const uint32_t n_meta = all_cta_meta ? gridDim.y : min(max(2u, meta_cfg), gridDim.y - 1u);
  const uint32_t n_attn = gridDim.y > n_meta ? (gridDim.y - n_meta) : 0u;
  const uint32_t tail = min(params.cap_meta_tail_rows,
                            params.num_rows > n_attn ? (params.num_rows - n_attn) : 0u);
  const uint32_t split = params.num_rows - tail;

  if constexpr (Params::k_pre_prep_mode < 2) {
    prepare_rows_range_persist<KTraits>(params, stamp, smem, 0u, split, 0u);
  }

  if (blockIdx.y < n_meta) {
    {
      const uint32_t meta_id = blockIdx.y;
      if constexpr (Params::k_pre_prep_mode < 2) {
        if (tail > 0u) {
          prepare_rows_range_persist<KTraits>(params, stamp, smem, split + meta_id, params.num_rows, n_meta);
        }
        if (tid == 0u) {
          while (host_batch_ld_acquire(ctrl + 1) < params.num_rows) __nanosleep(32);
        }
        __syncthreads();
      }
      if (meta_id == 0u) {
        uint32_t* claims = host_batch_row_claims(params);
        const uint32_t unique = host_batch_block_scan<KTraits::NUM_THREADS>(
            params.num_rows, [&](uint32_t r) { return claims[r]; }, params.row_slot_base);
        for (uint32_t r = tid; r < params.num_rows; r += KTraits::NUM_THREADS) claims[r] = 0u;
        __syncthreads();
        if (tid == 0u) {
          params.row_slot_base[params.num_rows] = unique;
          params.state[kHostBatchUnique] = unique;
          const uint32_t f_rows = host_batch_fetch_rows<false>(params, unique);
          ctrl[10] = f_rows;
#ifdef FLASHINFER_FAR_EMU
          const uint32_t cnt = min(unique, params.staging_capacity);
          if (cnt > 0u && can_post_fifo(params, cnt, f_rows)) {
            post_marked_fifo(params, f_rows, cnt, epoch);
          }
          if (unique == 0u && params.cap_opt_profile_phases) {
            unsigned long long t2;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
            reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
          }
#endif
          __threadfence();
          if (unique == 0u) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 6), "r"(stamp) : "memory");
          }
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 2), "r"(stamp) : "memory");
        }
      } else {
        if (tid == 0u) {
          while (host_batch_ld_acquire(ctrl + 2) != stamp) __nanosleep(32);
        }
      }
      __syncthreads();

      const uint32_t unique = params.state[kHostBatchUnique];
      if (unique > 0u) {
        resolve_rows_persist<KTraits>(params, smem, ctrl);
        count_available_slots_dyn<KTraits::NUM_THREADS>(
            params, epoch, unique, tid, reinterpret_cast<uint32_t*>(smem), ctrl);
        __syncthreads();
        if (tid == 0u) {
          __threadfence();
          const uint32_t done = atomicAdd(ctrl + 5, 1u) + 1u;
          if (done == n_meta) {
#ifdef FLASHINFER_FAR_EMU
            if (params.cap_opt_profile_phases) {
              unsigned long long t4;
              asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t4));
              reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[4] = t4;
            }
#endif
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 6), "r"(stamp) : "memory");
          }
          while (host_batch_ld_acquire(ctrl + 6) != stamp) __nanosleep(32);
        }
        __syncthreads();

        const uint32_t lru_cfg = all_cta_meta
            ? params.cap_lru_ctas
            : ((meta_cfg > params.cap_meta_ctas && params.cap_lru_ctas == params.cap_meta_ctas)
                ? meta_cfg : params.cap_lru_ctas);
        const uint32_t n_meta_lru = min(n_meta, max(1u, lru_cfg));
        if (meta_id < n_meta_lru) {
          if (params.cap_opt_early_avail) {
            const uint32_t cnt_ea = min(unique, params.staging_capacity);
            const uint32_t npp_ea = ceil_div(cnt_ea, params.num_pools);
            auto* counts_ea = reinterpret_cast<uint32_t*>(params.partial_lse);
            if (counts_ea[params.num_pools] < npp_ea) {
              for (uint32_t pool = meta_id; pool < params.num_pools; pool += n_meta_lru) {
                if (counts_ea[pool] & 0x80000000u) {
                  const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
                  const uint32_t base = pid * params.pool_capacity;
                  uint32_t av = 0u;
                  for (uint32_t i = tid; i < params.pool_capacity; i += KTraits::NUM_THREADS)
                    av += params.slot_stamp[base + i] != epoch + 1u;
                  for (int d = 16; d; d >>= 1) av += __shfl_down_sync(0xffffffffu, av, d);
                  uint32_t* sc = reinterpret_cast<uint32_t*>(smem);
                  if ((tid & 31u) == 0u) sc[tid / 32u] = av;
                  __syncthreads();
                  if (tid == 0u) {
                    uint32_t s_av = 0u;
                    for (uint32_t w = 0u; w < KTraits::NUM_THREADS / 32u; ++w) s_av += sc[w];
                    counts_ea[pool] = s_av;
                  }
                  __syncthreads();
                }
              }
              if (tid == 0u) {
                __threadfence();
                atomicAdd(ctrl + 4, 1u);
                while (host_batch_ld_acquire(ctrl + 4) < n_meta_lru) __nanosleep(32);
              }
              __syncthreads();
            }
          }
          const uint32_t cnt_wl = min(unique, params.staging_capacity);
          const uint32_t npp_wl = ceil_div(cnt_wl, params.num_pools);
          const bool is_stripe_wl = reinterpret_cast<const uint32_t*>(params.partial_lse)[params.num_pools] >= npp_wl;
          const bool cand_ok_wl = Params::k_cache_only_static && params.cap_opt_fast_lru &&
              (static_cast<uint64_t>(params.num_pools) * 16384u <= static_cast<uint64_t>(params.partial_capacity) * 16384u);
          const bool force_sync_refill = (params.num_pools <= 256u) && (ctrl[17] > 0u);
          if (is_stripe_wl && cand_ok_wl && epoch > 0u && !force_sync_refill &&
              params.num_pools <= 256u && !params.cap_opt_zr) {
            run_warp_fast_lru_phase<KTraits>(params, smem, ctrl, stamp, epoch, unique);
          } else {
            for (;;) {
              if (tid == 0u) scratch[2] = atomicAdd(ctrl + 12, 1u);
              __syncthreads();
              const uint32_t idx = scratch[2];
              if (idx >= params.num_pools) break;
              const uint32_t pool = (!(params.cap_opt_wave0_w & 8u) && params.num_pools <= 256u)
                  ? (reinterpret_cast<const uint32_t*>(params.partial_lse) + 1600u)[idx]
                  : idx;
              run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique, nullptr, 0xffffffffu, 0xffffffffu, force_sync_refill);
              __syncthreads();
            }
#ifdef FLASHINFER_FAR_EMU
            if (tid == 0u && params.cap_opt_profile_phases) {
              if (atomicAdd(ctrl + 14, 1u) + 1u == n_meta_lru) {
                unsigned long long t2;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
                reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
              }
            }
#endif
          }
        }
      }
    }
  } else {
#ifdef FLASHINFER_FAR_EMU
    if (params.cap_opt_profile_phases && blockIdx.y == n_meta && tid == 0u) {
      unsigned long long t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
      reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[1] = t1;
    }
#endif
  }

#ifdef FLASHINFER_FAR_EMU
  if (all_cta_meta && params.cap_opt_profile_phases && blockIdx.y == 0u && tid == 0u) {
    reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[1] =
        reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[0];
  }
#endif

#ifdef FLASHINFER_FAR_EMU
  if (tid == 0u) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = kHostBatchFetchRows;
  }
  __syncthreads();
  uint32_t* queue = fifo_window_state(params) + 4;
  using Pipe = ::sm90::prefill::sparse_fwd::KernelTemplate<576, true>;
  Pipe::template devfunc_persistent<true>(params, smem, queue, host_batch_flags(params),
                                          kHostBatchFetchRows, epoch, scratch, 1u);
#endif
  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1u;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
#ifdef FLASHINFER_FAR_EMU
    if (tid == 0u) {
      fifo_window_state(params)[4] = 0u;
      fifo_window_state(params)[5] = 0u;
    }
#endif
    if (tid < 32u) ctrl[tid] = 0u;
    if (tid == 0u) reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = params.pool_capacity;
    for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
      params.state[kHostBatchHostCounts + row] = 0u;
      host_batch_local_cursors(params)[row] = 0u;
    }
    if (tid == 0u) params.state[kHostBatchGaps] = 0u;
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
#ifdef FLASHINFER_FAR_EMU
      if (params.cap_opt_profile_phases) {
        unsigned long long t3;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t3));
        reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[3] = t3;
      }
#endif
      params.state[kHostBatchExit] = 0u;
      params.state[kHostBatchEpoch] = epoch + 1u;
    }
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAHostBatchKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(1024) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];
#ifdef FLASHINFER_FAR_EMU
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0) {
    if (params.cap_opt_profile_phases && blockIdx.y == 0 && tid == 0) {
      unsigned long long t0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[0] = t0;
    }
  }
#endif

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  const bool use_wave0 = Params::k_cache_only_static && !Params::k_persist_prep_static &&
                         !skip_prepare && params.cap_opt_wave0_w > 0u && epoch > 0u &&
                         !params.cap_opt_async_meta && params.cap_warp_host == 4 &&
                         params.stage && params.cap_row_prep &&
                         params.cap_opt_wave0_w < params.num_rows &&
                         params.cap_opt_wave0_w < gridDim.y;
  const uint32_t w0_W = use_wave0 ? params.cap_opt_wave0_w : 0u;
  const uint32_t w0_N1 = gridDim.y - w0_W;
  const bool is_w0_cta = use_wave0 && (blockIdx.y < w0_W);
  const uint32_t w1_rank = use_wave0 ? (blockIdx.y - w0_W) : blockIdx.y;
  const uint32_t w1_stride = use_wave0 ? w0_N1 : gridDim.y;
  if (!skip_prepare) {
    if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0) {
      if (params.cache_only && !is_w0_cta && w1_rank == 0 && tid == 0)
        reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = params.pool_capacity;
      if (params.cap_opt_pooled_cache && !params.cache_only && blockIdx.y == 0) {
        uint32_t* sc = reinterpret_cast<uint32_t*>(params.partial_lse);
        for (uint32_t p = tid; p < params.num_pools; p += KTraits::NUM_THREADS) sc[p * 32u] = 0u;
      }
    }
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      if constexpr (Params::hopper_attention) {
        if (!use_wave0 && cap_prefix_enabled(params) && blockIdx.y + 1 == gridDim.y)
          cap_post_prefix(params, epoch, tid);
        else if (params.cap_row_prep || cap_prefix_enabled(params)) {
          const uint32_t pr0 = is_w0_cta ? blockIdx.y : (use_wave0 ? (w0_W + w1_rank) : 0xffffffffu);
          const uint32_t pend = is_w0_cta ? w0_W : (use_wave0 ? params.num_rows : 0u);
          const uint32_t pstr = is_w0_cta ? w0_W : (use_wave0 ? w0_N1 : 0u);
          prepare_host_batch_rows_hot<KTraits>(params, epoch + 1, smem, pr0, pend, pstr);
        } else
          prepare_host_batch_rows<KTraits>(params, epoch + 1);
      } else {
        prepare_host_batch_rows<KTraits>(params, epoch + 1);
      }
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    if (is_w0_cta) {
      if constexpr (Params::k_cache_only_static && !Params::k_persist_prep_static) {
        __syncthreads();
        if (tid == 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          __threadfence();
          atomicAdd(ctrl + 0, 1u);
        }
      }
    } else {
      if constexpr (Params::k_cache_only_static && !Params::k_persist_prep_static) {
        if (params.cap_opt_async_meta && params.cap_opt_fast_lru && params.cap_warp_host == 4 &&
            tid == 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          if (epoch == 0u) {
            if (blockIdx.y == 0u) ctrl[14] = 0u;
          } else {
            for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
              const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
              const uint32_t* rec = reinterpret_cast<const uint32_t*>(params.partial_o) + pid * 4096u;
              const uint32_t rem = (rec[0] == epoch && rec[2] > rec[1]) ? (rec[2] - rec[1]) : 0u;
              atomicMin(ctrl + 14, rem);
            }
          }
        }
      }
      if (use_wave0) {
        if constexpr (Params::k_cache_only_static && !Params::k_persist_prep_static) {
          __syncthreads();
          if (tid == 0u) {
            uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
            __threadfence();
            atomicAdd(ctrl + 1, 1u);
            while (host_batch_ld_acquire(ctrl + 0) != w0_W) __nanosleep(32);
            while (host_batch_ld_acquire(ctrl + 1) != w0_N1) __nanosleep(32);
          }
          __syncthreads();
        }
      } else {
        cg::this_grid().sync();
      }
#ifdef FLASHINFER_FAR_EMU
      if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0) {
        if (params.cap_opt_profile_phases && w1_rank == 0 && tid == 0) {
          unsigned long long t1;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[1] = t1;
        }
      }
#endif
      gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
      bool use_async_meta = false;
      bool zero_miss_fast = false;
      if constexpr (Params::k_cache_only_static && !Params::k_persist_prep_static) {
        if (!use_wave0 && params.cap_opt_async_meta && params.cap_opt_fast_lru && params.cap_warp_host == 4 && !gaps) {
          uint32_t* row_base = reinterpret_cast<uint32_t*>(smem);
          const uint32_t* row_claims = host_batch_row_claims(params);
          unique = host_batch_block_scan<KTraits::NUM_THREADS>(
              params.num_rows, [&](uint32_t row) { return row_claims[row]; }, row_base);
          if (host_batch_use_async_meta(params, unique, epoch)) {
            use_async_meta = true;
            if (blockIdx.y == 0u) {
              for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
                params.row_slot_base[row] = row_base[row];
              }
              if (tid == 0u) {
                params.row_slot_base[params.num_rows] = unique;
                params.state[kHostBatchUnique] = unique;
#ifdef FLASHINFER_FAR_EMU
                const uint32_t count = min(unique, params.staging_capacity);
                const uint32_t rounds = params.fetch_ctas <= 8 ? 3 : 1;
                const uint32_t packet_rows = cap_prefix_enabled(params) ? kHostBatchFetchRows :
                    count < rounds * params.fetch_ctas * kHostBatchFetchRows ? kHostBatchMinFetchRows :
                                                                             kHostBatchFetchRows;
                if (can_post_fifo(params, count, packet_rows)) {
                  post_marked_fifo(params, packet_rows, count, epoch);
                }
#endif
              }
              __syncthreads();
              if (tid == 0u) {
                __threadfence();
                reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = 0xffffffffu;
                uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 0), "r"(epoch + 1u) : "memory");
              }
            }
          } else if (unique == 0u) {
            zero_miss_fast = true;
            if (blockIdx.y == 0u && tid == 0u) params.state[kHostBatchUnique] = 0u;
          }
        }
      }
      if (!use_async_meta && !zero_miss_fast) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
      else unique = resolve_host_batch_slots<KTraits>(params, smem, w1_rank, w1_stride);
#else
      unique = resolve_host_batch_slots<KTraits>(params, smem, w1_rank, w1_stride);
#endif
      if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u)) {
        if (params.cache_only && unique > 0) {
          __syncthreads();
          count_available_slots<KTraits::NUM_THREADS>(params, epoch, unique, tid, reinterpret_cast<uint32_t*>(smem), w1_rank, w1_stride);
        }
      }
      if (gaps) compact_host_batch_rows<KTraits>(params);
      // In place, victims are chosen now, so they are known when the attention loads the pages.
      if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
        for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
          run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                      reinterpret_cast<const uint32_t*>(smem));
          __syncthreads();
        }
      } else if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0) {
        if (params.cap_opt_pre_sync_lru && host_batch_caching(params) && unique > 0 &&
            blockIdx.y < params.num_pools) {
          const uint32_t pool = blockIdx.y;
          const uint32_t* rb = reinterpret_cast<const uint32_t*>(smem);
          const uint32_t cnt = min(unique, params.staging_capacity);
          const uint32_t r0 = params.pool_row_start[pool];
          const uint32_t r1 = params.pool_row_start[pool + 1];
          const uint32_t p_first = min(r0 < params.num_rows ? rb[r0] : unique, cnt);
          const uint32_t p_last = min(r1 < params.num_rows ? rb[r1] : unique, cnt);
          __syncthreads();
          run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique, nullptr, p_first, p_last);
          __syncthreads();
        }
      }
      if (w1_rank == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
      }
    }
  }
  uint32_t fetch_ctas = params.fetch_ctas;
#ifdef FLASHINFER_FAR_EMU
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 1024u) != 0) {
    fetch_ctas = pick_host_batch_fetch_ctas(params, unique);
    if (!is_w0_cta && w1_rank == 0 && tid == 0) fifo_window_state(params)[10] = fetch_ctas;
  }
#endif
  const bool from_back = blockIdx.y >= gridDim.y - fetch_ctas;
  if constexpr (!Params::k_persist_prep_static) if (!is_w0_cta && (unique > 0 || gaps || use_wave0) && !(Params::k_cache_only_static && params.cap_opt_async_meta && params.cap_warp_host == 4 && !gaps)) {
    if (use_wave0) {
      if constexpr (Params::k_cache_only_static) {
        __syncthreads();
        if (tid == 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          __threadfence();
          atomicAdd(ctrl + 2, 1u);
          while (host_batch_ld_acquire(ctrl + 2) != w0_N1) __nanosleep(32);
        }
        __syncthreads();
      }
    } else {
      cg::this_grid().sync();
    }
    if constexpr (Params::k_cache_only_static) {
      if (params.cap_opt_early_avail && unique > 0u) {
        const uint32_t count = min(unique, params.staging_capacity);
        const uint32_t need_per_pool = ceil_div(count, params.num_pools);
        auto* counts = reinterpret_cast<uint32_t*>(params.partial_lse);
        if (counts[params.num_pools] < need_per_pool) {
          for (uint32_t pool = w1_rank; pool < params.num_pools; pool += w1_stride) {
            if (counts[pool] & 0x80000000u) {
              const uint32_t pid = static_cast<uint32_t>(params.pool_id[pool]);
              const uint32_t base = pid * params.pool_capacity;
              uint32_t av = 0u;
              for (uint32_t i = tid; i < params.pool_capacity; i += KTraits::NUM_THREADS)
                av += params.slot_stamp[base + i] != epoch + 1u;
              for (int d = 16; d; d >>= 1) av += __shfl_down_sync(0xffffffffu, av, d);
              uint32_t* sc = reinterpret_cast<uint32_t*>(smem);
              if ((tid & 31u) == 0u) sc[tid / 32u] = av;
              __syncthreads();
              if (tid == 0u) {
                uint32_t sum = 0u;
                for (uint32_t w = 0u; w < KTraits::NUM_THREADS / 32u; ++w) sum += sc[w];
                counts[pool] = sum;
              }
              __syncthreads();
            }
          }
          if (use_wave0) {
            __syncthreads();
            if (tid == 0u) {
              uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
              __threadfence();
              atomicAdd(ctrl + 6, 1u);
              while (host_batch_ld_acquire(ctrl + 6) != w0_N1) __nanosleep(32);
            }
            __syncthreads();
          } else {
            cg::this_grid().sync();
          }
        }
      }
    }
    // Claim counts were read by every CTA's scan; reset them for the next launch.
    for (uint32_t row = w1_rank * KTraits::NUM_THREADS + tid; row < params.num_rows;
         row += w1_stride * KTraits::NUM_THREADS) {
      host_batch_row_claims(params)[row] = 0;
    }
    if (use_wave0) {
      if constexpr (Params::k_cache_only_static) {
        const uint32_t w1_fr = host_batch_fetch_rows<ROW_MERGE>(params, unique);
        if (w1_rank == 0u && tid == 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          fifo_window_state(params)[4] = w0_W;
          ctrl[4] = unique;
          ctrl[5] = w1_fr;
          __threadfence();
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctrl + 3), "r"(epoch + 1u) : "memory");
        }
        if (tid == 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          while (host_batch_ld_acquire(ctrl + 3) != epoch + 1u) __nanosleep(16);
        }
        __syncthreads();
      }
    }
  }
#ifdef FLASHINFER_FAR_EMU
  if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0 && !Params::k_persist_prep_static) {
    if (params.cap_opt_profile_phases && !is_w0_cta && w1_rank == 0 && tid == 0) {
      unsigned long long t2;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
      reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[2] = t2;
    }
  }
#endif
  const uint32_t fetch_rows = is_w0_cta ? kHostBatchFetchRows : host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if constexpr ((Params::opt_mask & 2048u) == 0) {
    if (unique > 0 && from_back && !host_batch_writes_back(params))
      fetch_host_batch_pages<KTraits>(params, smem, epoch, unique, fetch_rows, fetch_ctas);
  }
  run_host_batch_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
#ifdef FLASHINFER_FAR_EMU
    if constexpr (Params::hopper_attention) {
      if (params.cap_lru_ctas && tid == 0) {
        fifo_window_state(params)[4] = 0;
        fifo_window_state(params)[5] = 0;
      }
      if constexpr (Params::k_persist_prep_static) {
        uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
        if (tid < 32u) ctrl[tid] = 0u;
        if (tid == 0u) reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = params.pool_capacity;
      } else if constexpr (Params::k_cache_only_static) {
        if (params.cap_opt_async_meta || params.cap_opt_wave0_w > 0u) {
          uint32_t* ctrl = reinterpret_cast<uint32_t*>(params.partial_lse) + 256u;
          if (tid < 14u) ctrl[tid] = 0u;
          if (tid == 14u) ctrl[14] = 0xffffffffu;
          if (tid == 15u) ctrl[15] = 0u;
          if (tid == 0u) reinterpret_cast<uint32_t*>(params.partial_lse)[params.num_pools] = params.pool_capacity;
        }
      }
    }
#endif
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
        if constexpr (Params::k_cache_only_static && !Params::k_persist_prep_static) {
          if (params.cap_opt_async_meta) host_batch_row_claims(params)[row] = 0;
        }
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
#ifdef FLASHINFER_FAR_EMU
      if constexpr (Params::flashpipe_attention && (Params::opt_mask & 2048u) != 0) {
        if (params.cap_opt_profile_phases) {
          unsigned long long t3;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t3));
          reinterpret_cast<unsigned long long*>(fifo_window_state(params) + 10)[3] = t3;
        }
      }
#endif
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}

// Host-only schedule estimate for the medium whole-row dispatch. The original tail planner
// charges six KV tiles for Q/partial/merge traffic; direct rows charge four (Q and final O).
// Model the existing two-ended cyclic item assignment with no remote stall. A short last
// wave of whole rows must not replace a faster split plan just because there are two SM waves.
struct HostBatchCostEvent {
  uint64_t finish;
  uint32_t cta;
  int32_t item;
};
struct HostBatchCostLater {
  bool operator()(const HostBatchCostEvent& a, const HostBatchCostEvent& b) const {
    return a.finish > b.finish || (a.finish == b.finish && a.cta > b.cta);
  }
};
static inline bool host_batch_balanced_whole_rows_uncached(uint32_t rows, uint32_t max_kv_len,
                                          uint32_t grid, uint32_t fetch,
                                          uint32_t partial_capacity) {
  constexpr uint32_t TILE = 32;
  if (grid == 0 || fetch == 0 || fetch >= grid) return false;
  const uint32_t workers = grid - fetch;
  const uint32_t per_worker = rows / grid > 0 ? rows / grid - 1 : 0;
  const uint32_t full = min(rows, workers * per_worker);
  const uint32_t tail = rows - full;
  if (2 * tail > partial_capacity || tail == 0) return true;
  const uint32_t length = max(max_kv_len, 1u);
  uint32_t chunks = 1;
  uint64_t best = UINT64_MAX;
  for (uint32_t c = 1; c <= 32; ++c) {
    const uint32_t chunk_len = round_up(ceil_div(length, c), TILE);
    if (c > 1 && tail * (c + 1) > partial_capacity) break;
    if (c > 1 && chunk_len * (c - 1) >= length) continue;
    const uint64_t cost = ceil_div(tail * c, grid) * (chunk_len / TILE + 6u);
    if (cost < best) { best = cost; chunks = c; }
  }
  const uint32_t chunk_len = round_up(ceil_div(length, chunks), TILE);
  auto predict = [&](bool whole) {
    const uint32_t items = whole ? rows : full + tail * chunks;
    std::vector<uint8_t> claimed(items, 0);
    std::priority_queue<HostBatchCostEvent, std::vector<HostBatchCostEvent>,
                        HostBatchCostLater> pending;
    for (uint32_t cta = 0; cta < grid; ++cta) {
      const int32_t first = cta < workers ? static_cast<int32_t>(cta)
          : static_cast<int32_t>(items) - 1 - static_cast<int32_t>(cta - workers);
      pending.push({0, cta, first});
    }
    uint64_t finish = 0;
    while (!pending.empty()) {
      auto event = pending.top(); pending.pop();
      const bool back = event.cta >= workers;
      const int32_t step = back ? -static_cast<int32_t>(fetch)
                               : static_cast<int32_t>(workers);
      while (event.item >= 0 && static_cast<uint32_t>(event.item) < items &&
             claimed[event.item]) {
        if (back) { event.item = -1; break; }
        event.item += step;
      }
      if (event.item < 0 || static_cast<uint32_t>(event.item) >= items) continue;
      claimed[event.item] = 1;
      uint32_t cost = ceil_div(length, TILE) + 4u;
      if (!whole && static_cast<uint32_t>(event.item) >= full) {
        const uint32_t chunk = (static_cast<uint32_t>(event.item) - full) % chunks;
        cost = ceil_div(min(chunk_len, length - chunk * chunk_len), TILE) + 6u;
      }
      event.finish += cost;
      finish = event.finish > finish ? event.finish : finish;
      event.item += step;
      pending.push(event);
    }
    return finish;
  };
  return predict(true) <= predict(false);
}


// One bounded host memo avoids re-running shape planning on a stable decode shape. It
// depends only on the five scalar inputs, never on KV contents, device state or link timing.
struct HostBatchShapeMemo {
  uint32_t rows, length, grid, fetch, capacity;
  bool valid, whole;
};
static inline bool host_batch_balanced_whole_rows(uint32_t rows, uint32_t max_kv_len,
                                                 uint32_t grid, uint32_t fetch,
                                                 uint32_t partial_capacity) {
  static thread_local HostBatchShapeMemo last{};
  if (last.valid && last.rows == rows && last.length == max_kv_len && last.grid == grid &&
      last.fetch == fetch && last.capacity == partial_capacity) return last.whole;
  const bool whole = host_batch_balanced_whole_rows_uncached(rows, max_kv_len, grid, fetch,
                                                            partial_capacity);
  last = {rows, max_kv_len, grid, fetch, partial_capacity, true, whole};
  return whole;
}

// Two different KV tiles share each Q fragment. Each score accumulator keeps the
// native PE-then-CKV MMA order; this performs no duplicate QK work.
template <bool INIT, typename KTraits, uint32_t D, uint32_t Q_STRIDE,
          uint32_t K_STRIDE, SwizzleMode Q_SWIZZLE, SwizzleMode K_SWIZZLE>
__device__ __forceinline__ void host_batch_qk_pair_fragments(
    smem_t<Q_SWIZZLE> q, smem_t<K_SWIZZLE> ka, smem_t<K_SWIZZLE> kb,
    float (*sa)[8], float (*sb)[8]) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane=threadIdx.x, group=threadIdx.z, warp=threadIdx.y;
  alignas(16) uint32_t qf[4],kf[4];
#pragma unroll 4
  for (uint32_t dim=0;dim<D;++dim) {
    const uint32_t qo=q.template get_permuted_offset<Q_STRIDE>(
        warp*16+lane%16,dim*2+lane/16);
    q.ldmatrix_m8n8x4(qo,qf);
    const uint32_t ko=ka.template get_permuted_offset<K_STRIDE>(
        group*16+8*(lane/16)+lane%8,2*dim+(lane%16)/8);
    ka.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sa[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0],qf,kf);
    kb.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sb[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0],qf,kf);
  }
}

template <typename KTraits>
__device__ __forceinline__ void host_batch_compute_qk_pair(
    typename KTraits::SharedStorage& storage,uint32_t a,uint32_t b,
    float (*sa)[8],float (*sb)[8]) {
  smem_t<KTraits::SWIZZLE_MODE_Q_PE> qp(storage.q_smem_pe);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpa(storage.kpe_p_smem[a]),kpb(storage.kpe_p_smem[b]);
  host_batch_qk_pair_fragments<true,KTraits,KTraits::NUM_MMA_D_KPE,
      KTraits::UPCAST_STRIDE_Q_PE,KTraits::UPCAST_STRIDE_KPE>(qp,kpa,kpb,sa,sb);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> qn(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kna(storage.ckv_smem[a]),knb(storage.ckv_smem[b]);
  host_batch_qk_pair_fragments<false,KTraits,KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE,KTraits::UPCAST_STRIDE_CKV>(qn,kna,knb,sa,sb);
}


// Two native32-row score tiles share one maximum, denominator/output rescale, then each
// runs native PV in descending tile order. This changes FP32 reduction grouping, not the
// attention equation. It is distinct from the earlier paired-QK-only schedule.
template <typename KTraits>
__device__ __forceinline__ void update_joint_host_mdo(
    typename KTraits::SharedStorage* storage, typename KTraits::AttentionVariant variant,
    float (*s0)[8], float (*s1)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane = threadIdx.x, wg = threadIdx.z, warp = threadIdx.y;
  const float scale = variant.sm_scale_log2;
  float previous[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    previous[j] = m[j];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const float* s = t == 0 ? s0[0] : s1[0];
      m[j] = max(m[j], max(max(s[j*2], s[j*2+1]), max(s[j*2+4], s[j*2+5])));
    }
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 2));
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 1));
    if (lane % 4 == 0) storage->m_wg[wg][warp*16+j*8+lane/4] = m[j];
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    m[j] = max(storage->m_wg[0][warp*16+j*8+lane/4], storage->m_wg[1][warp*16+j*8+lane/4]);
    const float factor = math::ptx_exp2(previous[j]*scale - m[j]*scale);
    d[j] *= factor;
#pragma unroll
    for (uint32_t feature = 0; feature < KTraits::NUM_MMA_D_CKV/2; ++feature) {
      o[feature][j*2] *= factor;
      o[feature][j*2+1] *= factor;
      o[feature][j*2+4] *= factor;
      o[feature][j*2+5] *= factor;
    }
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      float* s = t == 0 ? s0[0] : s1[0];
      s[j*2] = math::ptx_exp2(s[j*2]*scale - m[j]*scale);
      s[j*2+1] = math::ptx_exp2(s[j*2+1]*scale - m[j]*scale);
      s[j*2+4] = math::ptx_exp2(s[j*2+4]*scale - m[j]*scale);
      s[j*2+5] = math::ptx_exp2(s[j*2+5]*scale - m[j]*scale);
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void attend_joint_host_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, int host_tiles, float (*scores)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::NUM_STAGES == 2 && KTraits::CTA_TILE_KV == 32 && Params::fully_staged);
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  int hi = ceil_div(kv_len, 32u) - 1;
  const int mask_tile = kv_len / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0 && tile < host_tiles)
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, tile*32);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len, tile*32, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, tile*32, tile%2, index_base);
      cp_async::commit_group();
    }
  }
#pragma unroll 1
  for (; hi >= 1; hi -= 2) {
    const int lo = hi - 1, next_hi = hi - 2, next_lo = hi - 3;
    if (next_hi >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_hi*32, pages);
    // The frozen pair helper reuses Q fragments for the two current tiles. It requires
    // both stages ready, trading the control's first-QK/load overlap for fewer Q loads.
    cp_async::wait_group<0>();
    __syncthreads();
    host_batch_compute_qk_pair<KTraits>(storage, hi%2, lo%2, scores, scores+1);
    if (hi >= mask_tile)
      logits_mask_<KTraits>(0, hi*32, 1, kv_len, kv_len, params.num_heads, scores);
    update_joint_host_mdo<KTraits>(&storage, variant, scores, scores+1, o, m, d);
    compute_mla_pv<KTraits>(&storage, hi%2, scores, d, o);
    if (next_hi >= 0) {
      if (next_hi < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_hi*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_hi*32, next_hi%2, index_base);
      cp_async::commit_group();
    }
    // Refill the first released stage before PV of the second tile, preserving overlap.
    if (next_lo >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_lo*32, pages);
    compute_mla_pv<KTraits>(&storage, lo%2, scores+1, d, o);
    if (next_lo >= 0) {
      if (next_lo < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_lo*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_lo*32, next_lo%2, index_base);
      cp_async::commit_group();
    }
  }
  cp_async::wait_group<0>();
  __syncthreads();
  if (hi == 0) {
    compute_mla_qk<KTraits>(&storage, 0, scores);
    logits_mask_<KTraits>(0, 0, 1, kv_len, kv_len, params.num_heads, scores);
    update_mdo_states_<KTraits>(&storage, 0, variant, scores, o, m, d);
    compute_mla_pv<KTraits>(&storage, 0, scores, d, o);
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void run_joint_host_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    attend_joint_host_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void run_joint_host_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[2][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

#pragma unroll 1
  for (int item = first; item >= 0 && item < items; item += step) {
    if (!claim_host_batch_item(params, scratch, item)) {
      if (fetcher) break;
      continue;
    }
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      // The next item reuses the shared memory the selection scanned into.
      __syncthreads();
      continue;
    }
    run_joint_host_item<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, item - lru_items, s_frag, o_frag,
                                 m, d);
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAJointQKKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(128) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  if (!skip_prepare) {
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      prepare_host_batch_rows<KTraits>(params, epoch + 1);
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    cg::this_grid().sync();
    gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
    if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
    else unique = resolve_host_batch_slots<KTraits>(params, smem);
#else
    unique = resolve_host_batch_slots<KTraits>(params, smem);
#endif
    if (gaps) compact_host_batch_rows<KTraits>(params);
    // In place, victims are chosen now, so they are known when the attention loads the pages.
    if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
      for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
        run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                    reinterpret_cast<const uint32_t*>(smem));
        __syncthreads();
      }
    }
    if (blockIdx.y == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
  }
  // unique is the same on every CTA (each runs the same scan), so the branch is grid-uniform and
  // the cooperative barriers below stay matched.
  // Which end of the item list this CTA walks from. This is a partition of the grid and must not
  // depend on `unique`: if the back CTAs also walked from the front they would retrace the same
  // items and contend on the claims (0% Host, 512 rows: 1514 -> 1784 us).
  const bool from_back = blockIdx.y >= gridDim.y - params.fetch_ctas;
  if (unique > 0 || gaps) {
    // Rows resolved or compacted by other CTAs must be complete before any item or fetch reads them, and fetch
    // CTAs clear the dedup slots the resolve step reads.
    cg::this_grid().sync();
    // Claim counts were read by every CTA's scan; reset them for the next launch.
    for (uint32_t row = blockIdx.y * KTraits::NUM_THREADS + tid; row < params.num_rows;
         row += gridDim.y * KTraits::NUM_THREADS) {
      host_batch_row_claims(params)[row] = 0;
    }

  }
  const uint32_t fetch_rows = host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if (unique > 0 && from_back && !host_batch_writes_back(params)) fetch_host_batch_pages<KTraits>(params, smem, epoch, unique, fetch_rows);
  run_joint_host_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}



template <typename Q, typename KV, typename O, typename Id>
struct CachedPETraits : JointQKTraits<Q, KV, O, Id> {};
template <typename Params>
struct CachedPEHostParams : JointQKHostParams<Params> {};

// Two different KV tiles share each Q fragment. Each score accumulator keeps the
// native PE-then-CKV MMA order; this performs no duplicate QK work.
template <bool INIT, typename KTraits, uint32_t D, uint32_t Q_STRIDE,
          uint32_t K_STRIDE, SwizzleMode Q_SWIZZLE, SwizzleMode K_SWIZZLE>
__device__ __forceinline__ void cached_pe_qk_pair_fragments(
    smem_t<Q_SWIZZLE> q, smem_t<K_SWIZZLE> ka, smem_t<K_SWIZZLE> kb,
    float (*sa)[8], float (*sb)[8]) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane=threadIdx.x, group=threadIdx.z, warp=threadIdx.y;
  alignas(16) uint32_t qf[4],kf[4];
#pragma unroll 4
  for (uint32_t dim=0;dim<D;++dim) {
    const uint32_t qo=q.template get_permuted_offset<Q_STRIDE>(
        warp*16+lane%16,dim*2+lane/16);
    q.ldmatrix_m8n8x4(qo,qf);
    const uint32_t ko=ka.template get_permuted_offset<K_STRIDE>(
        group*16+8*(lane/16)+lane%8,2*dim+(lane%16)/8);
    ka.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sa[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0],qf,kf);
    kb.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sb[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0],qf,kf);
  }
}


// Each lane owns four packed words per 16-feature QPE MMA fragment. The query
// head/feature map is the same map produced by native ldmatrix.x4.
template <typename Params>
__device__ __forceinline__ void cached_pe_load_query(const Params& params, uint32_t row,
                                                   uint32_t (&qpe)[4][4]) {
  const uint32_t lane = threadIdx.x, warp = threadIdx.y;
  const auto* query = params.q_pe + row * params.q_pe_stride_n;
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t head = warp * 16 + lane / 4, col = dim * 16 + (lane % 4) * 2;
    qpe[dim][0] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col);
    qpe[dim][1] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col);
    qpe[dim][2] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col + 8);
    qpe[dim][3] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col + 8);
  }
}

template <bool PAIR, typename KTraits>
__device__ __forceinline__ void cached_pe_compute_pe(
    typename KTraits::SharedStorage& storage, uint32_t a, uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8], float (*sb)[8]) {
  const uint32_t lane = threadIdx.x, group = threadIdx.z;
  smem_t<KTraits::SWIZZLE_MODE_KPE> ka(storage.kpe_p_smem[a]), kb(storage.kpe_p_smem[b]);
  alignas(16) uint32_t kf[4];
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t offset = ka.template get_permuted_offset<KTraits::UPCAST_STRIDE_KPE>(
        group * 16 + 8 * (lane / 16) + lane % 8, 2 * dim + (lane % 16) / 8);
    ka.ldmatrix_m8n8x4(offset, kf);
    if (dim == 0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sa[0], qpe[dim], kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0], qpe[dim], kf);
    if constexpr (PAIR) {
      kb.ldmatrix_m8n8x4(offset, kf);
      if (dim == 0)
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sb[0], qpe[dim], kf);
      else
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0], qpe[dim], kf);
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void cached_pe_compute_one(
    typename KTraits::SharedStorage& storage, uint32_t (&qpe)[4][4], float (*scores)[8]) {
  cached_pe_compute_pe<false, KTraits>(storage, 0, 0, qpe, scores, scores);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> q(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kv(storage.ckv_smem[0]);
  compute_qk_<false, KTraits, KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE, KTraits::UPCAST_STRIDE_CKV>(q, kv, scores);
}

template <typename KTraits>
__device__ __forceinline__ void cached_pe_compute_qk_pair(
    typename KTraits::SharedStorage& storage,uint32_t a,uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8],float (*sb)[8]) {
  cached_pe_compute_pe<true, KTraits>(storage, a, b, qpe, sa, sb);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> qn(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kna(storage.ckv_smem[a]),knb(storage.ckv_smem[b]);
  cached_pe_qk_pair_fragments<false,KTraits,KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE,KTraits::UPCAST_STRIDE_CKV>(qn,kna,knb,sa,sb);
}


// Two native32-row score tiles share one maximum, denominator/output rescale, then each
// runs native PV in descending tile order. This changes FP32 reduction grouping, not the
// attention equation. It is distinct from the earlier paired-QK-only schedule.
template <typename KTraits>
__device__ __forceinline__ void cached_pe_update_joint_host_mdo(
    typename KTraits::SharedStorage* storage, typename KTraits::AttentionVariant variant,
    float (*s0)[8], float (*s1)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane = threadIdx.x, wg = threadIdx.z, warp = threadIdx.y;
  const float scale = variant.sm_scale_log2;
  float previous[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    previous[j] = m[j];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const float* s = t == 0 ? s0[0] : s1[0];
      m[j] = max(m[j], max(max(s[j*2], s[j*2+1]), max(s[j*2+4], s[j*2+5])));
    }
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 2));
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 1));
    if (lane % 4 == 0) storage->m_wg[wg][warp*16+j*8+lane/4] = m[j];
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    m[j] = max(storage->m_wg[0][warp*16+j*8+lane/4], storage->m_wg[1][warp*16+j*8+lane/4]);
    const float factor = math::ptx_exp2(previous[j]*scale - m[j]*scale);
    d[j] *= factor;
#pragma unroll
    for (uint32_t feature = 0; feature < KTraits::NUM_MMA_D_CKV/2; ++feature) {
      o[feature][j*2] *= factor;
      o[feature][j*2+1] *= factor;
      o[feature][j*2+4] *= factor;
      o[feature][j*2+5] *= factor;
    }
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      float* s = t == 0 ? s0[0] : s1[0];
      s[j*2] = math::ptx_exp2(s[j*2]*scale - m[j]*scale);
      s[j*2+1] = math::ptx_exp2(s[j*2+1]*scale - m[j]*scale);
      s[j*2+4] = math::ptx_exp2(s[j*2+4]*scale - m[j]*scale);
      s[j*2+5] = math::ptx_exp2(s[j*2+5]*scale - m[j]*scale);
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void cached_pe_attend_joint_host_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, uint32_t row, int host_tiles, float (*scores)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::NUM_STAGES == 2 && KTraits::CTA_TILE_KV == 32 && Params::fully_staged);
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  alignas(16) uint32_t qpe[4][4];
  cached_pe_load_query(params, row, qpe);
  int hi = ceil_div(kv_len, 32u) - 1;
  const int mask_tile = kv_len / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0 && tile < host_tiles)
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, tile*32);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len, tile*32, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, tile*32, tile%2, index_base);
      cp_async::commit_group();
    }
  }
#pragma unroll 1
  for (; hi >= 1; hi -= 2) {
    const int lo = hi - 1, next_hi = hi - 2, next_lo = hi - 3;
    if (next_hi >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_hi*32, pages);
    // The frozen pair helper reuses Q fragments for the two current tiles. It requires
    // both stages ready, trading the control's first-QK/load overlap for fewer Q loads.
    cp_async::wait_group<0>();
    __syncthreads();
    cached_pe_compute_qk_pair<KTraits>(storage, hi%2, lo%2, qpe, scores, scores+1);
    if (hi >= mask_tile)
      logits_mask_<KTraits>(0, hi*32, 1, kv_len, kv_len, params.num_heads, scores);
    cached_pe_update_joint_host_mdo<KTraits>(&storage, variant, scores, scores+1, o, m, d);
    compute_mla_pv<KTraits>(&storage, hi%2, scores, d, o);
    if (next_hi >= 0) {
      if (next_hi < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_hi*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_hi*32, next_hi%2, index_base);
      cp_async::commit_group();
    }
    // Refill the first released stage before PV of the second tile, preserving overlap.
    if (next_lo >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_lo*32, pages);
    compute_mla_pv<KTraits>(&storage, lo%2, scores+1, d, o);
    if (next_lo >= 0) {
      if (next_lo < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_lo*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_lo*32, next_lo%2, index_base);
      cp_async::commit_group();
    }
  }
  cp_async::wait_group<0>();
  __syncthreads();
  if (hi == 0) {
    cached_pe_compute_one<KTraits>(storage, qpe, scores);
    logits_mask_<KTraits>(0, 0, 1, kv_len, kv_len, params.num_heads, scores);
    update_mdo_states_<KTraits>(&storage, 0, variant, scores, o, m, d);
    compute_mla_pv<KTraits>(&storage, 0, scores, d, o);
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void cached_pe_run_joint_host_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    cached_pe_attend_joint_host_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, row, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void cached_pe_run_joint_host_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[2][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

#pragma unroll 1
  for (int item = first; item >= 0 && item < items; item += step) {
    if (!claim_host_batch_item(params, scratch, item)) {
      if (fetcher) break;
      continue;
    }
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      // The next item reuses the shared memory the selection scanned into.
      __syncthreads();
      continue;
    }
    cached_pe_run_joint_host_item<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, item - lru_items, s_frag, o_frag,
                                 m, d);
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLACachedPEKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(128) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  if (!skip_prepare) {
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      prepare_host_batch_rows<KTraits>(params, epoch + 1);
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    cg::this_grid().sync();
    gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
    if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
    else unique = resolve_host_batch_slots<KTraits>(params, smem);
#else
    unique = resolve_host_batch_slots<KTraits>(params, smem);
#endif
    if (gaps) compact_host_batch_rows<KTraits>(params);
    // In place, victims are chosen now, so they are known when the attention loads the pages.
    if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
      for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
        run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                    reinterpret_cast<const uint32_t*>(smem));
        __syncthreads();
      }
    }
    if (blockIdx.y == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
  }
  // unique is the same on every CTA (each runs the same scan), so the branch is grid-uniform and
  // the cooperative barriers below stay matched.
  // Which end of the item list this CTA walks from. This is a partition of the grid and must not
  // depend on `unique`: if the back CTAs also walked from the front they would retrace the same
  // items and contend on the claims (0% Host, 512 rows: 1514 -> 1784 us).
  const bool from_back = blockIdx.y >= gridDim.y - params.fetch_ctas;
  if (unique > 0 || gaps) {
    // Rows resolved or compacted by other CTAs must be complete before any item or fetch reads them, and fetch
    // CTAs clear the dedup slots the resolve step reads.
    cg::this_grid().sync();
    // Claim counts were read by every CTA's scan; reset them for the next launch.
    for (uint32_t row = blockIdx.y * KTraits::NUM_THREADS + tid; row < params.num_rows;
         row += gridDim.y * KTraits::NUM_THREADS) {
      host_batch_row_claims(params)[row] = 0;
    }

  }
  const uint32_t fetch_rows = host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if (unique > 0 && from_back && !host_batch_writes_back(params)) fetch_host_batch_pages<KTraits>(params, smem, epoch, unique, fetch_rows);
  cached_pe_run_joint_host_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}



template <typename KTraits, typename Params>
__device__ __forceinline__ void fetch_stream_source_pages(const Params& params, uint8_t* smem,
                                                       uint32_t epoch, uint32_t unique,
                                                       uint32_t rows) {
  using DTypeKV = typename Params::DTypeKV;
  constexpr uint32_t ROW = KTraits::HEAD_DIM_CKV + KTraits::HEAD_DIM_KPE;
  constexpr uint32_t VECS_PER_ROW = ROW * sizeof(DTypeKV) / 16;
  constexpr uint32_t CHUNK_VECS = kHostBatchFetchRows * VECS_PER_ROW;
  constexpr uint32_t BUFFER_FIT = sizeof(typename KTraits::SharedStorage) / (CHUNK_VECS * 16);
  constexpr uint32_t BUFFERS = BUFFER_FIT >= 3 ? 3 : BUFFER_FIT;
  static_assert(sizeof(typename KTraits::SharedStorage) >= CHUNK_VECS * 16);
  static_assert(CHUNK_VECS % KTraits::NUM_THREADS == 0);
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t fetch_id = blockIdx.y - (gridDim.y - params.fetch_ctas);
  const uint32_t count = params.stage ? min(unique, params.staging_capacity) : unique;
  uint32_t* flags = host_batch_flags(params);
  uint4* buffer = reinterpret_cast<uint4*>(smem);

  const uint32_t chunk_vecs = rows * VECS_PER_ROW;
  __shared__ int32_t cache_rows[kHostBatchFetchRows];
  __shared__ typename Params::IdType page_ids[BUFFERS][kHostBatchFetchRows];
  __shared__ uint32_t deferred[kHostBatchMaxDeferred], deferred_count;
  if (tid == 0) deferred_count = 0;
  uint64_t stream_source_policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"
               : "=l"(stream_source_policy));
#ifdef FLASHINFER_FAR_EMU
  constexpr uint32_t POSTED = 12;
  __shared__ unsigned long long ready[POSTED];
  auto post_request = [&](uint32_t chunk, uint32_t index) {
    if (tid == 0 && chunk * rows < count) {
      const uint32_t rows_here = min(rows, count - chunk * rows);
      ready[index % POSTED] = ::flashinfer::far_emu::token(
          static_cast<unsigned long long>(rows_here) * ROW * sizeof(DTypeKV), epoch, chunk);
    }
  };
#pragma unroll 1
  for (uint32_t i = 0; i < POSTED; ++i) {
    post_request(fetch_id + i * params.fetch_ctas, i);
  }
#endif
  auto issue = [&](uint32_t chunk, uint32_t buf) {
    if constexpr (Params::shared_fetch_ids) {
      if (tid < rows && chunk * rows + tid < count) {
        page_ids[buf][tid] = params.unique_pages[chunk * rows + tid];
      }
      // This synchronizes the ordinary ID stores without draining the other buffer's
      // outstanding KV cp.async group. Every thread then reuses one shared ID per row.
      __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
      const uint32_t v = i * KTraits::NUM_THREADS + tid;
      const uint32_t slot = chunk * rows + v / VECS_PER_ROW;
      if (v < chunk_vecs && slot < count) {
        const auto page = [&]() {
          if constexpr (Params::shared_fetch_ids)
            return page_ids[buf][v / VECS_PER_ROW];
          else return params.unique_pages[slot];
        }();
        const auto* source = reinterpret_cast<const uint4*>(
            params.ckv + static_cast<int64_t>(page) * ROW);
        const uint32_t destination = static_cast<uint32_t>(
            __cvta_generic_to_shared(buffer + buf * CHUNK_VECS + v));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(destination), "l"(source + v % VECS_PER_ROW),
                        "l"(stream_source_policy));
      }
    }
    cp_async::commit_group();
  };

  uint32_t chunk = fetch_id;
#pragma unroll
  for (uint32_t i = 0; i + 1 < BUFFERS; ++i) {
    const uint32_t initial = fetch_id + i * params.fetch_ctas;
    if (initial * rows < count) issue(initial, i);
  }
#pragma unroll 1
  for (uint32_t k = 0; chunk * rows < count; ++k, chunk += params.fetch_ctas) {
    const uint32_t next = chunk + (BUFFERS - 1) * params.fetch_ctas;
    if (next * rows < count) issue(next, (k + BUFFERS - 1) % BUFFERS);
    if constexpr (BUFFERS == 3) {
      if (next * rows < count) {
        cp_async::wait_group<2>();
      } else if ((chunk + params.fetch_ctas) * rows < count) {
        cp_async::wait_group<1>();
      } else {
        cp_async::wait_group<0>();
      }
    } else if constexpr (BUFFERS == 2) {
      if (next * rows < count) {
        cp_async::wait_group<1>();
      } else {
        cp_async::wait_group<0>();
      }
    } else {
      cp_async::wait_group<0>();
    }
    const uint32_t buf = k % BUFFERS;
#ifdef FLASHINFER_FAR_EMU
    if (tid == 0) {
      ::flashinfer::far_emu::wait_token(ready[k % POSTED]);
      post_request(chunk + POSTED * params.fetch_ctas, k);
    }
#endif
    __syncthreads();
    auto* destination = reinterpret_cast<uint4*>(
        params.staging +
        (params.cache_slots + static_cast<int64_t>(chunk) * rows) * ROW);
#pragma unroll
    for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
      const uint32_t v = i * KTraits::NUM_THREADS + tid;
      if (params.stage && v < chunk_vecs && chunk * rows + v / VECS_PER_ROW < count) {
        destination[v] = buffer[buf * CHUNK_VECS + v];
      }
    }
    // The resolve step is done, so the dedup entries can be cleared for the next launch.
    if (tid < rows && chunk * rows + tid < count) {
      const auto page = [&]() {
        if constexpr (Params::shared_fetch_ids)
          return page_ids[buf][tid];
        else return params.unique_pages[chunk * rows + tid];
      }();
      params.host_slot[page - params.host_page_start] = 0;
    }
    if (params.stage) {
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flags + chunk), "r"(epoch + 1)
                     : "memory");
      }
    }
    // Fill the LRU cache from the same shared-memory copy, after the attention items waiting on
    // this chunk were released: one more HBM write per page, and no reread. The victims come from
    // the pools' LRU items, which workers run first (see run_host_batch_items). A staged chunk
    // that lands before its victims are chosen is not waited for: blocking here put the LRU
    // selection (~20 us at 4096 slots) on the PCIe stream's critical path at small batch. Its
    // index is kept and it is copied from staging after the loop. In place there is no staged
    // copy, so the loop waits (nothing in this launch waits on these copies).
    if (host_batch_caching(params)) {
      bool ready = true;
      if (tid < rows && chunk * rows + tid < count) {
        const uint32_t* pool_flag = params.pool_flags + params.slot_pool[chunk * rows + tid];
        ready = host_batch_ld_acquire(pool_flag) == epoch + 1;
      }
      const bool defer = params.stage && !__syncthreads_and(ready) &&
                         deferred_count < kHostBatchMaxDeferred;
      if (defer) {
        __syncthreads();
        if (tid == 0) deferred[deferred_count++] = chunk;
      } else {
        if (tid < rows) {
          const uint32_t slot = chunk * rows + tid;
          int32_t victim = -1;
          if (slot < count) {
            const uint32_t* pool_flag = params.pool_flags + params.slot_pool[slot];
            while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
            victim = params.victim_of[slot];
          }
          cache_rows[tid] = victim;
          if constexpr (Params::shared_fetch_ids) {
            if (victim >= 0) {
              const auto page = page_ids[buf][tid];
              const int32_t evicted = params.slot_page[victim];
              if (evicted >= 0) params.resident[evicted - params.host_page_start] = -1;
              params.resident[page - params.host_page_start] = victim;
              params.slot_page[victim] = page;
            }
          } else {
            bind_host_batch_staged_slot(params, slot, victim);
          }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < CHUNK_VECS / KTraits::NUM_THREADS; ++i) {
          const uint32_t v = i * KTraits::NUM_THREADS + tid;
          const int32_t victim = v < chunk_vecs ? cache_rows[v / VECS_PER_ROW] : -1;
          if (victim >= 0) {
            reinterpret_cast<uint4*>(
                params.staging +
                static_cast<int64_t>(victim) * ROW)[v % VECS_PER_ROW] =
                buffer[buf * CHUNK_VECS + v];
          }
        }
      }
      // The buffer is refilled next.
      __syncthreads();
    }
  }
  // Deferred staged chunks: their victims are chosen by now; copy staging -> cache, HBM to HBM,
  // the whole CTA over each chunk.
  __syncthreads();
#pragma unroll 1
  for (uint32_t d = 0; d < deferred_count; ++d) {
    const uint32_t chunk = deferred[d];
    if (tid < rows) {
      const uint32_t slot = chunk * rows + tid;
      int32_t victim = -1;
      if (slot < count) {
        const uint32_t* pool_flag = params.pool_flags + params.slot_pool[slot];
        while (host_batch_ld_acquire(pool_flag) != epoch + 1) __nanosleep(64);
        victim = params.victim_of[slot];
      }
      cache_rows[tid] = victim;
      bind_host_batch_staged_slot(params, slot, victim);
    }
    __syncthreads();
    const auto* source = reinterpret_cast<const uint4*>(
        params.staging + (params.cache_slots + static_cast<int64_t>(chunk) * rows) * ROW);
#pragma unroll 4
    for (uint32_t v = tid; v < chunk_vecs; v += KTraits::NUM_THREADS) {
      const int32_t victim = cache_rows[v / VECS_PER_ROW];
      if (victim >= 0) {
        reinterpret_cast<uint4*>(params.staging + static_cast<int64_t>(victim) * ROW)[v % VECS_PER_ROW] =
            source[v];
      }
    }
    __syncthreads();
  }
  // Overflow pages were never staged; clear their dedup entries too.
#pragma unroll 1
  for (uint32_t slot = count + fetch_id * KTraits::NUM_THREADS + tid; slot < unique;
       slot += params.fetch_ctas * KTraits::NUM_THREADS) {
    params.host_slot[params.unique_pages[slot] - params.host_page_start] = 0;
  }
}

template <typename Q, typename KV, typename O, typename Id>
struct StreamSourceTraits : JointQKTraits<Q, KV, O, Id> {};
template <typename Params>
struct StreamSourceHostParams : JointQKHostParams<Params> {};

// Two different KV tiles share each Q fragment. Each score accumulator keeps the
// native PE-then-CKV MMA order; this performs no duplicate QK work.
template <bool INIT, typename KTraits, uint32_t D, uint32_t Q_STRIDE,
          uint32_t K_STRIDE, SwizzleMode Q_SWIZZLE, SwizzleMode K_SWIZZLE>
__device__ __forceinline__ void stream_source_qk_pair_fragments(
    smem_t<Q_SWIZZLE> q, smem_t<K_SWIZZLE> ka, smem_t<K_SWIZZLE> kb,
    float (*sa)[8], float (*sb)[8]) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane=threadIdx.x, group=threadIdx.z, warp=threadIdx.y;
  alignas(16) uint32_t qf[4],kf[4];
  uint32_t qo=q.template get_permuted_offset<Q_STRIDE>(
      warp*16+lane%16,lane/16);
  uint32_t ko=ka.template get_permuted_offset<K_STRIDE>(
      group*16+8*(lane/16)+lane%8,(lane%16)/8);
#pragma unroll 4
  for (uint32_t dim=0;dim<D;++dim) {
    q.ldmatrix_m8n8x4(qo,qf);
    ka.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sa[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0],qf,kf);
    kb.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sb[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0],qf,kf);
    qo=q.template advance_offset_by_column<2>(qo,dim);
    ko=ka.template advance_offset_by_column<2>(ko,dim);
  }
}


// Each lane owns four packed words per 16-feature QPE MMA fragment. The query
// head/feature map is the same map produced by native ldmatrix.x4.
template <typename Params>
__device__ __forceinline__ void stream_source_load_query(const Params& params, uint32_t row,
                                                   uint32_t (&qpe)[4][4]) {
  const uint32_t lane = threadIdx.x, warp = threadIdx.y;
  const auto* query = params.q_pe + row * params.q_pe_stride_n;
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t head = warp * 16 + lane / 4, col = dim * 16 + (lane % 4) * 2;
    qpe[dim][0] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col);
    qpe[dim][1] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col);
    qpe[dim][2] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col + 8);
    qpe[dim][3] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col + 8);
  }
}

template <bool PAIR, typename KTraits>
__device__ __forceinline__ void stream_source_compute_pe(
    typename KTraits::SharedStorage& storage, uint32_t a, uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8], float (*sb)[8]) {
  const uint32_t lane = threadIdx.x, group = threadIdx.z;
  smem_t<KTraits::SWIZZLE_MODE_KPE> ka(storage.kpe_p_smem[a]), kb(storage.kpe_p_smem[b]);
  alignas(16) uint32_t kf[4];
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t offset = ka.template get_permuted_offset<KTraits::UPCAST_STRIDE_KPE>(
        group * 16 + 8 * (lane / 16) + lane % 8, 2 * dim + (lane % 16) / 8);
    ka.ldmatrix_m8n8x4(offset, kf);
    if (dim == 0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sa[0], qpe[dim], kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0], qpe[dim], kf);
    if constexpr (PAIR) {
      kb.ldmatrix_m8n8x4(offset, kf);
      if (dim == 0)
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sb[0], qpe[dim], kf);
      else
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0], qpe[dim], kf);
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void stream_source_compute_one(
    typename KTraits::SharedStorage& storage, uint32_t (&qpe)[4][4], float (*scores)[8]) {
  stream_source_compute_pe<false, KTraits>(storage, 0, 0, qpe, scores, scores);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> q(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kv(storage.ckv_smem[0]);
  compute_qk_<false, KTraits, KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE, KTraits::UPCAST_STRIDE_CKV>(q, kv, scores);
}

template <typename KTraits>
__device__ __forceinline__ void stream_source_compute_qk_pair(
    typename KTraits::SharedStorage& storage,uint32_t a,uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8],float (*sb)[8]) {
  stream_source_compute_pe<true, KTraits>(storage, a, b, qpe, sa, sb);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> qn(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kna(storage.ckv_smem[a]),knb(storage.ckv_smem[b]);
  stream_source_qk_pair_fragments<false,KTraits,KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE,KTraits::UPCAST_STRIDE_CKV>(qn,kna,knb,sa,sb);
}


// Two native32-row score tiles share one maximum, denominator/output rescale, then each
// runs native PV in descending tile order. This changes FP32 reduction grouping, not the
// attention equation. It is distinct from the earlier paired-QK-only schedule.
template <typename KTraits>
__device__ __forceinline__ void stream_source_update_joint_host_mdo(
    typename KTraits::SharedStorage* storage, typename KTraits::AttentionVariant variant,
    float (*s0)[8], float (*s1)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane = threadIdx.x, wg = threadIdx.z, warp = threadIdx.y;
  const float scale = variant.sm_scale_log2;
  float previous[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    previous[j] = m[j];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const float* s = t == 0 ? s0[0] : s1[0];
      m[j] = max(m[j], max(max(s[j*2], s[j*2+1]), max(s[j*2+4], s[j*2+5])));
    }
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 2));
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 1));
    if (lane % 4 == 0) storage->m_wg[wg][warp*16+j*8+lane/4] = m[j];
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    m[j] = max(storage->m_wg[0][warp*16+j*8+lane/4], storage->m_wg[1][warp*16+j*8+lane/4]);
    const float factor = math::ptx_exp2(previous[j]*scale - m[j]*scale);
    d[j] *= factor;
#pragma unroll
    for (uint32_t feature = 0; feature < KTraits::NUM_MMA_D_CKV/2; ++feature) {
      o[feature][j*2] *= factor;
      o[feature][j*2+1] *= factor;
      o[feature][j*2+4] *= factor;
      o[feature][j*2+5] *= factor;
    }
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      float* s = t == 0 ? s0[0] : s1[0];
      s[j*2] = math::ptx_exp2(s[j*2]*scale - m[j]*scale);
      s[j*2+1] = math::ptx_exp2(s[j*2+1]*scale - m[j]*scale);
      s[j*2+4] = math::ptx_exp2(s[j*2+4]*scale - m[j]*scale);
      s[j*2+5] = math::ptx_exp2(s[j*2+5]*scale - m[j]*scale);
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void stream_source_attend_joint_host_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, uint32_t row, int host_tiles, float (*scores)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::NUM_STAGES == 2 && KTraits::CTA_TILE_KV == 32 && Params::fully_staged);
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  alignas(16) uint32_t qpe[4][4];
  stream_source_load_query(params, row, qpe);
  int hi = ceil_div(kv_len, 32u) - 1;
  const int mask_tile = kv_len / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0 && tile < host_tiles)
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, tile*32);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len, tile*32, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, tile*32, tile%2, index_base);
      cp_async::commit_group();
    }
  }
#pragma unroll 1
  for (; hi >= 1; hi -= 2) {
    const int lo = hi - 1, next_hi = hi - 2, next_lo = hi - 3;
    if (next_hi >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_hi*32, pages);
    // The frozen pair helper reuses Q fragments for the two current tiles. It requires
    // both stages ready, trading the control's first-QK/load overlap for fewer Q loads.
    cp_async::wait_group<0>();
    __syncthreads();
    stream_source_compute_qk_pair<KTraits>(storage, hi%2, lo%2, qpe, scores, scores+1);
    if (hi >= mask_tile)
      logits_mask_<KTraits>(0, hi*32, 1, kv_len, kv_len, params.num_heads, scores);
    stream_source_update_joint_host_mdo<KTraits>(&storage, variant, scores, scores+1, o, m, d);
    compute_mla_pv<KTraits>(&storage, hi%2, scores, d, o);
    if (next_hi >= 0) {
      if (next_hi < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_hi*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_hi*32, next_hi%2, index_base);
      cp_async::commit_group();
    }
    // Refill the first released stage before PV of the second tile, preserving overlap.
    if (next_lo >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_lo*32, pages);
    compute_mla_pv<KTraits>(&storage, lo%2, scores+1, d, o);
    if (next_lo >= 0) {
      if (next_lo < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_lo*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_lo*32, next_lo%2, index_base);
      cp_async::commit_group();
    }
  }
  cp_async::wait_group<0>();
  __syncthreads();
  if (hi == 0) {
    stream_source_compute_one<KTraits>(storage, qpe, scores);
    logits_mask_<KTraits>(0, 0, 1, kv_len, kv_len, params.num_heads, scores);
    update_mdo_states_<KTraits>(&storage, 0, variant, scores, o, m, d);
    compute_mla_pv<KTraits>(&storage, 0, scores, d, o);
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void stream_source_run_joint_host_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    stream_source_attend_joint_host_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, row, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void stream_source_run_joint_host_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[2][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

#pragma unroll 1
  for (int item = first; item >= 0 && item < items; item += step) {
    if (!claim_host_batch_item(params, scratch, item)) {
      if (fetcher) break;
      continue;
    }
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      // The next item reuses the shared memory the selection scanned into.
      __syncthreads();
      continue;
    }
    stream_source_run_joint_host_item<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, item - lru_items, s_frag, o_frag,
                                 m, d);
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAStreamSourceKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(128) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  if (!skip_prepare) {
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      prepare_host_batch_rows<KTraits>(params, epoch + 1);
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    cg::this_grid().sync();
    gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
    if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
    else unique = resolve_host_batch_slots<KTraits>(params, smem);
#else
    unique = resolve_host_batch_slots<KTraits>(params, smem);
#endif
    if (gaps) compact_host_batch_rows<KTraits>(params);
    // In place, victims are chosen now, so they are known when the attention loads the pages.
    if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
      for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
        run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                    reinterpret_cast<const uint32_t*>(smem));
        __syncthreads();
      }
    }
    if (blockIdx.y == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
  }
  // unique is the same on every CTA (each runs the same scan), so the branch is grid-uniform and
  // the cooperative barriers below stay matched.
  // Which end of the item list this CTA walks from. This is a partition of the grid and must not
  // depend on `unique`: if the back CTAs also walked from the front they would retrace the same
  // items and contend on the claims (0% Host, 512 rows: 1514 -> 1784 us).
  const bool from_back = blockIdx.y >= gridDim.y - params.fetch_ctas;
  if (unique > 0 || gaps) {
    // Rows resolved or compacted by other CTAs must be complete before any item or fetch reads them, and fetch
    // CTAs clear the dedup slots the resolve step reads.
    cg::this_grid().sync();
    // Claim counts were read by every CTA's scan; reset them for the next launch.
    for (uint32_t row = blockIdx.y * KTraits::NUM_THREADS + tid; row < params.num_rows;
         row += gridDim.y * KTraits::NUM_THREADS) {
      host_batch_row_claims(params)[row] = 0;
    }

  }
  const uint32_t fetch_rows = host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if (unique > 0 && from_back && !host_batch_writes_back(params)) fetch_stream_source_pages<KTraits>(params, smem, epoch, unique, fetch_rows);
  stream_source_run_joint_host_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}


template <typename KTraits>
__device__ __forceinline__ void pv_feature_pv(typename KTraits::SharedStorage* smem_storage,
                                               const uint32_t stage_idx,
                                               typename KTraits::DTypeQKAccum (*s_frag)[8],
                                               typename KTraits::DTypeQKAccum* d,
                                               float (*o_frag)[8]) {
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  uint32_t ckv_smem_offset_r = ckv_smem.template get_permuted_offset<UPCAST_STRIDE_CKV>(
      lane_idx % 16, warpgroup_idx * NUM_MMA_D_CKV + lane_idx / 16);
  if constexpr (KTraits::QK_SHARD) {
    // shard s_frag computation on KV dimension across warpgroups, need allgather
    alignas(16) typename KTraits::DTypeKV p_f16[NUM_MMA_KV / 2][8];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
      vec_cast<typename KTraits::DTypeKV, float>::cast<8>(p_f16[mma_kv], s_frag[mma_kv]);
      mma::m16k16_rowsum_f16f16f32(d, p_f16[mma_kv]);
    }

    __syncthreads();
    smem_t<KTraits::SWIZZLE_MODE_P> p_smem(smem_storage->kpe_p_smem[stage_idx]);
    constexpr uint32_t UPCAST_STRIDE_P = KTraits::UPCAST_STRIDE_P;
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
#ifdef FLASHINFER_STMATRIX_M8N8X4_ENABLED
      uint32_t p_smem_offset_w = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx % 16,
          warpgroup_idx * NUM_MMA_KV + mma_kv * 2 + lane_idx / 16);
      p_smem.stmatrix_m8n8x4(p_smem_offset_w, (uint32_t*)p_f16[mma_kv]);
#else
      uint32_t p_smem_offset_w = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx / 4, warpgroup_idx * NUM_MMA_KV + mma_kv * 2);
      ((uint32_t*)(p_smem.base + p_smem_offset_w))[lane_idx % 4] = *(uint32_t*)&p_f16[mma_kv][0];
      ((uint32_t*)(p_smem.base + p_smem_offset_w + 8 * UPCAST_STRIDE_P))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][2];
      ((uint32_t*)(p_smem.base + (p_smem_offset_w ^ 0x1)))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][4];
      ((uint32_t*)(p_smem.base + (p_smem_offset_w ^ 0x1) + 8 * UPCAST_STRIDE_P))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][6];
#endif
    }
    uint32_t p_smem_offset_r = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
        warp_idx_in_wg * 16 + lane_idx % 16, lane_idx / 16);

    // wait for p_smem to be filled
    __syncthreads();

    // Keep both probabilities resident, then finish each O feature with both KV
    // halves. Per-output MMA order and the native P cast/rowsum/publish are kept.
    uint32_t p_frag[2][4];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
      p_smem.ldmatrix_m8n8x4(p_smem_offset_r, p_frag[mma_kv]);
      p_smem_offset_r = p_smem.template advance_offset_by_column<2>(p_smem_offset_r, mma_kv);
    }
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
      uint32_t v_frag[4];
      ckv_smem.ldmatrix_m8n8x4_trans(ckv_smem_offset_r, v_frag);
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(o_frag[mma_d], p_frag[0], v_frag);
      const uint32_t second = ckv_smem.template advance_offset_by_row<16, UPCAST_STRIDE_CKV>(ckv_smem_offset_r);
      ckv_smem.ldmatrix_m8n8x4_trans(second, v_frag);
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(o_frag[mma_d], p_frag[1], v_frag);
      ckv_smem_offset_r = ckv_smem.template advance_offset_by_column<2>(ckv_smem_offset_r, mma_d);
    }
  } else {
    // no need to store p_smem because all warpgroups are working on the same p
    alignas(16) typename KTraits::DTypeKV p_f16[NUM_MMA_KV][8];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
      vec_cast<typename KTraits::DTypeKV, float>::cast<8>(p_f16[mma_kv], s_frag[mma_kv]);
      mma::m16k16_rowsum_f16f16f32(d, p_f16[mma_kv]);
    }
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
        uint32_t v_frag[4];
        ckv_smem.ldmatrix_m8n8x4_trans(ckv_smem_offset_r, v_frag);
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(
            o_frag[mma_d], (uint32_t*)p_f16[mma_kv], v_frag);
        ckv_smem_offset_r = ckv_smem.template advance_offset_by_column<2>(ckv_smem_offset_r, mma_d);
      }
      ckv_smem_offset_r =
          ckv_smem.template advance_offset_by_row<16, UPCAST_STRIDE_CKV>(ckv_smem_offset_r) -
          NUM_MMA_D_CKV;
    }
  }
}

template <typename Q, typename KV, typename O, typename Id>
struct PVFeatureTraits : JointQKTraits<Q, KV, O, Id> {};
template <typename Params>
struct PVFeatureHostParams : JointQKHostParams<Params> {};

// Two different KV tiles share each Q fragment. Each score accumulator keeps the
// native PE-then-CKV MMA order; this performs no duplicate QK work.
template <bool INIT, typename KTraits, uint32_t D, uint32_t Q_STRIDE,
          uint32_t K_STRIDE, SwizzleMode Q_SWIZZLE, SwizzleMode K_SWIZZLE>
__device__ __forceinline__ void pv_feature_qk_pair_fragments(
    smem_t<Q_SWIZZLE> q, smem_t<K_SWIZZLE> ka, smem_t<K_SWIZZLE> kb,
    float (*sa)[8], float (*sb)[8]) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane=threadIdx.x, group=threadIdx.z, warp=threadIdx.y;
  alignas(16) uint32_t qf[4],kf[4];
  uint32_t qo=q.template get_permuted_offset<Q_STRIDE>(
      warp*16+lane%16,lane/16);
  uint32_t ko=ka.template get_permuted_offset<K_STRIDE>(
      group*16+8*(lane/16)+lane%8,(lane%16)/8);
#pragma unroll 4
  for (uint32_t dim=0;dim<D;++dim) {
    q.ldmatrix_m8n8x4(qo,qf);
    ka.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sa[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0],qf,kf);
    kb.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sb[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0],qf,kf);
    qo=q.template advance_offset_by_column<2>(qo,dim);
    ko=ka.template advance_offset_by_column<2>(ko,dim);
  }
}


// Each lane owns four packed words per 16-feature QPE MMA fragment. The query
// head/feature map is the same map produced by native ldmatrix.x4.
template <typename Params>
__device__ __forceinline__ void pv_feature_load_query(const Params& params, uint32_t row,
                                                   uint32_t (&qpe)[4][4]) {
  const uint32_t lane = threadIdx.x, warp = threadIdx.y;
  const auto* query = params.q_pe + row * params.q_pe_stride_n;
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t head = warp * 16 + lane / 4, col = dim * 16 + (lane % 4) * 2;
    qpe[dim][0] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col);
    qpe[dim][1] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col);
    qpe[dim][2] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col + 8);
    qpe[dim][3] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col + 8);
  }
}

template <bool PAIR, typename KTraits>
__device__ __forceinline__ void pv_feature_compute_pe(
    typename KTraits::SharedStorage& storage, uint32_t a, uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8], float (*sb)[8]) {
  const uint32_t lane = threadIdx.x, group = threadIdx.z;
  smem_t<KTraits::SWIZZLE_MODE_KPE> ka(storage.kpe_p_smem[a]), kb(storage.kpe_p_smem[b]);
  alignas(16) uint32_t kf[4];
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t offset = ka.template get_permuted_offset<KTraits::UPCAST_STRIDE_KPE>(
        group * 16 + 8 * (lane / 16) + lane % 8, 2 * dim + (lane % 16) / 8);
    ka.ldmatrix_m8n8x4(offset, kf);
    if (dim == 0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sa[0], qpe[dim], kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0], qpe[dim], kf);
    if constexpr (PAIR) {
      kb.ldmatrix_m8n8x4(offset, kf);
      if (dim == 0)
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sb[0], qpe[dim], kf);
      else
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0], qpe[dim], kf);
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void pv_feature_compute_one(
    typename KTraits::SharedStorage& storage, uint32_t (&qpe)[4][4], float (*scores)[8]) {
  pv_feature_compute_pe<false, KTraits>(storage, 0, 0, qpe, scores, scores);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> q(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kv(storage.ckv_smem[0]);
  compute_qk_<false, KTraits, KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE, KTraits::UPCAST_STRIDE_CKV>(q, kv, scores);
}

template <typename KTraits>
__device__ __forceinline__ void pv_feature_compute_qk_pair(
    typename KTraits::SharedStorage& storage,uint32_t a,uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8],float (*sb)[8]) {
  pv_feature_compute_pe<true, KTraits>(storage, a, b, qpe, sa, sb);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> qn(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kna(storage.ckv_smem[a]),knb(storage.ckv_smem[b]);
  pv_feature_qk_pair_fragments<false,KTraits,KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE,KTraits::UPCAST_STRIDE_CKV>(qn,kna,knb,sa,sb);
}


// Two native32-row score tiles share one maximum, denominator/output rescale, then each
// runs native PV in descending tile order. This changes FP32 reduction grouping, not the
// attention equation. It is distinct from the earlier paired-QK-only schedule.
template <typename KTraits>
__device__ __forceinline__ void pv_feature_update_joint_host_mdo(
    typename KTraits::SharedStorage* storage, typename KTraits::AttentionVariant variant,
    float (*s0)[8], float (*s1)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane = threadIdx.x, wg = threadIdx.z, warp = threadIdx.y;
  const float scale = variant.sm_scale_log2;
  float previous[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    previous[j] = m[j];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const float* s = t == 0 ? s0[0] : s1[0];
      m[j] = max(m[j], max(max(s[j*2], s[j*2+1]), max(s[j*2+4], s[j*2+5])));
    }
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 2));
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 1));
    if (lane % 4 == 0) storage->m_wg[wg][warp*16+j*8+lane/4] = m[j];
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    m[j] = max(storage->m_wg[0][warp*16+j*8+lane/4], storage->m_wg[1][warp*16+j*8+lane/4]);
    const float factor = math::ptx_exp2(previous[j]*scale - m[j]*scale);
    d[j] *= factor;
#pragma unroll
    for (uint32_t feature = 0; feature < KTraits::NUM_MMA_D_CKV/2; ++feature) {
      o[feature][j*2] *= factor;
      o[feature][j*2+1] *= factor;
      o[feature][j*2+4] *= factor;
      o[feature][j*2+5] *= factor;
    }
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      float* s = t == 0 ? s0[0] : s1[0];
      s[j*2] = math::ptx_exp2(s[j*2]*scale - m[j]*scale);
      s[j*2+1] = math::ptx_exp2(s[j*2+1]*scale - m[j]*scale);
      s[j*2+4] = math::ptx_exp2(s[j*2+4]*scale - m[j]*scale);
      s[j*2+5] = math::ptx_exp2(s[j*2+5]*scale - m[j]*scale);
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void pv_feature_attend_joint_host_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, uint32_t row, int host_tiles, float (*scores)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::NUM_STAGES == 2 && KTraits::CTA_TILE_KV == 32 && Params::fully_staged);
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  alignas(16) uint32_t qpe[4][4];
  pv_feature_load_query(params, row, qpe);
  int hi = ceil_div(kv_len, 32u) - 1;
  const int mask_tile = kv_len / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0 && tile < host_tiles)
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, tile*32);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len, tile*32, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, tile*32, tile%2, index_base);
      cp_async::commit_group();
    }
  }
#pragma unroll 1
  for (; hi >= 1; hi -= 2) {
    const int lo = hi - 1, next_hi = hi - 2, next_lo = hi - 3;
    if (next_hi >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_hi*32, pages);
    // The frozen pair helper reuses Q fragments for the two current tiles. It requires
    // both stages ready, trading the control's first-QK/load overlap for fewer Q loads.
    cp_async::wait_group<0>();
    __syncthreads();
    pv_feature_compute_qk_pair<KTraits>(storage, hi%2, lo%2, qpe, scores, scores+1);
    if (hi >= mask_tile)
      logits_mask_<KTraits>(0, hi*32, 1, kv_len, kv_len, params.num_heads, scores);
    pv_feature_update_joint_host_mdo<KTraits>(&storage, variant, scores, scores+1, o, m, d);
    pv_feature_pv<KTraits>(&storage, hi%2, scores, d, o);
    if (next_hi >= 0) {
      if (next_hi < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_hi*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_hi*32, next_hi%2, index_base);
      cp_async::commit_group();
    }
    // Refill the first released stage before PV of the second tile, preserving overlap.
    if (next_lo >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_lo*32, pages);
    pv_feature_pv<KTraits>(&storage, lo%2, scores+1, d, o);
    if (next_lo >= 0) {
      if (next_lo < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_lo*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_lo*32, next_lo%2, index_base);
      cp_async::commit_group();
    }
  }
  cp_async::wait_group<0>();
  __syncthreads();
  if (hi == 0) {
    pv_feature_compute_one<KTraits>(storage, qpe, scores);
    logits_mask_<KTraits>(0, 0, 1, kv_len, kv_len, params.num_heads, scores);
    update_mdo_states_<KTraits>(&storage, 0, variant, scores, o, m, d);
    pv_feature_pv<KTraits>(&storage, 0, scores, d, o);
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void pv_feature_run_joint_host_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    pv_feature_attend_joint_host_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, row, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void pv_feature_run_joint_host_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[2][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

#pragma unroll 1
  for (int item = first; item >= 0 && item < items; item += step) {
    if (!claim_host_batch_item(params, scratch, item)) {
      if (fetcher) break;
      continue;
    }
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      // The next item reuses the shared memory the selection scanned into.
      __syncthreads();
      continue;
    }
    pv_feature_run_joint_host_item<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, item - lru_items, s_frag, o_frag,
                                 m, d);
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAPVFeatureKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(128) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  if (!skip_prepare) {
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      prepare_host_batch_rows<KTraits>(params, epoch + 1);
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    cg::this_grid().sync();
    gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
    if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
    else unique = resolve_host_batch_slots<KTraits>(params, smem);
#else
    unique = resolve_host_batch_slots<KTraits>(params, smem);
#endif
    if (gaps) compact_host_batch_rows<KTraits>(params);
    // In place, victims are chosen now, so they are known when the attention loads the pages.
    if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
      for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
        run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                    reinterpret_cast<const uint32_t*>(smem));
        __syncthreads();
      }
    }
    if (blockIdx.y == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
  }
  // unique is the same on every CTA (each runs the same scan), so the branch is grid-uniform and
  // the cooperative barriers below stay matched.
  // Which end of the item list this CTA walks from. This is a partition of the grid and must not
  // depend on `unique`: if the back CTAs also walked from the front they would retrace the same
  // items and contend on the claims (0% Host, 512 rows: 1514 -> 1784 us).
  const bool from_back = blockIdx.y >= gridDim.y - params.fetch_ctas;
  if (unique > 0 || gaps) {
    // Rows resolved or compacted by other CTAs must be complete before any item or fetch reads them, and fetch
    // CTAs clear the dedup slots the resolve step reads.
    cg::this_grid().sync();
    // Claim counts were read by every CTA's scan; reset them for the next launch.
    for (uint32_t row = blockIdx.y * KTraits::NUM_THREADS + tid; row < params.num_rows;
         row += gridDim.y * KTraits::NUM_THREADS) {
      host_batch_row_claims(params)[row] = 0;
    }

  }
  const uint32_t fetch_rows = host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if (unique > 0 && from_back && !host_batch_writes_back(params)) fetch_stream_source_pages<KTraits>(params, smem, epoch, unique, fetch_rows);
  pv_feature_run_joint_host_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}


#ifndef FLASHINFER_FAR_EMU
// Fast normal-build BF16 inplace math; exact native owner cachewriteback.
template <typename KTraits>
__device__ __forceinline__ void direct_pv_pv(typename KTraits::SharedStorage* smem_storage,
                                               const uint32_t stage_idx,
                                               typename KTraits::DTypeQKAccum (*s_frag)[8],
                                               typename KTraits::DTypeQKAccum* d,
                                               float (*o_frag)[8]) {
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  uint32_t ckv_smem_offset_r = ckv_smem.template get_permuted_offset<UPCAST_STRIDE_CKV>(
      lane_idx % 16, warpgroup_idx * NUM_MMA_D_CKV + lane_idx / 16);
  if constexpr (KTraits::QK_SHARD) {
    // shard s_frag computation on KV dimension across warpgroups, need allgather
    alignas(16) typename KTraits::DTypeKV p_f16[NUM_MMA_KV / 2][8];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
      vec_cast<typename KTraits::DTypeKV, float>::cast<8>(p_f16[mma_kv], s_frag[mma_kv]);
      mma::m16k16_rowsum_f16f16f32(d, p_f16[mma_kv]);
    }

    __syncthreads();
    smem_t<KTraits::SWIZZLE_MODE_P> p_smem(smem_storage->kpe_p_smem[stage_idx]);
    constexpr uint32_t UPCAST_STRIDE_P = KTraits::UPCAST_STRIDE_P;
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
#ifdef FLASHINFER_STMATRIX_M8N8X4_ENABLED
      uint32_t p_smem_offset_w = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx % 16,
          warpgroup_idx * NUM_MMA_KV + mma_kv * 2 + lane_idx / 16);
      p_smem.stmatrix_m8n8x4(p_smem_offset_w, (uint32_t*)p_f16[mma_kv]);
#else
      uint32_t p_smem_offset_w = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx / 4, warpgroup_idx * NUM_MMA_KV + mma_kv * 2);
      ((uint32_t*)(p_smem.base + p_smem_offset_w))[lane_idx % 4] = *(uint32_t*)&p_f16[mma_kv][0];
      ((uint32_t*)(p_smem.base + p_smem_offset_w + 8 * UPCAST_STRIDE_P))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][2];
      ((uint32_t*)(p_smem.base + (p_smem_offset_w ^ 0x1)))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][4];
      ((uint32_t*)(p_smem.base + (p_smem_offset_w ^ 0x1) + 8 * UPCAST_STRIDE_P))[lane_idx % 4] =
          *(uint32_t*)&p_f16[mma_kv][6];
#endif
    }
    uint32_t p_smem_offset_r = p_smem.template get_permuted_offset<UPCAST_STRIDE_P>(
        warp_idx_in_wg * 16 + lane_idx % 16, lane_idx / 16);

    // wait for p_smem to be filled
    __syncthreads();

    // Keep both probabilities resident, then finish each O feature with both KV
    // halves. Per-output MMA order and the native P cast/rowsum/publish are kept.
    uint32_t p_frag[2][4];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
      p_smem.ldmatrix_m8n8x4(p_smem_offset_r, p_frag[mma_kv]);
      p_smem_offset_r = p_smem.template advance_offset_by_column<2>(p_smem_offset_r, mma_kv);
    }
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
      uint32_t v_frag[4];
      ckv_smem.ldmatrix_m8n8x4_trans(ckv_smem_offset_r, v_frag);
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(o_frag[mma_d], p_frag[0], v_frag);
      const uint32_t second = ckv_smem.template advance_offset_by_row<16, UPCAST_STRIDE_CKV>(ckv_smem_offset_r);
      ckv_smem.ldmatrix_m8n8x4_trans(second, v_frag);
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(o_frag[mma_d], p_frag[1], v_frag);
      ckv_smem_offset_r = ckv_smem.template advance_offset_by_column<2>(ckv_smem_offset_r, mma_d);
    }
  } else {
    // no need to store p_smem because all warpgroups are working on the same p
    alignas(16) typename KTraits::DTypeKV p_f16[NUM_MMA_KV][8];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
      vec_cast<typename KTraits::DTypeKV, float>::cast<8>(p_f16[mma_kv], s_frag[mma_kv]);
      mma::m16k16_rowsum_f16f16f32(d, p_f16[mma_kv]);
    }
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
        uint32_t v_frag[4];
        ckv_smem.ldmatrix_m8n8x4_trans(ckv_smem_offset_r, v_frag);
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeKV>(
            o_frag[mma_d], (uint32_t*)p_f16[mma_kv], v_frag);
        ckv_smem_offset_r = ckv_smem.template advance_offset_by_column<2>(ckv_smem_offset_r, mma_d);
      }
      ckv_smem_offset_r =
          ckv_smem.template advance_offset_by_row<16, UPCAST_STRIDE_CKV>(ckv_smem_offset_r) -
          NUM_MMA_D_CKV;
    }
  }
}

template <typename Q, typename KV, typename O, typename Id>
struct DirectPVTraits : JointQKTraits<Q, KV, O, Id> {};
template <typename Params>
struct DirectPVHostParams : Params {
 static constexpr bool stage=false,fully_staged=false,whole_rows=false,shared_fetch_ids=true,host_split=false;
 static constexpr uint32_t num_chunks=4;
};

// Two different KV tiles share each Q fragment. Each score accumulator keeps the
// native PE-then-CKV MMA order; this performs no duplicate QK work.
template <bool INIT, typename KTraits, uint32_t D, uint32_t Q_STRIDE,
          uint32_t K_STRIDE, SwizzleMode Q_SWIZZLE, SwizzleMode K_SWIZZLE>
__device__ __forceinline__ void direct_pv_qk_pair_fragments(
    smem_t<Q_SWIZZLE> q, smem_t<K_SWIZZLE> ka, smem_t<K_SWIZZLE> kb,
    float (*sa)[8], float (*sb)[8]) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane=threadIdx.x, group=threadIdx.z, warp=threadIdx.y;
  alignas(16) uint32_t qf[4],kf[4];
  uint32_t qo=q.template get_permuted_offset<Q_STRIDE>(
      warp*16+lane%16,lane/16);
  uint32_t ko=ka.template get_permuted_offset<K_STRIDE>(
      group*16+8*(lane/16)+lane%8,(lane%16)/8);
#pragma unroll 4
  for (uint32_t dim=0;dim<D;++dim) {
    q.ldmatrix_m8n8x4(qo,qf);
    ka.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sa[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0],qf,kf);
    kb.ldmatrix_m8n8x4(ko,kf);
    if (INIT && dim==0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ,MMAMode::kInit>(sb[0],qf,kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0],qf,kf);
    qo=q.template advance_offset_by_column<2>(qo,dim);
    ko=ka.template advance_offset_by_column<2>(ko,dim);
  }
}


// Each lane owns four packed words per 16-feature QPE MMA fragment. The query
// head/feature map is the same map produced by native ldmatrix.x4.
template <typename Params>
__device__ __forceinline__ void direct_pv_load_query(const Params& params, uint32_t row,
                                                   uint32_t (&qpe)[4][4]) {
  const uint32_t lane = threadIdx.x, warp = threadIdx.y;
  const auto* query = params.q_pe + row * params.q_pe_stride_n;
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t head = warp * 16 + lane / 4, col = dim * 16 + (lane % 4) * 2;
    qpe[dim][0] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col);
    qpe[dim][1] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col);
    qpe[dim][2] = *reinterpret_cast<const uint32_t*>(query + head * params.q_pe_stride_h + col + 8);
    qpe[dim][3] = *reinterpret_cast<const uint32_t*>(query + (head + 8) * params.q_pe_stride_h + col + 8);
  }
}

template <bool PAIR, typename KTraits>
__device__ __forceinline__ void direct_pv_compute_pe(
    typename KTraits::SharedStorage& storage, uint32_t a, uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8], float (*sb)[8]) {
  const uint32_t lane = threadIdx.x, group = threadIdx.z;
  smem_t<KTraits::SWIZZLE_MODE_KPE> ka(storage.kpe_p_smem[a]), kb(storage.kpe_p_smem[b]);
  alignas(16) uint32_t kf[4];
#pragma unroll
  for (uint32_t dim = 0; dim < 4; ++dim) {
    const uint32_t offset = ka.template get_permuted_offset<KTraits::UPCAST_STRIDE_KPE>(
        group * 16 + 8 * (lane / 16) + lane % 8, 2 * dim + (lane % 16) / 8);
    ka.ldmatrix_m8n8x4(offset, kf);
    if (dim == 0)
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sa[0], qpe[dim], kf);
    else
      mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sa[0], qpe[dim], kf);
    if constexpr (PAIR) {
      kb.ldmatrix_m8n8x4(offset, kf);
      if (dim == 0)
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ, MMAMode::kInit>(sb[0], qpe[dim], kf);
      else
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(sb[0], qpe[dim], kf);
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void direct_pv_compute_one(
    typename KTraits::SharedStorage& storage, uint32_t (&qpe)[4][4], float (*scores)[8]) {
  direct_pv_compute_pe<false, KTraits>(storage, 0, 0, qpe, scores, scores);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> q(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kv(storage.ckv_smem[0]);
  compute_qk_<false, KTraits, KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE, KTraits::UPCAST_STRIDE_CKV>(q, kv, scores);
}

template <typename KTraits>
__device__ __forceinline__ void direct_pv_compute_qk_pair(
    typename KTraits::SharedStorage& storage,uint32_t a,uint32_t b,
    uint32_t (&qpe)[4][4], float (*sa)[8],float (*sb)[8]) {
  direct_pv_compute_pe<true, KTraits>(storage, a, b, qpe, sa, sb);
  smem_t<KTraits::SWIZZLE_MODE_Q_NOPE> qn(storage.q_smem_nope);
  smem_t<KTraits::SWIZZLE_MODE_CKV> kna(storage.ckv_smem[a]),knb(storage.ckv_smem[b]);
  direct_pv_qk_pair_fragments<false,KTraits,KTraits::NUM_MMA_D_CKV,
      KTraits::UPCAST_STRIDE_Q_NOPE,KTraits::UPCAST_STRIDE_CKV>(qn,kna,knb,sa,sb);
}


// Two native32-row score tiles share one maximum, denominator/output rescale, then each
// runs native PV in descending tile order. This changes FP32 reduction grouping, not the
// attention equation. It is distinct from the earlier paired-QK-only schedule.
template <typename KTraits>
__device__ __forceinline__ void direct_pv_update_joint_host_mdo(
    typename KTraits::SharedStorage* storage, typename KTraits::AttentionVariant variant,
    float (*s0)[8], float (*s1)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::QK_SHARD && KTraits::CTA_TILE_KV == 32);
  const uint32_t lane = threadIdx.x, wg = threadIdx.z, warp = threadIdx.y;
  const float scale = variant.sm_scale_log2;
  float previous[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    previous[j] = m[j];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const float* s = t == 0 ? s0[0] : s1[0];
      m[j] = max(m[j], max(max(s[j*2], s[j*2+1]), max(s[j*2+4], s[j*2+5])));
    }
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 2));
    m[j] = max(m[j], math::shfl_xor_sync(m[j], 1));
    if (lane % 4 == 0) storage->m_wg[wg][warp*16+j*8+lane/4] = m[j];
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    m[j] = max(storage->m_wg[0][warp*16+j*8+lane/4], storage->m_wg[1][warp*16+j*8+lane/4]);
    const float factor = math::ptx_exp2(previous[j]*scale - m[j]*scale);
    d[j] *= factor;
#pragma unroll
    for (uint32_t feature = 0; feature < KTraits::NUM_MMA_D_CKV/2; ++feature) {
      o[feature][j*2] *= factor;
      o[feature][j*2+1] *= factor;
      o[feature][j*2+4] *= factor;
      o[feature][j*2+5] *= factor;
    }
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      float* s = t == 0 ? s0[0] : s1[0];
      s[j*2] = math::ptx_exp2(s[j*2]*scale - m[j]*scale);
      s[j*2+1] = math::ptx_exp2(s[j*2+1]*scale - m[j]*scale);
      s[j*2+4] = math::ptx_exp2(s[j*2+4]*scale - m[j]*scale);
      s[j*2+5] = math::ptx_exp2(s[j*2+5]*scale - m[j]*scale);
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void direct_pv_attend_joint_host_tiles(
    const Params& params, typename KTraits::SharedStorage& storage,
    typename KTraits::AttentionVariant& variant, const uint32_t* scratch, uint32_t index_base,
    uint32_t kv_len, uint32_t row, int host_tiles, float (*scores)[8], float (*o)[8], float* m, float* d) {
  static_assert(KTraits::NUM_STAGES == 2 && KTraits::CTA_TILE_KV == 32 && !Params::fully_staged);
  host_tiles=0; // Direct reads have no staging-ready dependency.
  typename KTraits::IdType pages[kHostBatchTileRows<KTraits>];
  alignas(16) uint32_t qpe[4][4];
  direct_pv_load_query(params, row, qpe);
  int hi = ceil_div(kv_len, 32u) - 1;
  const int mask_tile = kv_len / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0 && tile < host_tiles)
      wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, tile*32);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = hi - i;
    if (tile >= 0) {
      read_host_batch_pages<KTraits>(params, index_base, kv_len, tile*32, pages);
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, tile*32, tile%2, index_base);
      cp_async::commit_group();
    }
  }
#pragma unroll 1
  for (; hi >= 1; hi -= 2) {
    const int lo = hi - 1, next_hi = hi - 2, next_lo = hi - 3;
    if (next_hi >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_hi*32, pages);
    // The frozen pair helper reuses Q fragments for the two current tiles. It requires
    // both stages ready, trading the control's first-QK/load overlap for fewer Q loads.
    cp_async::wait_group<0>();
    __syncthreads();
    writeback_host_batch_tile<KTraits>(params,storage,index_base,kv_len,hi*32,hi%2);
    writeback_host_batch_tile<KTraits>(params,storage,index_base,kv_len,lo*32,lo%2);
    direct_pv_compute_qk_pair<KTraits>(storage, hi%2, lo%2, qpe, scores, scores+1);
    if (hi >= mask_tile)
      logits_mask_<KTraits>(0, hi*32, 1, kv_len, kv_len, params.num_heads, scores);
    direct_pv_update_joint_host_mdo<KTraits>(&storage, variant, scores, scores+1, o, m, d);
    direct_pv_pv<KTraits>(&storage, hi%2, scores, d, o);
    if (next_hi >= 0) {
      if (next_hi < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_hi*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_hi*32, next_hi%2, index_base);
      cp_async::commit_group();
    }
    // Refill the first released stage before PV of the second tile, preserving overlap.
    if (next_lo >= 0) read_host_batch_pages<KTraits>(params, index_base, kv_len, next_lo*32, pages);
    direct_pv_pv<KTraits>(&storage, lo%2, scores+1, d, o);
    if (next_lo >= 0) {
      if (next_lo < host_tiles)
        wait_host_batch_tile<KTraits>(params, scratch, index_base, kv_len, next_lo*32);
      __syncthreads();
      load_host_batch_kv<KTraits>(&storage, params, pages, kv_len, next_lo*32, next_lo%2, index_base);
      cp_async::commit_group();
    }
  }
  cp_async::wait_group<0>();
  __syncthreads();
  if (hi == 0) {
    writeback_host_batch_tile<KTraits>(params,storage,index_base,kv_len,0,0);
    direct_pv_compute_one<KTraits>(storage, qpe, scores);
    logits_mask_<KTraits>(0, 0, 1, kv_len, kv_len, params.num_heads, scores);
    update_mdo_states_<KTraits>(&storage, 0, variant, scores, o, m, d);
    direct_pv_pv<KTraits>(&storage, 0, scores, d, o);
  }
}

template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void direct_pv_run_joint_host_item(const Params& params,
                                                    typename KTraits::SharedStorage& storage,
                                                    uint8_t* smem, const uint32_t* scratch,
                                                    const uint32_t item, float (*s_frag)[8],
                                                    float (*o_frag)[8], float* m, float* d) {
  using IdType = typename KTraits::IdType;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  const uint32_t full_items = params.full_rows * params.num_head_tiles;
  const uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
  const uint32_t hbm_end = full_items + tail_tiles * params.num_chunks;
  uint32_t row, head_tile, partial = 0, kv_start, kv_len, host_tiles;
  if (Params::whole_rows || item < full_items) {
    row = item / params.num_head_tiles;
    head_tile = item % params.num_head_tiles;
    kv_start = 0;
    kv_len = host_batch_row_len(params, row);
    host_tiles = ceil_div(params.state[kHostBatchHostCounts + row], CTA_TILE_KV);
  } else if (item < hbm_end) {
    const uint32_t tile = (item - full_items) / params.num_chunks;
    const uint32_t chunk = (item - full_items) % params.num_chunks;
    row = params.full_rows + tile / params.num_head_tiles;
    head_tile = tile % params.num_head_tiles;
    partial = item - full_items;
    const uint32_t length = host_batch_row_len(params, row);
    const uint32_t host = host_batch_writes_back(params) ? 0 : host_batch_split_host(params, row);
    const uint32_t chunk_len = round_up(ceil_div(length - host, params.num_chunks), CTA_TILE_KV);
    if (chunk * chunk_len >= length - host) return;
    kv_start = host + chunk * chunk_len;
    kv_len = min(chunk_len, length - kv_start);
    // Without Host items the leading chunks carry the row's Host entries and wait on them.
    const uint32_t row_host = params.state[kHostBatchHostCounts + row];
    host_tiles = kv_start < row_host ? ceil_div(min(row_host, kv_start + kv_len) - kv_start, CTA_TILE_KV)
                                     : 0;
  } else {
    const uint32_t k = item - hbm_end;
    row = host_batch_host_item_rows(params)[k];
    const uint2 chunks = host_batch_host_chunks<CTA_TILE_KV>(
        params.state[kHostBatchHostCounts + row], host_batch_max_host_items(params),
        params.host_item_entries);
    const uint32_t local = k - host_batch_host_items(params)[row];
    head_tile = local / chunks.x;
    partial = tail_tiles * params.num_chunks + k;
    kv_start = local % chunks.x * chunks.y;
    kv_len = min(chunks.y, params.state[kHostBatchHostCounts + row] - kv_start);
    host_tiles = ceil_div(kv_len, CTA_TILE_KV);
  }

  typename KTraits::AttentionVariant variant(params, row, smem);
  init_states_<KTraits>(o_frag, m, d);
  __syncthreads();
  // A row of only padding (kv_len 0, e.g. a CUDA Graph filler row) writes a zero output from the
  // initial state (lse at its -5e4 start); it must not issue load_q, whose copies join the first
  // KV group.
  if (kv_len > 0) {
    load_q<KTraits>(&storage, params.q_nope + row * params.q_nope_stride_n,
                    params.q_pe + row * params.q_pe_stride_n, params.q_nope_stride_n,
                    params.q_nope_stride_h, params.q_pe_stride_n, params.q_pe_stride_h, 1,
                    head_tile * CTA_TILE_Q, params.num_heads);
    // load_q's copies join the first KV group, as in the native kernel.
    direct_pv_attend_joint_host_tiles<KTraits>(params, storage, variant, scratch,
                                     params.kv_indptr[row] + kv_start, kv_len, row, host_tiles, s_frag,
                                     o_frag, m, d);
  }
  __syncthreads();
  normalize_d_<KTraits>(&storage, 0, o_frag, m, d);
  finalize_m_<KTraits>(variant, m);

  // Each warp reads back output rows other lanes stored to shared memory.
  if (Params::whole_rows || item < full_items) {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, params.final_o + row * params.o_stride_n,
                     params.final_lse ? params.final_lse + row * params.num_heads : nullptr,
                     nullptr, nullptr, o_frag, m, d, params.o_stride_n, params.o_stride_h, 1,
                     head_tile * CTA_TILE_Q, params.num_heads, params.return_lse_base_on_e);
  } else {
    write_o<KTraits, /*SYNC_WARP=*/true>(&storage, nullptr, nullptr,
                     params.partial_o + static_cast<int64_t>(partial) * CTA_TILE_Q *
                                            KTraits::HEAD_DIM_CKV,
                     params.partial_lse + partial * CTA_TILE_Q, o_frag, m, d, params.o_stride_n,
                     params.o_stride_h, 1, head_tile * CTA_TILE_Q, params.num_heads,
                     params.return_lse_base_on_e);
  }
  if constexpr (ROW_MERGE) {
    if (item >= full_items) {
      // Publish every thread's partial writes before advancing this row's completed item count.
      __threadfence();
      __syncthreads();
      const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
      if (tid == 0) atomicAdd(host_batch_row_completed(params) + row, 1u);
    }
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__device__ __forceinline__ void direct_pv_run_joint_host_items(const Params& params,
                                                     typename KTraits::SharedStorage& storage,
                                                     uint8_t* smem, uint32_t* scratch,
                                                     bool fetcher, uint32_t unique) {
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  // With no Host page the item list has no Host items, and host_batch_host_items was never
  // written this launch, so it must not be read.
  const int lru_items = host_batch_caching(params) && params.stage && unique ? params.num_pools : 0;
  const int items = lru_items +
                    (params.full_rows + (params.num_rows - params.full_rows) * params.num_chunks) *
                        params.num_head_tiles +
                    (unique ? host_batch_host_items(params)[params.num_rows] : 0);
  const int workers = gridDim.y - params.fetch_ctas;
  const int first = fetcher ? items - 1 - (blockIdx.y - workers) : blockIdx.y;
  const int step = fetcher ? -static_cast<int>(params.fetch_ctas) : workers;

  float s_frag[2][8];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][8];
  float m[2];
  float d[2];

  const uint32_t qtid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#pragma unroll 1
  for (;;) {
    if (qtid == 0) scratch[kHostBatchScratchFetchRows] = atomicAdd(params.state + kHostBatchGaps, 1u);
    __syncthreads();
    const int item = scratch[kHostBatchScratchFetchRows];
    if (item >= items) break;
    if (item < lru_items) {
      run_host_batch_lru<KTraits>(params, smem, item, scratch[kHostBatchScratchEpoch], unique);
      __syncthreads();
      continue;
    }
    if (unique > 0) {
      const int ai = item - lru_items;
      const uint32_t ready_row = ai < params.full_rows * params.num_head_tiles
          ? ai / params.num_head_tiles
          : params.full_rows + (ai - params.full_rows * params.num_head_tiles) /
                (params.num_chunks * params.num_head_tiles);
      const uint32_t ready_pool = params.row_pool[ready_row];
      if (qtid == 0) {
        while (host_batch_ld_acquire(params.pool_flags + ready_pool) != scratch[kHostBatchScratchEpoch] + 1) __nanosleep(64);
      }
      __syncthreads();
    }
    direct_pv_run_joint_host_item<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, item - lru_items, s_frag, o_frag,
                                 m, d);
  }
}
template <typename KTraits, typename Params, bool ROW_MERGE>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLADirectPVKernel(
    const __grid_constant__ Params params) {
  // cp.async moves full 128-byte lines only when the shared destination is aligned like the
  // global source. The static scratch below would otherwise leave the dynamic buffer 16-byte
  // aligned, which split every request in two: twice the sysmem sectors on the fetch (~22 vs
  // ~26 GB/s) and slower HBM tile loads.
  // A distinct name: extern shared arrays are one symbol per translation unit, and the native MLA
  // kernels compiled alongside declare `smem` with 16-byte alignment, which would win.
  extern __shared__ __align__(128) uint8_t host_batch_smem[];
  uint8_t* smem = host_batch_smem;
  auto& storage = reinterpret_cast<typename KTraits::SharedStorage&>(*smem);
  __shared__ uint32_t scratch[3];
  const uint32_t tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  // The previous launch's last CTA advanced the epoch; ready flags from it no longer match.
  const uint32_t epoch = params.state[kHostBatchEpoch];

  // Not staging and no cache: nothing to prepare; remap is kv_indices (see the launcher) and
  // the host counts stay zero.
  const bool skip_prepare = !params.stage && !host_batch_caching(params);
  uint32_t unique = 0;
  // Grid-uniform: every CTA reads the flag after the same barrier.
  bool gaps = false;
  if (!skip_prepare) {
    if (params.stage) {
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
      if constexpr (ROW_MERGE) prepare_host_batch_small_rows<KTraits>(params, epoch + 1);
      else prepare_host_batch_rows<KTraits>(params, epoch + 1);
#else
      prepare_host_batch_rows<KTraits>(params, epoch + 1);
#endif
    } else {
      prepare_host_batch_rows_in_place<KTraits>(params, epoch + 1);
    }
    cg::this_grid().sync();
    gaps = params.stage && host_batch_ld_acquire(params.state + kHostBatchGaps) != 0;
#ifdef FLASHINFER_HOST_BATCH_SMALL_PREPARE
    if constexpr (ROW_MERGE) unique = resolve_host_batch_small_slots<KTraits>(params, smem);
    else unique = resolve_host_batch_slots<KTraits>(params, smem);
#else
    unique = resolve_host_batch_slots<KTraits>(params, smem);
#endif
    if (gaps) compact_host_batch_rows<KTraits>(params);
    // In place, victims are chosen now, so they are known when the attention loads the pages.
    if (host_batch_writes_back(params) && unique > 0) {
#pragma unroll 1
      for (uint32_t pool = blockIdx.y; pool < params.num_pools; pool += gridDim.y) {
        run_host_batch_lru<KTraits>(params, smem, pool, epoch, unique,
                                    reinterpret_cast<const uint32_t*>(smem));
        __syncthreads();
      }
    }
    if (blockIdx.y == 0 && tid == 0) params.state[kHostBatchUnique] = unique;
  }
  // unique is the same on every CTA (each runs the same scan), so the branch is grid-uniform and
  // the cooperative barriers below stay matched.
  // Which end of the item list this CTA walks from. This is a partition of the grid and must not
  // depend on `unique`: if the back CTAs also walked from the front they would retrace the same
  // items and contend on the claims (0% Host, 512 rows: 1514 -> 1784 us).
  const bool from_back = blockIdx.y >= gridDim.y - params.fetch_ctas;
  // Per-pool readiness replaces the second grid barrier.
  const uint32_t fetch_rows = host_batch_fetch_rows<ROW_MERGE>(params, unique);
  if (tid == 0) {
    scratch[kHostBatchScratchEpoch] = epoch;
    scratch[kHostBatchScratchFetchRows] = fetch_rows;
  }
  __syncthreads();
  // Fetch CTAs take attention items once their copies are issued, so low Host shares and the end
  // of the PCIe stream keep every SM busy; with no Host page there is nothing to fetch.
  if (unique > 0 && from_back && !host_batch_writes_back(params)) fetch_stream_source_pages<KTraits>(params, smem, epoch, unique, fetch_rows);
  direct_pv_run_joint_host_items<KTraits, Params, ROW_MERGE>(params, storage, smem, scratch, from_back, unique);
  // Uniform over the grid, so every CTA takes the same branch.
  if (!Params::whole_rows && params.full_rows < params.num_rows) {
    // A small staged merge waits only for the row it reads, overlapping the remaining rows and
    // cache writeback. Every other path retains the full-grid merge barrier.
    if constexpr (!ROW_MERGE) cg::this_grid().sync();
    // 32 features per thread fill the grid only with enough (row tile, head) units; a small batch
    // merged on 32 of 108 SMs at that width and took ~15 us for 8 rows, so it uses 8.
    const uint32_t units = (params.num_rows - params.full_rows) * params.num_head_tiles *
                           KTraits::CTA_TILE_Q;
    if (params.num_rows == 1) {
      merge_host_batch_single_query<KTraits, Params, ROW_MERGE>(params, smem);
    } else if (units >= gridDim.y * (KTraits::NUM_THREADS / (KTraits::HEAD_DIM_CKV / 32))) {
      merge_host_batch_chunks<KTraits, 32, Params, ROW_MERGE>(params);
    } else {
      merge_host_batch_chunks<KTraits, 8, Params, ROW_MERGE>(params);
    }
  }

  // The last CTA to leave resets the shared counters for the next launch: the exit count, the
  // per-row placement cursors (Host counts included), and then the epoch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    scratch[kHostBatchScratchClaimed] =
        atomicAdd(params.state + kHostBatchExit, 1u) == gridDim.y - 1;
  }
  __syncthreads();
  if (scratch[kHostBatchScratchClaimed]) {
    if (!skip_prepare) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS) {
        params.state[kHostBatchHostCounts + row] = 0;
        host_batch_local_cursors(params)[row] = 0;
        host_batch_row_claims(params)[row] = 0;
      }
      if (tid == 0) params.state[kHostBatchGaps] = 0;
    }
    if constexpr (ROW_MERGE) {
      for (uint32_t row = tid; row < params.num_rows; row += KTraits::NUM_THREADS)
        host_batch_row_completed(params)[row] = 0;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      params.state[kHostBatchExit] = 0;
      params.state[kHostBatchEpoch] = epoch + 1;
    }
  }
}


#endif  // !FLASHINFER_FAR_EMU

// Reuse the existing 32-row attention variants with enough shared memory for
// the H800's three 64-KV fetch buffers.
template <typename Base>
struct H800WideFetchTraits : Base {
  struct SharedStorage : Base::SharedStorage {
    uint8_t fetch_padding[221696 - sizeof(typename Base::SharedStorage)];
  };
};

// partial_capacity bounds the item states of the tail rows, in 64-head tiles.
template <uint32_t HEAD_DIM_CKV, uint32_t HEAD_DIM_KPE, typename Params>
cudaError_t BatchMLAHostBatchAttention(Params params, uint32_t max_kv_len,
                                       uint32_t partial_capacity, cudaStream_t stream,
                                       bool prepared = false) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  if constexpr (HEAD_DIM_CKV != 512 || HEAD_DIM_KPE != 64 || sizeof(DTypeKV) != 2 ||
                sizeof(DTypeQ) != 2) {
    return cudaErrorNotSupported;
  } else {
    int device, smem_limit_per_sm, num_sms;
    FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
    FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(
        &smem_limit_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    FLASHINFER_CUDA_CALL(
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
#ifndef FLASHINFER_FAR_EMU
    using DirectPVKernelTraits = DirectPVTraits<DTypeQ, DTypeKV, DTypeO, IdType>;
    using DirectPVKernelParams = DirectPVHostParams<Params>;
    constexpr size_t direct_pv_smem = sizeof(typename DirectPVKernelTraits::SharedStorage);
    static_assert(direct_pv_smem == 147968);
    const bool direct_pv = std::is_same<DTypeQ, nv_bfloat16>::value &&
        std::is_same<DTypeKV, nv_bfloat16>::value && std::is_same<DTypeO, nv_bfloat16>::value &&
        !params.stage && !params.host_split && params.num_head_tiles == 1 &&
        params.pool_capacity > 0 && params.num_rows >= 4u * num_sms && params.fetch_ctas >= 1 &&
        params.fetch_ctas < num_sms && smem_limit_per_sm >= direct_pv_smem + 4096 &&
        smem_limit_per_sm < 200000;
    if (direct_pv) {
      auto direct_pv_kernel = BatchMLADirectPVKernel<DirectPVKernelTraits, DirectPVKernelParams, false>;
      FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(direct_pv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, direct_pv_smem));
      int direct_pv_blocks = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&direct_pv_blocks, direct_pv_kernel, 256, direct_pv_smem));
      if (direct_pv_blocks >= 1) {
        const uint32_t direct_pv_grid = num_sms;
        if (params.pool_capacity > kHostBatchMaxPool || 2ull * params.pool_capacity * sizeof(uint32_t) > direct_pv_smem)
          return cudaErrorInvalidConfiguration;
        static_assert(sizeof(DirectPVKernelParams) == sizeof(Params));
        static_assert(alignof(DirectPVKernelParams) == alignof(Params));
        const uint32_t chunk_tail = params.num_rows % direct_pv_grid;
        params.full_rows = params.num_rows - chunk_tail;
        params.partial_capacity = partial_capacity;
        params.num_chunks = 4;
        const uint32_t length = max(max_kv_len, 1u);
        params.prepare_parts = min(ceil_div(direct_pv_grid, max(params.num_rows, 1u)), ceil_div(length, 256u));
        params.prepare_segment = round_up(ceil_div(length, params.prepare_parts), 256u);
        void* args[] = {(void*)&params};
        FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)direct_pv_kernel, dim3(1, direct_pv_grid), dim3(32, 4, 2), args, direct_pv_smem, stream));
        return cudaSuccess;
      }
    }
#endif  // !FLASHINFER_FAR_EMU
    const char* compute_env = std::getenv("H800_TUNE_COMPUTE");
    const char* compute = compute_env ? compute_env : "";
    if (params.cache_only && (std::strcmp(compute, "hopper") || params.num_rows < 64 ||
        params.host_split || params.num_heads != 64 || params.num_pools > num_sms ||
        max_kv_len > 2048 || !std::is_same_v<DTypeKV, __nv_bfloat16> ||
        !std::is_same_v<DTypeQ, __nv_bfloat16> || !std::is_same_v<DTypeO, __nv_bfloat16>))
      return cudaErrorNotSupported;
    using PVFeatureKernelTraits = H800WideFetchTraits<PVFeatureTraits<DTypeQ, DTypeKV, DTypeO, IdType>>;
    using PVFeatureKernelParams = PVFeatureHostParams<Params>;
    constexpr size_t pv_feature_smem = sizeof(typename PVFeatureKernelTraits::SharedStorage);
    static_assert(pv_feature_smem == 221696);
    const bool pv_feature = std::strcmp(compute, "pv") == 0 && params.stage && !params.host_split && params.num_head_tiles == 1 &&
        params.pool_capacity > 0 && params.fetch_ctas >= 1 &&
        params.fetch_ctas < num_sms && smem_limit_per_sm >= pv_feature_smem + 4096 &&
        static_cast<uint64_t>(params.staging_capacity) >=
            static_cast<uint64_t>(params.num_rows) * max_kv_len;
    if (pv_feature) {
      auto pv_feature_kernel = BatchMLAPVFeatureKernel<PVFeatureKernelTraits, PVFeatureKernelParams, false>;
      FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(pv_feature_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pv_feature_smem));
      int pv_feature_blocks = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pv_feature_blocks, pv_feature_kernel, 256, pv_feature_smem));
      if (pv_feature_blocks >= 1) {
        const uint32_t pv_feature_grid = num_sms;
        if (params.pool_capacity > kHostBatchMaxPool || 2ull * params.pool_capacity * sizeof(uint32_t) > pv_feature_smem)
          return cudaErrorInvalidConfiguration;
        static_assert(sizeof(PVFeatureKernelParams) == sizeof(Params));
        static_assert(alignof(PVFeatureKernelParams) == alignof(Params));
        params.full_rows = params.num_rows;
        params.partial_capacity = partial_capacity;
        params.num_chunks = 1;
        const uint32_t length = max(max_kv_len, 1u);
        params.prepare_parts = min(ceil_div(pv_feature_grid, max(params.num_rows, 1u)), ceil_div(length, 256u));
        params.prepare_segment = round_up(ceil_div(length, params.prepare_parts), 256u);
        void* args[] = {(void*)&params};
        FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)pv_feature_kernel, dim3(1, pv_feature_grid), dim3(32, 4, 2), args, pv_feature_smem, stream));
        return cudaSuccess;
      }
    }
    using StreamSourceKernelTraits = H800WideFetchTraits<StreamSourceTraits<DTypeQ, DTypeKV, DTypeO, IdType>>;
    using StreamSourceKernelParams = StreamSourceHostParams<Params>;
    constexpr size_t stream_source_smem = sizeof(typename StreamSourceKernelTraits::SharedStorage);
    static_assert(stream_source_smem == 221696);
    const bool stream_source = std::strcmp(compute, "stream") == 0 && params.stage && !params.host_split && params.num_head_tiles == 1 &&
        params.pool_capacity > 0 && params.fetch_ctas >= 1 &&
        params.fetch_ctas < num_sms && smem_limit_per_sm >= stream_source_smem + 4096 &&
        static_cast<uint64_t>(params.staging_capacity) >=
            static_cast<uint64_t>(params.num_rows) * max_kv_len;
    if (stream_source) {
      auto stream_source_kernel = BatchMLAStreamSourceKernel<StreamSourceKernelTraits, StreamSourceKernelParams, false>;
      FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(stream_source_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, stream_source_smem));
      int stream_source_blocks = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&stream_source_blocks, stream_source_kernel, 256, stream_source_smem));
      if (stream_source_blocks >= 1) {
        const uint32_t stream_source_grid = num_sms;
        if (params.pool_capacity > kHostBatchMaxPool || 2ull * params.pool_capacity * sizeof(uint32_t) > stream_source_smem)
          return cudaErrorInvalidConfiguration;
        static_assert(sizeof(StreamSourceKernelParams) == sizeof(Params));
        static_assert(alignof(StreamSourceKernelParams) == alignof(Params));
        params.full_rows = params.num_rows;
        params.partial_capacity = partial_capacity;
        params.num_chunks = 1;
        const uint32_t length = max(max_kv_len, 1u);
        params.prepare_parts = min(ceil_div(stream_source_grid, max(params.num_rows, 1u)), ceil_div(length, 256u));
        params.prepare_segment = round_up(ceil_div(length, params.prepare_parts), 256u);
        void* args[] = {(void*)&params};
        FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)stream_source_kernel, dim3(1, stream_source_grid), dim3(32, 4, 2), args, stream_source_smem, stream));
        return cudaSuccess;
      }
    }
    using CachedPEKernelTraits = H800WideFetchTraits<CachedPETraits<DTypeQ, DTypeKV, DTypeO, IdType>>;
    using CachedPEKernelParams = CachedPEHostParams<Params>;
    constexpr size_t cached_pe_smem = sizeof(typename CachedPEKernelTraits::SharedStorage);
    static_assert(cached_pe_smem == 221696);
    const bool cached_pe = std::strcmp(compute, "pe") == 0 && params.stage && !params.host_split && params.num_head_tiles == 1 &&
        params.pool_capacity > 0 && params.fetch_ctas >= 1 &&
        params.fetch_ctas < num_sms && smem_limit_per_sm >= cached_pe_smem + 4096 &&
        static_cast<uint64_t>(params.staging_capacity) >=
            static_cast<uint64_t>(params.num_rows) * max_kv_len;
    if (cached_pe) {
      auto cached_pe_kernel = BatchMLACachedPEKernel<CachedPEKernelTraits, CachedPEKernelParams, false>;
      FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(cached_pe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, cached_pe_smem));
      int cached_pe_blocks = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cached_pe_blocks, cached_pe_kernel, 256, cached_pe_smem));
      if (cached_pe_blocks >= 1) {
        const uint32_t cached_pe_grid = num_sms;
        if (params.pool_capacity > kHostBatchMaxPool || 2ull * params.pool_capacity * sizeof(uint32_t) > cached_pe_smem)
          return cudaErrorInvalidConfiguration;
        static_assert(sizeof(CachedPEKernelParams) == sizeof(Params));
        static_assert(alignof(CachedPEKernelParams) == alignof(Params));
        params.full_rows = params.num_rows;
        params.partial_capacity = partial_capacity;
        params.num_chunks = 1;
        const uint32_t length = max(max_kv_len, 1u);
        params.prepare_parts = min(ceil_div(cached_pe_grid, max(params.num_rows, 1u)), ceil_div(length, 256u));
        params.prepare_segment = round_up(ceil_div(length, params.prepare_parts), 256u);
        void* args[] = {(void*)&params};
        FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)cached_pe_kernel, dim3(1, cached_pe_grid), dim3(32, 4, 2), args, cached_pe_smem, stream));
        return cudaSuccess;
      }
    }
    using KV64Traits = H800WideFetchTraits<JointQKTraits<DTypeQ, DTypeKV, DTypeO, IdType>>;
    using KV64Params = JointQKHostParams<Params>;
    constexpr size_t kv64_smem = sizeof(typename KV64Traits::SharedStorage);
    static_assert(kv64_smem == 221696);
    const bool kv64 = std::strcmp(compute, "joint") == 0 && params.stage && !params.host_split && params.num_head_tiles == 1 &&
        params.pool_capacity > 0 && params.fetch_ctas >= 1 &&
        params.fetch_ctas < num_sms && smem_limit_per_sm >= kv64_smem + 4096 &&
        static_cast<uint64_t>(params.staging_capacity) >=
            static_cast<uint64_t>(params.num_rows) * max_kv_len;
    if (kv64) {
      auto kv64_kernel = BatchMLAJointQKKernel<KV64Traits, KV64Params, false>;
      FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(kv64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kv64_smem));
      int kv64_blocks = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&kv64_blocks, kv64_kernel, 256, kv64_smem));
      if (kv64_blocks >= 1) {
        const uint32_t kv64_grid = num_sms;
        if (params.pool_capacity > kHostBatchMaxPool || 2ull * params.pool_capacity * sizeof(uint32_t) > kv64_smem)
          return cudaErrorInvalidConfiguration;
        static_assert(sizeof(KV64Params) == sizeof(Params));
        static_assert(alignof(KV64Params) == alignof(Params));
        params.full_rows = params.num_rows;
        params.partial_capacity = partial_capacity;
        params.num_chunks = 1;
        const uint32_t length = max(max_kv_len, 1u);
        params.prepare_parts = min(ceil_div(kv64_grid, max(params.num_rows, 1u)), ceil_div(length, 256u));
        params.prepare_segment = round_up(ceil_div(length, params.prepare_parts), 256u);
        void* args[] = {(void*)&params};
        FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)kv64_kernel, dim3(1, kv64_grid), dim3(32, 4, 2), args, kv64_smem, stream));
        return cudaSuccess;
      }
    }
    DISPATCH_SMEM_CONFIG(smem_limit_per_sm, NUM_STAGES, CTA_TILE_KV, QK_SHARD, {
      using KTraits = KernelTraits<false, NUM_STAGES, QK_SHARD, HEAD_DIM_CKV, HEAD_DIM_KPE,
                                   /*CTA_TILE_Q_=*/64, CTA_TILE_KV, DTypeQ, DTypeKV, DTypeO, IdType>;
      // Keep the original path free of the row-completion protocol, including its register and
      // instruction-scheduling effects. Each launch still runs one cooperative kernel.
      const bool row_merge = params.stage && params.pool_capacity > 0 &&
                             params.num_rows * params.num_head_tiles <= 32;
      using WholeParams = WholeRowHostBatchParams<Params>;
      // Whole rows avoid partial states and a full-grid merge once enough independent rows
      // fill several waves. host_split=false opts into this schedule; small launches and
      // staging overflow retain the original path.
      const char* whole_env = std::getenv("H800_TUNE_WHOLE_ROWS");
      const bool hopper_opt = std::strcmp(compute, "hopper") == 0 &&
                              CTA_TILE_KV == 64 && params.stage && !params.host_split &&
                              params.num_head_tiles == 1 && params.pool_capacity > 0 &&
                              static_cast<uint64_t>(params.staging_capacity) >=
                                  static_cast<uint64_t>(params.num_rows) * max_kv_len;
      const char* cap_lru_env = std::getenv("H800_CAP_LRU_CTAS");
      const bool allow_8192 = std::getenv("H800_OPT_ALLOW_8192") && std::getenv("H800_OPT_ALLOW_8192")[0] == '1';
      const bool pipe_cap_ok = (params.pool_capacity == 16384) || (allow_8192 && (params.pool_capacity == 8192 || params.pool_capacity == 4096));
      if (hopper_opt && pipe_cap_ok && cap_lru_env) {
        const auto requested = std::max(0, std::atoi(cap_lru_env));
        params.cap_lru_ctas = std::min(
            static_cast<uint32_t>(requested),
            std::min(params.num_pools, static_cast<uint32_t>(num_sms) - params.fetch_ctas));
      }
      const char* cap_prep_env = std::getenv("H800_CAP_ROW_PREP");
      params.cap_row_prep = hopper_opt && pipe_cap_ok && max_kv_len <= 2048 &&
                            cap_prep_env && cap_prep_env[0] == '1';
      const bool force_whole = hopper_opt || (whole_env && whole_env[0] == '1');
      const bool whole_rows = params.stage && !params.host_split && params.num_head_tiles == 1 &&
          (force_whole || params.num_rows >= 4u * num_sms ||
           (CTA_TILE_KV == 32 && params.num_rows >= 2u * num_sms &&
            host_batch_balanced_whole_rows(params.num_rows, max_kv_len, num_sms,
                                          params.fetch_ctas, partial_capacity))) &&
          static_cast<uint64_t>(params.staging_capacity) >=
              static_cast<uint64_t>(params.num_rows) * max_kv_len;
      auto kernel = row_merge ? BatchMLAHostBatchKernel<KTraits, Params, true>
                              : BatchMLAHostBatchKernel<KTraits, Params, false>;
      if (whole_rows) {
        static_assert(sizeof(WholeParams) == sizeof(Params));
        static_assert(alignof(WholeParams) == alignof(Params));
        kernel = reinterpret_cast<decltype(kernel)>(BatchMLAHostBatchKernel<KTraits, WholeParams, false>);
        if constexpr (CTA_TILE_KV == 32) {
          if (params.pool_capacity > 0) {
            using SharedParams = CachedSharedIdsHostBatchParams<Params>;
            static_assert(sizeof(SharedParams)==sizeof(Params));
            static_assert(alignof(SharedParams)==alignof(Params));
            kernel = reinterpret_cast<decltype(kernel)>(BatchMLAHostBatchKernel<KTraits, SharedParams, false>);
          }
        }
      }
      using HopperTraits = hopper::HopperKernelTraits<false, 2, 512, 64, 64, 64,
                                                        DTypeQ, DTypeKV, DTypeO, IdType>;
      if constexpr (CTA_TILE_KV == 64) {
        if (hopper_opt) {
          using HopperParams = HopperHostBatchParams<Params>;
          static_assert(sizeof(HopperParams) == sizeof(Params));
          kernel = reinterpret_cast<decltype(kernel)>(
              BatchMLAHostBatchKernel<KTraits, HopperParams, false>);
        }
      }
      if constexpr (CTA_TILE_KV == 64 && std::is_same_v<DTypeKV, __nv_bfloat16> &&
                    std::is_same_v<DTypeQ, __nv_bfloat16> && std::is_same_v<DTypeO, __nv_bfloat16>) {
        if (hopper_opt && pipe_cap_ok && params.num_heads == 64 &&
            params.fetch_ctas > 0 && params.fetch_ctas < num_sms && max_kv_len <= 2048) {
          using PipeKTraits = FlashPipeTraits<KTraits>;
          using Pipe = ::sm90::prefill::sparse_fwd::KernelTemplate<576, true>;
          constexpr size_t pipe_base_smem = sizeof(typename Pipe::SharedMemoryPlan);
          size_t pipe_smem = pipe_base_smem;
          uint32_t opt_mask = 0;
          if (const char* e = std::getenv("H800_OPT_MASK")) opt_mask = static_cast<uint32_t>(std::atoi(e));
          if (const char* limit_env = std::getenv("H800_OPT_ADAPTIVE_FETCH_MB")) {
            const int limit_mb = std::atoi(limit_env);
            if (limit_mb > 0 && opt_mask == 191u && params.cap_lru_ctas &&
                params.cap_row_prep && params.fetch_ctas == 16 && params.num_rows >= 512u) {
              constexpr uint32_t row_bytes = 576 * sizeof(DTypeKV);
              params.cap_adaptive_fetch_limit = static_cast<uint32_t>(
                  std::min(uint64_t(params.staging_capacity), uint64_t(limit_mb) * 1000000 / row_bytes));
              opt_mask |= 1024u;
            }
          }
          if (const char* mode = std::getenv("H800_WARP_HOST_MODE")) {
            const int requested = std::atoi(mode);
            if (requested >= 1 && requested <= 4 && opt_mask == 191u &&
                params.cap_row_prep && params.cap_lru_ctas &&
                params.num_rows >= 64u && params.stage) {
              params.cap_warp_host = requested;
              opt_mask |= 2048u;
              if (const char* order = std::getenv("H800_WARP_EARLY_PACKETS")) {
                params.cap_warp_early_packets = order[0] == '1';
              }
              if (const char* pend = std::getenv("H800_WARP_PEND")) {
                params.cap_warp_pend = static_cast<uint32_t>(std::max(1, std::atoi(pend)));
              }
              if (const char* rejoin = std::getenv("H800_WARP_REJOIN")) {
                params.cap_warp_rejoin = rejoin[0] != '0';
              }
              if (const char* mv = std::getenv("H800_WARP_MOVERS")) {
                params.cap_warp_movers = static_cast<uint32_t>(std::max(0, std::atoi(mv)));
              }
              if (const char* rh = std::getenv("H800_OPT_REV_HOST")) {
                params.cap_opt_rev_host = rh[0] != '0';
              }
              if (const char* pp = std::getenv("H800_OPT_PROFILE_PHASES")) {
                params.cap_opt_profile_phases = pp[0] != '0';
              }
              if (const char* bp = std::getenv("H800_BOPT_PROF")) {
                if (bp[0] != '0') params.cap_opt_profile_phases = true;
              }
              if (const char* pd = std::getenv("H800_WARP_PCIE_DEFER_ATTN")) {
                params.cap_warp_pcie_defer_attn = pd[0] != '0';
              }
              if (const char* dc = std::getenv("H800_OPT_DIRECT_CACHE")) {
                params.cap_opt_direct_cache = dc[0] != '0';
              }
              if (const char* psl = std::getenv("H800_OPT_PRE_SYNC_LRU")) {
                params.cap_opt_pre_sync_lru = (psl[0] != '0') && (params.num_pools <= static_cast<uint32_t>(num_sms));
              }
              if (const char* pc = std::getenv("H800_OPT_POOLED_CACHE")) {
                params.cap_opt_pooled_cache = (pc[0] != '0') && (params.num_pools > 0);
                if (params.cap_opt_pooled_cache) {
                  params.cap_opt_pre_sync_lru = false;
                }
              }
              if (const char* pp_env = std::getenv("H800_OPT_PREP_PIPE")) {
                params.cap_opt_prep_pipe = pp_env[0] != '0';
              }
              if (const char* kvp = std::getenv("H800_OPT_KV_POLICY")) {
                params.cap_opt_kv_policy = static_cast<uint32_t>(std::max(0, std::atoi(kvp)));
              }
              if (const char* lru = std::getenv("H800_CAP_LRU_CTAS")) {
                params.cap_lru_ctas = std::min(
                    std::min(params.num_pools, static_cast<uint32_t>(num_sms)),
                    static_cast<uint32_t>(std::max(1, std::atoi(lru))));
              }
              if (requested == 4) {
                pipe_smem = ((pipe_base_smem + 127) & ~size_t(127)) + 384 + 6 * 576 * sizeof(DTypeKV);
              } else if (requested >= 2) {
                pipe_smem = ((pipe_base_smem + 127) & ~size_t(127)) +
                            576 * sizeof(DTypeKV) + sizeof(uint64_t);
              } else {
                pipe_smem = ((pipe_base_smem + 127) & ~size_t(127)) + 320;
              }
            }
          }
          if (params.cache_only && (opt_mask != 2239u || !params.cap_opt_pooled_cache ||
              !params.cap_opt_direct_cache || (params.cap_warp_host != 1 && params.cap_warp_host != 4) ||
              params.cap_opt_pre_sync_lru || !params.cap_prefix_rows && !params.cap_row_prep))
            return cudaErrorNotSupported;
          if (const char* bit = std::getenv("H800_POOL_ORDER_BITS"))
            params.order_bits = std::clamp(std::atoi(bit), 0, 27);
          if (const char* fl = std::getenv("H800_OPT_FAST_LRU"))
            params.cap_opt_fast_lru = (std::atoi(fl) != 0);
          if (const char* rp = std::getenv("H800_OPT_REQ_PREP"))
            params.cap_opt_req_prep = (std::atoi(rp) != 0);
          if (const char* pp = std::getenv("H800_OPT_PERSIST_PREP"))
            params.cap_opt_persist_prep = (std::atoi(pp) != 0);
          if (const char* ww = std::getenv("H800_WARP_WAVE_W"))
            params.cap_warp_wave_w = static_cast<uint32_t>(std::max(0, std::atoi(ww)));
          if (const char* w0 = std::getenv("H800_OPT_WAVE0_W")) {
            const uint32_t req_w = static_cast<uint32_t>(std::max(0, std::atoi(w0)));
            const uint32_t mv = params.cap_warp_movers ? std::min(params.cap_warp_movers, static_cast<uint32_t>(num_sms)) : static_cast<uint32_t>(num_sms);
            const uint32_t max_w = (static_cast<uint32_t>(num_sms) > mv) ? (static_cast<uint32_t>(num_sms) - mv) : 0u;
            if (params.cache_only && params.cap_warp_host == 4 && req_w > 0u && req_w <= max_w && req_w < params.num_rows) {
              params.cap_opt_wave0_w = req_w;
            }
          }
          if (const char* wp = std::getenv("H800_WARP_WAVE_P"))
            params.cap_warp_wave_p = static_cast<uint32_t>(std::max(1, std::atoi(wp)));
          if (const char* ea = std::getenv("H800_OPT_EARLY_AVAIL"))
            params.cap_opt_early_avail = (std::atoi(ea) != 0);
          if (const char* am = std::getenv("H800_OPT_ASYNC_META"))
            params.cap_opt_async_meta = (std::atoi(am) != 0);
          if (const char* bam = std::getenv("H800_BOPT_ASYNC_META"))
            params.cap_opt_async_meta = (std::atoi(bam) != 0);
          if (const char* pm = std::getenv("H800_BOPT_PAR_META"))
            params.cap_opt_async_meta = (std::atoi(pm) != 0);
          if (const char* zr = std::getenv("H800_BOPT_ZR"))
            params.cap_opt_zr = (std::atoi(zr) != 0);
          if (const char* stg = std::getenv("H800_BOPT_STAGGER")) {
            if (std::atoi(stg) != 0) params.cap_opt_wave0_w |= 64u;
          }
          if (const char* dmv = std::getenv("H800_BOPT_DYN_MV")) {
            const uint32_t rpm = static_cast<uint32_t>(std::max(0, std::min(65535, std::atoi(dmv))));
            params.cap_opt_wave0_w = (params.cap_opt_wave0_w & 0xffu) | (rpm << 8u);
          }
          if (const char* em = std::getenv("H800_EXACT_META"))
            params.cap_opt_exact_meta = (std::atoi(em) != 0);
          if (const char* acm = std::getenv("H800_ALL_CTA_META"))
            params.cap_opt_all_cta_meta = (std::atoi(acm) != 0);
          {
            const uint32_t rem = params.num_rows % static_cast<uint32_t>(num_sms);
            uint32_t def_meta = rem ? min(32u, static_cast<uint32_t>(num_sms) - rem) : 16u;
            def_meta = min(def_meta, static_cast<uint32_t>(num_sms) / 4u);
            params.cap_meta_ctas = max(1u, def_meta);
            if (const char* mc = std::getenv("H800_META_CTAS"))
              params.cap_meta_ctas = std::clamp(static_cast<uint32_t>(std::atoi(mc)), 1u, static_cast<uint32_t>(num_sms) - 1u);
            params.cap_meta_tail_rows = 0u;
            if (const char* mt = std::getenv("H800_META_TAIL_ROWS"))
              params.cap_meta_tail_rows = static_cast<uint32_t>(std::max(0, std::atoi(mt)));
          }
          void* pipe = nullptr;
          switch (opt_mask) {
            case 63u:  pipe = (void*)BatchMLAHostBatchKernel<PipeKTraits, FlashPipeParams<Params, 63u>, false>; break;
            case 191u: pipe = (void*)BatchMLAHostBatchKernel<PipeKTraits, FlashPipeParams<Params, 191u>, false>; break;
            case 1215u: pipe = (void*)BatchMLAHostBatchKernel<PipeKTraits, FlashPipeParams<Params, 1215u>, false>; break;
            case 2239u: {
              const bool use_pp = params.cache_only && params.cap_opt_persist_prep && params.stage &&
                                  params.pool_capacity > 0 &&
                                  (params.num_rows >= static_cast<uint32_t>(num_sms) ||
                                   (prepared && (params.num_rows == 64u || params.num_rows == 128u))) &&
                                  params.num_pools <= static_cast<uint32_t>(num_sms) &&
                                  params.cap_lru_ctas > 0 && params.cap_warp_host == 4 &&
                                  (params.num_pools + 32u <= 256u);
              if (prepared && !use_pp) return cudaErrorNotSupported;
              if (use_pp) {
                const uint32_t max_mv = static_cast<uint32_t>(num_sms) - params.cap_meta_ctas;
                if (params.cap_warp_movers == 0u || params.cap_warp_movers > max_mv)
                  params.cap_warp_movers = max_mv;
              }
              int pre_prep_mode = 0;
              if (const char* ppm = std::getenv("H800_PRE_PREP_MODE"))
                pre_prep_mode = std::clamp(std::atoi(ppm), 0, 2);
              pipe = use_pp
                  ? (prepared || pre_prep_mode == 2
                      ? (void*)BatchMLAPersistKernel<PipeKTraits, PersistCacheOnlyParams<Params, 2>>
                      : (void*)BatchMLAPersistKernel<PipeKTraits, PersistCacheOnlyParams<Params, 0>>)
                  : (params.cache_only && params.cap_warp_host == 4
                      ? (void*)BatchMLAHostBatchKernel<PipeKTraits, CacheOnlyWarpParams<Params>, false>
                      : (void*)BatchMLAHostBatchKernel<PipeKTraits, FlashPipeParams<Params, 2239u>, false>);
              break;
            }
            default:   pipe = (void*)BatchMLAHostBatchKernel<PipeKTraits, FlashPipeParams<Params, 0u>, false>; break;
          }
          FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(pipe, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   pipe_smem));
          const char* prefix_env = std::getenv("H800_CAP_PREFIX_ROWS");
          if (params.num_rows >= 512 && prefix_env)
            params.cap_prefix_rows = min(params.num_rows, uint32_t(std::max(0, std::atoi(prefix_env))));
          params.prepare_parts = 1;
          params.prepare_segment = round_up(max(1u, max_kv_len), PipeKTraits::NUM_THREADS);
          params.full_rows = params.num_rows;
          params.num_chunks = 1;
          params.partial_capacity = partial_capacity;
          if (const char* l2_env = std::getenv("H800_OPT_L2_PERSIST_MB")) {
            const int l2_mb = std::atoi(l2_env);
            if (l2_mb > 0 && params.resident != nullptr && params.slot_page != nullptr && params.slot_page > params.resident) {
              const int target = std::getenv("H800_OPT_L2_TARGET") ? std::atoi(std::getenv("H800_OPT_L2_TARGET")) : 0;
              const size_t max_persist = 32768000u;
              const size_t req_bytes = std::min(max_persist, static_cast<size_t>(l2_mb) * 1024u * 1024u);
              const size_t resident_bytes = static_cast<size_t>(
                  reinterpret_cast<const char*>(params.slot_page) -
                  reinterpret_cast<const char*>(params.resident));
              cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
              if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                  cap_status == cudaStreamCaptureStatusNone) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, req_bytes);
              }
              cudaStreamAttrValue attr = {};
              if (target == 1 && params.slot_stamp != nullptr && params.cache_slots > 0) {
                attr.accessPolicyWindow.base_ptr = const_cast<void*>(static_cast<const void*>(params.slot_stamp));
                attr.accessPolicyWindow.num_bytes = std::min(req_bytes, static_cast<size_t>(params.cache_slots) * sizeof(uint32_t));
              } else if (target == 2 && params.slot_stamp != nullptr && params.cache_slots > 0) {
                size_t total_b = static_cast<size_t>(
                    reinterpret_cast<const char*>(params.slot_stamp) -
                    reinterpret_cast<const char*>(params.resident)) +
                    static_cast<size_t>(params.cache_slots) * sizeof(uint32_t);
                attr.accessPolicyWindow.base_ptr = const_cast<void*>(static_cast<const void*>(params.resident));
                attr.accessPolicyWindow.num_bytes = std::min(total_b, size_t(64u << 20));
              } else {
                attr.accessPolicyWindow.base_ptr = const_cast<void*>(static_cast<const void*>(params.resident));
                attr.accessPolicyWindow.num_bytes = std::min(resident_bytes, size_t(64u << 20));
              }
              float ratio = static_cast<float>(req_bytes) /
                            static_cast<float>(std::max<size_t>(1, attr.accessPolicyWindow.num_bytes));
              attr.accessPolicyWindow.hitRatio = ratio > 1.0f ? 1.0f : ratio;
              attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
              attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
              cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
          }
          void* args[] = {(void*)&params};
          FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)pipe, dim3(1, num_sms),
                                                           dim3(384), args, pipe_smem, stream));
          return cudaSuccess;
        }
      }
      if (params.cache_only) return cudaErrorNotSupported;
      const size_t smem_size = hopper_opt ?
          std::max(sizeof(typename KTraits::SharedStorage), sizeof(typename HopperTraits::SharedStorage)) :
          sizeof(typename KTraits::SharedStorage);
      FLASHINFER_CUDA_CALL(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
      int blocks_per_sm = 0;
      FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, kernel, KTraits::NUM_THREADS, smem_size));
      const uint32_t grid = blocks_per_sm * num_sms;
      if (blocks_per_sm < 1 || params.fetch_ctas < 1 || params.fetch_ctas >= grid) {
        return cudaErrorInvalidConfiguration;
      }
      // LRU victim selection keeps a pool's keys in the dynamic shared memory, in place after
      // the row bases.
      const size_t lru_words = 2 * params.pool_capacity +
                               (params.stage ? 0 : round_up(params.num_rows, 32u));
      if (params.pool_capacity > kHostBatchMaxPool ||
          (params.pool_capacity && lru_words * sizeof(uint32_t) > smem_size)) {
        return cudaErrorInvalidConfiguration;
      }
      // Full rows give each worker one item less than an even share of all row tiles over the
      // grid. The remaining tail rows are split into HBM and Host items (see
      // host_batch_host_chunks), which both item walks consume (see run_host_batch_items).
      const uint32_t workers = grid - params.fetch_ctas;
      const uint32_t row_tiles = params.num_rows * params.num_head_tiles;
      const uint32_t per_worker = row_tiles / grid > 0 ? row_tiles / grid - 1 : 0;
      params.full_rows = min(params.num_rows, workers * per_worker / params.num_head_tiles);
      uint32_t tail_tiles = (params.num_rows - params.full_rows) * params.num_head_tiles;
      // Each tail row tile needs an HBM state and at least one Host state.
      if (2 * tail_tiles > partial_capacity) {
        params.full_rows = params.num_rows;
        tail_tiles = 0;
      }
      if (whole_rows) {
        params.full_rows=params.num_rows;
        tail_tiles=0;
      }
      params.partial_capacity = partial_capacity;
      const uint32_t kv_len = max(max_kv_len, 1u);
      // Prepare units: split rows only while there are fewer than the grid, one thread per entry
      // at the finest.
      params.prepare_parts =
          min(ceil_div(grid, max(params.num_rows, 1u)), ceil_div(kv_len, KTraits::NUM_THREADS));
      if (params.cap_row_prep) params.prepare_parts = 1;
      params.prepare_segment = round_up(ceil_div(kv_len, params.prepare_parts), KTraits::NUM_THREADS);
      params.num_chunks = 1;
      // Staged rows also produce Host items after these HBM chunks. Leave part of the first
      // wave for those items and the LRU, rather than sizing the HBM work to fill it alone.
      const uint32_t max_chunks = params.stage && params.host_split && params.pool_capacity > 0 &&
                                          tail_tiles > 0 && tail_tiles < grid
                                      ? min(32u, max(1u, grid * 3 / (tail_tiles * 4)))
                                      : 32u;
      uint64_t best_cost = UINT64_MAX;
      for (uint32_t chunks = 1; chunks <= max_chunks && tail_tiles > 0; ++chunks) {
        const uint32_t chunk_len = round_up(ceil_div(kv_len, chunks), CTA_TILE_KV);
        if (chunks > 1 && tail_tiles * (chunks + 1) > partial_capacity) break;
        // A count whose tile-rounded chunks leave the last one empty repeats a smaller split, but
        // larger counts can still be finer (one row of 2048: 8 chunks, then 13), so skip it.
        if (chunks > 1 && chunk_len * (chunks - 1) >= kv_len) continue;
        // In KV tiles over the whole row, Host share unknown: rounds of items over the grid,
        // each also loading Q (about two tiles of bytes) and writing a partial state that the
        // merge re-reads (about four).
        const uint64_t item_cost = chunk_len / CTA_TILE_KV + 6;
        const uint64_t cost = ceil_div(tail_tiles * chunks, grid) * item_cost;
        if (cost < best_cost) {
          best_cost = cost;
          params.num_chunks = chunks;
        }
      }
      void* args[] = {(void*)&params};
      const dim3 threads = hopper_opt ? dim3(256) : dim3(32, 4, 2);
      FLASHINFER_CUDA_CALL(cudaLaunchCooperativeKernel((void*)kernel, dim3(1, grid),
                                                       threads, args, smem_size, stream));
    });
    return cudaSuccess;
  }
}

}  // namespace mla

}  // namespace flashinfer

#endif  // FLASHINFER_MLA_HOST_BATCH_CUH_
