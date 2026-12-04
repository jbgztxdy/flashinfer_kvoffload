# H800 replay using the archived staged kernel and external LRU + FlashMLA.
import argparse, fcntl, hashlib, json, os, random, subprocess, sys, time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(os.environ["H800_JITTER_FLASHINFER_SRC"]).resolve()
DEST = Path(__file__).resolve().parent
EXECUTED = Path(__file__).read_bytes()
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / 'temp/h800'), str(ROOT / 'temp'), str(ROOT / 'temp/sim_link')]
import torch
import tiers
from flashinfer.jit import env as jit_env
from bench_glm52_host_batch import make_wrapper, reference
import jitter_emu as emu
from sgl_kernel.flash_mla import flash_mla_sparse_fwd

VARIANT = os.environ.get('TUNE_VARIANT', 'queuechunk4fix')
jit_env.FLASHINFER_INCLUDE_DIR = (DEST / ('include_' + VARIANT)).resolve()

META = json.loads((DEST / 'experiment.json').read_text())
ap = argparse.ArgumentParser()
ap.add_argument('--mtp', type=int, default=8)
ap.add_argument('--requests', type=int, default=128)
ap.add_argument('--positions', type=int, default=1024)
ap.add_argument('--passes', type=int, default=3)
ap.add_argument('--capacity', type=int, default=META['capacity'])
ap.add_argument('--tag', type=str, default='orig')
ap.add_argument('--scenario', choices=["extlru", "staged"], required=True)
ap.add_argument('--drop-first', type=int, default=1)
ap.add_argument('--tier', choices=['peer','host'], default='peer')
ap.add_argument("--local-far", action="store_true")

ap.add_argument("--profile-local", action="store_true")
ap.add_argument("--native-probe", action="store_true")
ap.add_argument("--kv-arena", action="store_true")
ap.add_argument("--sort-local", action="store_true")
ap.add_argument("--ragged-rows", action="store_true")

ap.add_argument("--profile-both", action="store_true")
ap.add_argument("--extlru-emu", action="store_true",
               help="pay the emulated link for the external-LRU fill")
ap.add_argument('--plan-only', action='store_true')
ap.add_argument('--seeds', nargs='+', type=int, default=[42,137,809])
ap.add_argument('--bandwidths', nargs='+', type=int, default=[50,100])
ap.add_argument("--graphs", action="store_true")
ap.add_argument("--fetch-ctas", nargs="+", type=int)
ap.add_argument("--host-items", type=int, default=64)
ap.add_argument("--partial-states-per-query", type=int, default=4)
ap.add_argument("--schedules", nargs="+", choices=("default", "whole", "split", "joint", "pe", "stream", "pv", "hopper", "rolling"), default=["default"])
A = ap.parse_args()
default_ctas = 48 if A.scenario == "extlru" else 24
fetch_ctas = A.fetch_ctas or [default_ctas]
assert len(fetch_ctas) == len(set(fetch_ctas)) and all(n > 0 for n in fetch_ctas)
assert A.local_far and A.scenario in ("extlru", "staged")
assert A.scenario != "extlru" or A.extlru_emu
assert A.scenario != "extlru" or A.schedules == ["default"]
cases = [(ctas, bw, seed, schedule) for schedule in A.schedules
         for ctas in fetch_ctas for bw in A.bandwidths for seed in A.seeds]

def set_link(bw, seed):
    os.environ["FLASHINFER_FAR_EMU"] = f"{bw}:0:0:0"
    os.environ["FLASHINFER_FAR_EMU_JITTER"] = f"{seed}:{A.passes * STEPS}"
    os.environ.pop("FLASHINFER_FAR_EMU_ARRIVAL", None)


GUARD = os.environ.get("BENCH_GPU_GUARD", "off")
assert GUARD == "off", "run this experiment through the selected-GPU lock in run.sh"
torch.set_num_threads(8)
if not A.plan_only:
    torch.cuda.set_device(0)
torch.manual_seed(META['seed'])
DEV = torch.device('cuda', 0)
R, M, K, C, CAP = A.requests, A.mtp, META['topk'], 65536, A.capacity
ROWS, NNZ = R * M, R * M * K
STEPS = A.positions // M
if A.sort_local and not A.profile_local:
    ap.error('--sort-local is only for a local probe')
near = R * C
farstart = near + R * CAP

caps = []
trace_dir = Path(os.environ["H800_REPLAY_TRACE_DIR"])
for p in sorted(trace_dir.glob("doc*.pt")):
    d = torch.load(p, map_location='cpu', weights_only=False)
    for layer in range(len(d['layers'])):
        for g in range(d['selections'].shape[1]):
            caps.append((d['selections'][layer, g].contiguous(), dict(
                file=p.name, layer=d['layers'][layer],
                window_start=int(d['group_starts'][g]))))
if len(caps) != 84:
    raise ValueError(f"Expected 84 captured windows in {trace_dir}, found {len(caps)}")
random.Random(META['seed']).shuffle(caps)
print('captures', len(caps), flush=True)
bindings = [caps[r % len(caps)][1] | {'request': r, 'repeated': r >= len(caps)} for r in range(R)]
pos = torch.stack([caps[r % len(caps)][0][:STEPS * M] for r in range(R)]).reshape(R, STEPS, M, K).permute(1, 0, 2, 3).contiguous()
starts = torch.tensor([b['window_start'] for b in bindings]).view(1, R, 1, 1)
newest = starts + torch.arange(STEPS * M).view(STEPS, 1, M, 1)
far_mask = pos < newest
owner = torch.arange(R).view(1, R, 1, 1)
PAGES = torch.where(far_mask, farstart + owner * C + pos, (owner % 128) * C + pos).int()
if A.ragged_rows:
    for row in range(M):
        keep = (K, K - 95, K - 137)[row % 3]
        PAGES[:, :, row, keep:] = -1

if A.sort_local:
    PAGES = PAGES.sort(dim=-1).values


def build(local_far):
    if local_far:
        kv = tiers.TieredKV(farstart, R * C, R * CAP + NNZ, 0, 'peer', 0)
    elif A.tier == 'host':
        kv = tiers.TieredKV(farstart, R * C, R * CAP + NNZ, 0, 'host')
    else:
        kv = tiers.TieredKV(farstart, R * C, R * CAP + NNZ, 0, 'peer', 1)
    main = kv.main()
    torch.manual_seed(META['seed'])
    if (not local_far) and A.tier == 'host':
        main[:farstart].normal_()
        kv.far_cpu().normal_()
    else:
        for b in range(0, kv.near + kv.far, 1 << 20):
            main[b:b + (1 << 20)].normal_()
    return kv, main


def common(main):
    torch.manual_seed(META['seed'])
    q = torch.randn(ROWS, 64, 512, dtype=torch.bfloat16, device=DEV)
    qr = torch.randn(ROWS, 64, 64, dtype=torch.bfloat16, device=DEV)
    o = torch.empty_like(q)
    idx = torch.empty(NNZ, dtype=torch.int32, device=DEV)
    w = make_wrapper(ROWS, idx, torch.empty(256 << 20, dtype=torch.uint8, device=DEV), K)
    return q, qr, o, idx, w


def create_plans():
    resident = torch.full((R * C,), -1, dtype=torch.long)
    slot_page = torch.full((R * CAP,), -1, dtype=torch.long)
    stamp = torch.full((R * CAP,), -1, dtype=torch.long)
    tot = A.passes * STEPS
    plans = []
    for step in range(tot):
        t = step % STEPS
        ent = PAGES[t]
        out_idx = torch.empty((ROWS, K), dtype=torch.int32)
        srcs, dsts = [], []
        for r in range(R):
            vals = ent[r].reshape(-1)
            isfar = vals >= farstart
            fv = vals[isfar]
            uniq, inv = torch.unique(fv, return_inverse=True)
            loc = (uniq - farstart)
            cur = resident[loc]
            hit = cur >= 0
            if hit.any():
                stamp[cur[hit]] = step
            miss_loc = loc[~hit]
            miss_pg = uniq[~hit]
            a_pairs = torch.empty(0, 2, dtype=torch.long)
            if miss_loc.numel():
                lo, hi = r * CAP, (r + 1) * CAP
                free = ((stamp[lo:hi] != step).nonzero().flatten()) + lo
                if free.numel():
                    chosen = free[torch.argsort(stamp[free])][:miss_loc.numel()]
                    n = chosen.numel()
                    pg = miss_pg[:n]
                    oldm = slot_page[chosen[:n]] >= 0
                    if oldm.any():
                        resident[slot_page[chosen[:n]][oldm] - farstart] = -1
                    resident[pg - farstart] = chosen[:n]
                    slot_page[chosen[:n]] = pg.long()
                    stamp[chosen[:n]] = step
                    a_pairs = torch.stack([pg.long(), chosen[:n]], 1)
            cur = resident[loc]
            mapped = torch.where(cur >= 0, near + cur, uniq)
            row = torch.empty(M * K, dtype=torch.int64)
            row[:] = ent[r].reshape(-1)
            row[isfar] = mapped[inv]
            out_idx[r * M:(r + 1) * M] = row.reshape(M, K).to(torch.int32)
            if a_pairs.numel():
                srcs.append(a_pairs[:, 0].int())
                # chosen is already a slot number across all request pools.
                dsts.append((near + a_pairs[:, 1]).int())
        src = torch.cat(srcs) if srcs else torch.empty(0, dtype=torch.int32)
        dst = torch.cat(dsts) if dsts else torch.empty(0, dtype=torch.int32)
        if dst.numel() and not bool(((dst >= near) & (dst < farstart)).all()):
            raise AssertionError("external LRU attempted to write outside the cache slots")
        plans.append((out_idx, src, dst))
    return plans


def plan_path():
    return DEST / f"plans_r{R}_mtp{M}_steps{STEPS}_passes{A.passes}_cap{CAP}.pt"


def run_extlru():
    kv, main = build(A.local_far)
    torch.manual_seed(META['seed'])
    q = torch.randn(ROWS, 64, 512, dtype=torch.bfloat16, device=DEV)
    qr = torch.randn(ROWS, 64, 64, dtype=torch.bfloat16, device=DEV)
    q_all = torch.cat([q, qr], dim=-1).contiguous()
    idx = torch.empty(NNZ, dtype=torch.int32, device=DEV)
    packed = torch.empty((R * CAP, 1, 576), dtype=torch.bfloat16, device=DEV)
    p = plan_path()
    cpu = torch.load(p, mmap=True, weights_only=True) if p.is_file() else create_plans()
    overflow_refs = sum(int((step[0] >= farstart).sum()) for step in cpu[A.drop_first * STEPS:])
    timed_refs = (A.passes - A.drop_first) * STEPS * NNZ
    print("external LRU refs outside cache", overflow_refs, "/", timed_refs,
          f"({100 * overflow_refs / timed_refs:.5f}%)", flush=True)
    plans = [(oi.to(DEV), src.to(DEV, dtype=torch.long), dst.to(DEV, dtype=torch.long))
             for oi, src, dst in cpu]
    emu._load()
    del cpu
    matrix = []
    for ctas, bw, seed, schedule in cases:
        set_link(bw, seed)
        print("CASE extlru", bw, seed, "ctas", ctas, flush=True)
        passes = []
        for rep in range(A.passes):
            ev = [(torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            fv = [(torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            fill_rows = []
            fg = [(torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            fsc = [(torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            _t_start = time.perf_counter()
            graph = torch.cuda.CUDAGraph() if A.graphs and rep >= max(1, A.drop_first) else None
            with torch.cuda.graph(graph) if graph is not None else nullcontext():
                for t in range(STEPS):
                    oi, src, dst = plans[rep * STEPS + t]
                    idx.copy_(oi.reshape(-1))
                    fv[t][0].record()
                    n = src.numel()
                    fill_rows.append(int(n))
                    if n:
                        # The fill is this method's PCIe leg, so it pays the same emulated bandwidth and
                        # latency as the staged kernel's fetch; the scatter into the cache slots is a
                        # local write in both methods.
                        fg[t][0].record()
                        if A.extlru_emu:
                            emu.gather(main, src, packed[:n], rep * STEPS + t, ctas)
                        else:
                            torch.index_select(main, 0, src.long(), out=packed[:n])
                        fg[t][1].record()
                        fsc[t][0].record()
                        main.index_copy_(0, dst, packed[:n])
                        fsc[t][1].record()
                    fv[t][1].record()
                    ev[t][0].record()
                    o = flash_mla_sparse_fwd(q_all, main, oi.reshape(ROWS, 1, K), 1.0 / 16.0, 512)[0]
                    ev[t][1].record()
            if graph is not None:
                graph.replay()
            torch.cuda.synchronize()
            _wall = (time.perf_counter() - _t_start) * 1e6
            us = [a.elapsed_time(b) * 1000 for a, b in ev]
            fs = [a.elapsed_time(b) * 1000 for a, b in fv]
            passes.append(dict(pass_index=rep, us=us, fill_us=fs, fill_rows=fill_rows,
                               gather_us=[a.elapsed_time(b) * 1000 for a, b in fg],
                               scatter_us=[a.elapsed_time(b) * 1000 for a, b in fsc]))
            _fr = sorted(fill_rows)
            print('extlru pass', rep, 'kernel', sum(us) / STEPS, 'fill', sum(fs) / STEPS,
                  'fill_rows median', _fr[len(_fr) // 2], 'mean', int(sum(fill_rows) / len(fill_rows)),
                  'mb', round(_fr[len(_fr) // 2] * 1152 / 1e6, 1), flush=True)
            _g = sorted(a.elapsed_time(b) * 1000 for a, b in fg)
            _s = sorted(a.elapsed_time(b) * 1000 for a, b in fsc)
            print('   fill split: gather %.1f us, scatter %.1f us' % (_g[len(_g) // 2], _s[len(_s) // 2]),
                  flush=True)
            if os.environ.get('FILL_DEBUG'):
                for _i in range(min(6, len(fill_rows))):
                    print('   step %d rows %d gather %.1f us' % (
                        _i, fill_rows[_i], fg[_i][0].elapsed_time(fg[_i][1]) * 1000), flush=True)
                print('   wall %.1f us/step, kernel+fill %.1f us/step' % (
                    _wall / STEPS, (sum(us) + sum(fs)) / STEPS), flush=True)
        rows = sorted({0, min(M, ROWS - 1), (R // 2) * M, ROWS - 1})
        checked = torch.tensor(rows, device=DEV)
        original = PAGES[-1].reshape(ROWS, K).to(DEV)
        mapped = idx.reshape(ROWS, K)
        torch.testing.assert_close(
            main[mapped[checked].long()], main[original[checked].long()], atol=0, rtol=0
        )
        expected = reference(main, q, qr, original.long(), rows)
        torch.testing.assert_close(o[checked].float(), expected, atol=.01, rtol=.01)
        print("extlru validation: KV exactly matches original pages; attention matches reference",
              flush=True)
        matrix.append(dict(bw=bw, seed=seed, fetch_ctas=ctas, schedule=schedule, passes=passes, validated=True,
                           overflow_refs=overflow_refs, timed_refs=timed_refs))
        save_result("extlru", matrix)
    kv.close()
    return matrix


def check_staged_cache(wrapper, source):
    store = wrapper._host_cache["store"]
    assert store["slots"] == R * CAP
    host_pages = store["host_pages"]
    slot_page = store["persist"][host_pages + 1:host_pages + 1 + store["slots"]]
    every_128 = torch.arange(0, store["slots"], 128, dtype=torch.int64, device=DEV)
    pages = slot_page[every_128].long()
    valid = pages >= farstart
    slots = every_128[valid]
    pages = pages[valid]
    torch.testing.assert_close(store["persist"][pages - farstart].long(), slots, atol=0, rtol=0)
    torch.testing.assert_close(store["kv"][slots], source[pages, 0], atol=0, rtol=0)
    return slots.numel()


def run_native_probe():
    kv, main = build(True)
    torch.manual_seed(META["seed"])
    q = torch.randn(ROWS, 64, 512, dtype=torch.bfloat16, device=DEV)
    qr = torch.randn(ROWS, 64, 64, dtype=torch.bfloat16, device=DEV)
    q_all = torch.cat((q, qr), dim=-1).contiguous()
    pages = PAGES.to(DEV).reshape(STEPS, ROWS, 1, K)
    matrix = []
    for ordered in (False, True, False):
        table = pages.sort(dim=-1).values if ordered else pages
        print(f"native {ordered=}", flush=True)
        passes = []
        for rep in range(A.passes):
            ev = [(torch.cuda.Event(enable_timing=True, external=True),
                   torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            graph = torch.cuda.CUDAGraph() if A.graphs and rep >= max(1, A.drop_first) else None
            with torch.cuda.graph(graph) if graph is not None else nullcontext():
                for t in range(STEPS):
                    ev[t][0].record()
                    out = flash_mla_sparse_fwd(q_all, main, table[t], 1.0 / 16.0, 512)[0]
                    ev[t][1].record()
            if graph is not None:
                graph.replay()
            torch.cuda.synchronize()
            times = [a.elapsed_time(b) * 1000 for a, b in ev]
            print("pass", rep, sum(times) / len(times), flush=True)
            passes.append(dict(us=times, pass_index=rep))
        picks = [0, ROWS // 2, ROWS - 1]
        ref = reference(main, q, qr, table[-1].reshape(ROWS, K).long(), picks)
        torch.testing.assert_close(out[picks].float(), ref, atol=.01, rtol=.01)
        matrix.append(dict(ordered=ordered, passes=passes, validated=True,
                           output_max_abs=float((out[picks].float() - ref).abs().max())))
    save_result("native", matrix)
    kv.close()


def check_row_sets(w, idx):
    store = w._host_cache["store"]
    hp, slots = store["host_pages"], store["slots"]
    slot_page = store["persist"][hp + 1:hp + 1 + slots]
    state = w._host_batch_buffers[5]
    remap = w._host_batch_buffers[3].reshape(ROWS, K)
    staged = w._host_batch_buffers[4]
    original = idx.reshape(ROWS, K)
    lengths = (original >= 0).sum(dim=1)
    valid = torch.arange(K, device=DEV)[None, :] < lengths[:, None]
    cache = (remap < 0) & (remap >= -slots) & valid
    fill = (remap < -slots) & valid
    actual = torch.where(valid, remap, -1)
    actual[cache] = slot_page[-remap[cache].long() - 1]
    actual[fill] = staged[-remap[fill].long() - slots - 1]
    torch.testing.assert_close(actual.sort(dim=1).values, original.sort(dim=1).values, atol=0, rtol=0)
    return int(lengths.sum())


def masked_ref(main, q, qr, idx, picks):
    indices = idx.reshape(ROWS, K)
    result = []
    for i in picks:
        pages = indices[i][indices[i] >= 0]
        values = main[pages.long(), 0].float()
        scores = (q[i].float() @ values[:, :512].T + qr[i].float() @ values[:, 512:].T) / 16.0
        result.append(scores.softmax(dim=-1) @ values[:, :512])
    return torch.stack(result)


def run_staged():
    kv, main = build(A.local_far)
    q, qr, o, idx, w = common(main)
    start_page = main.shape[0] if A.profile_local else farstart
    w.host_fetch_ctas = int(os.environ.get("HOST_FETCH_CTAS", "24"))
    w.host_item_entries = A.host_items
    w.host_stage = True
    w.host_split = False
    w._host_prefetch_shape = False
    w.host_staging_rows = NNZ
    w.set_host_cache(torch.arange(R + 1, dtype=torch.int32) * M, CAP)
    epoch_offset = 0
    if "rolling" in A.schedules:
        os.environ["H800_TUNE_COMPUTE"] = "hopper" if ROWS > 128 and A.schedules == ["hopper"] else "whole"
        os.environ["H800_TUNE_WHOLE_ROWS"] = "1"
        set_link(A.bandwidths[0], A.seeds[0])
        idx.copy_(PAGES[0].reshape(-1))
        w.run(q, qr, main[..., :512], main[..., 512:], out=o, host_page_start=start_page)
        buffers = list(w._host_batch_buffers)
        old_parts = buffers[7].numel() // 64
        parts = A.partial_states_per_query * ROWS
        state_size = buffers[5].numel() + 2 * (parts - old_parts)
        state = torch.zeros(state_size, dtype=torch.int32, device=DEV)
        state[3].copy_(buffers[5][3])
        buffers[5] = state
        buffers[6] = torch.empty((parts * 64, 512), dtype=q.dtype, device=DEV)
        buffers[7] = torch.empty(parts * 64, dtype=torch.float32, device=DEV)
        w._host_batch_buffers = tuple(buffers)
        epoch_offset = 1
    old_zeros = torch.zeros
    expected = (4 + 4 * ROWS + 1 + 16 * torch.cuda.get_device_properties(0).multi_processor_count
                + (NNZ + 15) // 16 + ROWS + R + ROWS)
    def zeros_for_fifo(shape, *args, **kwargs):
        if shape == expected:
            shape += 14
        return old_zeros(shape, *args, **kwargs)
    torch.zeros = zeros_for_fifo
    try:
        os.environ["H800_TUNE_COMPUTE"] = "hopper" if ROWS > 128 and A.schedules == ["hopper"] else "whole"
        os.environ["H800_TUNE_WHOLE_ROWS"] = "1"
        set_link(A.bandwidths[0], A.seeds[0])
        idx.copy_(PAGES[0].reshape(-1))
        w.run(q, qr, main[..., :512], main[..., 512:], out=o, host_page_start=start_page)
    finally:
        torch.zeros = old_zeros
    assert w._host_batch_buffers[5].numel() == expected + 14
    buffers = list(w._host_batch_buffers)
    if ROWS == 128:
        buffers[4] = torch.empty(NNZ * 2, dtype=torch.int32, device=DEV)
    w._host_batch_buffers = tuple(buffers)
    if A.kv_arena:
        assert not A.profile_local and kv.near == farstart
        store = w._host_cache["store"]
        capacity = store["kv"].shape[0]
        arena = kv.alias().view(-1, 576)
        store["kv"] = arena[kv.near:kv.near + capacity]
        assert store["kv"].shape[0] == capacity
        # The same physical layout is used by the two-pointer control.
        if VARIANT == "onebase":
            os.environ["H800_CAP_ATTN_KV_BASE"] = str(arena.data_ptr())
    epoch_offset = 1
    replay_pages = PAGES.to(DEV) if A.graphs else PAGES
    matrix = []
    pool_ids = torch.arange(R, device=DEV)
    for case, (ctas, bw, seed, schedule) in enumerate(cases):
        w.host_fetch_ctas = ctas
        w.host_split = schedule in ("split", "rolling")
        os.environ["H800_TUNE_COMPUTE"] = schedule
        os.environ["H800_TUNE_WHOLE_ROWS"] = "1" if schedule == "whole" else "0"
        set_link(bw, seed)
        w.release_host_cache(pool_ids)
        print("CASE staged", bw, seed, "ctas", ctas, schedule, flush=True)
        passes = []
        for rep in range(A.passes):
            ev = [(torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)) for _ in range(STEPS)]
            transferred = torch.empty(STEPS, dtype=torch.int32, device=DEV)
            graph = torch.cuda.CUDAGraph() if A.graphs and rep >= max(1, A.drop_first) else None
            with torch.cuda.graph(graph) if graph is not None else nullcontext():
                for t in range(STEPS):
                    idx.copy_(replay_pages[t].reshape(-1))
                    ev[t][0].record(); w.run(q, qr, main[..., :512], main[..., 512:], out=o, host_page_start=start_page); ev[t][1].record()
                    transferred[t].copy_(w._host_batch_buffers[5][1])
            if graph is not None:
                graph.replay()
            torch.cuda.synchronize()
            us = [a.elapsed_time(b) * 1000 for a, b in ev]
            passes.append(dict(pass_index=rep, us=us, fill_rows=transferred.tolist())); print('staged pass', rep, sum(us) / STEPS, flush=True)
        picks = [0, 1, 2, ROWS // 2, ROWS - 1]
        chk = torch.tensor(picks, device=DEV)
        ref = masked_ref(main, q, qr, idx, picks)
        torch.testing.assert_close(o[chk].float(), ref, atol=.01, rtol=.01)
        output_max_abs = float((o[chk].float() - ref).abs().max())
        verified_slots = 0 if A.profile_local else check_staged_cache(w, main)
        checked_indices = 0 if A.profile_local else check_row_sets(w, idx)
        print("exact attention indices", checked_indices, flush=True)
        print("attention max abs", output_max_abs, "exact cache entries", verified_slots, flush=True)
        assert int(w._host_batch_buffers[5][3]) == epoch_offset + (case+1)*A.passes*STEPS
        matrix.append(dict(bw=bw, seed=seed, fetch_ctas=ctas, schedule=schedule,
                           passes=passes, host_items=A.host_items, validated=True, output_max_abs=output_max_abs,
                           verified_slots=verified_slots, exact_indices=checked_indices))
        save_result("staged", matrix)
    print("staged validation: every case matches reference", flush=True)
    kv.close()
    return matrix


def save_result(method, matrix):
    result = dict(config=dict(requests=R, mtp=M, steps=STEPS, passes=A.passes,
                              drop_first=A.drop_first, capacity=CAP, captures=len(caps),
                              graphs=A.graphs, variant=VARIANT,
                              fetch_hosts=os.environ.get("H800_CAP_LRU_CTAS", "0"),
                              row_prep=os.environ.get("H800_CAP_ROW_PREP", "0"),
                              prefix_rows=os.environ.get("H800_CAP_PREFIX_ROWS", "0"),
                              gpu=torch.cuda.get_device_name(DEV), gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES")),
                  source_sha256=hashlib.sha256(EXECUTED).hexdigest(), method=method, cases=matrix)
    (DEST / f"{A.tag}.json").write_text(json.dumps(result, indent=2) + "\n")

if A.plan_only:
    p = plan_path()
    temp = p.with_suffix(".partial")
    torch.save(create_plans(), temp)
    temp.replace(p)
    print("CPU replay plan ready", p, flush=True)
elif A.native_probe:
    run_native_probe()
elif A.scenario == 'extlru':
    run_extlru()
elif A.profile_both:
    tag = A.tag
    A.tag = tag + "_local"
    A.profile_local = True
    run_staged()
    torch.cuda.empty_cache()
    A.tag = tag + "_staged"
    A.profile_local = False
    run_staged()
else:
    run_staged()
