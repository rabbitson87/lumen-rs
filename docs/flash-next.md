# Qwen3.8-Flash-Next on a Mac with 16–36 GB

Flash-Next (`pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`, 125B parameters, 6B active) is a
mixture-of-experts model whose routed experts are 68 GB of its 104 GB. lumen keeps the rest (about 3 GB
of attention, DeltaNet and shared weights) in memory and serves the routed experts from the SSD through
a pool of memory slots, so the model runs on a Mac whose RAM is a fraction of its size. The output is
the model's own: an expert's bytes are the checkpoint's bytes, read from disk instead of memory. The same
publisher's mixed 4/8-bit build is much closer to the original weights; see the last section.

This page lists the options. Every one of them changes speed or memory, none changes what the model
computes, except speculative decoding, which is marked.

## What decides the speed

- **Decode** is limited by how many experts a token needs that are not in the pool. A bigger pool
  means fewer reads (hit rate 0.66 at a 6.7 GB pool, 0.87 at 19.8 GB on a 36 GB Mac, over the first 300 tokens).
- **Prefill** reads each layer's experts once per prompt (up to 8,192 tokens at a time), so it is
  limited by the GPU, not the SSD: about 230 tokens/s on an 18K-token prompt at any pool size.
- A turn with a few hundred new tokens still needs nearly every expert of every layer, so its first
  token costs one pass over the SSD (6–13 s) however short the turn is.

## How the memory is planned

The GPU's working set (the part of RAM the OS lets one process keep resident, about 75% of it,
times 0.88 for the headroom other apps need; `LUMEN_MEMORY_LIMIT_GB` lowers it, and so does what
other apps hold at load, below) is split into the
resident weights, a reserve for prefilling, and the expert pool, which gets the rest. The resident weights are sized from the
checkpoint's headers as the loader holds them (packed weights as stored, float tensors in f32): 5.1 GB on
the mixed build and about 3.0 GB on the uniform one, with the token embedding (0.68 and 0.36 GB) read
from disk, the default; `LUMEN_QWEN4_EMBED_DISK=0` keeps it in memory. The
reserve is 0.6 GB of buffers, about 1.1 MB per token of the prefill chunk, the KV cache of the
longest prompt the plan allows (30 KB per token in bf16, below; 60 KB in f32), and half the attention scores. So the longest prompt
and the pool trade against each other: `LUMEN_MAX_PROMPT_TOKENS` (the server's prompt cap, which the
plan also reads; `LUMEN_MAX_CTX` can only lower it) is 16,384 by default, and 65,536 takes about 1.5 GB out of the pool (3 GB in f32). The server rejects a
longer prompt with the usual "prompt too large" error instead of running out of memory halfway. A
chunk attends to a long context in blocks of query rows so its scores never exceed 2 GB.

| GPU working set | Machine | Chunk | Longest prompt | Pool (auto) | Decode |
|---|---|---|---|---|---|
| 26.5 GB | 36 GB Mac | 1,024 | 16,384 | 19.4 GB | 12.9 tok/s |
| 14 GB (emulated) | 24 GB Mac | 1,024 | 16,384 | 6.85 GB | 7.2 tok/s |
| 9.7 GB (emulated; a real 16 GB Mac reports ~10 GB) | 16 GB Mac | 512 | 8,192 | 4.2 GB | 6.1 tok/s |

Decode figures are with the expert pack, the default eviction and direct reads, on this machine's fast
SSD (6.6 GB/s), at the nearest explicit pool (19.8, 6.7 and 4.2 GB; 300 tokens of prose). The two
smaller rows' plans were made on a 36 GB M3 Max with `LUMEN_MEMORY_LIMIT_GB` set to 13 and 9, so they show
what the plan does, not how a real 16 or 24 GB Mac's own memory pressure behaves. On a 16 GB Mac (under 11 GB of working set) the
pool has room for only one staging region, so prefill cannot read the next layer while computing the
current one; a 5.8K-token prompt prefilled at 209 tok/s there, with a peak resident size of 7.2 GB.
The table's plans were made with an f32 KV cache; bf16 (the default now) leaves the pool more.

Holding every routed expert in memory is the default, and the choice is the user's: `LUMEN_QWEN4_RESIDENT_EXPERTS`
(on by default; the app's **Expert memory** setting, Resident or Pool). Resident means the runner does not
build a pool at all: it holds the experts as ordinary resident weights (`[qwen4_exp] every expert fits the
plan: holding all ...`). A pool reads each layer's routing back to the host before it can gather the
experts, which stalls the GPU once a layer even when every expert is already in the pool; resident experts
need no readback and the step is one lazy graph. On a 12-layer cut of the Qwen4-35B-A3B checkpoint (all of its
5.4 GB of experts in the pool, hit rate 0.92, no SSD wait) that was 66-75 tok/s in the pool and 105-110
tok/s resident, with the same text; the full model is 71-73 against 33-35 tok/s (below).

Resident is planned within the GPU's working set, not within the memory free now, even when other apps are
holding it: the system compresses or swaps them to make room, once, at load (`[qwen4_exp] resident experts:
planning within the GPU's ... GB working set`). The full model's experts are 18.1 GB, so the working set
needs about 22.5 GB for the plan at the default prompt reserve (a 36 GB Mac has 26.6). A Mac whose working
set is smaller serves from the pool as it always did, and so does a load that asks for a pool smaller than
every expert (`LUMEN_MOE_EXPERT_CACHE_GB`), a 3-bit expert copy, or the draft head. **`LUMEN_QWEN4_RESIDENT_EXPERTS=0`
selects the pool path**: its size is fitted to the memory free at load (`LUMEN_MEMORY_PLAN_RECLAIMABLE`),
which leaves the other apps alone and more room for a long prompt, at about half the speed. The pool's size
cannot change while the server runs, so the choice is made at launch.

### The hyper-connection kernels (`LUMEN_QWEN4_HC_KERNELS`, on by default)

Qwen4's decoder layer mixes its four residual streams twice (before the mixer and before the MLP). Run
as MLX ops that is 14 dispatches each, 28 of the layer's ~88, around three tiny quantized matvecs whose
weights are ~2 MB: launch latency, not bandwidth (a stage profile put the 80 mixes of a token at a third
of its time). On a one-row decode step they run as three Metal kernels (group norm; the low-rank matvec
and the inject matvec with their activations; the up matvec with the sigmoid, the weighting and the mean
over the streams) that reproduce MLX's own matvec, norm, sigmoid and mean arithmetic, so the output is
**identical to the bit**, not close: `qwen4_exp::model::hyper::tests` compares every bit against the ops
on random and edge states. On the full 35B-A3B with the pool pinned at 12 GB it measured 27.6 tok/s
against 21.5 with the ops (+28%, +19% without one disturbed run) before the MLX v0.32.5 migration; on
the migrated tree the same flag alone measures 30.4 against 29.7 tok/s with all three kernel flags off
(+2%, six runs a side, in separate sessions), the whole set's gain being the next two sections. The
300-token greedy text is identical with the flag on and off. A verify block of two to four rows
(MTP) runs the same kernels with a row dimension, each row with the one-row arithmetic, so every row
equals the composed ops and its own decode step (`a_verify_block_equals_the_composed_ops_and_each_row_its_own_mix`);
a prefill chunk, a checkpoint whose scales are not f32 and the final mixer (it has no inject
projection) keep the ops. `LUMEN_QWEN4_HC_KERNELS=0` restores them.

### The gated-delta mixer kernels (`LUMEN_QWEN4_GDN_KERNELS`, on by default)

Three of every four layers mix with gated-delta linear attention. Run as MLX ops that is 29 dispatches in
a dependent chain (four quantized in-projections, a concat and a copy for the convolution window, the
convolution and its SiLU, the q/k norms, a scale, two gates, the recurrence, a gated RMS norm, the
out-projection), each a few microseconds on a few megabytes. On a one-row decode step they run as four
Metal kernels around the recurrence, which is unchanged: the four in-projections as one launch of rows
(they read the same activation), then the convolution with its SiLU, the q/k norms, the new convolution
state and the two gates (one threadgroup a head), the recurrence, and the gated output norm. Each step
is MLX's own `qmv_fast`, `sum`, `rms_norm` and unary arithmetic, so the output, the convolution state and
the recurrent state equal the ops' **in every bit**: `qwen4_exp::model::gdn::tests` compares all three on
several weight spreads. The two-row verify pass of MTP runs them too (each row's arithmetic is a step's;
the convolution window and the state after the first row, which a rejected draft resumes from, come out
of the same kernels, and the recurrence of both rows is one launch that carries the state in registers from
the first row to the second and writes the state after the first on the way; the in-projections' weights,
12 MB a layer, are read once for both rows, each dotted with both activations and added as for one row: 30
mixers take 6.7 ms for two rows read separately, 5.85 ms read once, 4.7 ms with the recurrence in one launch,
3.6 ms for one row); a prefill chunk and a checkpoint with other
dimensions (head width 128, a hidden size that is a multiple of 512, f32 scales) keep the ops, and a layer
the kernels decline leaves its state untouched. `LUMEN_QWEN4_GDN_KERNELS=0` restores the ops.

### The router kernels (`LUMEN_QWEN4_ROUTER_KERNELS`, on by default)

A layer's router is the gate matvec, a softmax, an `argpartition`, a `take_along_axis`, a sum and a
divide: six dispatches, and the `argpartition` is a sort of 256 values. On a one-row decode step they run
as two kernels: the gate's logits (the 35B-A3B decode kernel's, 8-bit group-64 gates) and a select
that is the same text the 35B-A3B kernels fold into their gate/up kernel (softmax as MLX's kernel adds it,
the top eight in MLX's sort order with equal probabilities taking the higher index first, the renormalising
sum from the smallest). The experts, their order and their scores equal the graph's in every bit
(`native_moe_decode::tests` run it on 256 and 512 experts and on routers with tied probabilities).
A verify block of two to four rows takes them too: one simdgroup a row and gate row, one select threadgroup
a row, and the composed graph projects such a block through the gate one row at a time (MLX's matmul over
two to four rows is another kernel, 400-900 logit bits off a decode step's), so each row of a block routes as
its own decode step and the kernels still equal the graph in every bit (`a_verify_block_routes_as_each_row_alone_and_as_the_composed_block`).
Needs `LUMEN_NATIVE_FUSED_MOE_ROUTER` on too. `LUMEN_QWEN4_ROUTER_KERNELS=0` restores the graph.

Measured on this tree (M3 Max, greedy, 200 tokens, same prompt): on the 12-layer cut with every expert
resident the mixer kernels give about +3% (160 against 155 tok/s) and the router kernels about +2%
(155.5 against 152.5), because there the GPU is busy 62% of the step and the rest is the host's
token-to-token gap. On the full model with the pool pinned at 12 GB, where every layer ends in a routing
readback and a segment's launches are exposed, the three kernel sets together give 34.5 tok/s against 30.4
with the hyper-connection kernels alone (+13.7%) and 34.1 against 29.7 with all three flags off (+14.6%).
The 300-token greedy text is identical in every arm.

### Resident experts in slices (`LUMEN_QWEN4_EARLY_EVAL`, on by default)

A resident step is one lazy graph: the host builds all 40 layers, and only then does `eval` start
encoding it, so the GPU idles for the whole build. With every expert in memory the step now hands the
graph to the GPU in slices (`async_eval` after the second layer and every fourth after it), the pattern
Inkling 2 uses. The graph, the kernels and their order are the same, so the output is **identical to the
bit**. A pool step already submits once a layer and keeps its own order. Measured on real-weights cuts
of the checkpoint with every expert resident, greedy text identical in every run: 12 layers 141.1 against
152.1 tok/s (+7.8%, six runs a side), 24 layers 88.3 against 98.6 (+11.7%). Where the first slice goes
(after one or two layers) and how often the next follow (every 2 to 8) changed the 24-layer step by under
0.6%. On the same 24-layer cut the pool path with all of the cut's experts in the pool runs 54.5 tok/s, so
holding the experts resident is +81% over the pool with the slices and +62% without them.

A straight line through the two cuts (2.85 ms + 0.353 ms a layer without the slices, 3.01 ms + 0.297 ms
with them) put the full 40 layers at about 59 tok/s without and 67 tok/s with the slices. The full
model, every one of its 18.12 GB of experts resident, measured **71.2 and 73.0 tok/s** (600 greedy tokens
after three warm-up rounds at 68.8-72.5), against 33.2-35.1 tok/s for a 12 GB pool at the time (42-43 now,
see `LUMEN_QWEN4_QUEUE_AHEAD` below), and the greedy text is the same as the pool's (same md5). That run needed the plan's room: about
22.5 GB at the default prompt reserve. On the 36 GB M3 Max with other apps open (about 17 GB held),
making that room first pushes the other apps' pages to swap: three loads were stopped after 2.4, 4.8 and
4.8 GB of swap growth (the stop was a guard of the measurement, not of the server), and the fourth, with
those pages already out, loaded without growing it and served at the figure above. That cost is why the
choice is the user's and not the plan's: resident is faster per token, the pool leaves the other apps
alone and the context room. `LUMEN_QWEN4_EARLY_EVAL=0` builds the whole step
first.

### The pool path's pipelined decode (`LUMEN_QWEN4_BUILD_AHEAD`, `LUMEN_QWEN4_SHARED_AHEAD`, on by default)

With a pool, every MoE layer ends in a segment that reads the routing back to the host. The host builds
the next segment's graph while the GPU runs this one (`BUILD_AHEAD`: 12 GB pool 33.1 against 34.2 tok/s,
+3.3%; 6 GB +3.4%; 16 GB +5.0%), and `SHARED_AHEAD` also submits the layer's shared expert as a command
buffer of its own right after the routing, so the GPU runs it while the host plans and reads the
experts. It reads only the layer's input, so the same kernels run on the same bytes: the output is
**identical to the bit** and the greedy text is the same. At a 12 GB pool, fresh servers in ABBA and BAAB
order, 600 tokens: 33.20 against 34.04 tok/s (+2.5%, twelve runs a side). The GPU wait of a layer call
falls from about 370 to 320 us. (The two pairs were measured in different sessions, and the machine's
baseline moved by about 1 tok/s between them; each pair is one session's interleaved runs.) Each flag set
to `0` restores the plain order. `LUMEN_MOE_OVERLAP`, which hides an SSD read behind resident experts, is
not reached by a one-row step in this order; set `LUMEN_QWEN4_BUILD_AHEAD=0` to use it. These
figures are the 35B-A3B checkpoint's. The 125B Flash-Next shares the runner, so it runs this order too,
and was not measured with it; `=0` brings back the order it had.

### Giving the GPU the next layer before the experts are there (`LUMEN_QWEN4_QUEUE_AHEAD`, on by default)

In that order the GPU still stood idle for more than half of a token's time, and most of that was not the
SSD: once a layer's experts were in memory, the host submitted the work that reads them, and the GPU started
0.2 ms later, forty times a token. Now that work, and the whole next layer behind it, is in the GPU's queue
before the routing is even known. An empty command buffer in front of it holds it back, and a thread of its
own lets it go once the experts are in the pool and their slot numbers are written. The main thread goes on
building meanwhile. The graph and the kernels are the same, so the output is **identical to the bit**.

Qwen4-35B-A3B on a 36 GB M3 Max, through the server, against the order before it, the same replies in every
run (8 prompts, another topic before each; a reply now and then takes much longer in both orders, so each
prompt counts with its best run of two or three):

| Pool | Server just started | Server that has been serving |
|---|---:|---:|
| 12 GB (3 prompts, up to 600 tokens each) | 27.9 → 23.6 ms a token, +18% | |
| 8 GB | 34.0 → 30.4 ms a token, +12% | 32.4 → 28.6 ms a token, +13% |
| 4.63 GB | 44.9 → 43.6 ms a token, +4% | +9% to +12% |

Where an 8 GB token's time goes (GPU idle, ms a token, four of the prompts):

| | Before | Now |
|---|---:|---:|
| Experts there, until the GPU runs | 9.1 | 5.1 |
| SSD, and settling the reads ahead | 7.4 | 7.7 |
| Routing done, until the host has it | 1.4 | 1.0 |
| Between two tokens | 0.8 | 0.6 |
| **GPU idle, of the token's time** | **18.7 of 33.6 (56%)** | **14.4 of 29.1 (50%)** |

What is left is the SSD and about 0.1 ms a layer that the driver takes to start a command buffer. The price is
about one more CPU core while a reply is generated (59 → 82 ms of CPU time a token at 8 GB): the thread looks
for the routing instead of sleeping, since waking it costs 20 us a layer. On a battery that may matter more
than the speed; `LUMEN_QWEN4_QUEUE_AHEAD=0` brings the order above back. Not measured: Flash-Next, which shares
the runner, and other Macs.

### Smaller command buffers (`LUMEN_QWEN4_SMALL_COMMAND_BUFFERS`, on by default)

MLX cuts a command buffer, and hands it to the GPU, after 50 operations on this GPU. A pool layer's
segment is about that long, so its first kernel waited for the host to finish encoding the whole of
it. The runner now sets `MLX_MAX_OPS_PER_BUFFER=20` when the operator has not (an operator's value
stands, and `LUMEN_QWEN4_SMALL_COMMAND_BUFFERS=0` leaves MLX's own), so a segment's first kernels run
while the rest is still being encoded. Same kernels, same order: the text is identical. At a 12 GB
pool, 600 greedy tokens: 33.7 against 35.5 tok/s (+5.3%, six runs a side, the limit set by hand) and, as
the runner sets it with the flag switched on and off between fresh servers, 33.17 against 35.08
(+5.8%, six runs a side); prefill of a 4.9K-token
prompt did not slow (725-751 against 756-763 tok/s); the 24-layer resident cut 98.3 against 99.2
(+0.9%, within noise). The limit is the process's, so another MLX model in the same server sees it too,
and it was measured only on an M3 Max, where MLX's own limit is 50. Other limits on the pool path: 30 gave +2.5%, 400 was slower, and 5 gave +6.0% there
but 7.9% less on the resident cut, which is why 20 is the default. As above, the measurements are the
35B-A3B checkpoint's; the 125B Flash-Next gets the limit too, unmeasured.

What did not help, so it is not in the tree: building the next layer's router graph before reading the
routing back (34.32 against 34.07 tok/s, within noise). On the pool path the host already waits about
360 us a layer for the GPU, so work moved earlier on the host buys nothing; only a shorter GPU segment does.

### The KV cache in bf16 (`LUMEN_QWEN4_KV_BF16`, on by default)

The 12 attention layers (and the draft head's) keep their keys and values, and the sparse indexer its
keys, in bf16: 30 KB per token of context instead of 60, and attention runs in bf16 (the indexer pools
its keys in f32). Everything that holds a conversation is half the size: the plan's reserve for the
longest prompt, each session and resume point, an agent's system-prompt head (in memory and on disk).
This changes the numbers slightly, so `LUMEN_QWEN4_KV_BF16=0` brings back f32 (and a disk state saved
under one setting is never read under the other). Measured against f32 on this Mac:

| | f32 | bf16 |
|---|---|---|
| Same top token, 98K teacher-forced positions (Korean, English, code; 16K-token contexts) | (the reference) | 95.9% (95.3-96.2% at every depth) |
| KL from f32 / perplexity | - | 0.0093 nats / -0.05% |
| Expert pool at `LUMEN_MEMORY_LIMIT_GB=13` (24 GB class) | 6.16 GB | 6.90 GB |
| 16K-token prefill (two runs each, interleaved) | 60.8, 63.4 s | 56.7, 58.8 s |

For scale, the two 4-bit builds (group size 64 and 32) differ from each other by KL 0.20. Decode at
16K tokens reads 0.38 GB of KV per token instead of 0.77, about 1% of a token there.

### What other apps hold

The working set says how much one process may keep resident, not how much is free. With an editor,
a browser and chat apps open, a plan made from it alone takes memory those apps hold, and macOS makes
room by compressing them and writing them to swap. So at load the server also reads the kernel's page
counts (`host_statistics64`, the numbers `vm_stat` prints) and plans within

    free now = this process + free pages + file-backed pages + purgeable pages - headroom

when that is less than the working set's share. File-backed pages are copies of files, which the
kernel drops and reads again (speculative read-ahead is among them); purgeable pages are caches their
owners marked discardable. Taking either swaps nobody. Anonymous pages are not counted, inactive ones
included: they are another app's heap or GPU buffers, and taking them is compressing or swapping that
app. The headroom is 2 GB, or 5% of RAM on a Mac of more than 40 GB. The plan is MLX's, and the
process goes about 1.2 GB past it whatever the pool (measured at pools of 9.6, 13.0 and 19.2 GB:
0.55-0.75 GB beside MLX's buffers, and MLX's prefill peak ~0.5 GB over its soft limit); the rest is
for the free pages the kernel keeps and for other apps growing while the server runs.

`memory_pressure`'s "System-wide memory free percentage" is a different number: active + inactive +
free + speculative pages over RAM (`kern.memorystatus_level`), so every page that is neither wired nor
compressed, other apps' anonymous memory included. On the 36 GB M3 Max, read side by side:

| State | free | file-backed | purgeable | Reclaimable | Other apps hold | `memory_pressure` |
|---|---|---|---|---|---|---|
| Editor, browser, chat apps and an idle model server (10.7 GB compressed) | 0.7 | 6.9 | 0.3 | 7.9 GB | 30.8 GB | 55% = 21.3 GB |
| The same, the idle server stopped | 10.8 | 6.9 | 0.3 | 17.9 GB | 20.7 GB | 83% = 32.1 GB |

Only the pool shrinks: the chunk and the longest prompt stay what the working set gives (a busy 36 GB
Mac still takes 16K-token prompts, which the prompt guard reads from the plan). MLX's memory limit is
lowered to the same figure, or its buffer cache would grow back into the memory left to other apps. The
pool cannot change while the server runs, so a server started on a busy Mac keeps the smaller pool,
and decodes slower, until it is restarted. The log says so:

    [qwen4_exp] free now: 18.6 GB (free 14.1 + file-backed 4.5 + purgeable 0.0; other apps hold 20.0 GB that only compressing or swapping them frees) + this process 0.1 - headroom 1.9 = 16.7 GB for the plan (LUMEN_MEMORY_PLAN_RECLAIMABLE=0 plans without it)
    [qwen4_exp] GPU may use 26.5 GB, 16.7 GB of it free now: expert pool 9.64 GB, prefill chunk 1024 tokens, prompts up to 16384 tokens (...). Pool 9.6 GB (other apps hold memory: 9.8 GB below the working set); close apps and restart for a bigger pool

A process that has just exited gives its memory back about a second later (MLX's buffers are wired:
2.8 GB was reclaimable when a loaded server's process had exited, 26 GB a second later), so a server
restarted at once would plan for almost nothing. While a reading would cut the plan, the server takes
it again every half second until it stops growing, for at most 3 s; memory other apps hold does not
grow back, so on a busy Mac that costs the load one extra reading.

An explicit `LUMEN_MOE_EXPERT_CACHE_GB` is lowered to what is free now in the same way, with a line
that says so. When not even the smallest pool (2.83 GB) fits beside what other apps hold, the server
uses it anyway, as a tight Mac always has, and the line says to expect swapping.
`LUMEN_MEMORY_PLAN_RECLAIMABLE=0` plans from the working set alone, as before.

Measured on the 36 GB M3 Max with those apps open: a fresh server per run, defaults (no pool size, no
memory limit), a 14,962-token prompt of real text, then 300 tokens; runs stopped when swap grew by more
than 1.5 GB. The headroom was 1.93 GB then (5% of RAM; it is now at least 2 GB).

| Plan | Free now at load | Pool | Swap growth | Pages compressed | Peak footprint | First token | Decode |
|---|---|---|---|---|---|---|---|
| Free now (run 1) | 18.6 GB | 9.64 GB | 0 | 5.0 GB | 17.9 GB | 94.6 s | 2.9 tok/s |
| Free now (run 2) | 21.9 GB | 12.97 GB | 0 | 7.2 GB | 21.3 GB | 97.2 s | 3.1 tok/s |
| Working set (run 1) | 24.1 GB | 19.42 GB | +1.66 GB in 29 s, stopped | 21.8 GB | 25.3 GB | none | - |
| Working set (run 2) | 26.9 GB | 19.42 GB | +1.82 GB in 76 s, stopped | 7.2 GB | 26.9 GB | none | - |

The working-set plan grew swap by 1.7-1.8 GB before its first token, while it was still loading the
pool and reading the prompt; the plan from what was free swapped nothing. It did not stop macOS from
compressing other apps (their anonymous memory was 11.9 GB when the first run started and 7.9 GB when
the second did): the kernel compresses inactive anonymous pages before it has dropped every file page. Decode speeds here are
this machine's at the time (other GPU work running; 3.6 tok/s at a 19.2 GB pool with nothing in its
way, against 13 on an idle machine), so they compare the runs with each other, not with the tables
above. A real 16 or 24 GB Mac was not measured.

### What else is in memory

The reserve is sized for one prompt, and the server keeps more than one. A chat session holds its KV
twice (the session and its rollback point: 1.9 GB for a 15K-token prompt, plus 0.12 GB of DeltaNet
state per copy), and a request with tools keeps a snapshot of its prompt and of its system prompt's
head (0.4-0.8 GB each at 6K-12K tokens), without a bound. On the emulated 16 and 24 GB Macs a second
long conversation took the live memory past `LUMEN_MEMORY_LIMIT_GB` (14.2 GB against 14.0 for the
24 GB plan), and then MLX stops recycling its buffer cache: it frees the cache at every allocation, so
each of the thousands of buffers a decode step makes is a new Metal buffer. From the second long prompt
on, decode ran at half speed and prefill 15-40% slower (2.7 times, in the twelve-request run below). Nothing leaked: the live memory came back to
10.2 GB when the sessions were dropped, and with one session at a time, or the same plan under a 20 GB
limit, the second prompt decoded at 8.2-8.4 tok/s.

Two different 15K-16K-token prompts in a row (24 GB class) and 7.5K-8K (16 GB class), the text
identical in every run, N=4-5 per row:

| Plan | Decode, first → second prompt | Second prompt's first token |
|---|---|---|
| 24 GB class, kept without a bound | 7.1-7.4 → 4.0-4.1 tok/s | 65-80 s |
| 24 GB class, dropped to fit | 6.9-7.2 → 8.2-8.3 tok/s | 57-67 s |
| 16 GB class, kept without a bound | 7.6-8.1 → 3.8 tok/s | 44 s |
| 16 GB class, dropped to fit | 7.7-7.8 → 7.2-7.3 tok/s | 37 s |

Twelve mixed requests (chat, tool rounds, long prompts), 24 GB class: the long prompts after the first
decoded at 3.5-3.9 tok/s and prefilled 11.5K tokens in 54-99 s; now 6.5-7.7 tok/s and 37-40 s, the
same as with memory to spare (6.1-7.0 tok/s, 36-50 s). The 16 GB class went from 3.6-3.9 to 6.7-7.6
tok/s (control with memory to spare: 6.5-7.6).

So before it feeds a prompt the server adds what the feed will leave in memory (its KV for every copy
kept, and a sequence state) and half a GB for MLX's cache to what is live, and if that is past the
plan it drops, until it fits: the heads of other system prompts (and if that is not enough this
prompt's own head snapshot is not taken; it is still prefilled in the same two stages, so its text
does not change), the least recently used other sessions, then the least recently used prefix
snapshots. The conversation being continued, and the snapshot being forked, are never dropped, and a
feed that leaves under 0.5 GB (a title request, a short turn) drops nothing unless it would pass the
limit by itself. Half a GB is what the cache needs: with two 16K-token conversations kept, 0.18 to
0.64 GB of cache room decoded at 8.4-9.3 tok/s, none at 4.3. The price is that a conversation dropped
this way is prefilled again when it comes back; with more memory, or a shorter
`LUMEN_MAX_PROMPT_TOKENS`, the server keeps more. `LUMEN_MLX_MEMORY_EVICT=0` switches it off, and
`LUMEN_QWEN4_MEM_LOG=1` logs MLX's active, cache and peak memory and what each sequence holds after
every prefill and every 32 decode steps. The plan above (pool sizes, reserve) is unchanged.

### An agent's system prompt on disk

Requests with tools (agents) keep the head of their system prompt (the system message and the rendered
tools) in memory, so the next conversation with the same system prompt feeds only its own turn. The
disk KV tier also writes that head to disk (`LUMEN_KV_DISK_DIR`, default `~/.cache/lumen/kv`), once per
system prompt, after the reply. A restart, or the memory plan above dropping the head, then reads it
back instead of prefilling it again.

The disk tier is on by default, within three limits:

| Variable | Default | `0` means |
|---|---|---|
| `LUMEN_KV_DISK_MAX_GB` | 10: past it the least recently used entries go | unlimited |
| `LUMEN_KV_DISK_TTL_SECS` | 2592000 (30 days since an entry was last used) | entries never expire |
| `LUMEN_KV_DISK_MIN_FREE_GB` | 10: no writes while the store's volume has less free | no floor |

Under the free-space floor nothing is deleted: what is on disk stays and is still read, and writes
resume once there is room (one log line when they stop, one when they resume). `LUMEN_KV_DISK=0` (or
`false`, `off`, `no`) turns the tier off; the desktop app's DISK KV CACHE card sends the same switch.

Measured with a 12.3K-token agent prompt (instructions, two project documents, 26 tool schemas) at a
6.7 GB pool, medians of N=3, every reply identical to the cold one:

| Next conversation with the same system prompt | Before | Now |
|---|---|---|
| The first one (cold) | 43.7 s | 40.6 s |
| Head in memory | 2.6 s | 3.0 s (2.9-3.0) |
| After the head was dropped from memory | 39.1 s (prefilled again) | 2.8 s (read back in 0.25-0.4 s) |
| After a server restart | 44.2 s (prefilled again) | 3.5 s |
| 24 GB class (`LUMEN_MEMORY_LIMIT_GB=13`): a second agent's system prompt pushed the head out | 40.4 s | 2.8 s |
| 24 GB class, after a restart | 43.3 s | 3.1 s |

The head of 12,244 tokens is 795 MB on disk; a restore reads each array straight into its memory, so
loading an 0.8 GB state takes 0.8 GB, not 1.6 GB (and 0.3 s against 0.7 s, warm). The request that
writes it spends 0.1 s reading it back
and 0.1-0.4 s serializing it after its last token (its final chunk comes that much later); the file
write runs on the disk tier's own thread and lands 0.3-1.4 s later. A request that starts while that
write is still going shares the SSD with it (the in-memory hit right after the first request: 2.9-3.0 s
against 2.6 s). Later requests only mark the file used. On a 24 GB Mac, a head read back for a prompt
the memory plan sent without one is used for that prompt and released again (it stays on disk), so
decode keeps its speed.

The head sits where the cold request with that system prompt already cuts its prefill (the head, then
the rest), so forking it computes exactly what the cold request computes. On this mixture-of-experts
model that matters: the same prompt cut at a different place (the 1,024-token chunk grid instead of the
head) gave a different greedy reply, and moving the head down to the grid would make every hit feed up to
a chunk again (10.3 s instead of 2.6 s for a hit, measured). That is also why only heads are written: a
conversation's latest turn is not a cut its next turn's cold prefill makes. The cold request now feeds
the head and the rest in one pass, so each layer's experts are read once instead of twice (40.6 s against
42.5 s in two calls). A conversation that continues after a restart resumes from the head and feeds its
later turns again; a prompt the memory plan sends without a head writes none.

### An agent's later rounds (`LUMEN_PREFIX_EXACT_REUSE`, on by default)

A tool round resumes only from the head or a point a whole number of chunks past it (kept instead of the
previous round's full-prompt snapshot) and re-feeds the rest on that grid, so every round is exactly its
cold prefill. `LUMEN_PREFIX_EXACT_REUSE=0` goes back to extending the previous round's full-prompt
snapshot, which is cut where the previous prompt ended, a place the round's own cold prefill (the head,
then a chunk at a time from there) does not cut, so its reply can differ. Measured on three 6-round agent tasks (12.3K-token head, real tool
results, the conversation fixed so every variant got the same inputs; 6.7 GB pool, greedy):

| | Replies that differ from the round's cold prefill | Prefill of rounds 2-6, mean / p90 | 3 sessions |
|---|---|---|---|
| Snapshot (`=0`) | 4 of 18 (each a different tool call or arguments) | 10.8 s / 15.9 s | 505 s |
| Exact (default) | 0 of 18 | 10.8 s / 11.6 s | 486 s |
| Every round cold | (the reference) | 51.5 s / 66.9 s | 1,138 s |

Exact re-feeds 58-979 more tokens than the snapshot path (mean 389). That costs nothing when the round feeds a
few hundred tokens anyway (both read every layer's experts once), but a round with under ~100 new tokens
goes from 2.7-4 s to 10.4 s, since re-feeding from the head reads them all. The snapshot path loses its
snapshot when a reply's text before its tool call is only a newline (that turn re-renders as different
tokens) and re-feeds from the head, up to 6,099 tokens and 24 s, where exact keeps its point. Note that the
cold prefill with the cache on (cut at the head) is not the cache-off prefill (one cut per chunk from the
start): those two differed in 10 of the 18 rounds, so exact matches the former, not the latter.

### Several agents at once (`LUMEN_JOINT_PREFILL`, on by default)

The server serves one request at a time. When others are waiting, each waiting agent round that extends a
conversation the prefix cache holds (a tools request) is fed together with the one being served: one pass
over the layers feeds them all, so each layer's experts are read from the SSD once instead of once per
request. Each request still gets its own feed, from its own snapshot and cut into its own chunks, so its
reply is the one it gets alone. It takes the result only if, when its turn comes, its sequence is still the
untouched fork of that snapshot; otherwise it computes its own, and the result fed ahead is dropped. Up to
8,192 tokens are fed together, and only as much as the memory plan holds without dropping anything.
`LUMEN_JOINT_PREFILL=0` feeds each request on its own. Both OpenAI-format (`/v1/chat/completions`) and
Anthropic-format (`/v1/messages`) requests are fed ahead, streamed or not; requests with images are not
(they do not use the prefix cache).

Measured with the three 6-round agent tasks above sent at once (one second of tool time between a reply and
the next request; 2.9 GB pool, greedy, streamed):

| | 3 sessions | Mean wait for the first token | Replies that differ from serving one request at a time |
|---|---|---|---|
| One request at a time | 623.6 s | 25.5 s | (the reference) |
| Three at once, `=0` | 609.0 s | 88.1 s | 0 of 18 |
| Three at once (default) | 530.1 s (-13%) | 76.2 s | 0 of 18 |

The wait includes the time a request spends queued behind the others. Without joint feeding, three at once
is barely faster than one at a time: the server does the same work, only without the second between rounds.
Joint feeding is what removes work: eight times two waiting rounds were fed together, and seven of those
pairs took 20-29 s against 30-38 s apart (about 10 s saved each); two short rounds (74 and 58 tokens) took
4.9 s against 7.2 s apart. Prefill took 77 s less in all; decode is the same (4.8 tok/s).

Short feeds fed together each take the expert pool, as they would alone: staging a whole layer for them
(as a long prefill does) made that same pair take 11.4 s. And a request whose result was fed ahead plans
no more memory for it, since the result is in memory already: counted again, it released the agent's
system-prompt head on a busier machine, and that conversation's next round prefilled cold (60 s).

## Which expert leaves the pool

When a layer needs an expert that is not in the pool, another one has to give up its slot. The default,
`bias`, keeps a decayed hit count per slot and learns, per layer, which expert tends to follow which at the
next token ("expert 17 at token t was followed by expert 203 at token t + 1"). It evicts, from 64 slots
sampled at random, the one with the lowest count plus predicted-next score. It costs about 2 µs per layer
call and 25 MB. `gclock` is plain CLOCK with a 2-bit counter and `clock` is plain CLOCK.

Chosen by replaying routing traces of 18 real sessions (prose, code, Korean, tool-calling agents,
multi-turn chat, an 8K-token document, reasoning) through a model of the pool that reproduces the
engine's hit/miss decisions exactly (0 differences in 15 million), then checked on the real server:

| Pool | Hit rate, `clock` → `bias` (3 sessions) | Misses | Decode speed, 300 tokens, N=9, `bias` vs `clock` (default I/O mode) |
|---|---|---|---|
| 4 GB | 52.8% → 57.6% | −10% | +3.9% (3.7 σ) |
| 6.7 GB | 64.2% → 68.6% | −12% | +11.1% (11.7 σ) |
| 19 GB | 88.2% → 89.9% | −14% | +3.4% (not significant) |

At 6.7 GB the multi-turn session gained 13–18% per turn. The first token also comes sooner (−5% to −10% at
4 and 6.7 GB). The text is identical for every policy and every pool size. FIFO, round-robin and random
evict 4–7 points worse than `clock` (a token re-asks 34% of its experts at the very next token, so
recency matters). A plain frequency count (LFU with aging) was 16 points worse at the smallest pool and
only 1.6 points better than `clock` at 19.8 GB. Admitting the prompt's experts to the pool after a prefill, bypassing the
pool for big calls and a shipped popularity table gained nothing worth their complexity. At 19 GB `bias` and
`gclock` gain about the same.

**Exactness.** The experts' output must not depend on where in the pool they sit. MLX's sorted `gather_qmm`
changes kernel when a call has at least 4 rows per expert of the tensor it gathers over, and the pool path
gathers over the whole pool, so a call of 205 or more rows used to round differently at every pool size. Such
calls (long prompt chunks) now take the staging path, which gathers over one layer exactly as the resident
model does; this can change the text of a long prompt compared with earlier builds, and it makes the output
the same for every pool size and policy. The check is `cargo xtask offload-check` (it runs the tests in
`offload/exactness_tests.rs`); run it after every MLX upgrade, since the threshold is an MLX internal.

## Reading the next layer's experts ahead (`LUMEN_MOE_READ_AHEAD`, on by default)

While a layer's experts compute, the next layer's router is asked which experts it will want, from the streams
this layer already has, and those of its 8 favourites that are not in the pool are queued to be read into it, best
first. The next layer usually finds them there. The guesses are read one at a time, behind every read a layer is
waiting for, and the next layer waits only for the ones it asks for: a wrong guess that has not started is dropped
unread, and one that has finishes behind the layer's back. Prompt chunks are not read ahead: they stream whole
layers through the staging regions already.

Up to v0.23.0 the next layer waited for every guess, right or wrong, and the first 3 missing of its 10 favourites
were read at once. The change is worth, on Qwen4-35B-A3B (36 GB M3 Max, through the server, direct reads, the same
replies in each case):

| Pool | SSD | v0.23.0 | Now | Change |
|---|---|---:|---:|---:|
| 4 GB | held to 3 GB/s | 10.4 | 13.9 | +33% |
| 4.6 GB | 6.5 GB/s | 20.1 | 22.7 | +13% |
| 8 GB | 6.5 GB/s | 27.3 | 30.1 | +10% |

(tok/s, mean over 6 prompts of 96 tokens in the first row and 8 of 128 in the others, each prompt the median of 3, 6
and 4 server launches a side.) About half of what is read ahead is used now, 40% before.

The table below is Flash-Next's own, against no read-ahead at all, and was measured with the earlier behaviour; the
new one has not been measured on that checkpoint. On a 36 GB M3 Max through the server: off, on, on, off, each with the four setups forward and back, warm
rounds of three prompts × 160 tokens, the pool exactly as asked. 15 GB is 4 runs per side (3 for the checkpoint +
draft head off, one run left out for swapping), 6.7 GB is 8.

| Pool | Setup | Off | On | Change | Hit rate |
|---|---|---:|---:|---:|---|
| 15 GB | checkpoint | 10.4 | 11.9 | +14.6% | 80.6% → 88.2% |
| 15 GB | checkpoint + draft head | 11.4 | 13.4 | +17.3% | 76.5% → 84.6% |
| 15 GB | `3,64,top` copy | 13.5 | 14.4 | +7.1% | 85.2% → 90.9% |
| 15 GB | `3,64,top` + draft head | 13.8 | 16.3 | +18.5% | 83% → 88% |
| 6.7 GB | checkpoint | 7.3 | 8.0 | +10.7% | 66.5% → 79.8% |
| 6.7 GB | checkpoint + draft head | 7.6 | 8.6 | +13.8% | 59.4% → 74.2% |
| 6.7 GB | `3,64,top` copy | 9.1 | 10.4 | +14.2% | 71.8% → 83.2% |
| 6.7 GB | `3,64,top` + draft head | 9.2 | 10.7 | +15.9% | 65.2% → 76.5% |

Every change clears two standard errors but the checkpoint at 6.7 GB (+0.78 ± 0.83 tok/s; its quieter half alone
gave +17%). The SSD reads about 20% more in all, and the time to the first token is within ±2% at 6.7 GB and up to
+4.5% (2.16 → 2.25 s) for the copy at 15 GB.

The text is the same with it on and off: only which experts are in the pool changes, and the replica tests check
the logits bit for bit through prompts, single steps and verify passes. With the draft head the server picks
drafting or plain steps by measured speed, so a faster step can change which tokens go through a two-row verify,
and a verify rounds a little differently; one of three replies changed that way at the checkpoint, as it can with
any change in speed. `LUMEN_MOE_READ_AHEAD=0` turns it off.

## Estimating the speed on your Mac

A token costs a fixed part plus the SSD reads for the experts that are not in the pool:

- **Fixed:** the GPU streams about 4.9 GB per token (the 1.3 GB of experts it uses plus the 3.6 GB of
  resident weights), so about `4.9 GB ÷ memory bandwidth + 24 ms` (the 24 ms is dispatch and sync; it is
  the least certain constant, ±10 ms, and the predictions barely move with it).
- **Reads:** the experts missing from the pool, `(1 − hit rate) × 1.3 GB`, at the SSD's random read speed
  times 0.63 when reading the shipped shards or 0.72 with the expert pack. The hit rate rises with the
  pool (default eviction, first 300 tokens; longer sessions warm up and do better): 0.48 at 2.8 GB,
  0.55 at 4.2 GB, 0.66 at 6.7 GB, 0.75 at 10 GB, 0.83 at 15 GB, 0.87 at 19.8 GB.

The app measures the two inputs (Tuning → Flash-Next → *Measure this Mac*: the GPU's memory bandwidth in
about a second with `lumen-server --measure-memory-bandwidth`, and the SSD with the Doctor's read probe)
and then estimates the speed for the pool you chose. Until both are measured the card shows only the
table below as a reference, never as a promise. On the Mac it was calibrated on (an M3 Max with 36 GB:
281 GB/s memory, 6.6 GB/s SSD, direct reads) the formula reproduces the twelve measured speeds within 4%;
on other Macs it is an estimate, not a measurement, and the hit-rate curve is the part it cannot know.
Measure with the server stopped and nothing else busy, since a decode or another GPU job shares the GPU
and the SSD and can make the reading come out lower (three runs on an idle Mac here read 281–282 GB/s).
Reference speeds (tokens/s, expert pool set explicitly, direct reads, 300 tokens of prose):

| Pool | Shards | Pack |
|---|---|---|
| 2.8 GB (the floor) | 4.7 | 5.4 |
| 4.2 GB | 5.6 | 6.1 |
| 6.7 GB | 6.7 | 7.2 |
| 10 GB | 8.1 | 9.0 |
| 15 GB | 10.4 | 11.2 |
| 19.8 GB | 12.0 | 13.0 |

These are the uniform build's, measured before read-ahead existed (it adds 7–18%, see above). Serving
the mixed build's 3-bit copy (`3,64,top`) the card uses a model and table of their own, measured on the
same Mac with read-ahead on: a token streams 6.2 GB (the mixed build's 5.1 GB of resident weights plus
1.0 GB of copy experts), the fixed part is `6.2 GB ÷ memory bandwidth + 33 ms`, and the reads go at 0.61
of the SSD's random speed, read-ahead included. Those two constants are a straight-line fit of the
measured time per token against the measured miss bytes; it lands within 3% of five pools and 6% of
4.2 GB. Each pool was run on three fresh servers (two at 18 GB, where one grew swap). The speed is the
second round of three prompts × 160 tokens (code, math, a Korean agent turn), with the pool set
explicitly and no draft head. The hit rate is the copy's own, read-ahead counted. The first round, while
the pool fills, ran 1–9% slower:

| Pool | 3-bit copy | First round | Hit rate |
|---|---|---|---|
| 2.21 GB (the floor) | 8.4 | 7.6 | 0.735 |
| 4.2 GB | 8.8 | 8.8 | 0.800 |
| 6.7 GB | 10.8 | 9.9 | 0.844 |
| 10 GB | 11.6 | 11.2 | 0.883 |
| 15 GB | 13.3 | 12.8 | 0.918 |
| 18 GB | 14.1 | 13.3 | 0.933 |

With `LUMEN_MOE_IO_MODE=auto` on a Mac that has more than 12 GB to spare, the OS page cache holds
experts too and can make a small pool run faster than these numbers (a 4 GB pool even outran 6.7 GB
there); a 16 or 24 GB Mac has little to spare, which is why the reference uses direct reads.

## Images (`LUMEN_VISION=1`)

The checkpoint carries an image tower (the Qwen 3-VL tower lumen already runs for Qwen 3.6: 27 blocks,
patch 16, 2x2 merge). With `LUMEN_VISION=1` the server loads it (0.9 GB, counted in the memory plan, so
the expert pool is that much smaller) and accepts images in OpenAI `image_url` and Anthropic `image`
blocks. Without it nothing changes: the tower is not loaded and text output is the same, bit for bit.

An image becomes its own run of placeholder tokens (one per 32x32 pixels after resizing, 16 to 1,024 per
image, `LUMEN_VISION_MIN_IMAGE_TOKENS` / `LUMEN_VISION_MAX_IMAGE_TOKENS`), whose embeddings the tower's
features replace before the four residual streams are formed. Its pixels are normalized as the
checkpoint's `preprocessor_config.json` says. The prompt takes 3-D rotary positions (time, height, width)
in the attention layers and in the sparse indexer, which places each block of keys at its first token's
position; the reply decodes on from there. A request with an image starts from a fresh state: the prefix
cache, joint prefill, the disk tier and the draft head are keyed on text and stay out of it.

Measured on this Mac with a generated test image (a red circle, a blue square, "LUMEN 42"): the reply
named all three, in 14 s for a 334-token prompt, and again with an 11K-character document before it
(3,833 tokens, past the indexer's 2,048-token budget) in 15 s.

### The converted Qwen4 35B-A3B

The converted 35B-A3B (README, "Qwen4 35B-A3B": three builds to download, or your own) carries the same tower.
`scripts/convert_qwen4.py` writes it untouched in BF16 as `vision.safetensors` beside the shards, outside the weight index, and puts
`vision_config` and the three token ids in `config.json`; `--vision-only SOURCE OUTPUT` adds it to a
checkpoint converted before (its shards are not touched), `--no-vision` leaves it out. The new file is part
of what an expert pack and a low-bit copy are tied to (below), so make those after the tower is in the
folder, or again if you add it later: the server ignores a pack made without it, and refuses to start with
`LUMEN_QWEN4_EXPERT_COPY` set to a copy made without it. With `LUMEN_VISION=1`
the server loads it (`[qwen4_exp] vision tower loaded (0.89 GB)`, counted in the memory plan) and takes
OpenAI `image_url` and Anthropic `image` blocks. Without the flag an image request is a 400 that names it,
and the text path is untouched: the same greedy 80 tokens, md5 equal with the flag off and on. Bytes that are
not an image, or over the size limits, are a 400 too.

An image is `<|vision_start|><|image_pad|><|vision_end|>` inside its message, as the checkpoint's own chat
template renders it, and expands to one placeholder per 32x32 pixels after resizing (16 to 1,024 per image;
the resize rounds a half to the even multiple, as the processor it follows does, so 1280x720 is 704x1280 =
880 tokens; the rule is shared with Qwen 3.6 and Flash-Next above, whose tokens for a side that is an exact
half multiple of 32 change with it: that same 1280x720 was 736x1280 = 920 tokens before). Its pixels are normalized with CLIP's constants, not the 0.5 / 0.5 of the upstream
`preprocessor_config.json`, which the converter does not copy: on 96 images of random five-letter codes the
same weights read 80 exactly with CLIP and 51 with 0.5 / 0.5. The tower agrees with the reference
implementation (mlx-vlm's Qwen3-VL tower, run by `scripts/golden/qwen_vision_ref.py` on the pixels
`examples/qwen_vision_dump.rs` writes) to the noise of bf16: mean cosine 0.999 per token, a relative error of
0.03, the same as the reference's own bf16 against float32. Rotary positions, the indexer and the restrictions
on a request with an image are as for Flash-Next above.

Measured on the 36 GB M3 Max with every expert resident: a 1,792x1,792 image (1,024 tokens, 1,063 in the
prompt) is read and answered with 7 tokens in 2.4-2.6 s; MLX's peak went from 20.75 GB to 21.52 GB and the
active memory came back to 20.63 GB (the tower's 0.9 GB is in both). Three 1,024-token images (3,126
tokens, past the indexer's budget) came back as the three codes they showed, in order, in 7.4 s, and the
same at a prefill chunk of 128. A chunk size changes greedy text slightly on any prompt (a text-only one
too; each setting repeats itself exactly), so an image reply is not word for word the same across chunk sizes.

## A reply stuck in a loop

Sampled replies of the 4-bit 35B-A3B builds sometimes fall into a loop: one word or character, and nothing
else until the token limit. Of 1,374 kept texts of three builds four did, after 27 to 305 good tokens; three
others repeated themselves for up to 98 tokens and came out again. The server ends a reply once the same block
of tokens has come more than 512 times in a row with nothing changed. All four were stuck on a block of one or
two tokens, which takes 13 or 26 s at 40 tokens/s.

The count is that high because good replies repeat too when they are asked to: a line two hundred times, a
table of 512 equal entries. It counts rounds and not tokens for the same reason: asked for them, the model
wrote 801 tokens of equal rows for a 16 x 16 matrix of zeros and 1,299 for a C array of 256 zero bytes. The
n-gram count that guards Gemma 4 (`LUMEN_RUNAWAY_NGRAM`, `LUMEN_RUNAWAY_NGRAM_MAX_REPEATS`) would cut both, and
a product of decimals, a price list and a run of percentages among the kept answers as well, so it is not used
here. None of the other kept texts came nearer than a fifth of the limit.

What the guard gets wrong: more than 512 equal entries in one unbroken run are ended too, even when they were
asked for (600 zeros in one list stop after 513). `LUMEN_RUNAWAY_DETECT=0` lets them through. A loop on a longer
phrase has to come round as often, so it mostly reaches the token limit first, and a loop that changes
something each time round (a number that counts up) is not caught.

Every Qwen model is guarded by the same rule: Qwen 3.5, 3.6, 3.8, Flash-Next and Qwen4 decode in the same loops.
How often the others get stuck by themselves has not been counted; the counts above are Qwen4's. Asked for one
syllable two thousand times, Qwen 3.6 35B-A3B and Qwen 3.8 27B (with its draft head) ended after 513 to 536 tokens
on every route. Replies that repeat because they were asked to came out word for word as before (3.8 with the draft
head off: with it on, a sampled reply differs from run to run). Flash-Next runs the loops Qwen4 does and was not run
for this.

The log says `[runaway] seq N aborted at T tokens: stuck on a block of B tokens`. The reply reports `stop`
(`end_turn`), so that an agent does not ask for the rest of the loop. It reports `length` (`max_tokens`) when it
holds nothing whole yet: a loop inside the reasoning, a tool call or a `response_format` value. So does a run
of the same whole call, or an agent would make that call 513 times.

## Options

| Variable | Default | What it does |
|---|---|---|
| `LUMEN_MOE_EXPERT_CACHE_GB` | `auto` | Size of the expert pool: `auto`, or a size such as `4g`, `8GB`, `12.5g`, `512m` (a plain number is GB). `auto` takes what the GPU's working set (or what other apps leave free at load, when that is less) leaves after the resident weights (sized from the checkpoint: 5.1 GB on the mixed build, about 3.0 GB on the uniform one, the token embedding read from disk) and the prefill reserve. A size that does not fit beside them (at the longest prompt the plan allows) is lowered to what does, and the log says so; a shorter `LUMEN_MAX_PROMPT_TOKENS` makes room. Measured on a 36 GB M3 Max with the pack and direct reads, 300 tokens: 4.2 GB 6.1 tok/s, 6.7 GB 7.2, 10 GB 9.0, 15 GB 11.2, 19.8 GB 13.0. |
| `LUMEN_QWEN4_RESIDENT_EXPERTS` | on | Hold every expert as a resident weight, with no pool and no routing readback, when the GPU's working set has room for all of them, planned within the working set even when other apps hold the memory now (they are compressed or swapped). `0` serves from a pool sized to the memory free at load. See How the memory is planned. |
| `LUMEN_QWEN4_HC_KERNELS` | on | Run the hyper-connection mix of a one-row decode step as three Metal kernels, bit for bit what the MLX ops give. `0` restores the ops. See The hyper-connection kernels. |
| `LUMEN_QWEN4_GDN_KERNELS` | on | Run the gated-delta mixer of a one-row decode step as four Metal kernels around the recurrence, bit for bit what the MLX ops give. `0` restores the ops. See The gated-delta mixer kernels. |
| `LUMEN_QWEN4_ROUTER_KERNELS` | on | Run a layer's router (gate logits, softmax, top eight, renormalised scores) of a one-row decode step as two Metal kernels, bit for bit what the MLX graph gives. Needs `LUMEN_NATIVE_FUSED_MOE_ROUTER`. `0` restores the graph. See The router kernels. |
| `LUMEN_QWEN35_PREFILL_CHUNK` | 1024 (512 under 11 GB) | Tokens per prefill chunk. Prefill speed does not depend on it; its activations come out of the pool. |
| `LUMEN_MAX_PROMPT_TOKENS` | 16384 (8192 under 11 GB) | Longest prompt; the KV cache for it is planned out of the pool. |
| `LUMEN_MEMORY_LIMIT_GB` | 32 | Cap on MLX's memory in GiB; the pool is planned within it. |
| `LUMEN_MEMORY_PLAN_RECLAIMABLE` | on | Plan the pool within what is free at load: this process, free, file-backed and purgeable pages, less 2 GB or 5% of RAM (see What other apps hold). MLX's memory limit is lowered to the same figure. `0` plans from the working set alone, and the system makes room by compressing and swapping other apps. A load that holds every expert resident (above) plans that way whatever this says. |
| `LUMEN_MOE_EVICTION` | `bias` | Which expert leaves the pool when it is full: `bias` (learned, see below), `gclock` or `clock`. Never changes the output. |
| `LUMEN_MOE_READ_AHEAD` | on | Read up to 8 of the next layer's likely experts into the pool while a layer computes, one at a time and behind the reads a layer waits for. Never changes the output. See above. |
| `LUMEN_MOE_IO_MODE` | `auto` | `direct` bypasses the page cache for expert reads, `buffered` uses it, `auto` uses it while the machine has more than 12 GB of memory to spare. |
| `LUMEN_MOE_IO_LANES` | 32 | Reader threads (1–64). |
| `LUMEN_MOE_PACK` | `auto` | The contiguous expert pack: `auto` uses `experts.lpack` when it is next to the weights, `off` never does, `build` makes it first. See below. |
| `LUMEN_QWEN4_EXPERT_COPY` | off | Serve the experts from a low-bit copy, such as `3,64,top`. Faster at the same memory; replies differ from the checkpoint's. See the last section. |
| `LUMEN_QWEN4_MTP` | `off` | The draft head for speculative decoding: `off`, `auto` (use it when installed, with a speed governor) or `on` (the same, but refuses to start without the head). See below. |
| `LUMEN_QWEN4_MTP_FLOOR` | 0.4 | Share of drafts a conversation must keep getting accepted to keep speculating. |
| `LUMEN_RUNAWAY_DETECT` | on | End a reply that is stuck in a loop (see above). `0` lets it run to the token limit. |

## Speculative decoding (the draft head)

The model ships a small extra layer (the MTP head) that guesses the token after next. lumen verifies
the guess with the full model in a two-token pass and keeps the extra token when the guess was right
(58–76% of the time in prose, 86–90% in code).

The head is a separate 1.5 GB file that the shipped weights leave out. Fetch it once:

```sh
python3 scripts/qwen4_mtp_fetch.py ~/.slotstream/models/qwen38-flash-next-gs64
```

That downloads only the head's tensors from a public conversion (about 1.5 GB, a couple of minutes),
and writes `mtp.safetensors` and `mtp.json` into the model directory. The server finds them there.

- The head's routed experts are held in memory beside the pool while they are at most a sixteenth of
  it (the pool gives up their bytes, so the total is the same; `LUMEN_QWEN4_MTP_HEAD_RESIDENT=0` serves
  them from the pool). Held, the head's layer is one graph with no routing readback: a draft takes 2.3 ms
  where from the pool it took 2.8 ms with the SSD's page cache warm and 4.7 ms with it cold (the head's
  experts are different tokens' every round). Beside a smaller pool, or with a low-bit copy, they are
  served from the pool like the trunk's and the head keeps only about 50 MB resident.
- **The verify pass costs 1.28 plain steps on a 12 GB pool** (35.7 ms against 27.9; it was 1.45 before the
  hyper-connection, gated-delta and router kernels took a verify block of two rows, one row's arithmetic
  each, bit for bit). Rounds of oracle drafts, so every draft is accepted, on the experimental head: 19.4
  to 20.4 ms a token against 27.1 to 27.6 plain (a round is a 2.3 ms draft, a 35.5 ms verify and 0.6 ms
  to settle the head). At the 82% acceptance measured on the same head that projects to 1.29 times a plain
  step's speed on that pool. Reading the gated-delta in-projections' weights once for both rows took a further
  0.9 ms off the pass (34.5 to 33.6 ms, three processes each, interleaved; a plain step 26.3 to 28.0 ms), and
  running both rows' recurrence in one launch (the state after the first row comes out of the same kernel, bit
  for bit what a launch of its own writes, and the ten per-row slices and the concatenation around two launches
  are gone) another 1.2 ms (33.5 and 33.2 to 32.1 and 32.1 ms, two processes each, interleaved: 1.24 to 1.29 plain
  steps down to 1.21 to 1.23).
- **On the server, with that head and the whole expert bank held in the pool** (greedy, `LUMEN_QWEN4_MTP=on`,
  `LUMEN_QWEN4_MTP_FLOOR=0`; the acceptance is the server's own count, at every 512 rounds): 83.0% of drafts
  accepted over the first 512 rounds of 1,800 tokens of code (84% at 1,536 rounds), 64% over 1,024 rounds of
  English prose and 58–60% over 1,024 rounds of Korean prose. Code ran 41.0 and 43.6 tokens/s on a fresh server
  against 38.8 and 35.8 plain, and 46.2 and 42.7 on a second request against 40.4 and 40.3 (1.06 to 1.22
  times over the four pairs of launches). A round there is a 2.3 ms draft and a 36–37 ms verify, which is
  1.4–1.5 plain steps of about 25 ms
  because with every expert held a plain step got cheaper (it was 27.9 ms at 12 GB) and the verify did not. The
  governor starts the first rounds cold (it measured 100 ms a token with drafts against 43 plain, switched
  off, and switched on again at 21 against 27), so a 600-token run gains less than a long one.
- **With every expert resident the head does not pay, so the head keeps the pool path.** Tried: the same checkpoint
  with all 18.1 GB held (no pool, no routing readback) and the head loaded beside them. A plain step is 14 ms
  (62-72 tokens/s over four runs); a round is a 2.2 ms draft and a 22.5 ms verify (1.6 plain steps, against 1.4 on the
  pool path) for 1.85 tokens at 85-86% acceptance on code, which is 13.4 ms a token. The measured server runs gave 66-71
  tokens/s with the head against 61-72 without, inside the noise of two launches of the same configuration, and
  the governor mostly had nothing to win. Not adopted: a verify pass would have to cost about 1.2 plain steps there.
- **What it buys here is little, so it is off unless you ask for it.** A verify pass needs about twice
  the experts of a plain step, and expert reads are what limits decode, so drafting saves only the GPU
  part of one step. Measured on a 36 GB M3 Max with the pack and direct reads (median of three 400-token
  runs, tokens/s, `off` → `auto`):

  | Pool | Prose | Code |
  |---|---|---|
  | 4.2 GB | 6.16 → 5.89 (−4.4%) | 6.48 → 6.74 (+4.0%) |
  | 6.7 GB | 7.38 → 7.15 (−3.1%) | 8.03 → 7.85 (−2.2%) |
  | 19.8 GB | 13.12 → 12.95 (−1.3%) | 13.44 → 13.30 (−1.0%) |

  The mean is −1.1% and the best case +4%. For code the governor stayed on and each round cost 1.8–2.0
  plain steps for 1.9 tokens, which is break-even; for prose the draft was accepted too rarely, so the
  governor mostly stayed off and its calibration and probe passes cost 1–2.5%.
- On a low-bit copy of the experts it pays: reads are the part drafting cannot save, and a copy has fewer
  of them. At a 6.7 GB pool the head adds 4% on the checkpoint, 13% on a 3-bit copy and 16% on a 2-bit
  one (see the last section).
- A governor measures milliseconds per token with and without drafts, on this machine with this text,
  and speculates only while that is clearly faster (it switches on below 0.95 of the plain time and
  off above 1.02); it looks at the other mode every few hundred tokens. Machines whose reads are
  slower or faster than this one's settle where it is better.
- **Making the verify rows exact cost 0.8 ms.** Running the shared expert's projections through the row-exact
  kernels (its gate and up in one launch) and the attention one query at a time took a verify pass from 33.07
  to 33.87 ms on a 12 GB pool (+2.4%; six runs each, interleaved, on a machine at load 11 to 13); a plain step
  is unchanged.
- **Greedy text is the plain text, byte for byte.** A verify pass computes each of its two rows as the
  decode step it stands in for: the matvec, hyper-connection, gated-delta and router kernels, the shared
  expert (its gate and up in one launch, its gate and down a row at a time) and the attention (the two
  query rows attend one at a time over their own keys, because MLX runs two queries with another kernel
  than one at 1,024, 1,025 and 8,193 keys) read the same bits a plain step does. On the real checkpoint
  every verify row equals its plain step (96 of 96), and the runner with the head on, walked 2,600 tokens
  of code through the contexts of 1,024 and 2,048 (where the indexer starts masking), held the plain
  walk's state and token after every call. The server's text over 1,800 tokens of code, 1,200 of English
  prose and 1,200 of Korean prose matched the plain server's text in all three (greedy, `LUMEN_QWEN4_MTP=on`,
  `LUMEN_QWEN4_MTP_FLOOR=0`). So the governor, which switches by measured speed, changes how fast the
  text comes and not the text. It holds while `LUMEN_NATIVE_DECODE_QMV_ROWS` is on, as it is by default;
  with it off MLX picks its own kernels for two rows and the text can differ from the plain text. Only
  greedy requests were compared.
- Requests with a repetition, presence or frequency penalty, or under a grammar (tool calls,
  `response_format`), take plain steps.

## The expert pack

In the checkpoint an expert is nine ranges in nine tensors; a miss is nine scattered reads. The pack
rewrites the same bytes as one 2.7 MB record per expert, so a miss is one read. It costs another
68 GB of disk and is made once (49 s on an internal SSD):

```sh
lumen-server --pack-experts ~/.slotstream/models/qwen38-flash-next-gs64
```

or start the server with `LUMEN_MOE_PACK=build` and it builds the pack first if there is none.
Measured on a 36 GB M3 Max (median of three 300-token runs, direct reads, tokens/s, shards → pack, text
identical): 6.7 GB pool 6.69 → 7.15, 10 GB 8.06 → 8.96, 15 GB 10.39 → 11.15, 19.8 GB 11.96 → 12.95. A pack made for other
weights, or one cut short by an interrupted copy, is ignored and the shards are read as before.
Delete `experts.lpack` to get the disk back.

## A low-bit copy of the experts

The pool holds more experts when each one is smaller, so fewer are read from the SSD. A copy keeps the top
bits of every routed expert's codes, and the draft head's. **It is a different model, so it is off unless you
ask for it:** replies differ from the checkpoint's.

```sh
lumen-server --build-expert-copy path/to/checkpoint 3,64,top
LUMEN_QWEN4_EXPERT_COPY=3,64,top LUMEN_QWEN4_MTP=auto lumen-server
```

`--build-expert-copy` keeps a copy that is already there and reads back, and builds it again when it does
not. The `qwen4_exp_lowbit_pack` example builds the other recipes (`lsq`, `minmax`, `topfit`, `pick4`) too.

The copy goes next to the weights as `experts.3b64.top.lpack` (54 GB, a few minutes; 39 GB at 2 bits). The
memory plan reads the copy's size, and persisted state is kept apart from the checkpoint's. A copy that holds no
draft head serves without drafts. Delete the file to get the disk back.

The desktop app builds it on request (Tuning → Flash-Next → *Build the 3-bit copy*; 56 GB free, the server
stopped) and from then on serves it, unless the card's copy setting is *Off*. It never names a copy that is
not complete, which the server would refuse to load. The Doctor's *Flash-Next 3-bit expert copy* row says
whether one is there and served.

`--recipe lsq` fits each group again by least squares. It gives a better signal-to-noise ratio and a worse copy:
it clips the tails, and agreement does not follow that ratio. At 3 bits it agrees 95.81% with a natural-text KL
of 0.148, against 96.21% and 0.096 for `top`.

Measured on a 36 GB M3 Max with other work running (load 2–8). Tokens/s are warm rounds of three prompts,
160 tokens each, direct reads; agreement is how often the copy picks the checkpoint's token at the same
history, over 7,040 positions of the checkpoint's own replies. Two rows of the checkpoint against one agree
99.75%, which is the ceiling of that measure.

| | Agrees | Long prompts (6–9K) | 6.7 GB pool | + draft head | About 14 GB pool | + draft head |
|---|---:|---:|---:|---:|---:|---:|
| Checkpoint, 4 bits | 100% | 100% | 7.3 | 7.6 | 10.2 | 10.5 |
| 3 bits, `top` | 96.21% | 93.67% | 9.1 | 9.6 | 13.0 | 14.1 |
| 2 bits, `lsq` | 89.49% | 83.67% | 11.7 | 13.5 | 16.4 | 17.4 |

The 14 GB column comes from the runs that got 13.3–15.0 GB: the server lowers a requested pool to what is free
at load, so check the `expert bank` line of its log before reading a speed against a pool size. These speeds are
without reading ahead; with it, `top` + the draft head gives 10.7 at 6.7 GB and 16.3 at 15 GB (see Reading the
next layer's experts ahead). At 2 bits, `top` agrees 90.80% (86.33% on long prompts). With reading ahead on, it
ran 14.8 alone and 16.2 with the draft head at 6.7 GB, and 18.4 and 21.5 at 15 GB; 3-bit `top` ran 9.9 and 11.1,
and 14.4 and 16.9, in the same runs (six a side, load 2–5).

- **3 bits holds up on tasks.** Over 80 GSM8K problems it got 78 right against the checkpoint's 77, and over 54
  rounds of tool use it made 0 syntax and 2 schema errors in 60 calls against 0 and 4 in 71. All 267 differences
  in agreement are close calls: the checkpoint's top token never led by 2 logits or more where the copy picked
  another.
- **2 bits does not, on this build.** It picks another token at about 10% of positions, some of them confident
  ones, and it was not put through the task checks here. On the mixed 4/8-bit build it was, and held up: see the
  next section.
- **Inside one long text a copy can drift.** Fed a long document as raw text, a 3-bit `lsq` copy followed the
  checkpoint on seven documents and left it on one, KL 1.11 against about 0.1: the error sits in the recurrent
  state of the linear attention layers and stays there to the end of the text. `top` holds better on the same
  text, KL 0.27, and is not free of it. The next user turn cleared it in the one case tried, and the reply agreed
  as usual (93%). A very long single reply has not been measured.
- **Correcting a copy where it is unsure does not bring it to the checkpoint.** Running a position again on the
  checkpoint's experts when the copy's top two are close (`qwen4_exp_quant_quality correct`) fixed about a
  quarter of the corrected tokens and broke 7–10% that the copy had right, because the state before them is the
  copy's. 2 bits went from 90.80% to 93.35% with 14% of positions corrected, 3 bits from 96.21% to 96.51% with
  3%, and both ran 12–18% slower than 3 bits alone at the same memory (without the draft head). For agreement
  closer to the checkpoint, use more bits or the checkpoint itself.
- **Choosing each group's four levels does not help 2 bits either.** `pick4` keeps, per group of 64, the four
  of the checkpoint's 16 codes that leave the least weight error, the way some 2-bit formats pick their levels
  per block. It agreed 90.36% (86.32% on long prompts) against 90.80% for `top`, whose levels are fixed: the
  same, within the measure, though its weight error is the lowest of the 2-bit copies. The best fit pulls a
  group's few extreme weights in toward the rest, and it missed twice as many tokens the checkpoint was sure
  of. Both copies miss mostly the same positions. `pick4` is stored at 4 bits so the checkpoint's kernels
  serve it (`4,64,pick4`, the checkpoint's size): it is a measurement, not a faster mode.

## The mixed 4/8-bit build

The same publisher's `pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit` keeps the routed experts at 4 bits and
puts the other 498 matrices (embeddings, attention, DeltaNet, the shared experts) at 8 bits. Its card gives it
+1.3% wikitext perplexity over the bf16 original, against +20.6% for the uniform 4-bit build this page is written
around. Most of what 4 bits costs this model is in the small weights every token reads, not in the experts.
lumen serves it as it is. It is 106 GB, 2.4 GB more than the uniform build, and those 2.4 GB stay in memory.

Its routed experts are the uniform build's, byte for byte. A pack or a copy is still tied to the shards it was
made from, so make them again in the new folder: 63 s for the pack, about 70 s for a 2-bit or a 3-bit copy. The draft head's two
files (`mtp.safetensors`, `mtp.json`) can be copied or linked across.

```sh
lumen-server --pack-experts path/to/mixed-4_8bit
lumen-server --build-expert-copy path/to/mixed-4_8bit 2,64,top
LUMEN_QWEN4_EXPERT_COPY=2,64,top MODEL_ID=path/to/mixed-4_8bit lumen-server
```

For the 3-bit copy, `3,64,top` in both places.

Measured on a 36 GB M3 Max, load about 2, reading ahead on. Perplexity is over 40,178 positions of five long
texts (Rust code, English documentation, Korean). Agreement is how often a build picks the mixed build's token at
the same history, over 7,067 positions of the mixed build's own replies. Tokens/s are warm rounds as above, and the
mixed build gets 2.4 GB less pool, so both use the same memory. Task checks are 80 GSM8K problems and 54 rounds
of tool use (calls, syntax errors, schema errors).

| | Perplexity | Agrees | 6.7 GB | + draft head | 15 GB | + draft head | GSM8K right / wrong / cut | Tool calls |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Uniform 4-bit | 3.921 | 91.37% | 8.97 | 9.55 | 11.78 | 13.18 | 77 / 1 / 2 | 71, 0, 4 |
| Mixed 4/8-bit | 3.469 | 100% | 7.27 | 7.99 | 10.72 | 11.02 | 78 / 1 / 1 | 61, 0, 0 |
| Mixed, 3-bit `top` copy | 3.570 | 96.18% | 9.46 | 10.01 | 13.01 | 15.12 | 79 / 0 / 1 | 61, 0, 0 |
| Mixed, 2-bit `top` copy | 3.837 | 91.69% | 11.85 | 11.14 | 15.30 | 16.29 | 79 / 0 / 1 | 60, 0, 0 |

The mixed build alone was measured in a separate run, against the uniform build at 9.00, 9.34, 12.22 and 13.40.
The 3-bit copy was measured in a third, beside the 2-bit copy at 11.16 and 15.30 without the draft head.

- **The mixed build is the better model and the slower one.** Its perplexity is 11.5% lower, and the two builds
  pick a different greedy token at 8.6% of positions (14.5% on prompts of 6–10K tokens). At the same memory it
  runs 0.81× at 6.7 GB and 0.88× at 15 GB: its 8-bit weights take 2.4 GB of pool and are read every token
  (how much each part costs was not measured).
- **With a 2-bit copy it is better and faster than the uniform build.** Its perplexity is 2.1% below the uniform
  build's, against +12.8% for the same copy on the uniform build. It ran 1.32× at 6.7 GB and 1.30× at 15 GB;
  best against best (with or without the draft head), 1.24× at both. The draft head costs it speed at 6.7 GB
  and pays at 15 GB.
- **A 3-bit copy keeps nearly all of the mixed build.** Its perplexity is 2.9% above the mixed build's and 8.9%
  below the uniform build's. It agrees 96.18% (95.12% on long prompts), as the 3-bit copy of the uniform build
  did with its own (96.21%). It ran 0.85× the 2-bit copy in the same run, and with the draft head at 15 GB as
  fast as the 2-bit copy without it. Against the uniform build, which was not in that run, that is about 1.05×
  at 6.7 GB and 1.10–1.15× at 15 GB.
- The task checks are small: one problem or a few calls either way is within what a rerun can move. The 3-bit
  copy named one file that does not exist, in 61 calls; no other build did.
