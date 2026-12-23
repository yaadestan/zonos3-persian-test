# From the Hugging Face Space Zyphra/ZONOS3-Small (Apache-2.0), revision 95a0e327: portable_lm.py; changes: runs without CUDA streams and graphs on a CPU.
"""ZONOS3-Small's language model in plain PyTorch, for GPUs the engine's ``sm_90a`` kernels do not run on.

``zonos3.lm`` needs Hopper; ZeroGPU hands out RTX PRO 6000 Blackwell slices (``sm_120``). This module runs the same
NVFP4 artifact with stock PyTorch operators: the math of ``zonos3.reference``, with recurrent state, a K/V cache, a
blocked delta rule for prompts and batched expert products.

One request decodes at a time, as ``B`` sequences in step: the request and its guidance twins (the same request without
one of its conditions). The twins' prompts differ; every row after them is shared.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from zonos3 import safetensors
from zonos3.config import ModelConfig
from zonos3.nvfp4 import E2M1_MAGNITUDES
from zonos3.refcomp import apply_rope, rope_table

# The default cuDNN attention plans every new length (up to 0.4 s each), and here every step has a new length.
ATTENTION_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
DELTA_BLOCK = 64  # prompt rows solved together by the delta rule
DIRECT_ROWS = 8  # up to this many rows, each routed (row, expert) pair gets its own copy of the expert's weights
EXPERT_CHUNK = 32  # experts dequantized at a time for longer inputs


def _code_table() -> torch.Tensor:
    """int64 [65536]: the four bf16 values of every pair of packed e2m1 bytes (low nibble first)."""
    magnitudes = torch.tensor(E2M1_MAGNITUDES)
    values = torch.cat([magnitudes, -magnitudes])
    codes = torch.arange(1 << 16)
    quads = torch.stack([values[(codes >> shift) & 15] for shift in (0, 4, 8, 12)], dim=-1)
    return quads.to(torch.bfloat16).contiguous().view(torch.int64).reshape(-1)


def _scale_table() -> torch.Tensor:
    """bf16 [256]: the value of every e4m3 byte."""
    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)


@dataclass(kw_only=True)
class State:
    """What ``B`` sequences carry between passes. Sequence ``b``'s keys fill ``[first[b], length)`` of the cache: they
    are right-aligned, so all sequences write their next key at ``length``.

    A one-row pass reads its row and position from ``row`` and ``cursor``, so that all its shapes and addresses are
    fixed: its second run is captured as a CUDA graph, which the later ones replay (dispatching a step's ~4000 operators
    from Python takes longer than running them)."""

    gdn: torch.Tensor  # fp32 [gdn layers, B, value heads, V, K]
    tail: torch.Tensor  # bf16 [gdn layers, B, 3, conv channels]: the last inputs of the causal convolution
    keys: torch.Tensor  # bf16 [attention layers, B, kv heads, capacity, head]
    values: torch.Tensor
    first: list[int]
    length: int
    row: torch.Tensor  # int64 [1, 11]
    cursor: torch.Tensor  # int64 [1]
    first_keys: torch.Tensor  # int64 [B, 1]: first
    stream: torch.cuda.Stream | None
    has_stepped: bool = False
    graph: torch.cuda.CUDAGraph | None = None
    hidden: torch.Tensor | None = None  # the graph's output

    @property
    def batch(self) -> int:
        return len(self.first)


@dataclass
class Prompt:
    tokens: torch.Tensor  # int64 [T, 11]
    context: torch.Tensor | None = None  # bf16 [G, D]: compressed audio rows ...
    context_rows: torch.Tensor | None = None  # int64 [G]: ... and the prompt rows they replace


class PortableLM:
    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor]):
        self.cfg = cfg
        self.w = weights
        self.gdn_index = {layer: i for i, layer in enumerate(cfg.gdn_layers)}
        self.attn_index = {layer: i for i, layer in enumerate(cfg.attn_layers)}

    @classmethod
    def load(cls, artifact: str | Path, device: str | torch.device) -> "PortableLM":
        """The NVFP4 artifact. Tables are built on the CPU and every tensor moves to ``device`` last, unmodified after:
        outside a GPU call, ZeroGPU only emulates CUDA."""
        artifact = Path(artifact)
        cfg = ModelConfig.from_params(json.loads((artifact / "config.json").read_text())["model"])
        weights = {
            "table.codes": _code_table(),
            "table.scales": _scale_table(),
            "table.rope": rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta),
        }
        for name in ("lm_dense.safetensors", "lm_experts_nvfp4.safetensors"):
            with safetensors.open(artifact / name) as file:
                for key in file.keys():
                    tensor = file.read(key)
                    weights[key] = tensor.view(torch.uint8) if key.endswith(".block_scale") else tensor
        for key in list(weights):
            weights[key] = weights[key].contiguous().to(device)
        return cls(cfg, weights)

    @property
    def rope(self) -> torch.Tensor:
        return self.w["table.rope"]

    # --------------------------------------------------------------------------------------------------- passes
    def start(self, prompts: Sequence[Prompt], capacity: int) -> tuple[State, torch.Tensor]:
        """Run the prompts; returns their state, with room for ``capacity`` rows after the longest, and the final hidden
        state [B, D] of each prompt's last row."""
        cfg, device = self.cfg, self.rope.device
        lengths = [int(p.tokens.shape[0]) for p in prompts]
        longest, batch = max(lengths), len(prompts)
        size = min(longest + capacity, cfg.max_seqlen)
        first = [longest - n for n in lengths]
        cache = (len(cfg.attn_layers), batch, cfg.n_kv_heads, size, cfg.head_dim)
        heads, head = cfg.gdn_v_heads, cfg.gdn_head_dim
        state = State(
            gdn=torch.zeros(len(cfg.gdn_layers), batch, heads, head, head, device=device),
            tail=torch.zeros(len(cfg.gdn_layers), batch, 3, cfg.gdn_conv_dim, dtype=torch.bfloat16, device=device),
            keys=torch.zeros(cache, dtype=torch.bfloat16, device=device),
            values=torch.zeros(cache, dtype=torch.bfloat16, device=device),
            first=first,
            length=longest,
            row=torch.zeros(1, cfg.n_codebooks + 1, dtype=torch.int64, device=device),
            cursor=torch.zeros(1, dtype=torch.int64, device=device),
            first_keys=torch.tensor(first, device=device)[:, None],
            stream=torch.cuda.Stream(device) if device.type == "cuda" else None,
        )
        rows = []
        for prompt in prompts:
            h = self._embed(prompt.tokens.to(device))
            if prompt.context is not None:
                h = h.index_copy(0, prompt.context_rows.to(device), prompt.context.to(h.dtype))
            rows.append(h)
        hidden = self._forward(state, torch.cat(rows), lengths, begin=list(first))
        return state, hidden

    def extend(self, state: State, rows: torch.Tensor) -> torch.Tensor:
        """Feed the same rows int64 [T, 11] to every sequence; returns the final hidden state [B, D] of the last one."""
        count = int(rows.shape[0])
        if state.length + count > state.keys.shape[3]:
            raise RuntimeError(f"the sequence is longer than its {state.keys.shape[3]} cached rows")
        begin = [state.length] * state.batch
        state.length += count
        if count == 1:
            state.row.copy_(rows)
            state.cursor.fill_(state.length - 1)
            return self._step(state)
        h = self._embed(rows.to(self.rope.device)).repeat(state.batch, 1)
        return self._forward(state, h, [count] * state.batch, begin=begin)

    def _step(self, state: State) -> torch.Tensor:
        if state.stream is None:
            return self._forward(state, self._embed(state.row).repeat(state.batch, 1))
        if state.graph is None:
            current = torch.cuda.current_stream(self.rope.device)
            state.stream.wait_stream(current)
            with torch.cuda.stream(state.stream):
                if not state.has_stepped:  # eagerly once: libraries set up their workspaces outside the capture
                    hidden = self._forward(state, self._embed(state.row).repeat(state.batch, 1))
                    state.has_stepped = True
                else:
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        state.hidden = self._forward(state, self._embed(state.row).repeat(state.batch, 1))
                    finally:
                        graph.capture_end()
                    state.graph = graph
            current.wait_stream(state.stream)
            if state.graph is None:
                return hidden
        state.graph.replay()
        return state.hidden

    def audio_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Soft-capped fp32 [B, 10, 4098]."""
        return self._cap(F.linear(hidden, self.w["head.audio"])).unflatten(-1, (self.cfg.n_codebooks, -1))

    def text_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Soft-capped fp32 [B, 41088]."""
        return self._cap(F.linear(hidden, self.w["head.text"]))

    def _cap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.cfg.loss_softcap
        return cap * torch.tanh(logits.float() / cap)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        w = self.w
        return (
            w["emb.audio0"][tokens[:, 0]]
            + w["emb.audio1"][tokens[:, 1]]
            + w["emb.text"][tokens[:, self.cfg.n_codebooks]]
        )

    def _forward(
        self, state: State, h: torch.Tensor, lengths: list[int] | None = None, begin: list[int] | None = None
    ) -> torch.Tensor:
        """The layers over the sequences' new rows packed as [N, D]; sequence ``b`` has ``lengths[b]`` of them, whose
        keys go to cache positions from ``begin[b]`` on. Without ``lengths``: one row each, at ``state.cursor``."""
        cfg, w, eps = self.cfg, self.w, self.cfg.norm_eps
        count, dim = h.shape
        step = lengths is None
        mask = None
        if step:
            positions = state.cursor - state.first_keys[:, 0]
            slots = torch.arange(state.keys.shape[3], device=h.device)
            mask = ((slots >= state.first_keys) & (slots <= state.cursor))[:, None, None]
        else:
            positions = torch.cat(
                [torch.arange(b - f, b - f + n) for b, f, n in zip(begin, state.first, lengths)]
            ).to(h.device, non_blocking=True)
        rope = self.rope[positions].unsqueeze(1)
        x = F.rms_norm(h, (dim,), eps=eps)
        # Attention residuals: the completed blocks, with their logits under every query (computed once per block).
        queries = w["queries"]
        bank = x.new_empty(count, cfg.n_blocks + 1, dim, dtype=torch.float32)
        logits = x.new_empty(count, cfg.n_blocks + 1, cfg.n_queries, dtype=torch.float32)
        blocks = 0

        def mix(partial: torch.Tensor, query: int) -> torch.Tensor:
            partial = partial.float()
            bank[:, blocks] = partial
            own = F.rms_norm(partial, (dim,), eps=eps) @ queries[query]
            scores = torch.cat((logits[:, :blocks, query], own[:, None]), dim=1)
            return torch.bmm(torch.softmax(scores, dim=1)[:, None], bank[:, : blocks + 1])[:, 0]

        for layer in range(cfg.n_layers):
            p = f"l{layer}."
            a_in = F.rms_norm(mix(x, 2 * layer), (dim,), w[p + "attn_norm"], eps=eps).to(torch.bfloat16)
            if cfg.is_gdn(layer):
                a = self._gdn_step(layer, state, a_in) if step else self._gdn_rows(layer, state, a_in, lengths)
            else:
                a = self._attention(layer, state, a_in, rope, mask, lengths, begin)
            if cfg.starts_block(layer):
                # mix() left x in the next free entry: it is a completed block now.
                logits[:, blocks] = F.rms_norm(bank[:, blocks], (dim,), eps=eps) @ queries.t()
                blocks += 1
                h = a
            else:
                h = x + a
            f_in = F.rms_norm(mix(h, 2 * layer + 1), (dim,), w[p + "ffn_norm"], eps=eps).to(torch.bfloat16)
            x = h + (self._experts(p, f_in) if cfg.is_moe(layer) else self._dense(p, f_in))
        out = mix(x, 2 * cfg.n_layers)
        if not step:
            out = out[(torch.tensor(lengths).cumsum(0) - 1).to(out.device)]
        return F.rms_norm(out, (dim,), w["out_norm"], eps=eps).to(torch.bfloat16)

    # ------------------------------------------------------------------------------------------ gated delta rule
    def _gdn_inputs(self, p: str, mixed: torch.Tensor, conv: torch.Tensor):
        """q, k [N, 12, 128] (unit length), v [N, 24, 128], log decay and write gate [N, 24], all fp32."""
        cfg, w = self.cfg, self.w
        qk, head, heads = cfg.gdn_inner_dim, cfg.gdn_head_dim, cfg.gdn_v_heads
        conv = F.silu(conv)
        q = conv[:, :qk].unflatten(-1, (-1, head))
        k = conv[:, qk : 2 * qk].unflatten(-1, (-1, head))
        v = conv[:, 2 * qk :].unflatten(-1, (-1, head))
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        gates = mixed[:, -2 * heads :].float()
        decay = -w[p + "A_log"].exp() * F.softplus(gates[:, :heads] + w[p + "dt_bias"])
        return q, k, v, decay, torch.sigmoid(gates[:, heads:])

    def _gdn_output(self, p: str, mixed: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        o = o * cfg.gdn_head_dim**-0.5
        o = F.rms_norm(o, (cfg.gdn_head_dim,), w[p + "out_weight"], eps=1e-5).flatten(1)
        z = mixed[:, cfg.gdn_conv_dim : cfg.gdn_conv_dim + cfg.gdn_value_dim].float()
        return F.linear((o * F.silu(z)).to(torch.bfloat16), w[p + "wo"])

    def _gdn_step(self, layer: int, state: State, x: torch.Tensor) -> torch.Tensor:
        """One row of every sequence."""
        cfg, p, i = self.cfg, f"l{layer}.", self.gdn_index[layer]
        mixed = F.linear(x, self.w[p + "gdn_in"])
        window = torch.cat((state.tail[i], mixed[:, None, : cfg.gdn_conv_dim]), dim=1)
        state.tail[i] = window[:, 1:]
        q, k, v, decay, beta = self._gdn_inputs(p, mixed, (window * self.w[p + "conv"].t()).sum(1, dtype=torch.float32))
        group = cfg.gdn_v_heads // cfg.gdn_qk_heads
        shape = (-1, cfg.gdn_head_dim, 1)
        q = q.repeat_interleave(group, 1).reshape(shape)
        k = k.repeat_interleave(group, 1).reshape(shape)
        memory = state.gdn[i].flatten(0, 1)  # [B * 24, V, K], a view
        memory.mul_(decay.exp().view(-1, 1, 1))
        write = (v.reshape(shape) - torch.bmm(memory, k)) * beta.view(-1, 1, 1)
        memory.baddbmm_(write, k.transpose(1, 2))
        return self._gdn_output(p, mixed, torch.bmm(memory, q).view(v.shape))

    def _gdn_rows(self, layer: int, state: State, x: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        """Any number of rows per sequence, ``DELTA_BLOCK`` at a time.

        Inside a block the writes w_t = beta_t (v_t - S_t-1 k_t) are a unit lower-triangular system in the decayed
        overlaps of the keys, so one solve replaces the row-by-row recurrence."""
        cfg, p, i = self.cfg, f"l{layer}.", self.gdn_index[layer]
        group = cfg.gdn_v_heads // cfg.gdn_qk_heads
        mixed = F.linear(x, self.w[p + "gdn_in"])
        kernel = self.w[p + "conv"]
        outputs = []
        for b, rows in enumerate(mixed.split(lengths)):
            count = rows.shape[0]
            inputs = torch.cat((state.tail[i, b], rows[:, : cfg.gdn_conv_dim]))
            state.tail[i, b] = inputs[-3:]
            conv = sum(inputs[j : j + count].float() * kernel[:, j] for j in range(4))
            q, k, v, decay, beta = self._gdn_inputs(p, rows, conv)
            q, k, v = (t.transpose(0, 1) for t in (q, k, v))  # [heads, T, 128]
            decay, beta = decay.t(), beta.t()
            memory, out = state.gdn[i, b], []
            for lo in range(0, count, DELTA_BLOCK):
                block = slice(lo, lo + DELTA_BLOCK)
                qb = q[:, block].repeat_interleave(group, 0)
                kb = k[:, block].repeat_interleave(group, 0)
                total = decay[:, block].cumsum(1)  # log decay since the block's start
                fade = total.exp()[..., None]
                between = (total[:, :, None] - total[:, None, :]).tril().exp()  # decay from row j's write to row t
                overlap = torch.bmm(kb, kb.transpose(1, 2)) * between
                gate = beta[:, block, None]
                system = (gate * overlap).tril(-1)
                system.diagonal(dim1=1, dim2=2).fill_(1.0)
                target = gate * (v[:, block] - fade * torch.bmm(kb, memory.transpose(1, 2)))
                write = torch.linalg.solve_triangular(system, target, upper=False, unitriangular=True)
                read = (torch.bmm(qb, kb.transpose(1, 2)) * between).tril()
                out.append(fade * torch.bmm(qb, memory.transpose(1, 2)) + torch.bmm(read, write))
                leaving = (total[:, -1:] - total).exp()[..., None]
                memory = memory * fade[:, -1:] + torch.bmm((leaving * write).transpose(1, 2), kb)
            state.gdn[i, b] = memory
            outputs.append(self._gdn_output(p, rows, torch.cat(out, dim=1).transpose(0, 1)))
        return torch.cat(outputs)

    # ------------------------------------------------------------------------------------------------ attention
    def _attention(
        self,
        layer: int,
        state: State,
        x: torch.Tensor,
        rope: torch.Tensor,
        mask: torch.Tensor | None,
        lengths: list[int] | None,
        begin: list[int] | None,
    ) -> torch.Tensor:
        cfg, w, p, i = self.cfg, self.w, f"l{layer}.", self.attn_index[layer]
        heads, kv, head = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        raw = F.linear(x, w[p + "attn_in"])
        q, k, v, gate = raw.split((heads * head, kv * head, kv * head, heads), dim=-1)
        q = F.rms_norm(q.unflatten(-1, (heads, head)), (head,), eps=1e-6) * w[p + "temp_abs"].view(1, heads, 1).to(q.dtype)
        k = F.rms_norm(k.unflatten(-1, (kv, head)), (head,), eps=1e-6)
        v = v.unflatten(-1, (kv, head))
        q = apply_rope(q, rope[..., 0], rope[..., 1])
        k = apply_rope(k, rope[..., 0], rope[..., 1])
        with sdpa_kernel(ATTENTION_BACKENDS):
            if lengths is None:
                keys, values = state.keys[i], state.values[i]
                keys.index_copy_(2, state.cursor, k.unsqueeze(2))
                values.index_copy_(2, state.cursor, v.unsqueeze(2))
                # The query heads that share a key head are its queries: no key is copied per query head.
                o = F.scaled_dot_product_attention(q.unflatten(1, (kv, -1)), keys, values, attn_mask=mask).flatten(1, 2)
            else:
                end, parts = state.length, []
                for b, (qs, ks, vs) in enumerate(zip(q.split(lengths), k.split(lengths), v.split(lengths))):
                    state.keys[i, b, :, begin[b] : end] = ks.transpose(0, 1)
                    state.values[i, b, :, begin[b] : end] = vs.transpose(0, 1)
                    ks, vs = (
                        t[i, b, :, state.first[b] : end].repeat_interleave(heads // kv, 0) for t in (state.keys, state.values)
                    )
                    past = begin[b] - state.first[b]
                    causal = None
                    if past:
                        causal = torch.ones(lengths[b], past + lengths[b], dtype=torch.bool, device=x.device).tril(past)
                    parts.append(
                        F.scaled_dot_product_attention(
                            qs.transpose(0, 1)[None], ks[None], vs[None], attn_mask=causal, is_causal=causal is None
                        )[0].transpose(0, 1)
                    )
                o = torch.cat(parts)
        return F.linear((o * torch.sigmoid(gate).unsqueeze(-1)).flatten(1), w[p + "wo"])

    # ------------------------------------------------------------------------------------------- feed-forward
    def _dense(self, p: str, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.w[p + "ffn_in"])
        return F.linear(h[:, 0::2] * F.silu(h[:, 1::2]), self.w[p + "ffn_out"])

    def _expert_weights(self, name: str, index: torch.Tensor | slice) -> torch.Tensor:
        """bf16 [n, rows, columns] of the indexed experts without their global scale: an e2m1 value times an e4m3 scale
        fits bf16 exactly, the global scale would not (callers apply it to the product)."""
        packed = self.w[name + ".packed"][index]
        scales = self.w[name + ".block_scale"][index]
        n, rows, half = packed.shape
        values = torch.index_select(self.w["table.codes"], 0, packed.contiguous().view(torch.uint16).reshape(-1).int())
        scales = torch.index_select(self.w["table.scales"], 0, scales.reshape(-1).int())
        weights = values.view(torch.bfloat16).view(n, rows, -1, 16)
        return weights.mul_(scales.view(n, rows, -1, 1)).view(n, rows, 2 * half)

    def _expert_products(self, p: str, index: torch.Tensor | slice, x: torch.Tensor) -> torch.Tensor:
        """fp32 [n, 640, m]: each indexed expert applied to the m columns of its x [n, 640, m]."""
        w = self.w
        h = torch.bmm(self._expert_weights(p + "w13", index), x) * w[p + "w13.global_scale"][index].view(-1, 1, 1)
        h = (h[:, 0::2] * F.silu(h[:, 1::2])).to(torch.bfloat16)
        return torch.bmm(self._expert_weights(p + "w2", index), h) * w[p + "w2.global_scale"][index].view(-1, 1, 1)

    def _experts(self, p: str, x: torch.Tensor) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        latent, top = cfg.routed_dim, cfg.moe_router_topk
        raw = F.linear(x, w[p + "ffn_in"])
        logits = raw[:, latent:].float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + cfg.norm_eps)
        ids = torch.topk(logits - w[p + "router_bias"], top, dim=-1).indices
        scores = torch.softmax(logits.gather(1, ids), dim=-1)
        inputs, count = raw[:, :latent], x.shape[0]
        if count <= DIRECT_ROWS:
            pairs = inputs.repeat_interleave(top, 0).unsqueeze(-1)
            y = self._expert_products(p, ids.reshape(-1), pairs).view(count, top, latent)
            out = torch.bmm(scores[:, None], y)[:, 0]
        else:
            # Each expert's rows side by side, padded to the busiest expert's count.
            expert, order = ids.reshape(-1).sort(stable=True)
            row = order // top
            counts = torch.bincount(expert, minlength=cfg.moe_n_experts)
            column = torch.arange(expert.numel(), device=x.device) - (counts.cumsum(0) - counts)[expert]
            grouped = inputs.new_zeros(cfg.moe_n_experts, int(counts.max()), latent)
            grouped[expert, column] = inputs[row]
            grouped = grouped.transpose(1, 2)
            y = torch.cat(
                [
                    self._expert_products(p, slice(lo, lo + EXPERT_CHUNK), grouped[lo : lo + EXPERT_CHUNK]).transpose(1, 2)
                    for lo in range(0, cfg.moe_n_experts, EXPERT_CHUNK)
                ]
            )
            out = x.new_zeros(count, latent, dtype=torch.float32)
            out.index_add_(0, row, y[expert, column] * scores.reshape(-1)[order, None])
        return F.linear(out.to(torch.bfloat16), w[p + "latent_up"])
