"""regpatch: token-group interchange interventions for timm Vision Transformers.

Built for DINOv2 ViTs with and without register tokens, as loaded by timm
(e.g. ``vit_small_patch14_reg4_dinov2.lvd142m``). Token order in these models is

    [CLS] [REG_0 ... REG_{R-1}] [PATCH_0 ... PATCH_{P-1}]

with R = 4 for the register checkpoints and R = 0 otherwise.

Vocabulary used throughout
--------------------------
site l        The residual stream that ENTERS transformer block l, for l = 0..L-1.
              Site L is the stream that leaves the last block (input of the final norm).
recipient     The image whose forward pass is being edited.
donor         The image whose activations are copied in.
single-site   Replace a token group at one site, then let the model run freely.
clamped       Replace the token group at every site from l0 onward, using the donor's
              own clean trajectory, so later layers cannot rewrite it.

Everything here is inference only. Nothing is trained and no gradients are needed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor


# --------------------------------------------------------------------------------------
# Token layout
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenLayout:
    """Where each kind of token sits in the sequence."""

    n_reg: int      # number of register tokens (0 or 4 for DINOv2)
    grid_h: int     # patches per column
    grid_w: int     # patches per row
    has_cls: bool = True

    @property
    def n_prefix(self) -> int:
        return int(self.has_cls) + self.n_reg

    @property
    def n_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def n_tokens(self) -> int:
        return self.n_prefix + self.n_patches

    @property
    def cls_index(self) -> int:
        if not self.has_cls:
            raise ValueError("model has no CLS token")
        return 0

    @property
    def reg_indices(self) -> List[int]:
        start = int(self.has_cls)
        return list(range(start, start + self.n_reg))

    @property
    def patch_start(self) -> int:
        return self.n_prefix


def layout_of(model: nn.Module) -> TokenLayout:
    """Read the token layout from a timm VisionTransformer."""
    gh, gw = model.patch_embed.grid_size
    n_reg = int(getattr(model, "num_reg_tokens", 0) or 0)
    has_cls = getattr(model, "cls_token", None) is not None
    lay = TokenLayout(n_reg=n_reg, grid_h=int(gh), grid_w=int(gw), has_cls=has_cls)
    assert lay.n_prefix == model.num_prefix_tokens, (
        f"layout mismatch: computed {lay.n_prefix} prefix tokens, model reports {model.num_prefix_tokens}"
    )
    return lay


def token_mask(
    layout: TokenLayout,
    batch: int,
    *,
    cls: bool = False,
    reg: Union[bool, Sequence[int]] = False,
    patches: Optional[Tensor] = None,
) -> Tensor:
    """Boolean mask of shape (batch, n_tokens) selecting a token group.

    cls      include the CLS token
    reg      True for all registers, or a list of register numbers (0-based) for a subset
    patches  optional bool tensor (batch, n_patches) or (n_patches,) selecting patch tokens
    """
    m = torch.zeros(batch, layout.n_tokens, dtype=torch.bool)
    if cls:
        m[:, layout.cls_index] = True
    if reg is True:
        m[:, layout.reg_indices] = True
    elif reg not in (False, None):
        idx = [layout.reg_indices[i] for i in reg]
        m[:, idx] = True
    if patches is not None:
        p = patches.bool()
        if p.dim() == 1:
            p = p[None].expand(batch, -1)
        assert p.shape == (batch, layout.n_patches), f"patch mask has shape {tuple(p.shape)}"
        m[:, layout.patch_start:] = p
    return m


# --------------------------------------------------------------------------------------
# Intervention plans
# --------------------------------------------------------------------------------------
@dataclass
class Op:
    """One replacement applied at one site.

    mask    (B, N) bool, which tokens of each recipient to overwrite
    source  'donor'  copy the paired donor's activation at the same site and position
            'zero'   overwrite with zeros
            'value'  overwrite with a fixed tensor (use this for dataset means)
            'noise'  Gaussian noise with the given per-dimension mean and std
    value   for 'value': tensor broadcastable to (B, N, D), e.g. (N, D) per-site mean
    mean, std  for 'noise': tensors broadcastable to (B, N, D)
    """

    mask: Tensor
    source: str = "donor"
    value: Optional[Tensor] = None
    mean: Optional[Tensor] = None
    std: Optional[Tensor] = None
    seed: int = 0


Plan = Dict[int, List[Op]]


def single_site(site: int, mask: Tensor, source: str = "donor", **kw) -> Plan:
    """Replace the token group once, at ``site``."""
    return {site: [Op(mask=mask, source=source, **kw)]}


def clamp(
    sites: Iterable[int],
    mask: Tensor,
    source: str = "donor",
    values: Optional[Dict[int, Tensor]] = None,
    **kw,
) -> Plan:
    """Replace the token group at every site in ``sites``.

    For source='donor' the donor's clean activation at each site is used, which is the
    donor's own trajectory because donors are never edited.
    For source='value' pass ``values`` = {site: tensor} (for example per-layer means).
    """
    plan: Plan = {}
    for s in sites:
        v = None if values is None else values[s]
        plan[s] = [Op(mask=mask, source=source, value=v, **kw)]
    return plan


def merge_plans(*plans: Plan) -> Plan:
    out: Plan = {}
    for p in plans:
        for s, ops in p.items():
            out.setdefault(s, []).extend(ops)
    return out


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
class Interchange:
    """Run a timm ViT while replacing token groups in the residual stream.

    Recipients and donors are stacked into one batch: rows [0, B) are recipients and rows
    [B, 2B) are their donors, pair i being (i, B + i). Donor rows are never modified, so at
    every site they hold the donor's clean activations, ready to be copied.
    """

    def __init__(self, model: nn.Module):
        self.model = model.eval()
        self.layout = layout_of(model)
        self.blocks = list(model.blocks)
        self.L = len(self.blocks)
        # site l < L: pre-hook on block l.  site L: pre-hook on the final norm.
        self._site_modules = self.blocks + [model.norm]

    # -- hooks -------------------------------------------------------------------------
    @staticmethod
    def _apply(ops: List[Op], rec: Tensor, donor: Optional[Tensor]) -> Tensor:
        """Overwrite the masked tokens of the recipients' stream ``rec`` (B, N, D).

        donor  the donors' clean stream at the same site, (B, N, D), or None
        """
        new = rec
        for op in ops:
            m = op.mask.to(rec.device)[..., None]
            if op.source == "donor":
                if donor is None:
                    raise ValueError("source='donor' needs donor images")
                src = donor.to(dtype=rec.dtype)
            elif op.source == "zero":
                src = torch.zeros_like(rec)
            elif op.source == "value":
                src = op.value.to(device=rec.device, dtype=rec.dtype).expand_as(rec)
            elif op.source == "noise":
                g = torch.Generator(device="cpu").manual_seed(op.seed)
                eps = torch.randn(rec.shape, generator=g).to(device=rec.device, dtype=rec.dtype)
                src = op.mean.to(rec) + op.std.to(rec) * eps
            else:
                raise ValueError(f"unknown source {op.source!r}")
            new = torch.where(m, src, new)
        return new

    def _make_hook(self, ops: List[Op], n_rec: int, has_donor: bool):
        def hook(module, args):
            h = args[0]
            new = self._apply(ops, h[:n_rec], h[n_rec: 2 * n_rec] if has_donor else None)
            h = torch.cat([new, h[n_rec:]], dim=0) if has_donor else new
            return (h,) + tuple(args[1:])

        return hook

    @contextmanager
    def _hooks(self, plan: Optional[Plan], n_rec: int, has_donor: bool):
        handles = []
        try:
            for site, ops in (plan or {}).items():
                if not 0 <= site <= self.L:
                    raise ValueError(f"site {site} outside 0..{self.L}")
                for op in ops:
                    assert op.mask.shape == (n_rec, self.layout.n_tokens), (
                        f"mask shape {tuple(op.mask.shape)} != {(n_rec, self.layout.n_tokens)}"
                    )
                handles.append(
                    self._site_modules[site].register_forward_pre_hook(self._make_hook(ops, n_rec, has_donor))
                )
            yield
        finally:
            for h in handles:
                h.remove()

    # -- public API --------------------------------------------------------------------
    @torch.no_grad()
    def run(self, x_rec: Tensor, x_don: Optional[Tensor] = None, plan: Optional[Plan] = None) -> Dict[str, Tensor]:
        """Forward pass with interventions.

        Returns the final, normalized token sequences:
            'rec'  (B, N, D) recipients after the interventions
            'don'  (B, N, D) clean donors (only if x_don was given)
        """
        n_rec = x_rec.shape[0]
        has_donor = x_don is not None
        if has_donor:
            assert x_don.shape == x_rec.shape, "recipients and donors must pair one to one"
        x = torch.cat([x_rec, x_don], dim=0) if has_donor else x_rec
        with self._hooks(plan, n_rec, has_donor):
            tokens = self.model.forward_features(x)
        out = {"rec": tokens[:n_rec]}
        if has_donor:
            out["don"] = tokens[n_rec:]
        return out

    @torch.no_grad()
    def collect(
        self,
        x: Tensor,
        sites: Optional[Iterable[int]] = None,
        select=None,
        return_tokens: bool = False,
    ):
        """Clean residual streams at the requested sites, {site: (B, N, D)}.

        Use it to compute dataset means, variance partitions and probes.
        ``select`` is an optional function applied to each (B, N, D) stream before it is
        stored, e.g. ``lambda h: h[:, :5]`` to keep only CLS and registers and save memory.
        With ``return_tokens=True`` the final, normalized token sequence of the same forward
        pass is returned as well: (streams, tokens).
        """
        sites = list(range(self.L + 1)) if sites is None else list(sites)
        store: Dict[int, Tensor] = {}
        handles = []

        def make(site):
            def hook(module, args):
                h = args[0].detach()
                store[site] = (select(h) if select is not None else h).clone()
            return hook

        try:
            for s in sites:
                handles.append(self._site_modules[s].register_forward_pre_hook(make(s)))
            tokens = self.model.forward_features(x)
        finally:
            for h in handles:
                h.remove()
        return (store, tokens) if return_tokens else store

    @torch.no_grad()
    def run_from(self, site: int, h: Tensor, plan: Optional[Plan] = None, donor: Optional[Dict[int, Tensor]] = None) -> Tensor:
        """Finish a forward pass from the stream ``h`` that enters ``site``. Returns final tokens (B, N, D).

        This is the fast route for sweeps. A plan that only touches sites from ``site`` on
        leaves everything before it clean, so the blocks before it need not run again, and
        donors are never edited, so their streams can be recorded once and reused:

            h      the recipients' clean stream at ``site``, as recorded by collect()
            donor  {site: (B, N, D)} the donors' clean streams, needed at every site where
                   the plan copies from the donor

        With those inputs the result equals run(x_rec, x_don, plan)['rec'] up to float
        round-off. test_sanity.py checks that equality.
        """
        plan = plan or {}
        for s, ops in plan.items():
            if not site <= s <= self.L:
                raise ValueError(f"plan touches site {s}, outside {site}..{self.L}")
            for op in ops:
                assert op.mask.shape == (h.shape[0], self.layout.n_tokens), (
                    f"mask shape {tuple(op.mask.shape)} != {(h.shape[0], self.layout.n_tokens)}"
                )
        for s in range(site, self.L + 1):
            ops = plan.get(s)
            if ops:
                d = None
                if any(op.source == "donor" for op in ops):
                    if donor is None or s not in donor:
                        raise ValueError(f"the plan copies from the donor at site {s}, but no donor stream was given for it")
                    d = donor[s]
                h = self._apply(ops, h, d)
            if s < self.L:
                h = self.blocks[s](h)
        return self.model.norm(h)

    def cls(self, tokens: Tensor) -> Tensor:
        """CLS embedding from a final token sequence."""
        return tokens[:, self.layout.cls_index]

    def patch_tokens(self, tokens: Tensor) -> Tensor:
        return tokens[:, self.layout.patch_start:]

    def reg_tokens(self, tokens: Tensor) -> Tensor:
        return tokens[:, self.layout.reg_indices]


# --------------------------------------------------------------------------------------
# Token-group summaries (what the 'stored' analyses and the probes look at)
# --------------------------------------------------------------------------------------
def group_names(layout: TokenLayout, common: bool = False) -> List[str]:
    """Names of the summaries returned by group_summaries, in order."""
    return ["cls"] + [f"reg{i}" for i in range(layout.n_reg)] + ["fg_patches", "bg_patches"] + (["bg_common"] if common else [])


def group_summaries(layout: TokenLayout, h: Tensor, fg_w: Tensor, bg_w: Tensor, common_w: Optional[Tensor] = None) -> Tensor:
    """One summary vector per token group, (B, G, D), from a residual stream h (B, N, D).

    In order: the CLS token, each register, the mean of the patch tokens selected by fg_w
    (the object's interior) and the mean of those selected by bg_w (pure background).
    fg_w and bg_w are (B, P) weights, 1 on the selected patches.

    common_w, if given, is one (P,) weight vector shared by every image: the positions that
    show pure background whichever object is pasted. Its mean is appended as 'bg_common'.
    Which positions bg_w selects depends on the object's outline, so that summary knows a
    little about the object before any block has run. The common positions do not.
    """
    h = h.float()
    pt = h[:, layout.patch_start:]
    parts = [h[:, layout.cls_index]] + [h[:, r] for r in layout.reg_indices]
    parts.append((pt * fg_w[..., None]).sum(1) / fg_w.sum(1, keepdim=True).clamp_min(1))
    parts.append((pt * bg_w[..., None]).sum(1) / bg_w.sum(1, keepdim=True).clamp_min(1))
    if common_w is not None:
        parts.append((pt * common_w[None, :, None]).sum(1) / common_w.sum().clamp_min(1))
    return torch.stack(parts, 1)


# --------------------------------------------------------------------------------------
# Attention read-out decomposition (mechanism experiments)
# --------------------------------------------------------------------------------------
def _attention_parts(block: nn.Module, x: Tensor):
    """Queries, keys, values and attention weights of one timm Block for input stream x."""
    a = block.attn
    if getattr(a, "gate", None) is not None or not isinstance(getattr(a, "norm", nn.Identity()), nn.Identity):
        raise NotImplementedError("decomposition assumes plain attention (no gate, no post-attention norm)")
    y = block.norm1(x)
    B, N, C = y.shape
    H = a.num_heads
    qkv = a.qkv(y).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = a.q_norm(q), a.k_norm(k)
    logits = (q * a.scale) @ k.transpose(-2, -1)          # (B, H, N, N)
    return logits, v


def _project(block: nn.Module, per_head: Tensor) -> Tensor:
    """Map per-head mixed values (B, H, Q, hd) to a residual-stream update (B, Q, D), no bias."""
    B, H, Q, hd = per_head.shape
    z = per_head.transpose(1, 2).reshape(B, Q, H * hd)
    return block.ls1(F.linear(z, block.attn.proj.weight))


@torch.no_grad()
def attention_readout(
    block: nn.Module,
    x: Tensor,
    groups: Dict[str, Tensor],
    readers: Optional[Tensor] = None,
) -> Dict[str, Dict[str, Tensor]]:
    """Split one block's attention update by SOURCE token group.

    The attention update written into reader token t is a sum over source tokens j of
    (attention weight t->j) x (value of j), pushed through the output projection and
    LayerScale. Summing only the sources in a group gives that group's contribution.

    groups   {name: (N,) bool mask of source tokens}; masks should partition the sequence
    readers  (N,) bool mask of reader tokens; default is all tokens

    Returns {name: {'contrib': (B, Q, D), 'mass': (B, H, Q)}} plus the key '_bias' holding
    the constant projection bias term (D,). The contributions and the bias add up exactly
    to block.ls1(block.attn(block.norm1(x))) on the reader tokens.
    """
    logits, v = _attention_parts(block, x)
    attn = logits.softmax(dim=-1)
    N = x.shape[1]
    ridx = torch.arange(N, device=x.device) if readers is None else readers.to(x.device).nonzero().squeeze(-1)
    out: Dict[str, Dict[str, Tensor]] = {}
    for name, gmask in groups.items():
        sidx = gmask.to(x.device).nonzero().squeeze(-1)
        w = attn[:, :, ridx][:, :, :, sidx]                 # (B, H, Q, S)
        mixed = w @ v[:, :, sidx]                           # (B, H, Q, hd)
        out[name] = {"contrib": _project(block, mixed), "mass": w.sum(-1)}
    out["_bias"] = {"contrib": block.ls1(block.attn.proj.bias)}
    return out


@torch.no_grad()
def attention_weights(block: nn.Module, x: Tensor, reader: int) -> Tensor:
    """The attention one reader token pays to every token in one block, (B, H, N). Each row sums to 1."""
    logits, _ = _attention_parts(block, x)
    return logits[:, :, reader].softmax(dim=-1)


class ValuePathOverride:
    """Replace what one block's attention delivers FROM a source group TO reader tokens.

    This separates two things a residual-stream swap mixes together: how much attention a
    token group receives (the key path) and what it sends back (the value path).

    mode 'replace'   substitute the group's contribution with ``value`` (B or 1, Q, D),
                     e.g. its dataset mean
    mode 'donor'     substitute it with the paired donor's contribution at the same block;
                     the batch must be [recipients; donors] and ``n_rec`` must be given
    mode 'zero'      drop the group's contribution, attention to other tokens unchanged
                     (attention knock-out without renormalization)
    mode 'renorm'    forbid attention to the group and renormalize over the remaining tokens

    Use as a context manager around ``model.forward_features``.
    """

    def __init__(
        self,
        block: nn.Module,
        source: Tensor,
        readers: Tensor,
        mode: str = "replace",
        value: Optional[Tensor] = None,
        n_rec: Optional[int] = None,
    ):
        assert mode in ("replace", "donor", "zero", "renorm")
        if mode == "replace":
            assert value is not None, "mode='replace' needs a value tensor"
        if mode == "donor":
            assert n_rec is not None, "mode='donor' needs n_rec (batch is [recipients; donors])"
        self.block, self.source, self.readers = block, source.bool(), readers.bool()
        self.mode, self.value, self.n_rec = mode, value, n_rec
        self._orig = None

    def _forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        blk = self.block
        logits, v = _attention_parts(blk, x)
        src = self.source.to(x.device)
        rd = self.readers.to(x.device)
        n_rec = x.shape[0] if self.n_rec is None else self.n_rec     # rows [0, n_rec) are edited

        attn = logits.softmax(dim=-1)
        full = _project(blk, attn @ v) + blk.ls1(blk.attn.proj.bias)     # (B, N, D), unedited update
        sidx = src.nonzero().squeeze(-1)
        ridx = rd.nonzero().squeeze(-1)

        if self.mode == "renorm":
            masked = logits.clone()
            block_mask = rd[:, None] & src[None, :]                        # (N, N) reader x source
            masked[:, :, block_mask] = float("-inf")
            alt = _project(blk, masked.softmax(dim=-1) @ v) + blk.ls1(blk.attn.proj.bias)
            delta = (alt - full)[:, ridx]
        else:
            w = attn[:, :, ridx][:, :, :, sidx]
            contrib = _project(blk, w @ v[:, :, sidx])                     # (B, Q, D)
            if self.mode == "zero":
                delta = -contrib
            elif self.mode == "donor":
                delta = torch.zeros_like(contrib)
                delta[:n_rec] = contrib[n_rec: 2 * n_rec] - contrib[:n_rec]
            else:
                delta = self.value.to(contrib).expand_as(contrib) - contrib

        edit = torch.zeros_like(full)
        edit[:, ridx] = delta
        keep = torch.zeros(x.shape[0], 1, 1, dtype=full.dtype, device=x.device)
        keep[:n_rec] = 1.0                                           # donors stay clean
        update = full + keep * edit

        x = x + blk.drop_path1(update)
        x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return x

    def __enter__(self):
        self._orig = self.block.forward
        self.block.forward = self._forward
        return self

    def __exit__(self, *exc):
        self.block.forward = self._orig
        return False


class GatedReads:
    """Scale what reader tokens take from each register through attention, block by block.

    gates    (L, R) tensor, one value per block and register. 1 leaves the read as it is,
             0 removes it, values between scale it. The tensor may require gradients, so the
             gates can be learned while the model stays frozen.
    readers  (N,) bool, the tokens whose reads are gated (for example CLS alone, or CLS and
             all patch tokens)

    Only the registers' part of each block's attention update to the readers is scaled.
    Attention to other tokens, and every other token's update, stay as they are. With all
    gates at 1 the model is unchanged; with all gates at 0 and CLS as the only reader this is
    ValuePathOverride(mode='zero') applied in every block.

    Use as a context manager around ``model.forward_features``.
    """

    def __init__(self, ic: "Interchange", gates: Tensor, readers: Tensor):
        assert gates.shape == (ic.L, ic.layout.n_reg), f"gates must have shape {(ic.L, ic.layout.n_reg)}"
        self.ic, self.gates, self.readers = ic, gates, readers.bool()
        self._orig: List = []

    def _make(self, l: int):
        blk = self.ic.blocks[l]
        reg_idx = torch.tensor(self.ic.layout.reg_indices)

        def forward(x: Tensor, *args, **kwargs) -> Tensor:
            logits, v = _attention_parts(blk, x)
            attn = logits.softmax(dim=-1)
            full = _project(blk, attn @ v) + blk.ls1(blk.attn.proj.bias)          # (B, N, D), the block's own update
            ridx = self.readers.to(x.device).nonzero().squeeze(-1)
            rg = reg_idx.to(x.device)
            w = attn[:, :, ridx][:, :, :, rg]                                     # (B, H, Q, R) attention of the readers to each register
            scale = (self.gates[l].to(device=x.device, dtype=w.dtype) - 1.0)      # (R,) zero where the gate is open
            delta = _project(blk, (w * scale) @ v[:, :, rg])                      # (B, Q, D) change of the readers' update
            edit = torch.zeros_like(full).index_add(1, ridx, delta)
            x = x + blk.drop_path1(full + edit)
            return x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))

        return forward

    def __enter__(self):
        self._orig = [blk.forward for blk in self.ic.blocks]
        for l, blk in enumerate(self.ic.blocks):
            blk.forward = self._make(l)
        return self

    def __exit__(self, *exc):
        for blk, f in zip(self.ic.blocks, self._orig):
            blk.forward = f
        return False


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def transmitted_fraction(z_int: Tensor, z_rec: Tensor, z_don: Tensor, eps: float = 1e-12) -> Dict[str, Tensor]:
    """How far an intervention moved the output toward the donor's output.

    z_int  output of the intervened recipient, (B, D): an embedding or a logit vector
    z_rec  clean output of the same recipient
    z_don  clean output of the donor

    Decompose the movement  z_int - z_rec  into a part along the recipient->donor axis and
    a part off that axis:

        tf   = <z_int - z_rec, z_don - z_rec> / |z_don - z_rec|^2      0 = no transfer, 1 = full
        off  = |movement off the axis| / |z_don - z_rec|                generic disruption

    Returned per pair, together with the numerator and denominator so that a pooled
    estimate  sum(num) / sum(den)  can be formed, which is the more stable summary.
    """
    d = z_don - z_rec
    move = z_int - z_rec
    num = (move * d).sum(-1)
    den = (d * d).sum(-1)
    tf = num / den.clamp_min(eps)
    resid = move - tf[..., None] * d
    off = resid.norm(dim=-1) / den.clamp_min(eps).sqrt()
    return {"tf": tf, "off": off, "num": num, "den": den}


def pooled_tf(num: Tensor, den: Tensor) -> float:
    return float(num.sum() / den.sum().clamp_min(1e-12))


def logit_difference_recovery(
    logits_int: Tensor, logits_rec: Tensor, logits_don: Tensor, y_rec: Tensor, y_don: Tensor
) -> Tensor:
    """Classic normalized patching effect on the (donor class minus recipient class) logit gap.

    0 means the gap is where the clean recipient left it, 1 means it reached the donor's.
    Only meaningful for pairs whose labels differ.
    """
    def gap(lg):
        return lg.gather(1, y_don[:, None]).squeeze(1) - lg.gather(1, y_rec[:, None]).squeeze(1)

    g_int, g_rec, g_don = gap(logits_int), gap(logits_rec), gap(logits_don)
    return (g_int - g_rec) / (g_don - g_rec)


def flip_to_donor_rate(logits_int: Tensor, y_don: Tensor) -> float:
    return float((logits_int.argmax(-1) == y_don).float().mean())
