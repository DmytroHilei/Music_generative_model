# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Parts from Muon and modded-nanogpt (MIT, Copyright (c) 2024 Keller Jordan), see THIRD_PARTY_LICENSES.md
"""
Muon optimizer (Keller Jordan, 2024) with the Moonlight update scaling ("Muon is Scalable for LLM Training", 2025),
plus a tiny wrapper that steps Muon (hidden matrices) and AdamW (everything else) as one optimizer.

Muon: momentum SGD whose update for a 2D weight is orthogonalized with a Newton-Schulz iteration (~U V^T of the
momentum), so all directions of the matrix get updated at a similar rate. Moonlight scaling multiplies the
orthogonalized update by 0.2 * sqrt(max(rows, cols)) so its RMS matches AdamW's: then Muon can use the SAME learning
rate and decoupled weight decay as AdamW, and the existing LR schedule works unchanged.

Variants (off by default; the 42M A/B of todo c7cb78dd): ns='polar' = Polar Express coefficients (Amsel et al. 2025,
a different quintic per Newton-Schulz step, closer to U V^T in the same 5 steps), normuon=True = NorMuon (Li et al.
2025: the orthogonalized update divided per output neuron by the root of an EMA of its mean square, then scaled back to
RMS 0.2), cautious=True = Cautious mask (Liang et al. 2024: update entries whose sign disagrees with the current
gradient zeroed, the rest scaled up by 1 / the kept share), rms_match=True = the orthogonalized update rescaled to RMS
0.2 exactly (NorMuon's last step without its per-neuron division: the step-size control for NorMuon). With normuon or
rms_match, moonlight_rms() reports the mean RMS the Moonlight scale would have given those updates.
"""

import math

import torch


# Polar Express (Amsel et al. 2025, as in modded-nanogpt): one quintic per step, with the safety factor 1.02 in the
# normalization; steps past the 5th reuse the last one
POLAR_EXPRESS = ((8.156554524902461, -22.48329292557795, 15.878769915207462),
                 (4.042929935166739, -2.808917465908714, 0.5000178451051316),
                 (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
                 (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
                 (2.3465413258596377, -1.7097828382687081, 0.42323551169305323))
NS_KINDS = ('quintic', 'polar')


@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5, kind='quintic'):
    """Approximate the orthogonal polar factor U V^T of G with a quintic Newton-Schulz iteration (in bf16).
    kind 'quintic': Keller Jordan's fixed coefficients; 'polar': Polar Express (POLAR_EXPRESS)."""
    assert kind in NS_KINDS, kind
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    if kind == 'polar':
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
        coeffs = [POLAR_EXPRESS[min(i, len(POLAR_EXPRESS) - 1)] for i in range(steps)]
    else:
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        coeffs = [(3.4445, -4.7750, 2.0315)] * steps
    for a, b, c in coeffs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=6e-4, momentum=0.95, nesterov=True, weight_decay=0.1, ns_steps=5,
                 momentum_dtype=None, compile_ns=False, ns_chunk=8, ns='quintic', normuon=False, normuon_beta2=0.95,
                 cautious=False, rms_match=False):
        # momentum_dtype: torch.bfloat16 halves the optimizer state (2 instead of 4 bytes per param). The buffer is a
        # smoothed direction that Newton-Schulz orthogonalizes in bf16 anyway; the fp32 weights still take the update.
        # Same-shaped matrices (qkv, attn proj, fc, mlp proj of every layer) run Newton-Schulz together as one batched
        # matmul, ns_chunk matrices at a time (caps the temporary memory: all 56 MLP matrices of a 450M model at once
        # ran out of memory on 8 GB); compile_ns=True also compiles it (one graph per shape).
        # ns / normuon / cautious / rms_match: the variants in the module docstring
        assert ns in NS_KINDS, ns
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)
        self.momentum_dtype = momentum_dtype
        self.ns_chunk = ns_chunk
        self.ns_kind = ns
        self.normuon, self.normuon_beta2, self.cautious, self.rms_match = normuon, normuon_beta2, cautious, rms_match
        self._rms_sum, self._rms_n = None, 0  # Moonlight-scaled update RMS summed over matrices (normuon / rms_match)
        self.ns = torch.compile(zeropower_via_newtonschulz5) if compile_ns else zeropower_via_newtonschulz5

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            by_shape = {}
            for p in group['params']:
                if p.grad is not None:
                    by_shape.setdefault(p.shape, []).append(p)
            chunks = [(shape, ps[c:c + self.ns_chunk]) for shape, ps in by_shape.items()
                      for c in range(0, len(ps), self.ns_chunk)]
            for shape, params in chunks:
                bufs = []
                for p in params:
                    state = self.state[p]
                    dtype = self.momentum_dtype or p.grad.dtype
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(p.grad, dtype=dtype)
                    elif state['momentum_buffer'].dtype != dtype:  # load_state_dict casts state to the param dtype
                        state['momentum_buffer'] = state['momentum_buffer'].to(dtype)
                    bufs.append(state['momentum_buffer'])
                grads = [p.grad for p in params]
                torch._foreach_mul_(bufs, group['momentum'])
                torch._foreach_add_(bufs, grads)
                # stacked straight into bf16 (what Newton-Schulz runs in), one chunk of a shape group at a time
                g = torch.stack([(gr.add(buf, alpha=group['momentum']) if group['nesterov'] else buf).bfloat16()
                                 for gr, buf in zip(grads, bufs)])
                update = self.ns(g, steps=group['ns_steps'], kind=self.ns_kind)
                scale = 0.2 * max(shape[0], shape[1]) ** 0.5  # Moonlight: match AdamW update RMS
                if self.normuon or self.rms_match:  # both replace the Moonlight scale: record what it would give
                    r = (update.float().norm(dim=(-2, -1)) * (scale / (shape[0] * shape[1]) ** 0.5)).sum()
                    self._rms_sum = r if self._rms_sum is None else self._rms_sum + r
                    self._rms_n += len(params)
                if self.rms_match:  # RMS 0.2 exactly, like NorMuon after its per-neuron division
                    u = update.float()
                    update = u * (0.2 * (shape[0] * shape[1]) ** 0.5 / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
                    scale = 1.0
                if self.normuon:  # per output neuron (row): / sqrt(EMA of the row's mean square), then RMS 0.2
                    u = update.float()
                    for p in params:
                        if 'neuron_v' not in self.state[p]:
                            self.state[p]['neuron_v'] = torch.zeros(shape[0], device=p.device)
                    vs = [self.state[p]['neuron_v'] for p in params]
                    torch._foreach_lerp_(vs, list(u.square().mean(-1).unbind(0)), 1 - self.normuon_beta2)
                    u = u / (torch.stack(vs).sqrt() + 1e-8).unsqueeze(-1)
                    update = u * (0.2 * (shape[0] * shape[1]) ** 0.5 / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
                    scale = 1.0
                if self.cautious:  # keep the entries that agree in sign with the current gradient, mean scale kept
                    mask = (update * torch.stack(grads).to(update.dtype) > 0).to(update.dtype)
                    update = update * mask / mask.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-3)
                torch._foreach_mul_(params, 1 - group['lr'] * group['weight_decay'])
                torch._foreach_add_(params, list(update.unbind(0)), alpha=-group['lr'] * scale)


    def moonlight_rms(self):
        """Mean RMS the Moonlight scale would have given the updates since the last call (None without normuon /
        rms_match or with no step since)."""
        if not self._rms_n:
            return None
        out = self._rms_sum.item() / self._rms_n
        self._rms_sum, self._rms_n = None, 0
        return out


class CombinedOptimizer:
    """Several optimizers stepped together; exposes param_groups so the LR schedule in train.py just works."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states):
        for opt, s in zip(self.optimizers, states):
            opt.load_state_dict(s)


# T1 vector, T2 prefix adapter, section captions (their prefix adapter and gated cross-attention)
TEXT_PREFIX = ('transformer.text_proj.', 'transformer.text_prefix.', 'transformer.section_prefix.',
               'transformer.section_xattn.')


# the length input's zero-init tables (MusicConfig.n_remain / n_progress)
LENGTH_TABLES = ('transformer.cond_remain.', 'transformer.cond_progress.')


def length_group(model, remain_lr_mult):
    """remain_lr_mult != 1: the length tables in their own AdamW group, lr x remain_lr_mult, no weight decay (a
    zero-init table at the trunk's fine-tune LR barely moves: 107M pilot 2026-10-23, row norms ~0.1 vs ~1 for the
    note embedding); [] otherwise (they stay in the decayed group)."""
    params = [p for n, p in model.named_parameters() if n.startswith(LENGTH_TABLES) and p.requires_grad] \
        if remain_lr_mult != 1.0 else []
    if params:
        print(f"length tables: {sum(p.numel() for p in params):,} params, lr x{remain_lr_mult:g}, no weight decay")
    return [{'params': params, 'weight_decay': 0.0, 'lr_mult': remain_lr_mult}] if params else []


def is_text_param(n):
    """The text adapter's parameters and the caption slots' LoRA (MusicConfig.slot_lora): one AdamW group."""
    return n.startswith(TEXT_PREFIX) or '.lora_' in n


def _own_group(n, remain_lr_mult):
    """Parameters that text_group / length_group collect (left out of the generic groups)."""
    return is_text_param(n) or (remain_lr_mult != 1.0 and n.startswith(LENGTH_TABLES))


def text_group(model, text_lr_mult):
    """The text adapter (text_proj or text_prefix) in its own AdamW group: lr x text_lr_mult, no weight decay (like the style table);
    [] when the model has none or it is frozen."""
    params = [p for n, p in model.named_parameters() if is_text_param(n) and p.requires_grad]
    if params:
        print(f"text adapter: {sum(p.numel() for p in params):,} params, lr x{text_lr_mult:g}")
    return [{'params': params, 'weight_decay': 0.0, 'lr_mult': text_lr_mult}] if params else []


def build_adamw(model, weight_decay, learning_rate, betas, device_type, text_lr_mult=1.0, linear_lr_mult=1.0,
                remain_lr_mult=1.0):
    """AdamW (fused on CUDA). Weight decay on the 2D tensors (matmul weights, embeddings); none on biases, norms and
    the cascade's condition embeddings (they must stay at the scale of h). linear_lr_mult != 1: the parameters of the
    linear attention layers (musicar.model.linear_attn.GatedDeltaNet, e.g. fresh from a conversion) in their own
    groups with lr x linear_lr_mult."""
    import inspect
    from musicar.model.linear_attn import GatedDeltaNet
    linear = {id(p) for m in model.modules() if isinstance(m, GatedDeltaNet) for p in m.parameters()} \
        if linear_lr_mult != 1.0 else set()
    decay, nodecay, lin_decay, lin_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad or _own_group(n, remain_lr_mult):
            continue
        d = p.dim() >= 2 and 'cond_emb' not in n
        if id(p) in linear:
            (lin_decay if d else lin_nodecay).append(p)
        else:
            (decay if d else nodecay).append(p)
    print(f"num decayed parameter tensors: {len(decay)}, with {sum(p.numel() for p in decay):,} parameters")
    print(f"num non-decayed parameter tensors: {len(nodecay)}, with {sum(p.numel() for p in nodecay):,} parameters")
    if linear:
        print(f"linear attention layers: {sum(p.numel() for p in lin_decay + lin_nodecay):,} params, "
              f"lr x{linear_lr_mult:g}")
    fused = 'fused' in inspect.signature(torch.optim.AdamW).parameters and device_type == 'cuda'
    print(f"using fused AdamW: {fused}")
    groups = [{'params': decay, 'weight_decay': weight_decay}, {'params': nodecay, 'weight_decay': 0.0},
              {'params': lin_decay, 'weight_decay': weight_decay, 'lr_mult': linear_lr_mult},
              {'params': lin_nodecay, 'weight_decay': 0.0, 'lr_mult': linear_lr_mult}]
    return torch.optim.AdamW([g for g in groups if g['params']] + text_group(model, text_lr_mult)
                             + length_group(model, remain_lr_mult),
                             lr=learning_rate, betas=betas, **(dict(fused=True) if fused else {}))


def build_muon_optimizer(model, weight_decay, learning_rate, betas, device_type, momentum=0.95, style_lr_mult=1.0,
                         momentum_dtype=None, compile_ns=False, text_lr_mult=1.0, ns='quintic', normuon=False,
                         cautious=False, rms_match=False, remain_lr_mult=1.0):
    """Muon for the 2D matrices inside the transformer blocks, AdamW for embeddings, heads, norms.
    The style table (if any) gets its own AdamW group: lr x style_lr_mult (the train loop applies each group's
    'lr_mult'), no weight decay, so a zero-initialized conditioning vector can move far in a short fine-tune."""
    import inspect
    muon_params, adam_decay, adam_nodecay, style_params = [], [], [], []
    muon_ids = {id(p) for p in model.transformer.h.parameters() if p.dim() == 2}
    for n, p in model.named_parameters():
        if not p.requires_grad or _own_group(n, remain_lr_mult):
            continue
        if id(p) in muon_ids:
            muon_params.append(p)
        elif n.startswith('transformer.style.'):
            style_params.append(p)
        elif p.dim() >= 2 and 'cond_emb' not in n:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    fused = 'fused' in inspect.signature(torch.optim.AdamW).parameters and device_type == 'cuda'
    groups = [{'params': adam_decay, 'weight_decay': weight_decay},
              {'params': adam_nodecay, 'weight_decay': 0.0}]
    if style_params:
        groups.append({'params': style_params, 'weight_decay': 0.0, 'lr_mult': style_lr_mult})
    adamw = torch.optim.AdamW(groups + text_group(model, text_lr_mult) + length_group(model, remain_lr_mult),
                              lr=learning_rate, betas=betas, **(dict(fused=True) if fused else {}))
    muon = Muon(muon_params, lr=learning_rate, momentum=momentum, weight_decay=weight_decay,
                momentum_dtype=momentum_dtype, compile_ns=compile_ns, ns=ns, normuon=normuon, cautious=cautious,
                rms_match=rms_match)
    variant = ', '.join(x for x, on in ((f"ns {ns}", ns != 'quintic'), ('NorMuon', normuon), ('cautious', cautious),
                                        ('RMS 0.2', rms_match)) if on)
    print(f"Muon{f' ({variant})' if variant else ''}: {len(muon_params)} matrices, "
          f"{sum(p.numel() for p in muon_params):,} params | "
          f"AdamW: {sum(p.numel() for p in adam_decay + adam_nodecay):,} params"
          + (f" | style table: {sum(p.numel() for p in style_params):,} params, lr x{style_lr_mult:g}" if style_params else ""))
    return CombinedOptimizer(muon, adamw)


def build_adamw8bit(model, weight_decay, learning_rate, betas, style_lr_mult=1.0, text_lr_mult=1.0,
                    remain_lr_mult=1.0):
    """torchao AdamW with 8-bit (block-quantized) moments for every trainable parameter: ~2 bytes of state per
    parameter instead of 8, so a full fine-tune of the 450M fits in 8 GB. Groups as in build_adamw (no
    weight decay on 1D tensors and the cascade's cond_emb), plus the style table in its own group (lr x
    style_lr_mult, no weight decay) as in build_muon_optimizer, and the length tables' group (length_group)."""
    from torchao.optim import AdamW8bit
    decay, nodecay, style = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad or _own_group(n, remain_lr_mult):
            continue
        if n.startswith('transformer.style.'):
            style.append(p)
        elif p.dim() >= 2 and 'cond_emb' not in n:
            decay.append(p)
        else:
            nodecay.append(p)
    groups = [{'params': decay, 'weight_decay': weight_decay}, {'params': nodecay, 'weight_decay': 0.0}]
    if style:
        groups.append({'params': style, 'weight_decay': 0.0, 'lr_mult': style_lr_mult})
    groups = [g for g in groups if g['params']] + text_group(model, text_lr_mult) + length_group(model, remain_lr_mult)
    print(f"AdamW8bit: {sum(p.numel() for g in groups for p in g['params']):,} params"
          + (f" | style table lr x{style_lr_mult:g}" if style else ""))
    return AdamW8bit(groups, lr=learning_rate, betas=betas)


def build_optimizer(name, model, weight_decay, learning_rate, betas, device_type, style_lr_mult=1.0,
                    muon_momentum=0.95, muon_bf16=False, compile_ns=False, text_lr_mult=1.0, linear_lr_mult=1.0,
                    muon_ns='quintic', muon_normuon=False, muon_cautious=False, muon_rms=False, remain_lr_mult=1.0):
    """name: 'adamw' | 'adamw8bit' | 'muon' (Muon for the transformer-block matrices, AdamW for the rest).
    linear_lr_mult: AdamW only (build_adamw); muon_ns / muon_normuon / muon_cautious / muon_rms: Muon only (Muon
    variants); remain_lr_mult: the length tables' group (length_group)."""
    assert name == 'muon' or (muon_ns, muon_normuon, muon_cautious, muon_rms) == ('quintic', False, False, False), \
        'muon_ns / muon_normuon / muon_cautious / muon_rms: Muon only'
    assert linear_lr_mult == 1.0 or name == 'adamw', 'linear_lr_mult: AdamW only'
    if name == 'muon':
        return build_muon_optimizer(model, weight_decay, learning_rate, betas, device_type, momentum=muon_momentum,
                                    style_lr_mult=style_lr_mult, compile_ns=compile_ns,
                                    momentum_dtype=torch.bfloat16 if muon_bf16 else None, text_lr_mult=text_lr_mult,
                                    ns=muon_ns, normuon=muon_normuon, cautious=muon_cautious, rms_match=muon_rms,
                                    remain_lr_mult=remain_lr_mult)
    if name == 'adamw8bit':
        return build_adamw8bit(model, weight_decay, learning_rate, betas, style_lr_mult=style_lr_mult,
                               text_lr_mult=text_lr_mult, remain_lr_mult=remain_lr_mult)
    assert name == 'adamw', f"unknown optimizer {name!r}"
    return build_adamw(model, weight_decay, learning_rate, betas, device_type, text_lr_mult=text_lr_mult,
                       linear_lr_mult=linear_lr_mult, remain_lr_mult=remain_lr_mult)


def freeze_params(model, prefixes, except_prefixes=''):
    """Keep the parameters whose names start with one of the comma-separated prefixes frozen (requires_grad False);
    '*' = all of them. except_prefixes: comma-separated prefixes that stay trainable anyway."""
    prefixes = tuple(x.strip() for x in prefixes.split(',') if x.strip())
    keep = tuple(x.strip() for x in except_prefixes.split(',') if x.strip())
    frozen = [(n, p) for n, p in model.named_parameters()
              if (prefixes == ('*',) or n.startswith(prefixes)) and not (keep and n.startswith(keep))]
    assert frozen, f"freeze={prefixes!r} matches no parameter"
    for _, p in frozen:
        p.requires_grad_(False)
    names = 'all but ' + ', '.join(keep) if prefixes == ('*',) else ', '.join(sorted({n.rsplit('.', 1)[0]
                                                                                      for n, _ in frozen}))
    print(f"frozen: {len(frozen)} tensors, {sum(p.numel() for _, p in frozen):,} params ({names})")


def cooldown_start(lr_decay_iters, cooldown_frac):
    """First iteration of the WSD cooldown."""
    return lr_decay_iters - int(cooldown_frac * lr_decay_iters)


def lr_at(it, schedule, learning_rate, min_lr, warmup_iters, lr_decay_iters, cooldown_frac):
    """Linear warmup, then 'cosine' (to min_lr at lr_decay_iters, min_lr after) or 'wsd' (constant, then a 1 - sqrt
    cooldown to min_lr over the last cooldown_frac of lr_decay_iters; Hägele et al. 2024)."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if schedule == 'wsd':
        start = cooldown_start(lr_decay_iters, cooldown_frac)
        if it < start:
            return learning_rate
        progress = min(1.0, (it - start) / max(1, lr_decay_iters - start))
        return min_lr + (1 - math.sqrt(progress)) * (learning_rate - min_lr)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def set_lr(optimizer, lr):
    """lr * each group's 'lr_mult'. torchao optimizers keep lr as a tensor (updated in place only)."""
    for group in optimizer.param_groups:
        if torch.is_tensor(group['lr']):
            group['lr'].fill_(lr * group.get('lr_mult', 1.0))
        else:
            group['lr'] = lr * group.get('lr_mult', 1.0)
