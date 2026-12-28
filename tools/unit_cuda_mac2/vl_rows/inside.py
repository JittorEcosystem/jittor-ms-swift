def chunk(s):
    anchor='        x_parallel, _ = self.fc1(x)'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''        if x.shape[0] > 8192:
            return torch.cat([self.forward(part) for part in x.split(8192, dim=0)], dim=0)
'''+anchor)
    a=s.index('        qk_concat = torch.cat([q, k], dim=0)')
    b=s.index('        q, k = torch.chunk(qk_rotated',a)
    s=s[:a]+'''        if q.shape[1] > 8192:
            assert q.shape[1] == rotary_pos_emb_cos.shape[0] == rotary_pos_emb_sin.shape[0]
            qk_rotated = q.new_empty((q.shape[0] * 2, *q.shape[1:]))
            for start in range(0, q.shape[1], 8192):
                rows = slice(start, start + 8192)
                rotated = self.apply_rotary_emb(
                    torch.cat([q[:, rows], k[:, rows]], dim=0),
                    rotary_pos_emb_cos[rows],
                    rotary_pos_emb_sin[rows],
                )
                qk_rotated[:, rows].copy_(rotated)
                del rotated
        else:
            qk_rotated = self.apply_rotary_emb(
                torch.cat([q, k], dim=0), rotary_pos_emb_cos, rotary_pos_emb_sin,
            )
'''+s[b:]
    return s
