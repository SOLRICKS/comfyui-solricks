# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import torch


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if tile_size <= 0 or overlap < 0 or overlap * 2 >= tile_size:
        raise ValueError(
            f"Invalid tiling settings: tile_size={tile_size}, overlap={overlap}"
        )
    last = max(0, length - tile_size)
    starts = list(range(0, last + 1, tile_size - overlap * 2))
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_weight_map(th, tw, overlap, device, dtype):
    w_y = torch.ones(th, device=device, dtype=dtype)
    w_x = torch.ones(tw, device=device, dtype=dtype)
    ramp = min(overlap, th // 4, tw // 4)

    if ramp > 0:
        values = torch.linspace(
            1.0 / (ramp + 1), ramp / (ramp + 1), ramp, device=device, dtype=dtype
        )
        w_y[:ramp] = values
        w_y[-ramp:] = torch.flip(values, dims=[0])
        w_x[:ramp] = values
        w_x[-ramp:] = torch.flip(values, dims=[0])

    return torch.minimum(w_y.view(1, 1, th, 1), w_x.view(1, 1, 1, tw))


def accumulate_tiles(net, image, tile_size, overlap, rows, columns, weight_map):
    b, c, h, w = image.shape
    out = torch.zeros_like(image)
    weight = torch.zeros(b, 1, h, w, device=image.device, dtype=image.dtype)
    weight_cache = {}
    for y0 in rows:
        y1 = min(y0 + tile_size, h)
        for x0 in columns:
            x1 = min(x0 + tile_size, w)
            tile = image[:, :, y0:y1, x0:x1]
            tile_out = net(tile)
            th, tw = tile.shape[-2:]
            key = (th, tw)
            if key not in weight_cache:
                weight_cache[key] = weight_map(th, tw, overlap, image.device, image.dtype)
            w_map = weight_cache[key]
            out[:, :, y0:y1, x0:x1] += tile_out * w_map
            weight[:, :, y0:y1, x0:x1] += w_map
    return (out / weight.clamp(min=1e-6)).clamp(0.0, 1.0)
