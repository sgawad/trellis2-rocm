"""
Pure PyTorch UV-space rasterizer.

Drop-in replacement for nvdiffrast dr.rasterize() + dr.interpolate() in postprocess.py.

Root cause of the replacement:
  The CalebisGross/TRELLIS-AMD nvdiffrast HIP fork has a bug where fineRasterKernel
  completes without error but writes all-zero output on RDNA3 (gfx1100/gfx1151).
  This affects both dr.RasterizeCudaContext and the deprecated dr.RasterizeGLContext
  (which is just an alias in the fork).

Usage in postprocess.py -- the patch replaces:
    ctx = dr.RasterizeCudaContext()
    uvs_rast = torch.cat([out_uvs * 2 - 1, zeros, ones], dim=-1).unsqueeze(0)
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(ctx, uvs_rast, out_faces[i:i+100000], ...)
        ...
    mask = rast[0, ..., 3] > 0
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]

With:
    from o_voxel.uv_rasterizer import rasterize_uv, interpolate_uv as _interp_uv
    _rast_face_id, _rast_bary = rasterize_uv(out_uvs, out_faces, texture_size)
    mask = _rast_face_id > 0
    pos = _interp_uv(out_vertices, _rast_face_id, _rast_bary, out_faces)

Performance:
  Vectorized path (default): ~2s for 15K faces at 2048px with realistic UV charts.
  Loop fallback (used when bbox total is too large): slower but always works.
"""

import math
import torch


# ---------------------------------------------------------------------------
# Vectorized rasterizer (fast path -- no Python loop over faces)
# ---------------------------------------------------------------------------

def _rasterize_uv_vectorized(
    uvs_2d: torch.Tensor,
    faces: torch.Tensor,
    texture_size: int,
    max_pairs: int = 150_000_000,
):
    """
    Vectorized UV-space rasterizer.

    Enumerates all candidate (pixel, face) pairs using torch.repeat_interleave
    over per-face bounding boxes, then does a single batched barycentric test.

    Falls back to None if total pairs exceed max_pairs (use loop fallback).

    Args:
        uvs_2d:       (V, 2) float32 GPU tensor, UV in [0, 1]
        faces:        (F, 3) int32 GPU tensor
        texture_size: int, output H = W
        max_pairs:    maximum total candidate pairs before falling back

    Returns:
        (rast_face_id, rast_bary) or (None, None) if max_pairs exceeded
    """
    H = W = texture_size
    device = uvs_2d.device
    dtype = torch.float32

    px = uvs_2d[:, 0] * (W - 1)
    py = uvs_2d[:, 1] * (H - 1)

    f0, f1, f2 = faces[:, 0].long(), faces[:, 1].long(), faces[:, 2].long()
    ax, ay = px[f0], py[f0]
    bx, by = px[f1], py[f1]
    cx, cy = px[f2], py[f2]

    # Barycentric denominator (signed 2x triangle area)
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    valid = denom.abs() > 1e-8

    # Per-face integer bounding boxes (pixel space)
    vx = torch.stack([ax, bx, cx], 1)
    vy = torch.stack([ay, by, cy], 1)
    xmins = vx.min(1).values.floor().long().clamp(0, W - 1)
    xmaxs = vx.max(1).values.ceil().long().clamp(0, W - 1)
    ymins = vy.min(1).values.floor().long().clamp(0, H - 1)
    ymaxs = vy.max(1).values.ceil().long().clamp(0, H - 1)

    bbox_w = (xmaxs - xmins + 1).clamp(min=0)
    bbox_h = (ymaxs - ymins + 1).clamp(min=0)
    bbox_area = bbox_w * bbox_h  # (F,)

    valid_fi = torch.where(valid)[0]
    ba_valid = bbox_area[valid_fi]

    total_v = ba_valid.sum().item()
    if total_v > max_pairs:
        return None, None   # caller uses loop fallback

    # Build flat enumeration: repeat each face index by its bbox area
    offsets = torch.zeros(valid_fi.shape[0] + 1, dtype=torch.long, device=device)
    offsets[1:] = ba_valid.cumsum(0)
    face_idx = torch.repeat_interleave(valid_fi, ba_valid)   # (total_v,)

    # Local (lx, ly) within each face's bounding box
    local_idx = torch.arange(total_v, device=device, dtype=torch.long)
    local_idx -= offsets[:-1].repeat_interleave(ba_valid)
    bw = bbox_w[face_idx]
    lx = local_idx % bw
    ly = local_idx // bw

    # Pixel center coords
    gx = (xmins[face_idx] + lx).float() + 0.5
    gy = (ymins[face_idx] + ly).float() + 0.5

    # Vectorised barycentric coordinates
    _ax, _ay = ax[face_idx], ay[face_idx]
    _bx, _by = bx[face_idx], by[face_idx]
    _cx, _cy = cx[face_idx], cy[face_idx]
    d = denom[face_idx]

    w0 = ((_by - _cy) * (gx - _cx) + (_cx - _bx) * (gy - _cy)) / d
    w1 = ((_cy - _ay) * (gx - _cx) + (_ax - _cx) * (gy - _cy)) / d
    w2 = 1.0 - w0 - w1

    inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)

    pix_x = gx[inside].long()
    pix_y = gy[inside].long()
    fi = face_idx[inside]
    flat_idx = pix_y * W + pix_x

    # Sort by flat_idx so scatter writes are contiguous
    order = flat_idx.argsort(stable=True)
    fi_s = fi[order]
    flat_s = flat_idx[order]
    b0_s = w0[inside][order]
    b1_s = w1[inside][order]
    b2_s = w2[inside][order]

    # Write results (last face written to a pixel wins -- faces are sorted by index
    # after the stable argsort, so later faces overwrite earlier ones in same pixel)
    rast_face_id_flat = torch.zeros(H * W, dtype=torch.int32, device=device)
    rast_b0 = torch.zeros(H * W, dtype=dtype, device=device)
    rast_b1 = torch.zeros(H * W, dtype=dtype, device=device)
    rast_b2 = torch.zeros(H * W, dtype=dtype, device=device)

    rast_face_id_flat.scatter_(0, flat_s, (fi_s + 1).to(torch.int32))
    rast_b0.scatter_(0, flat_s, b0_s)
    rast_b1.scatter_(0, flat_s, b1_s)
    rast_b2.scatter_(0, flat_s, b2_s)

    rast_bary = torch.stack([rast_b0, rast_b1, rast_b2], dim=1)
    return rast_face_id_flat.view(H, W), rast_bary.view(H, W, 3)


# ---------------------------------------------------------------------------
# Loop fallback (slow but handles any UV layout including degenerate cases)
# ---------------------------------------------------------------------------

def _rasterize_uv_loop(
    uvs_2d: torch.Tensor,
    faces: torch.Tensor,
    texture_size: int,
):
    """
    Loop-based UV-space rasterizer (fallback when vectorized is not feasible).

    Iterates over faces in Python. Slow (~30s for 15K faces at 2048px) but
    uses minimal memory and handles edge cases.
    """
    H = W = texture_size
    device = uvs_2d.device
    dtype = torch.float32
    F_count = faces.shape[0]

    px = uvs_2d[:, 0] * (W - 1)
    py = uvs_2d[:, 1] * (H - 1)

    f0, f1, f2 = faces[:, 0].long(), faces[:, 1].long(), faces[:, 2].long()
    ax, ay = px[f0], py[f0]
    bx, by = px[f1], py[f1]
    cx, cy = px[f2], py[f2]

    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)

    all_y = torch.arange(H, device=device, dtype=dtype) + 0.5
    all_x = torch.arange(W, device=device, dtype=dtype) + 0.5

    rast_face_id = torch.zeros(H, W, dtype=torch.int32, device=device)
    rast_bary    = torch.zeros(H, W, 3, dtype=dtype, device=device)

    for i in range(F_count):
        d = denom[i].item()
        if abs(d) < 1e-8:
            continue

        _ax, _ay = ax[i].item(), ay[i].item()
        _bx, _by = bx[i].item(), by[i].item()
        _cx, _cy = cx[i].item(), cy[i].item()

        x0 = max(0, math.floor(min(_ax, _bx, _cx)))
        x1 = min(W - 1, math.ceil(max(_ax, _bx, _cx)))
        y0 = max(0, math.floor(min(_ay, _by, _cy)))
        y1 = min(H - 1, math.ceil(max(_ay, _by, _cy)))
        if x0 > x1 or y0 > y1:
            continue

        GX = all_x[x0:x1 + 1].unsqueeze(0)   # (1, nx)
        GY = all_y[y0:y1 + 1].unsqueeze(1)   # (ny, 1)

        w0 = ((_by - _cy) * (GX - _cx) + (_cx - _bx) * (GY - _cy)) / d
        w1 = ((_cy - _ay) * (GX - _cx) + (_ax - _cx) * (GY - _cy)) / d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not inside.any():
            continue

        iy = GY.expand_as(inside)[inside].long()
        ix = GX.expand_as(inside)[inside].long()
        rast_face_id[iy, ix] = i + 1
        rast_bary[iy, ix, 0] = w0[inside]
        rast_bary[iy, ix, 1] = w1[inside]
        rast_bary[iy, ix, 2] = w2[inside]

    return rast_face_id, rast_bary


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rasterize_uv(
    uvs_2d: torch.Tensor,
    faces: torch.Tensor,
    texture_size: int,
    max_vectorized_pairs: int = 150_000_000,
) -> tuple:
    """
    Rasterize a mesh in UV space.

    Tries the fast vectorized path first; falls back to the loop-based path if
    the total number of candidate (pixel, face) pairs exceeds max_vectorized_pairs.
    With proper UV unwrapping (xatlas-style small charts), the vectorized path
    is almost always used and completes in 1-3 seconds.

    Replaces the nvdiffrast block in postprocess.py:
        ctx = dr.RasterizeCudaContext()
        uvs_rast = torch.cat([out_uvs*2-1, zeros, ones], dim=-1).unsqueeze(0)
        rast = zeros(...)
        for chunk: rast_chunk, _ = dr.rasterize(...)  ...
        mask = rast[0, ..., 3] > 0
        pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]

    Args:
        uvs_2d:                 (V, 2) float32 GPU tensor, UV in [0, 1]
        faces:                  (F, 3) int32 GPU tensor of vertex indices
        texture_size:           int, output H = W
        max_vectorized_pairs:   switch to loop if total bbox pairs exceed this

    Returns:
        rast_face_id: (H, W) int32 GPU tensor, 1-indexed face id (0 = background)
        rast_bary:    (H, W, 3) float32 GPU tensor of barycentric weights
                      (w0, w1, w2) corresponding to faces[:, 0], [1], [2]
    """
    result = _rasterize_uv_vectorized(uvs_2d, faces, texture_size, max_vectorized_pairs)
    if result[0] is not None:
        return result
    # Fallback: Python loop (slower, unlimited memory)
    print(f"[uv_rasterizer] Large UV bboxes detected; using loop fallback (may be slow).")
    return _rasterize_uv_loop(uvs_2d, faces, texture_size)


def interpolate_uv(
    attr: torch.Tensor,
    rast_face_id: torch.Tensor,
    rast_bary: torch.Tensor,
    faces: torch.Tensor,
) -> torch.Tensor:
    """
    Interpolate per-vertex attributes at rasterized pixels.

    Replaces: dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]

    Args:
        attr:         (V, C) float32 GPU tensor of per-vertex attributes
        rast_face_id: (H, W) int32 GPU tensor from rasterize_uv (1-indexed, 0=bg)
        rast_bary:    (H, W, 3) float32 GPU tensor from rasterize_uv
        faces:        (F, 3) int32 GPU tensor

    Returns:
        out: (H, W, C) float32 GPU tensor, zero at background pixels
    """
    H, W = rast_face_id.shape
    C = attr.shape[1]
    device = attr.device

    out = torch.zeros(H, W, C, device=device, dtype=torch.float32)
    mask = rast_face_id > 0
    if not mask.any():
        return out

    fid = rast_face_id[mask].long() - 1   # 0-indexed
    bary = rast_bary[mask]                 # (N, 3)

    vi0 = faces[fid, 0].long()
    vi1 = faces[fid, 1].long()
    vi2 = faces[fid, 2].long()

    out[mask] = (attr[vi0] * bary[:, 0:1] +
                 attr[vi1] * bary[:, 1:2] +
                 attr[vi2] * bary[:, 2:3])
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    device = "cuda"
    print("=== UV Rasterizer Self-Test ===\n")

    # Test 1: single triangle
    uvs = torch.tensor([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=torch.float32, device=device)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    rast_id, rast_bary = rasterize_uv(uvs, faces, 64)
    n = (rast_id > 0).sum().item()
    bsum = rast_bary[rast_id > 0].sum(dim=-1)
    print(f"[1] Single triangle @ 64px: {n} pixels covered")
    print(f"    Bary sum range: [{bsum.min():.6f}, {bsum.max():.6f}]  (expect 1.0)")
    assert n > 100
    assert bsum.min() > 0.999 and bsum.max() < 1.001

    # Test 2: color interpolation
    colors = torch.tensor([[1,0,0],[0,1,0],[0,0,1]], dtype=torch.float32, device=device)
    interp = interpolate_uv(colors, rast_id, rast_bary, faces)
    near_v0 = interp[6, 6, :]  # pixel near UV (0.1, 0.1) = v0 = red
    print(f"    Color near v0 (should be reddish): {near_v0.tolist()}")
    assert near_v0[0] > near_v0[1] and near_v0[0] > near_v0[2], "Expected red near v0"

    # Test 3: full quad
    uvs2 = torch.tensor([[0,0],[1,0],[1,1],[0,1]], dtype=torch.float32, device=device)
    faces2 = torch.tensor([[0,1,2],[0,2,3]], dtype=torch.int32, device=device)
    rast_id2, _ = rasterize_uv(uvs2, faces2, 64)
    n2 = (rast_id2 > 0).sum().item()
    print(f"[2] Full quad @ 64px: {n2} pixels covered (expect ~4096)")
    assert n2 >= 3900

    # Test 4: 3D position interpolation
    out_uvs = uvs2.clone()
    out_vertices = torch.tensor([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], dtype=torch.float32, device=device)
    rast_id3, rast_bary3 = rasterize_uv(out_uvs, faces2, 64)
    pos = interpolate_uv(out_vertices, rast_id3, rast_bary3, faces2)
    cx_pos = pos[32, 32, :]
    print(f"[3] Position at texture center: {cx_pos.tolist()}  (expect ~[0, 0, 0])")
    assert abs(cx_pos[0].item()) < 0.1 and abs(cx_pos[1].item()) < 0.1

    # Test 5: realistic UV timing (2048px)
    N_charts = 1000
    uvs_list, faces_list, offset = [], [], 0
    for c in range(N_charts):
        _cx = (c % 32) / 32.0 + 0.016
        _cy = (c // 32) / 32.0 + 0.016
        scale = 0.025
        n_v = 20
        verts = (torch.rand(n_v, 2) * scale + torch.tensor([_cx, _cy])).clamp(0, 1)
        fidx = torch.randint(0, n_v, (15, 3))
        uvs_list.append(verts)
        faces_list.append(fidx + offset)
        offset += n_v

    uvs_r = torch.cat(uvs_list).cuda()
    faces_r = torch.cat(faces_list).to(torch.int32).cuda()
    t0 = time.time()
    rast_id_r, rast_bary_r = rasterize_uv(uvs_r, faces_r, 2048)
    torch.cuda.synchronize()
    t1 = time.time()
    n_r = (rast_id_r > 0).sum().item()
    print(f"[4] Realistic UV layout (15K faces, 2048px): {t1-t0:.2f}s, {n_r} pixels covered")

    print("\nAll tests PASSED.")
