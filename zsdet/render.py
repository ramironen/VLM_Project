"""Multi-view CAD rendering with Open3D (textured or grey)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def fibonacci_views(n: int = 42) -> list[tuple[float, float]]:
    """Return (elevation_deg, azimuth_deg) pairs spaced roughly evenly on a sphere."""
    views: list[tuple[float, float]] = []
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        y = 1 - ((i + 0.5) / n) * 2  # +0.5 keeps views off the exact poles (degenerate camera up)
        elev = float(np.degrees(np.arcsin(np.clip(y, -1, 1))))
        azim = float(np.degrees((i * golden) % (2 * np.pi)))
        views.append((elev, azim))
    return views


def _load_bop_textured_mesh(
    cad_path: str | Path, texture_path: str | Path, flip_v: bool = False
) -> o3d.geometry.TriangleMesh | None:
    """Parse an ASCII BOP PLY with per-vertex (texture_u, texture_v) into a textured mesh.

    Returns None if the file has no texture coordinates or is not ASCII.
    """
    with open(cad_path, "r") as f:
        header: list[str] = []
        for line in f:
            header.append(line.strip())
            if line.strip() == "end_header":
                break
        if "format ascii 1.0" not in header:
            return None
        props = [h.split()[-1] for h in header if h.startswith("property float")]
        if "texture_u" not in props:
            return None
        n_v = int([h for h in header if h.startswith("element vertex")][0].split()[-1])
        n_f = int([h for h in header if h.startswith("element face")][0].split()[-1])
        verts = np.array([f.readline().split() for _ in range(n_v)], dtype=np.float64)
        faces = np.array([f.readline().split()[1:4] for _ in range(n_f)], dtype=np.int64)

    xyz = verts[:, [props.index(k) for k in ("x", "y", "z")]]
    uv = verts[:, [props.index("texture_u"), props.index("texture_v")]].copy()
    if flip_v:  # Open3D already treats v as bottom-origin like the PLY, so off by default
        uv[:, 1] = 1.0 - uv[:, 1]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(xyz)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uv[faces.reshape(-1)])
    mesh.triangle_material_ids = o3d.utility.IntVector([0] * len(faces))
    mesh.textures = [o3d.io.read_image(str(texture_path))]
    return mesh


def render_cad_views(
    cad_path: str | Path,
    out_dir: str | Path,
    n_views: int = 42,
    size: int = 448,
    grey: bool = False,
    texture_path: str | Path | None = None,
) -> list[Path]:
    """Render a CAD mesh from many viewpoints; save RGB + mask PNGs and return RGB paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    texture_img = None
    if texture_path is not None and Path(texture_path).exists() and not grey:
        # BOP/HOPE PLYs store per-vertex texture_u/texture_v which Open3D ignores,
        # so load them ourselves and attach the texture PNG.
        mesh = _load_bop_textured_mesh(cad_path, texture_path)
        if mesh is not None:
            texture_img = o3d.io.read_image(str(texture_path))
    if texture_img is None:
        mesh = o3d.io.read_triangle_mesh(str(cad_path))
        if grey or not mesh.has_vertex_colors():
            mesh.paint_uniform_color([0.6, 0.6, 0.6])

    mesh.compute_vertex_normals()
    bounds = mesh.get_axis_aligned_bounding_box()
    extent = float(np.linalg.norm(bounds.get_extent()))
    center = bounds.get_center()
    distance = max(extent * 1.3, 1e-3)

    renderer = o3d.visualization.rendering.OffscreenRenderer(size, size)
    scene = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    if texture_img is not None:
        # Unlit: show the true texture colours (the default light leaves objects dark).
        mat.shader = "defaultUnlit"
        mat.base_color = [1.0, 1.0, 1.0, 1.0]
        mat.albedo_img = texture_img
    else:
        mat.shader = "defaultLit"
        if grey:
            mat.base_color = [0.6, 0.6, 0.6, 1.0]
    scene.add_geometry("obj", mesh, mat)

    paths: list[Path] = []
    for i, (elev, azim) in enumerate(fibonacci_views(n_views)):
        elev_r = np.radians(elev)
        azim_r = np.radians(azim)
        eye = center + distance * np.array(
            [
                np.cos(elev_r) * np.cos(azim_r),
                np.sin(elev_r),
                np.cos(elev_r) * np.sin(azim_r),
            ]
        )
        up = [0.0, 0.0, 1.0] if abs(elev) > 75 else [0.0, 1.0, 0.0]  # avoid degenerate up near poles
        renderer.setup_camera(60.0, center, eye, up)
        # Open3D occasionally returns a blank/black frame (not ready yet); re-render until the
        # object is visible and has real colour (at most 6 tries).
        for _try in range(6):
            img = np.asarray(renderer.render_to_image())
            rgb = np.array(img[..., :3])
            # Exact object mask from the depth buffer: background pixels have depth exactly
            # 1.0 (far plane), object pixels are strictly less. (A colour threshold fails
            # because the lit background is light grey, not pure white.)
            depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=False))
            obj = np.isfinite(depth) & (depth < 1.0)
            if obj.mean() > 0.01 and (texture_img is None or rgb[obj].mean() > 10):
                break
        mask = obj.astype(np.uint8) * 255
        rgb[~obj] = 255  # clean white background in the saved render

        rgb_path = out_dir / f"view_{i:03d}.png"
        mask_path = out_dir / f"view_{i:03d}_mask.png"
        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(mask).save(mask_path)
        paths.append(rgb_path)

    # Release GPU / GL resources.
    del renderer
    return paths
