from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

from src.config import OUTPUT_DIR


def trimesh_to_pyvista(mesh: trimesh.Trimesh) -> pv.PolyData:
    faces = mesh.faces
    n_faces = len(faces)
    pv_faces = np.column_stack([np.full(n_faces, 3), faces]).ravel()
    return pv.PolyData(mesh.vertices.copy(), pv_faces)


def _setup_camera(plotter):
    plotter.camera_position = "xy"
    plotter.camera.azimuth = 20
    plotter.camera.elevation = 15


def render_meshes_side_by_side(
    meshes: list[trimesh.Trimesh],
    titles: list[str],
    filename: str,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(meshes)
    pl = pv.Plotter(shape=(1, n), off_screen=True, window_size=(450 * n, 450))

    for i, (mesh, title) in enumerate(zip(meshes, titles)):
        pl.subplot(0, i)
        pv_mesh = trimesh_to_pyvista(mesh)
        pl.add_mesh(pv_mesh, color="orange", show_edges=False, smooth_shading=True)
        pl.add_text(title, font_size=10, position="upper_left")
        _setup_camera(pl)

    out_path = output_dir / filename
    pl.show(screenshot=str(out_path))
    pl.close()
    return out_path


def render_deformation_steps(
    meshes: list[trimesh.Trimesh],
    source_name: str,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    n_steps = len(meshes)
    titles = [f"t={i / (n_steps - 1):.2f}" for i in range(n_steps)]
    titles[0] = f"{source_name} (t=0)"
    titles[-1] = "teapot (t=1)"
    filename = f"deformation_{source_name}.png"
    return render_meshes_side_by_side(meshes, titles, filename, output_dir)


def render_rotation_invariance(
    meshes_per_rotation: list[list[trimesh.Trimesh]],
    rotation_labels: list[str],
    source_name: str,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    n_rotations = len(meshes_per_rotation)
    pl = pv.Plotter(
        shape=(n_rotations, 2),
        off_screen=True,
        window_size=(900, 450 * n_rotations),
    )

    for row, (meshes, label) in enumerate(zip(meshes_per_rotation, rotation_labels)):
        input_mesh, output_mesh = meshes

        pl.subplot(row, 0)
        pl.add_mesh(trimesh_to_pyvista(input_mesh), color="steelblue", smooth_shading=True)
        pl.add_text(f"Input: {label}", font_size=9, position="upper_left")
        _setup_camera(pl)

        pl.subplot(row, 1)
        pl.add_mesh(trimesh_to_pyvista(output_mesh), color="orange", smooth_shading=True)
        pl.add_text("Output (t=1)", font_size=9, position="upper_left")
        _setup_camera(pl)

    filename = f"invariance_{source_name}.png"
    out_path = output_dir / filename
    pl.show(screenshot=str(out_path))
    pl.close()
    return out_path
