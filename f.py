"""
GLB -> textured OBJ (+ .mtl + texture images), optionally decimated with UVs preserved.

Usage:
    python glb_to_textured_obj.py model.glb out_dir [--faces 350000]

Output (in out_dir):
    <name>.obj / <name>.mtl / textures   full-resolution export
    <name>_<N>.obj / .mtl                decimated version (only if the mesh has more than N faces)

Needs: pip install trimesh pillow pymeshlab
"""

import argparse
import os
import sys

import trimesh


def export_textured_obj(glb_path, out_dir, name):
    # Load as a Scene (no force='mesh') so per-mesh materials/textures survive.
    scene = trimesh.load(glb_path, force="mesh")
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.Scene(scene)

    meshes = scene.dump()  # list of meshes with scene transforms applied
    n_faces = sum(len(m.faces) for m in meshes)
    textured = [
        type(m.visual).__name__ == "TextureVisuals" and m.visual.uv is not None
        for m in meshes
    ]
    print(
        f"[load] {len(meshes)} meshes, {n_faces} faces, textured: {sum(textured)}/{len(meshes)}"
    )
    if not any(textured):
        print(
            "[warn] no mesh in this GLB carries UVs + texture; the OBJ will have no texture."
        )

    os.makedirs(out_dir, exist_ok=True)
    obj_text, files = trimesh.exchange.obj.export_obj(
        scene,
        include_normals=True,
        include_texture=True,
        return_texture=True,
        mtl_name=f"{name}.mtl",
    )
    obj_path = os.path.join(out_dir, f"{name}.obj")
    with open(obj_path, "w") as f:
        f.write(obj_text)
    for fname, data in files.items():  # the .mtl and the texture images
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(data)
    print(f"[export] {obj_path} (+ {len(files)} files: {', '.join(files)})")
    return obj_path, n_faces


def decimate_with_uvs(obj_path, target_faces):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(obj_path)
    if not ms.current_mesh().has_wedge_tex_coord():
        sys.exit(
            "[error] loaded OBJ has no UVs, can't do texture-preserving decimation"
        )

    ms.meshing_decimation_quadric_edge_collapse_with_texture(
        targetfacenum=target_faces,
        preserveboundary=True,
    )
    out_path = obj_path.replace(".obj", f"_{target_faces}.obj")
    # Saved next to the original so the .mtl still finds the texture files.
    ms.save_current_mesh(out_path)
    print(f"[decimate] {ms.current_mesh().face_number()} faces -> {out_path}")
    return out_path


def check_obj(path):
    counts = {"v": 0, "vt": 0, "vn": 0, "f": 0}
    mtllib = None
    with open(path) as f:
        for line in f:
            tag = line.split(" ", 1)[0]
            if tag in counts:
                counts[tag] += 1
            elif tag == "mtllib":
                mtllib = line.split(None, 1)[1].strip()
    print(f"[check] {os.path.basename(path)}: {counts}, mtllib={mtllib}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out_dir")
    ap.add_argument("--faces", type=int, default=350000, help="decimate if above this")
    args = ap.parse_args()

    name = os.path.splitext(os.path.basename(args.glb))[0]
    obj_path, n_faces = export_textured_obj(args.glb, args.out_dir, name)
    check_obj(obj_path)

    if n_faces > args.faces:
        check_obj(decimate_with_uvs(obj_path, args.faces))
    else:
        print(f"[skip] {n_faces} <= {args.faces} faces, no decimation needed")


if __name__ == "__main__":
    main()
