#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 3
PIPELINE_VERSION = "3.0.0"
ALIGNED_PROTEIN_AXIS = (-0.9975257504781797, 0.0603857263884184, -0.03599918306694417)
SUPPLIED_NYLON_ROI_AXIS_POINT_A = (15.68610322, 34.11965086, 15.15073229)
SUPPLIED_NYLON_NATIVE_AXIS_POINT_A = (15.68610322, 33.75987287, 20.48624713)
SUPPLIED_NYLON_NORMAL = (-1.0, 0.0, 0.0)
DEFAULT_U_HINT = (0.0, -1.0, 0.0)

SUPPLIED_NYLON_ADJACENT_NORMALS = (
    (-0.5106372010275039, -0.0165423056080986, 0.8596371333600624),
    (0.5106372010275039, 0.0165423056080986, -0.8596371333600624),
    (0.0, 0.9998148979820791, 0.0192397965977849),
    (0.0, -0.9998148979820791, -0.0192397965977849),
)


@dataclass
class NylonFacet:
    target_depth_A: float = 3.0
    adjacent_guard_A: float = 4.0
    adjacent_normals: tuple = SUPPLIED_NYLON_ADJACENT_NORMALS
    center_mode: str = "facet_centroid"
    face_margin_A: float = 0.1

    def validate(self, outward_axis):
        if self.center_mode not in {"native_axis", "audited_roi", "facet_centroid"}:
            raise ValueError("Nylon center_mode must be native_axis, audited_roi or facet_centroid.")
        if not np.isfinite(self.target_depth_A) or self.target_depth_A <= 0:
            raise ValueError("target_depth_A must be finite and positive.")
        if not np.isfinite(self.adjacent_guard_A) or self.adjacent_guard_A <= 0:
            raise ValueError("adjacent_guard_A must be finite and positive.")
        if not np.isfinite(self.face_margin_A) or self.face_margin_A < 0:
            raise ValueError("face_margin_A must be finite and nonnegative.")
        normals = np.asarray([unit(n) for n in self.adjacent_normals])
        if normals.ndim != 2 or normals.shape[0] < 4:
            raise ValueError("Supply at least four directed adjacent macro-face normals for this cuboid frame.")
        n = unit(outward_axis)
        if np.any(np.abs(normals @ n) > .999):
            raise ValueError("An adjacent normal is parallel to the target normal; check the facet frame.")
        hint = np.eye(3)[np.argmin(np.abs(n))]
        eu = unit(hint-(hint@n)*n); ev = np.cross(n, eu)
        angles = np.sort(np.arctan2(normals@ev, normals@eu))
        gaps = np.diff(np.r_[angles,angles[0]+2*np.pi])
        if gaps.max() >= np.pi-1e-8:
            raise ValueError("Adjacent normals do not enclose the target wall in both in-plane directions.")


def polygon_centroid(uv):
    from scipy.spatial import ConvexHull
    if len(uv) < 3 or np.linalg.matrix_rank(uv - np.mean(uv, axis=0)) < 2:
        raise ValueError("The selected nylon wall has no two-dimensional footprint.")
    hull = ConvexHull(uv)
    p = np.asarray(uv)[hull.vertices]
    nxt = np.roll(p, -1, axis=0)
    cross = p[:, 0] * nxt[:, 1] - nxt[:, 0] * p[:, 1]
    centroid = ((p + nxt) * cross[:, None]).sum(0) / (3 * cross.sum())
    return centroid, p, float(abs(cross.sum()) / 2)


def classify_nylon_walls(xyz, outward_axis, adjacent_normals):
    n = unit(outward_axis)
    normals = np.asarray([n, -n, *[unit(a) for a in adjacent_normals]])
    xyz = np.asarray(xyz, float)
    distances = np.max(xyz @ normals.T, axis=0)-xyz @ normals.T
    labels = np.argmin(distances, axis=1).astype(np.int16)
    return labels, distances


def select_nylon_facet(xyz, outward_axis, facet=None):
    facet = facet or NylonFacet()
    facet.validate(outward_axis)
    xyz = np.asarray(xyz, float)
    n = unit(outward_axis)
    normals = np.asarray([unit(a) for a in facet.adjacent_normals])
    target_depth = np.max(xyz @ n) - xyz @ n
    adjacent_depths = np.max(xyz @ normals.T, axis=0) - xyz @ normals.T
    selected = (target_depth <= facet.target_depth_A + 1e-10)
    selected &= np.all(adjacent_depths > facet.adjacent_guard_A + 1e-10, axis=1)
    labels, wall_depths = classify_nylon_walls(xyz, outward_axis, facet.adjacent_normals)
    clearance = np.min(wall_depths[:, 1:], axis=1)-target_depth
    selected &= (labels == 0) & (clearance > facet.face_margin_A+1e-10)
    if selected.sum() < 3:
        raise ValueError("No usable single nylon wall remains. Check normals, units and geometric guards.")
    audit = {"policy": "target is the uniquely nearest macro-wall AND target slab AND adjacent guards; filter AFTER visibility",
             "settings": asdict(facet), "selected_shell_points": int(selected.sum()),
             "excluded_shell_points": int((~selected).sum()),
             "selected_target_depth_max_A": float(target_depth[selected].max()),
             "selected_adjacent_depth_min_A": float(adjacent_depths[selected].min()),
             "selected_wall_clearance_min_A": float(clearance[selected].min()),
             "selected_foreign_wall_points": int(np.sum(labels[selected] != 0)),
             "macro_wall_labels": {"0": "target", "1": "opposite", "2+": "adjacent normals in configured order"},
             "limitation": "Conservative single-wall core. Rounded boundary zones are excluded; not an exact molecular facet annotation."}
    return selected, audit


@dataclass
class Shell:
    path: Path | None
    xyz: np.ndarray
    charge: np.ndarray
    source_line: np.ndarray


@dataclass
class Settings:
    pixel_size_A: float = 1.0
    point_radius_A: float = 0.75
    point_visibility: str = "hpr"
    hpr_camera_distance_factor: float = 100.0
    hpr_radius_factor: float = 10_000.0
    padding_pixels: int = 1
    roi_radius_A: float | None = None
    max_depth_A: float | None = None
    charge_scale: float = 1.0
    method: str = "auto"
    max_grid_pixels: int = 1_000_000

    def validate(self):
        for key in ("pixel_size_A", "point_radius_A", "charge_scale"):
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive.")
        for key in ("hpr_camera_distance_factor", "hpr_radius_factor"):
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 1:
                raise ValueError(f"{key} must be finite and greater than one.")
        if self.point_visibility not in {"hpr", "none"}:
            raise ValueError("point_visibility must be hpr or none (unfiltered diagnostic).")
        for key in ("roi_radius_A", "max_depth_A"):
            value = getattr(self, key)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be None or finite and nonnegative.")
        if self.padding_pixels < 0 or int(self.padding_pixels) != self.padding_pixels:
            raise ValueError("padding_pixels must be a nonnegative integer.")
        if self.method not in {"auto", "points", "mesh"}:
            raise ValueError("method must be auto, points, or mesh.")
        if self.max_grid_pixels < 1:
            raise ValueError("max_grid_pixels must be positive.")


def vector(value, label="vector"):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{label}: expected three finite coordinates.")
    return arr


def unit(value, label="direction"):
    arr = vector(value, label)
    norm = np.linalg.norm(arr)
    if norm < 1e-12:
        raise ValueError(f"{label} must be nonzero.")
    return arr / norm


def read_axis_samples(path):
    samples = {}
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        sep = re.search(r"[,;\t]", text)
        fields = next(csv.reader([text], delimiter=sep.group() if sep else ","))
        if len(fields) < 2:
            raise ValueError(f"{path}:{lineno}: expected a sample name and coordinates.")
        name = fields[0].strip()
        tail = ",".join(fields[1:]).strip().strip('"').strip("[]() ")
        if name.lower() in {"name", "protein", "sample"} and (
                "exit" in tail.lower() or tail.replace(" ", "").lower() == "x,y,z"):
            continue
        try:
            vals = [float(x) for x in re.split(r"[,;\s]+", tail) if x]
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid coordinates.") from exc
        if not name or name in samples:
            raise ValueError(f"{path}:{lineno}: empty or duplicate sample name.")
        samples[name] = vector(vals, name)
    if not samples:
        raise ValueError("The axis calibration file is empty.")
    return samples


def infer_axis(samples, center_A=(0, 0, 0), tolerance_deg=2.0):
    center = vector(center_A, "calibration center")
    if not samples or not np.isfinite(tolerance_deg) or not 0 <= tolerance_deg < 90:
        raise ValueError("Supply axis samples and a tolerance in [0,90) degrees.")
    dirs = np.stack([unit(vector(v) - center) for v in samples.values()])
    if np.linalg.norm(dirs.mean(0)) < 1e-12:
        raise ValueError("Calibration axes differ or cancel: opposite directions do not identify one binding face.")
    n = unit(dirs.mean(0), "mean directed sample axis")
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(dirs, n), axis=1), dirs @ n))
    if angles.max() > tolerance_deg + 1e-10:
        raise ValueError(f"Calibration axes differ by up to {angles.max():.6g} degrees. "
                         "Check rotational alignment; do not use a common axis.")
    return n, {"direction": n.tolist(), "center_A": center.tolist(),
               "sample_count": len(samples), "max_deviation_deg": float(angles.max()),
               "tolerance_deg": tolerance_deg,
               "samples": {name: np.asarray(v).tolist() for name, v in samples.items()},
               "assumption": "Unlabelled structures share the same rotational alignment."}


def read_charge_shell(path):
    path = Path(path)
    xyz, q, lines = [], [], []
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            qfield = "charge_raw" if "charge_raw" in headers else "charge"
            if not {"x", "y", "z", qfield}.issubset(headers):
                raise ValueError("Shell CSV must contain x,y,z,charge_raw (or charge).")
            for i, row in enumerate(reader, 2):
                try:
                    xyz.append([float(row[k]) for k in ("x", "y", "z")])
                    q.append(float(row[qfield]))
                    lines.append(i)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{i}: invalid numeric shell record.") from exc
    elif path.suffix.lower() == ".pdb":
        text_lines = path.read_text().splitlines()
        if sum(line.startswith("MODEL ") for line in text_lines) > 1:
            raise ValueError("Split multiple PDB models before projection.")
        for i, line in enumerate(text_lines, 1):
            if line[:6].strip() not in {"ATOM", "HETATM"}:
                continue
            try:
                xyz.append([float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54))])
                # Accept both standard B-factor and SURFMAP's extended field,
                # including when a previous pipeline appended a depth column.
                standard = line[60:66].strip()
                token = re.match(r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))", line[60:])
                btext = token.group(1) if standard and token else standard
                q.append(float(btext))
                lines.append(i)
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: invalid XYZ or missing charge in B-factor.") from exc
    else:
        raise ValueError("Input must be an existing mapped-shell PDB or charge CSV.")
    xyz, q = np.asarray(xyz, float), np.asarray(q, float)
    if xyz.size == 0 or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{path}: no surface points.")
    if not np.isfinite(xyz).all() or not np.isfinite(q).all():
        raise ValueError(f"{path}: non-finite surface coordinates or charges.")
    return Shell(path, xyz, q, np.asarray(lines, int))


def build_frame(xyz, axis_point_A=(0, 0, 0), outward_axis=ALIGNED_PROTEIN_AXIS,
                u_hint=DEFAULT_U_HINT):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError("xyz must be a nonempty, finite (N,3) array.")
    c = vector(axis_point_A, "axis point")
    n = unit(outward_axis)
    hint = unit(u_hint, "u hint")
    uraw = hint - (hint @ n) * n
    if np.linalg.norm(uraw) < 1e-8:
        # Deterministic fallback; recorded so the orientation is reproducible.
        hint = np.eye(3)[np.argmin(np.abs(n))]
        uraw = hint - (hint @ n) * n
    u = unit(uraw)
    v = np.cross(n, u)
    height = (xyz - c) @ n
    support = float(height.max())
    origin = c + support * n
    uv = (xyz - origin) @ np.stack([u, v], axis=1)
    depth = support - height
    reconstructed = origin + uv[:, 0, None] * u + uv[:, 1, None] * v - depth[:, None] * n
    error = np.linalg.norm(xyz - reconstructed, axis=1)
    return {"axis_point_A": c, "normal": n, "u_axis": u, "v_axis": v,
            "plane_origin_A": origin, "support_offset_A": support,
            "uv_A": uv, "depth_A": depth,
            "reconstruction_max_error_A": float(error.max())}


def _msms_records(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"{path}: empty MSMS file.")
    try:
        count = int(rows[0][0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"{path}: missing MSMS count header.") from exc
    records = rows[1:]
    if len(records) != count:
        raise ValueError(f"{path}: header count {count} differs from {len(records)} records.")
    return records


def read_msms_mesh(vert_path, face_path, shell_xyz, tolerance_A=0.002):
    try:
        xyz = np.asarray([[float(t) for t in r[:3]] for r in _msms_records(vert_path)])
        faces = np.asarray([[int(t) - 1 for t in r[:3]] for r in _msms_records(face_path)], dtype=int)
    except ValueError as exc:
        raise ValueError("Invalid MSMS vertex/triangle record.") from exc
    shell_xyz = np.asarray(shell_xyz)
    if xyz.shape != shell_xyz.shape or not np.isfinite(xyz).all():
        raise ValueError("MSMS vertices and mapped shell have different point counts.")
    error = np.linalg.norm(xyz - shell_xyz, axis=1)
    if error.max() > tolerance_A:
        raise ValueError(f"MSMS-to-shell vertex order/frame mismatch: max {error.max():.6g} Å. "
                         "Use the mesh that generated this shell and the same rigid transform.")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0 or faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("Invalid MSMS triangle indices.")
    return faces, {"vert_path": str(Path(vert_path).resolve()), "face_path": str(Path(face_path).resolve()),
                   "max_vertex_error_A": float(error.max()), "triangle_count": len(faces)}


def _grid(uv, settings):
    s = settings.pixel_size_A
    if settings.roi_radius_A is not None:
        ku = kv = int(np.ceil(settings.roi_radius_A / s)) + settings.padding_pixels
    else:
        margin = settings.point_radius_A if settings.method in {"points", "auto"} else 0.0
        ku, kv = np.ceil((np.max(np.abs(uv), axis=0) + margin) / s).astype(int) + settings.padding_pixels
    pixels = (2 * ku + 1) * (2 * kv + 1)
    if pixels > settings.max_grid_pixels:
        raise MemoryError(f"Requested {pixels:,} pixels. Check units/alignment or increase pixel_size_A. "
                          f"max_grid_pixels={settings.max_grid_pixels:,}.")
    # Odd dimensions place zero EXACTLY on a pixel centre for every structure.
    return np.arange(-ku, ku + 1, dtype=float) * s, np.arange(-kv, kv + 1, dtype=float) * s


def _point_zbuffer(uv, depth, charge, u_values, v_values, radius):
    shape = (len(v_values), len(u_values))
    dmap = np.full(shape, np.inf)
    qmap = np.full(shape, np.nan)
    source = np.full(shape, -1, dtype=np.int64)
    candidates = np.zeros(shape, dtype=np.int32)
    s = u_values[1] - u_values[0] if len(u_values) > 1 else 1.0
    for pid, ((up, vp), dp, qp) in enumerate(zip(uv, depth, charge)):
        left = max(0, int(np.ceil((up - radius - u_values[0]) / s - 1e-9)))
        right = min(shape[1] - 1, int(np.floor((up + radius - u_values[0]) / s + 1e-9)))
        bottom = max(0, int(np.ceil((vp - radius - v_values[0]) / s - 1e-9)))
        top = min(shape[0] - 1, int(np.floor((vp + radius - v_values[0]) / s + 1e-9)))
        if left > right or bottom > top:
            continue
        u = u_values[left:right + 1][None, :]
        v = v_values[bottom:top + 1][:, None]
        covered = (u - up) ** 2 + (v - vp) ** 2 <= radius ** 2 + 1e-10
        block = np.s_[bottom:top + 1, left:right + 1]
        candidates[block] += covered
        nearer = covered & (dp < dmap[block] - 1e-10)
        dmap[block][nearer] = dp
        qmap[block][nearer] = qp
        source[block][nearer] = pid
    dmap[~np.isfinite(dmap)] = np.nan
    return {"charge_raw": qmap, "depth_A": dmap, "source_point_id": source,
            "source_face_id": np.full(shape, -1, dtype=np.int64),
            "candidate_count": candidates, "barycentric_weights": None}


def _hpr_candidates(xyz, frame, settings):
    from scipy.spatial import ConvexHull, QhullError
    if len(xyz) < 4:
        return np.ones(len(xyz), bool), {"method": "hpr", "status": "too few points; all considered", "retained_points": len(xyz)}
    diameter = float(np.linalg.norm(np.ptp(xyz, axis=0)))
    if diameter < 1e-12:
        return np.ones(len(xyz), bool), {"method": "hpr", "status": "coincident points; all considered", "retained_points": len(xyz)}
    # A coordinate-origin translation must not change which points HPR sees.
    # Place the viewer above the FULL-shell centroid projected onto the same
    # support plane, rather than above the configurable in-plane map origin.
    centroid = xyz.mean(axis=0)
    plane_level = float(frame["plane_origin_A"] @ frame["normal"])
    camera_base = centroid + (plane_level-centroid@frame["normal"])*frame["normal"]
    camera = camera_base + settings.hpr_camera_distance_factor * diameter * frame["normal"]
    rel = xyz - camera
    radii = np.linalg.norm(rel, axis=1)
    radius = float(radii.max() * settings.hpr_radius_factor)
    flipped = rel * (2 * radius / radii[:, None] - 1)
    # Positive coordinate-wise scaling and translation preserve convex hull
    # membership and improve numerical conditioning for this distant camera.
    cloud = np.vstack([flipped, np.zeros((1, 3))])
    center = cloud.mean(0)
    scale = np.maximum(np.ptp(cloud, axis=0), 1e-12)
    try:
        hull = ConvexHull((cloud - center) / scale)
        ids = hull.vertices[hull.vertices < len(xyz)]
    except QhullError as exc:
        # Collinear/degenerate inputs have no reliable three-dimensional HPR
        # hull. Do not randomize/joggle a molecular cloud silently.
        if np.linalg.matrix_rank(xyz - xyz.mean(0)) <= 1:
            ids = np.arange(len(xyz))
        else:
            raise ValueError("HPR visibility failed. Supply a matching mesh or explicitly select point_visibility='none' for diagnostics.") from exc
    mask = np.zeros(len(xyz), bool)
    mask[ids] = True
    return mask, {"method": "hpr", "status": "approximate point-cloud visibility",
                  "camera_A": camera.tolist(), "camera_distance_A": settings.hpr_camera_distance_factor * diameter,
                  "camera_anchor": "Full-shell centroid projected onto the support plane; independent of map-centre choice",
                  "radius_A": radius, "retained_points": int(mask.sum()),
                  "camera_distance_factor": settings.hpr_camera_distance_factor,
                  "radius_factor": settings.hpr_radius_factor,
                  "reference": "Katz, Tal & Basri (2007), DOI: 10.1145/1276377.1276407",
                  "limitation": "Finite distant-camera visibility estimate, not exact parallel-ray mesh occlusion."}


def _mesh_zbuffer(uv, depth, charge, faces, u_values, v_values):
    shape = (len(v_values), len(u_values))
    dmap = np.full(shape, np.inf)
    qmap = np.full(shape, np.nan)
    face_map = np.full(shape, -1, dtype=np.int64)
    weights_map = np.full((*shape, 3), np.nan)
    candidates = np.zeros(shape, dtype=np.int32)
    s = u_values[1] - u_values[0] if len(u_values) > 1 else 1.0
    skipped = 0
    for fid, ids in enumerate(faces):
        a, b, c = uv[ids]
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            skipped += 1
            continue
        lo = np.ceil((uv[ids].min(0) - [u_values[0], v_values[0]]) / s - 1e-9).astype(int)
        hi = np.floor((uv[ids].max(0) - [u_values[0], v_values[0]]) / s + 1e-9).astype(int)
        left, bottom = np.maximum(lo, 0)
        right, top = np.minimum(hi, [shape[1] - 1, shape[0] - 1])
        if left > right or bottom > top:
            continue
        U = u_values[left:right + 1][None, :]
        V = v_values[bottom:top + 1][:, None]
        w0 = ((b[1] - c[1]) * (U - c[0]) + (c[0] - b[0]) * (V - c[1])) / det
        w1 = ((c[1] - a[1]) * (U - c[0]) + (a[0] - c[0]) * (V - c[1])) / det
        w2 = 1 - w0 - w1
        covered = (w0 >= -1e-10) & (w1 >= -1e-10) & (w2 >= -1e-10)
        w = np.stack([w0, w1, w2], axis=-1)
        ds = w @ depth[ids]
        qs = w @ charge[ids]
        block = np.s_[bottom:top + 1, left:right + 1]
        candidates[block] += covered
        nearer = covered & (ds < dmap[block] - 1e-10)
        dmap[block][nearer] = ds[nearer]
        qmap[block][nearer] = qs[nearer]
        face_map[block][nearer] = fid
        weights_map[block][nearer] = w[nearer]
    dmap[~np.isfinite(dmap)] = np.nan
    return {"charge_raw": qmap, "depth_A": dmap, "source_point_id": np.full(shape, -1, dtype=np.int64),
            "source_face_id": face_map, "candidate_count": candidates,
            "barycentric_weights": weights_map, "zero_footprint_triangles": skipped}


def project_arrays(xyz, charges, axis_point_A=(0, 0, 0), outward_axis=ALIGNED_PROTEIN_AXIS,
                   u_hint=DEFAULT_U_HINT, settings=None, faces=None,
                   selection_mask=None, selection_audit=None):
    settings = settings or Settings()
    settings.validate()
    xyz, charges = np.asarray(xyz, float), np.asarray(charges, float)
    if charges.shape != (len(xyz),) or not np.isfinite(charges).all():
        raise ValueError("Expected one finite mapped charge per shell point.")
    frame = build_frame(xyz, axis_point_A, outward_axis, u_hint)
    selection = np.ones(len(xyz), bool) if selection_mask is None else np.asarray(selection_mask)
    if selection.shape != (len(xyz),) or selection.dtype != np.dtype(bool) or not selection.any():
        raise ValueError("selection_mask must contain one boolean per shell point and select at least one point.")
    method = settings.method
    if method == "auto":
        method = "mesh" if faces is not None else "points"
    if method == "mesh" and faces is None:
        raise ValueError("Mesh visibility requires matching MSMS .vert and .face files.")
    grid_settings = Settings(**asdict(settings))
    grid_settings.method = method
    u, v = _grid(frame["uv_A"][selection], grid_settings)
    if method == "mesh":
        raw_faces = np.asarray(faces)
        faces = np.asarray(faces, dtype=int)
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0 or not np.array_equal(faces, raw_faces):
            raise ValueError("faces must be an integer (N,3) array.")
        if faces.min() < 0 or faces.max() >= len(xyz):
            raise ValueError("Triangle index is outside the shell.")
        result = _mesh_zbuffer(frame["uv_A"], frame["depth_A"], charges, faces, u, v)
        candidate_mask = np.ones(len(xyz), bool)
        visibility_audit = None
    else:
        if settings.point_visibility == "hpr":
            candidate_mask, visibility_audit = _hpr_candidates(xyz, frame, settings)
        else:
            candidate_mask = np.ones(len(xyz), bool)
            visibility_audit = {"method": "none", "retained_points": len(xyz),
                                "limitation": "No point-cloud visibility prefilter; deeper layers may leak through sampling gaps."}
        candidate_ids = np.flatnonzero(candidate_mask)
        result = _point_zbuffer(frame["uv_A"][candidate_ids], frame["depth_A"][candidate_ids],
                               charges[candidate_ids], u, v, settings.point_radius_A)
        occupied = result["source_point_id"] >= 0
        result["source_point_id"][occupied] = candidate_ids[result["source_point_id"][occupied]]
    roi = np.ones((len(v), len(u)), dtype=bool)
    if settings.roi_radius_A is not None:
        roi = v[:, None] ** 2 + u[None, :] ** 2 <= settings.roi_radius_A ** 2 + 1e-10
    valid = np.isfinite(result["depth_A"]) & roi
    # Rasterize ALL first hits, then reject hits outside the requested wall.
    # Rasterizing only selected faces could expose a hidden layer behind an
    # excluded occluder. No new point is revealed by this selection.
    if selection_mask is not None:
        if method == "points":
            hit = result["source_point_id"] >= 0
            allowed = np.zeros_like(valid)
            allowed[hit] = selection[result["source_point_id"][hit]]
        else:
            hit = result["source_face_id"] >= 0
            allowed = np.zeros_like(valid)
            allowed[hit] = np.all(selection[faces[result["source_face_id"][hit]]], axis=1)
        valid &= allowed
    if settings.max_depth_A is not None:
        valid &= result["depth_A"] <= settings.max_depth_A + 1e-10
    for key in ("charge_raw", "depth_A"):
        result[key][~valid] = np.nan
    result["source_point_id"][~valid] = -1
    result["source_face_id"][~valid] = -1
    if result["barycentric_weights"] is not None:
        result["barycentric_weights"][~valid] = np.nan
    if np.any(valid) and np.nanmin(result["depth_A"]) < -1e-7:
        raise AssertionError("The first-contact plane intersects the mapped surface.")
    result["depth_A"][valid] = np.maximum(result["depth_A"][valid], 0.0)
    result.update({"charge": result["charge_raw"] / settings.charge_scale,
                   "valid_mask": valid, "roi_mask": roi, "u_A": u, "v_A": v,
                   "frame": frame, "settings": asdict(settings), "method": method,
                   "shell_xyz": xyz, "shell_charge_raw": charges, "faces": faces,
                   "raster_candidate_mask": candidate_mask, "point_visibility_audit": visibility_audit,
                   "geometric_selection_mask": selection, "facet_audit": selection_audit})
    selected = np.zeros(len(xyz), bool)
    if method == "points":
        selected[np.unique(result["source_point_id"][valid])] = True
    elif np.any(valid):
        selected[np.unique(faces[np.unique(result["source_face_id"][valid])])] = True
    result["contributing_point_mask"] = selected
    result["summary"] = {
        "shell_points": len(xyz), "contributing_points": int(selected.sum()),
        "visibility_candidate_points": int(candidate_mask.sum()),
        "grid_rows": len(v), "grid_columns": len(u), "valid_pixels": int(valid.sum()),
        "grid_occupancy_fraction": float(valid.mean()), "roi_pixels": int(roi.sum()),
        "roi_coverage_fraction": float(valid.sum() / roi.sum()),
        "depth_min_A": float(np.nanmin(result["depth_A"])) if valid.any() else None,
        "depth_median_A": float(np.nanmedian(result["depth_A"])) if valid.any() else None,
        "depth_max_A": float(np.nanmax(result["depth_A"])) if valid.any() else None,
        "charge_min": float(np.nanmin(result["charge"])) if valid.any() else None,
        "charge_max": float(np.nanmax(result["charge"])) if valid.any() else None,
        "reconstruction_max_error_A": frame["reconstruction_max_error_A"],
        "origin_column": len(u) // 2, "origin_row": len(v) // 2,
        "pixel_size_A": settings.pixel_size_A, "method": method,
    }
    if method == "points" and valid.any():
        rows, cols = np.nonzero(valid)
        ids = result["source_point_id"][valid]
        offsets = np.hypot(u[cols] - frame["uv_A"][ids, 0], v[rows] - frame["uv_A"][ids, 1])
        result["summary"]["max_representative_lateral_offset_A"] = float(offsets.max())
    if not valid.any():
        warnings.warn("No valid pixels: check the ROI, scale, point radius and surface orientation.")
    return result


def project_nylon_file(path, axis_point_A=SUPPLIED_NYLON_NATIVE_AXIS_POINT_A,
                       outward_axis=SUPPLIED_NYLON_NORMAL, u_hint=DEFAULT_U_HINT,
                       settings=None, facet=None, mesh_vert_path=None, mesh_face_path=None,
                       audited_roi_axis_point_A=None):
    facet = facet or NylonFacet()
    shell = read_charge_shell(path)
    selection, audit = select_nylon_facet(shell.xyz, outward_axis, facet)
    initial = build_frame(shell.xyz, axis_point_A, outward_axis, u_hint)
    cuv, hull, area = polygon_centroid(initial["uv_A"][selection])
    centroid = initial["plane_origin_A"] + cuv[0] * initial["u_axis"] + cuv[1] * initial["v_axis"]
    candidates = {"native_axis": vector(axis_point_A), "facet_centroid": centroid}
    if audited_roi_axis_point_A is not None:
        candidates["audited_roi"] = vector(audited_roi_axis_point_A)
    if facet.center_mode not in candidates:
        raise ValueError("audited_roi mode requires audited_roi_axis_point_A for this nylon.")
    center_rows = []
    for name, point in candidates.items():
        f = build_frame(shell.xyz, point, outward_axis, u_hint)
        off = (centroid - f["plane_origin_A"]) @ np.stack([f["u_axis"], f["v_axis"]], axis=1)
        center_rows.append({"center_mode": name, "plane_origin_A": f["plane_origin_A"].tolist(),
                            "facet_centroid_u_A": float(off[0]), "facet_centroid_v_A": float(off[1]),
                            "distance_to_facet_centroid_A": float(np.linalg.norm(off)),
                            "selected": name == facet.center_mode})
    faces, mesh_audit = None, None
    if (mesh_vert_path is None) != (mesh_face_path is None):
        raise ValueError("Provide BOTH mesh_vert_path and mesh_face_path, or neither.")
    if mesh_vert_path is not None:
        faces, mesh_audit = read_msms_mesh(mesh_vert_path, mesh_face_path, shell.xyz)
    audit.update({"footprint_hull_area_A2": area, "geometric_centroid_A": centroid.tolist(),
                  "centering": "Nylon-only area centroid of guarded footprint" if facet.center_mode == "facet_centroid"
                  else "Explicit nylon anchor; geometric footprint offset is reported separately",
                  "center_audit": center_rows})
    result = project_arrays(shell.xyz, shell.charge, candidates[facet.center_mode], outward_axis,
                            u_hint, settings, faces, selection, audit)
    result.update({"input_path": str(shell.path.resolve()),
                   "input_sha256": hashlib.sha256(shell.path.read_bytes()).hexdigest(),
                   "source_line": shell.source_line, "mesh_audit": mesh_audit})
    labels, _ = classify_nylon_walls(shell.xyz, outward_axis, facet.adjacent_normals)
    result["shell_macro_wall_id"] = labels
    rendered_labels = np.full(result["valid_mask"].shape, -1, dtype=np.int16)
    valid = result["valid_mask"]
    if result["method"] == "points":
        rendered_labels[valid] = labels[result["source_point_id"][valid]]
    elif valid.any():
        vertices = faces[result["source_face_id"][valid]]
        if np.any(labels[vertices] != 0):
            raise AssertionError("A rendered nylon triangle has a vertex on another macro-wall.")
        rendered_labels[valid] = 0
    result["macro_wall_id"] = rendered_labels
    audit["rendered_foreign_wall_pixels"] = int(np.sum(rendered_labels[valid] != 0))
    audit["single_wall_verified"] = bool(valid.any() and audit["rendered_foreign_wall_pixels"] == 0)
    result["summary"].update({"nylon_center_mode": facet.center_mode,
                              "facet_selected_points": int(selection.sum()),
                              "foreign_wall_pixels": audit["rendered_foreign_wall_pixels"]})
    # Assert that no neighbouring-face source survived either backend.
    if np.any(result["contributing_point_mask"] & ~selection):
        raise AssertionError("An excluded nylon wall contributed to the output map.")
    return result


def project_file(path, axis_point_A=(0, 0, 0), outward_axis=ALIGNED_PROTEIN_AXIS,
                 u_hint=DEFAULT_U_HINT, settings=None, mesh_vert_path=None, mesh_face_path=None):
    shell = read_charge_shell(path)
    faces, mesh_audit = None, None
    if (mesh_vert_path is None) != (mesh_face_path is None):
        raise ValueError("Provide BOTH mesh_vert_path and mesh_face_path, or neither.")
    if mesh_vert_path is not None:
        faces, mesh_audit = read_msms_mesh(mesh_vert_path, mesh_face_path, shell.xyz)
    result = project_arrays(shell.xyz, shell.charge, axis_point_A, outward_axis, u_hint, settings, faces)
    result["input_path"] = str(shell.path.resolve())
    result["input_sha256"] = hashlib.sha256(shell.path.read_bytes()).hexdigest()
    result["source_line"] = shell.source_line
    if mesh_audit:
        for key in ("vert_path", "face_path"):
            mesh_audit[key.replace("_path", "_sha256")] = hashlib.sha256(Path(mesh_audit[key]).read_bytes()).hexdigest()
    result["mesh_audit"] = mesh_audit
    return result


def audit_nylon_center_modes(path, axis_point_A, outward_axis=SUPPLIED_NYLON_NORMAL,
                            u_hint=DEFAULT_U_HINT, settings=None, facet=None,
                            audited_roi_axis_point_A=None, mesh_vert_path=None,
                            mesh_face_path=None, show=True, save_figure_path=None):
    facet = facet or NylonFacet(); settings = settings or Settings()
    rows = []; previous_selection = previous_candidates = None
    common_half_extent = np.zeros(2)
    if show or save_figure_path is not None:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
        cmap = plt.get_cmap("bwr_r").copy(); cmap.set_bad("#e5e5e5")
    for i, mode in enumerate(("native_axis", "audited_roi", "facet_centroid")):
        current_facet = NylonFacet(**{**asdict(facet), "center_mode":mode})
        result = project_nylon_file(path, axis_point_A, outward_axis, u_hint, settings,
                                    current_facet, mesh_vert_path, mesh_face_path,
                                    audited_roi_axis_point_A)
        selection, candidates = result["geometric_selection_mask"], result["raster_candidate_mask"]
        if previous_selection is not None:
            if not np.array_equal(selection,previous_selection) or not np.array_equal(candidates,previous_candidates):
                raise AssertionError("Changing the nylon origin changed wall membership or visibility.")
        previous_selection, previous_candidates = selection.copy(), candidates.copy()
        audit = result["facet_audit"]
        if not audit["single_wall_verified"]:
            raise ValueError(f"{mode}: no valid single-wall output; inspect normals and selection.")
        center = next(r for r in audit["center_audit"] if r["center_mode"]==mode)
        rows.append({"center_mode":mode, "selected_wall_points":int(selection.sum()),
                     "visibility_candidates":int(candidates.sum()),
                     "contributing_points":result["summary"]["contributing_points"],
                     "valid_pixels":result["summary"]["valid_pixels"],
                     "rendered_foreign_wall_pixels":audit["rendered_foreign_wall_pixels"],
                     "distance_to_wall_centroid_A":center["distance_to_facet_centroid_A"],
                     "rendered_depth_max_A":result["summary"]["depth_max_A"],
                     "origin_x_A":center["plane_origin_A"][0],
                     "origin_y_A":center["plane_origin_A"][1],
                     "origin_z_A":center["plane_origin_A"][2]})
        if show or save_figure_path is not None:
            u,v,step=result["u_A"],result["v_A"],settings.pixel_size_A
            common_half_extent=np.maximum(common_half_extent,[np.abs(u).max()+step/2,np.abs(v).max()+step/2])
            im=axes[i].imshow(result["charge"],origin="lower",cmap=cmap,vmin=-1,vmax=1,
                              extent=[u[0]-step/2,u[-1]+step/2,v[0]-step/2,v[-1]+step/2],interpolation="nearest")
            axes[i].plot(0,0,"+",color="black",ms=10,mew=1.5,label="Chosen origin")
            centroid=next(r for r in audit["center_audit"] if r["center_mode"]=="facet_centroid")
            delta=np.asarray(centroid["plane_origin_A"])-result["frame"]["plane_origin_A"]
            uv=np.array([delta@result["frame"]["u_axis"],delta@result["frame"]["v_axis"]])
            axes[i].plot(*uv,"x",color="#b88600",ms=10,mew=1.5,label="Wall footprint centroid")
            axes[i].set(title=f"{mode}\nForeign-wall pixels: 0",xlabel="u (Å)",ylabel="v (Å)",aspect="equal")
            axes[i].set_facecolor("#e5e5e5")
            axes[i].legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=8)
        del result
    if show or save_figure_path is not None:
        for ax in axes:
            ax.set(xlim=(-common_half_extent[0],common_half_extent[0]),
                   ylim=(-common_half_extent[1],common_half_extent[1]))
        fig.colorbar(im,ax=axes,shrink=.75,label="Mapped charge (shared display scale)")
        fig.suptitle("Same nylon wall; three declared origins",fontsize=12)
        if save_figure_path is not None: fig.savefig(save_figure_path,dpi=160)
        if show: plt.show()
        plt.close(fig)
    return rows


def _metadata(result):
    frame = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result["frame"].items()
             if k not in {"uv_A", "depth_A"}}
    return {"format_version": FORMAT_VERSION, "pipeline_version": PIPELINE_VERSION,
            "projection_request": result.get("projection_request"),
            "input_path": result.get("input_path"),
            "input_sha256": result.get("input_sha256"), "mesh_audit": result.get("mesh_audit"),
            "frame": frame, "settings": result["settings"], "summary": result["summary"],
            "point_visibility_audit": result.get("point_visibility_audit"),
            "facet_audit": result.get("facet_audit"),
            "array_convention": "map[row,column]; row follows increasing v; column follows increasing u; origin=lower for plotting",
            "units": {"coordinates": "angstrom", "depth": "angstrom", "charge": "input mapped charge / charge_scale"},
            "centering": (result["facet_audit"]["centering"] if result.get("facet_audit") else
                          "Protein tunnel-axis intersection; no footprint recentering."),
            "contact_model": "Global support plane of the complete shell, including protrusions outside an optional ROI.",
            "visibility": ("First intersected triangle at the pixel centre; piecewise-linear mesh geometry and charge."
                           if result["method"] == "mesh" else
                           "Approximate point-cloud visibility plus bounded-disc z-buffer. Connectivity is unavailable; inspect point_visibility_audit."),
            "charge_model": "Mapped surface descriptor; repeated atomic charges are not independent physical point charges.",
            "missing_values": "NaN outside observed/selected support; consult valid_mask. Zero depth/charge is a real value."}


def export_projection(result, directory, overwrite=False):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(f"{directory} is not empty. Use a new output folder or overwrite=True.")
    directory.mkdir(parents=True, exist_ok=True)
    meta = _metadata(result)
    for key in ("charge", "charge_raw", "depth_A", "valid_mask", "roi_mask", "u_A", "v_A"):
        np.save(directory / f"{key}.npy", result[key], allow_pickle=False)
    arrays = {k: result[k] for k in ("charge", "charge_raw", "depth_A", "valid_mask", "roi_mask", "u_A", "v_A",
                                    "source_point_id", "source_face_id", "candidate_count")}
    if result["barycentric_weights"] is not None:
        arrays["barycentric_weights"] = result["barycentric_weights"]
        arrays["mesh_faces"] = result["faces"]
    arrays["plane_origin_A"] = result["frame"]["plane_origin_A"]
    arrays["plane_normal"] = result["frame"]["normal"]
    arrays["u_axis"] = result["frame"]["u_axis"]
    arrays["v_axis"] = result["frame"]["v_axis"]
    arrays["geometric_selection_mask"] = result["geometric_selection_mask"]
    if "macro_wall_id" in result:
        arrays["macro_wall_id"] = result["macro_wall_id"]
        arrays["shell_macro_wall_id"] = result["shell_macro_wall_id"]
        np.save(directory / "macro_wall_id.npy", result["macro_wall_id"], allow_pickle=False)
    arrays["metadata_json"] = np.asarray(json.dumps(meta, allow_nan=False))
    np.savez_compressed(directory / "maps.npz", **arrays)
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    xyz, q, frame = result["shell_xyz"], result["shell_charge_raw"], result["frame"]
    source_line = result.get("source_line", np.arange(len(xyz)))
    macro_labels = result.get("shell_macro_wall_id", np.full(len(xyz), -1, dtype=np.int16))
    with (directory / "points.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point_id", "source_line", "x", "y", "z", "u_A", "v_A", "depth_A", "charge_raw", "charge",
                         "considered_by_raster", "contributes_to_valid_map", "in_geometric_selection", "macro_wall_id"])
        for i in range(len(xyz)):
            writer.writerow([i, source_line[i], *xyz[i], *frame["uv_A"][i], frame["depth_A"][i], q[i],
                             q[i] / result["settings"]["charge_scale"], int(result["raster_candidate_mask"][i]),
                             int(result["contributing_point_mask"][i]), int(result["geometric_selection_mask"][i]),
                             int(macro_labels[i])])
    rows, cols = np.nonzero(result["valid_mask"])
    with (directory / "pixels.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "column", "u_A", "v_A", "charge_raw", "charge", "depth_A", "source_point_id", "source_face_id",
                         "vertex_0", "vertex_1", "vertex_2", "weight_0", "weight_1", "weight_2", "sample_u_A", "sample_v_A",
                         "representative_lateral_offset_A", "candidate_count", "macro_wall_id"])
        for row, col in zip(rows, cols):
            up, vp = result["u_A"][col], result["v_A"][row]
            pid = int(result["source_point_id"][row, col]); fid = int(result["source_face_id"][row, col])
            if pid >= 0:
                vertices, weights = [-1] * 3, [""] * 3
                sample_u, sample_v = frame["uv_A"][pid]
                error = np.hypot(sample_u - up, sample_v - vp)
            else:
                vertices = result["faces"][fid].tolist()
                weights = result["barycentric_weights"][row, col].tolist()
                sample_u, sample_v, error = up, vp, 0.0
            writer.writerow([row, col, up, vp, result["charge_raw"][row, col], result["charge"][row, col],
                             result["depth_A"][row, col], pid, fid, *vertices, *weights, sample_u, sample_v, error,
                             result["candidate_count"][row, col],
                             int(result["macro_wall_id"][row,col]) if "macro_wall_id" in result else -1])
    return directory


def show_projection(result_or_npz, title="Surface", depth_vmax_A=None, show=True, save_path=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib import patheffects
    if isinstance(result_or_npz, (str, Path)):
        with np.load(result_or_npz, allow_pickle=False) as packed:
            result = {k: packed[k].copy() for k in ("charge", "depth_A", "valid_mask", "u_A", "v_A")}
            meta = json.loads(str(packed["metadata_json"]))
        method = meta["summary"]["method"]
        step = meta["settings"]["pixel_size_A"]
    else:
        result = result_or_npz
        method, step = result["method"], result["settings"]["pixel_size_A"]
    charge = result["charge"]
    depth = result["depth_A"]
    valid = result["valid_mask"]
    u, v = result["u_A"], result["v_A"]
    extent = [u[0] - step / 2, u[-1] + step / 2, v[0] - step / 2, v[-1] + step / 2]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
    qcm, dcm = plt.get_cmap("bwr_r").copy(), plt.get_cmap("viridis").copy()
    qcm.set_bad("#e5e5e5"); dcm.set_bad("#e5e5e5")
    imq = axes[0].imshow(charge, origin="lower", extent=extent, cmap=qcm, vmin=-1, vmax=1, interpolation="nearest")
    vmax = depth_vmax_A if depth_vmax_A is not None else max(1.0, float(np.nanmax(depth)) if valid.any() else 1.0)
    imd = axes[1].imshow(depth, origin="lower", extent=extent, cmap=dcm, vmin=0, vmax=vmax, interpolation="nearest")
    axes[2].imshow(valid, origin="lower", extent=extent, cmap=ListedColormap(["#e5e5e5", "#222222"]), vmin=0, vmax=1, interpolation="nearest")
    for ax, label in zip(axes, ("Mapped charge", "Depth from first-contact plane", "Valid map support")):
        ax.set(xlabel="u (Å)", ylabel="v (Å)", title=label, aspect="equal")
        marker, = ax.plot(0, 0, marker="+", markersize=10, color="black", markeredgewidth=1.4)
        marker.set_path_effects([patheffects.Stroke(linewidth=3.0, foreground="white"), patheffects.Normal()])
    fig.colorbar(imq, ax=axes[0], shrink=.78, label="Input charge / shared scale")
    fig.colorbar(imd, ax=axes[1], shrink=.78, label="Depth (Å)")
    centering = ((meta.get("facet_audit") or {}).get("settings", {}).get("center_mode", "tunnel axis")
                 if isinstance(result_or_npz, (str, Path)) else
                 (result.get("facet_audit") or {}).get("settings", {}).get("center_mode", "tunnel axis"))
    fig.suptitle(f"{title} | {method} | {step:g} Å/pixel | centre = {centering}", fontsize=12)
    if np.any(np.abs(charge[valid]) > 1 + 1e-9):
        print(f"{title}: display saturates at ±1; numeric charges are unchanged.")
    if save_path is not None:
        fig.savefig(save_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def diagnose_point_visibility(path, axis_point_A=(0,0,0), outward_axis=ALIGNED_PROTEIN_AXIS,
                              u_hint=DEFAULT_U_HINT, settings=None,
                              radius_factors=(3000.0, 10000.0, 30000.0), central_radius_A=15.0):
    shell = read_charge_shell(path)
    settings = settings or Settings()
    base = Settings(**asdict(settings))
    base.method, base.point_visibility = "points", "hpr"
    reference = project_arrays(shell.xyz, shell.charge, axis_point_A, outward_axis, u_hint, base)
    report = []
    configs = [("none", None)] + [("hpr", float(f)) for f in radius_factors]
    for visibility, factor in configs:
        test = Settings(**asdict(base))
        test.point_visibility = visibility
        if factor is not None:
            test.hpr_radius_factor = factor
        current = project_arrays(shell.xyz, shell.charge, axis_point_A, outward_axis, u_hint, test)
        overlap = current["valid_mask"] & reference["valid_mask"]
        union = current["valid_mask"] | reference["valid_mask"]
        central = (np.hypot(current["v_A"][:,None], current["u_A"][None,:]) <= central_radius_A)
        dv = current["depth_A"][central & current["valid_mask"]]
        a,b = reference["charge"][overlap],current["charge"][overlap]
        pearson = float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>1e-12 and np.std(b)>1e-12 else None
        report.append({"visibility": visibility, "hpr_radius_factor": factor,
                       "visibility_candidate_points": int(current["raster_candidate_mask"].sum()),
                       "valid_pixels": int(current["valid_mask"].sum()), "common_pixels_with_default": int(overlap.sum()),
                       "support_IoU_with_default": float(overlap.sum()/union.sum()) if union.any() else None,
                       "charge_Pearson_with_default_on_common_pixels": pearson,
                       "central_radius_A": central_radius_A, "central_valid_pixels": len(dv),
                       "central_depth_P50_A": float(np.quantile(dv,.5)) if len(dv) else None,
                       "central_depth_P99_A": float(np.quantile(dv,.99)) if len(dv) else None,
                       "central_depth_max_A": float(dv.max()) if len(dv) else None})
        del current
    return report


def _batch_jobs(protein_dir, nylon_specs, axis_samples_csv, protein_axis,
                protein_axis_point_A, protein_glob, recursive, protein_mesh_specs):
    if axis_samples_csv is not None:
        axis, calibration = infer_axis(read_axis_samples(axis_samples_csv), protein_axis_point_A)
    else:
        axis = unit(protein_axis)
        calibration = {"direction": axis.tolist(), "source": "explicit shared axis",
                       "assumption": "All proteins are rotationally aligned and use the supplied axis point."}
    paths = sorted(Path(protein_dir).rglob(protein_glob) if recursive else Path(protein_dir).glob(protein_glob)) if protein_dir else []
    if protein_dir and not paths:
        raise FileNotFoundError(f"No mapped shells matching {protein_glob!r} in {protein_dir}.")
    jobs = []
    for path in paths:
        name = re.sub(r"_(?:bfactor_)?mapped_shell$|_shell$", "", path.stem, flags=re.I)
        spec = {"name": name, "path": path, "axis_point_A": protein_axis_point_A,
                "outward_axis": axis, "u_hint": DEFAULT_U_HINT, "kind": "protein"}
        spec.update((protein_mesh_specs or {}).get(path.name, {}))
        jobs.append(spec)
    for spec in nylon_specs or []:
        spec = dict(spec)
        if not {"name", "path", "axis_point_A", "outward_axis"}.issubset(spec):
            raise ValueError("Each nylon needs an explicit name, path, axis_point_A and outward_axis. "
                             "Do not automatically guess its binding face from PCA.")
        spec["kind"] = "nylon"
        jobs.append(spec)
    names = [job["name"] for job in jobs]
    if not jobs or len(set(names)) != len(names) or any(Path(n).name != n or n in {"", ".", ".."} for n in names):
        raise ValueError("Expected at least one surface and unique safe output names.")
    return jobs, calibration


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _projection_request(job, settings):
    facet = asdict(NylonFacet(**job.get("facet", {}))) if job["kind"] == "nylon" else None
    request = {"pipeline_version": PIPELINE_VERSION, "name": job["name"], "kind": job["kind"],
               "input_sha256": _file_digest(job["path"]), "settings": asdict(settings),
               "axis_point_A": vector(job["axis_point_A"]).tolist(),
               "outward_axis": unit(job["outward_axis"]).tolist(),
               "u_hint": vector(job.get("u_hint", DEFAULT_U_HINT)).tolist(),
               "facet": facet, "mesh_sha256": {}}
    if job.get("audited_roi_axis_point_A") is not None:
        request["audited_roi_axis_point_A"] = vector(job["audited_roi_axis_point_A"]).tolist()
    for key in ("mesh_vert_path", "mesh_face_path"):
        if job.get(key) is not None:
            request["mesh_sha256"][key] = _file_digest(job[key])
    # Canonicalize tuple/list representations so JSON cache comparisons agree.
    return json.loads(json.dumps(request, allow_nan=False))


def validate_cached_batch(protein_dir, nylon_specs, output_dir, settings=None,
                          axis_samples_csv=None, protein_axis=ALIGNED_PROTEIN_AXIS,
                          protein_axis_point_A=(0,0,0), protein_glob="*_bfactor_mapped_shell.pdb",
                          recursive=False, protein_mesh_specs=None):
    settings = settings or Settings(); settings.validate()
    jobs, _ = _batch_jobs(protein_dir, nylon_specs, axis_samples_csv, protein_axis,
                          protein_axis_point_A, protein_glob, recursive, protein_mesh_specs)
    output = Path(output_dir)
    with (output / "batch_summary.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    if len(saved) != len(jobs) or {r["name"] for r in saved} != {j["name"] for j in jobs}:
        raise ValueError("Cached protein/nylon set differs from the current inputs. Set RUN_PROJECTION=True and use a new output folder.")
    summaries = []
    for job in jobs:
        folder = output / job["name"]
        meta = json.loads((folder / "metadata.json").read_text())
        if meta.get("pipeline_version") != PIPELINE_VERSION or meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{job['name']}: old cached projection. Run the current implementation and recalculate in a new output folder.")
        if meta.get("projection_request") != _projection_request(job, settings):
            raise ValueError(f"{job['name']}: cached input, centre, geometry, mesh or settings have changed. Set RUN_PROJECTION=True; do not reuse this map.")
        with np.load(folder / "maps.npz", allow_pickle=False) as z:
            packed_meta = json.loads(str(z["metadata_json"]))
            if packed_meta != meta:
                raise ValueError(f"{job['name']}: JSON and NPZ metadata disagree. Re-export the projection.")
            if job["kind"] == "nylon":
                audit = meta.get("facet_audit") or {}
                if not audit.get("single_wall_verified") or "macro_wall_id" not in z:
                    raise ValueError(f"{job['name']}: cached nylon has no verified single-wall mask. Recalculate.")
                if np.any(z["macro_wall_id"][z["valid_mask"]] != 0):
                    raise ValueError(f"{job['name']}: cached nylon includes another wall. Recalculate.")
        summaries.append({"name":job["name"], "kind":job["kind"], **meta["summary"], "output_dir":str(folder)})
    return summaries


def run_batch(protein_dir, nylon_specs, output_dir, settings=None, axis_samples_csv=None,
              protein_axis=ALIGNED_PROTEIN_AXIS, protein_axis_point_A=(0, 0, 0),
              protein_glob="*_bfactor_mapped_shell.pdb", recursive=False,
              protein_mesh_specs=None, display_first_n=5, depth_vmax_A=None,
              overwrite=False):
    settings = settings or Settings(); settings.validate()
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    jobs, calibration = _batch_jobs(protein_dir, nylon_specs, axis_samples_csv, protein_axis,
                                    protein_axis_point_A, protein_glob, recursive, protein_mesh_specs)
    names = [job["name"] for job in jobs]
    # Check output collisions before spending time on the batch.
    for name in names:
        folder = output / name
        if folder.exists() and any(folder.iterdir()) and not overwrite:
            raise FileExistsError(f"{folder} is not empty. Set overwrite=True or choose a new output folder.")
    summaries = []
    for i, job in enumerate(jobs):
        if job["kind"] == "nylon":
            result = project_nylon_file(job["path"], job["axis_point_A"], job["outward_axis"],
                                        job.get("u_hint", DEFAULT_U_HINT), settings,
                                        NylonFacet(**job.get("facet", {})),
                                        job.get("mesh_vert_path"), job.get("mesh_face_path"),
                                        job.get("audited_roi_axis_point_A"))
        else:
            result = project_file(job["path"], job["axis_point_A"], job["outward_axis"],
                                  job.get("u_hint", DEFAULT_U_HINT), settings,
                                  job.get("mesh_vert_path"), job.get("mesh_face_path"))
        result["axis_calibration"] = calibration if job["kind"] == "protein" else None
        result["projection_request"] = _projection_request(job, settings)
        folder = export_projection(result, output / job["name"], overwrite)
        if job["kind"] == "protein":
            # Also retain the shared-axis calibration beside each protein.
            (folder / "axis_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        else:
            audit = result["facet_audit"]
            (folder / "nylon_center_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            print("Nylon single-wall audit:", audit["selected_shell_points"], "selected shell points;")
            for center in audit["center_audit"]:
                print(f"  {center['center_mode']}: distance to geometric footprint centroid = "
                      f"{center['distance_to_facet_centroid_A']:.3f} Å")
        summary = {"name": job["name"], "kind": job["kind"], **result["summary"], "output_dir": str(folder)}
        summaries.append(summary)
        print(f"[{i+1}/{len(jobs)}] {job['name']}: {result['method']}, "
              f"{summary['grid_rows']}×{summary['grid_columns']}, "
              f"{summary['valid_pixels']} valid pixels; depth median {summary['depth_median_A']} Å")
        if i < display_first_n or (job["kind"] == "nylon" and display_first_n > 0):
            show_projection(result, job["name"], depth_vmax_A)
        del result
    with (output / "batch_summary.csv").open("w", newline="") as handle:
        keys = list(dict.fromkeys(k for row in summaries for k in row))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(summaries)
    (output / "batch_settings.json").write_text(json.dumps({"pipeline_version": PIPELINE_VERSION,
                                                          "settings": asdict(settings), "protein_axis": calibration,
                                                          "surface_count": len(jobs)}, indent=2) + "\n")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON batch configuration; see the example.")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    config["settings"] = Settings(**config.get("settings", {}))
    run_batch(**config)


if __name__ == "__main__":
    main()
