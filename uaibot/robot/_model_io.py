"""Load declarative Uaibot robot definitions and resolve their mesh assets."""
from base64 import b64encode
from collections.abc import Mapping
from functools import lru_cache
from gzip import compress
import json
from mimetypes import guess_type
from pathlib import Path
import re
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import url2pathname, urlopen

import numpy as np

from uaibot.graphics.meshmaterial import MeshMaterial
from uaibot.graphics.model3d import Model3D
from uaibot.graphics.mtlmeshmaterial import MTLMeshMaterial

from ._dynamics import dynamics_backend, pose_array
from .links import Link


def asset_url(path, base=None):
    """Resolve a filename or an HTTP(S) URL without consulting the filesystem."""
    base_is_remote = base is not None and urlsplit(base).scheme in ("http", "https")
    if isinstance(path, Path) or (not base_is_remote and Path(path).is_absolute()):
        return Path(path).expanduser().resolve().as_uri()
    parts = urlsplit(path)
    if parts.scheme:
        if parts.scheme not in ("file", "http", "https"):
            raise ValueError(f"Unsupported robot asset URL scheme: {parts.scheme}")
        return path
    if base is None or path.startswith("~/"):
        return Path(path).expanduser().resolve().as_uri()
    return urljoin(base, quote(path, safe="/%:@"))


def directory_url(path):
    return asset_url(path).rstrip("/") + "/"


def read_definition(source):
    with urlopen(asset_url(source), timeout=30) as stream:
        return json.load(stream), urljoin(stream.geturl(), ".")


@lru_cache(maxsize=12)
def _embedded_mesh(path, modified_ns, size, mesh_type):
    data = path.read_bytes()
    if mesh_type == "obj":
        return b64encode(compress(data, compresslevel=6, mtime=0)).decode("ascii")
    return _data_url(data, "application/octet-stream")


def _data_url(data, mime):
    return f"data:{mime};base64," + b64encode(data).decode("ascii")


_TEXTURE_MAPS = {"map_kd", "map_ks", "map_ke", "map_d", "map_bump", "bump", "norm"}
_TEXTURE_OPTIONS = re.compile(r"^(?:(?:-bm\s+\S+|-[so]\s+\S+\s+\S+\s+\S+)\s+)*")


def _embedded_mtl(url):
    path = Path(url2pathname(urlsplit(url).path))
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for i, line in enumerate(lines):
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or fields[0].lower() not in _TEXTURE_MAPS:
            continue
        kind, value = fields
        options = _TEXTURE_OPTIONS.match(value).group()
        texture = asset_url(value[len(options):].strip().strip('"'), urljoin(url, "."))
        if urlsplit(texture).scheme == "file":
            texture_path = Path(url2pathname(urlsplit(texture).path))
            mime = guess_type(texture_path.name)[0] or "application/octet-stream"
            texture = _data_url(texture_path.read_bytes(), mime)
        lines[i] = f"{kind} {options}{texture}"
    return "\n".join(lines)


class _DefinitionMesh(Model3D):
    """Serialize definition meshes, embedding local files in saved HTML."""

    def __init__(self, url, *, override_mtl_opacity=False, **kwargs):
        super().__init__(url, **kwargs)
        self._override_mtl_opacity = override_mtl_opacity

    def gen_code(self, name, port):
        url = self.url
        asset = {
            "url": url, "scale": float(self.scale), "type": self._type,
        }
        parts = urlsplit(url)
        if parts.scheme == "file":
            path = Path(url2pathname(parts.path))
            stat = path.stat()
            data = _embedded_mesh(path, stat.st_mtime_ns, stat.st_size, self._type)
            if self._type == "obj":
                asset["compressed_obj"] = data
            else:
                asset["url"] = data
        material = self.mesh_material
        if isinstance(material, MTLMeshMaterial):
            config = {"type": "mtl", "url": material.url}
            if self._override_mtl_opacity:
                config["opacity"] = material.opacity
            if urlsplit(material.url).scheme == "file":
                config["source"] = b64encode(_embedded_mtl(material.url).encode()).decode("ascii")
            material_json = json.dumps(config).replace("<", "\\u003c")
            material_code = f"const material_{name} = {material_json};\n"
        else:
            material_code = material.gen_code(name, port)
        # Escape HTML's script end tag in serialized user strings.
        asset_code = json.dumps(asset).replace("<", "\\u003c")
        htm = json.dumps(np.asarray(self.htm).ravel().tolist())
        return (
            material_code
            + f"const object3d_{name} = {{...{asset_code}, matrix: new Matrix4().set(...{htm}), "
              f"mesh_material: material_{name}}};\n"
        )


def _mesh(spec, base):
    cfg = dict(spec)
    url = asset_url(cfg.pop("url"), base)
    kind = Path(urlsplit(url).path).suffix
    if kind not in (".obj", ".stl", ".dae"):
        raise ValueError("Definition meshes must use .obj, .stl or .dae files")
    if kind == ".dae" and urlsplit(url).scheme == "file":
        raise ValueError("Use an OBJ or STL for local assets, or host the DAE and its dependencies")
    if "scale" in cfg and (not np.isfinite(cfg["scale"]) or cfg["scale"] < 0):
        raise ValueError("Mesh scale must be nonnegative and finite")
    material = dict(cfg.pop("material", {}))
    if "url" in material:
        material["url"] = asset_url(material["url"], base)
        mesh_material = MTLMeshMaterial(**material)
    else:
        mesh_material = MeshMaterial(**material)
    if "htm" in cfg:
        cfg["htm"] = pose_array(cfg["htm"])
    return _DefinitionMesh(url, mesh_material=mesh_material,
                           override_mtl_opacity="opacity" in material, **cfg)


def _build_manipulator(cls, *, links, asset_base, meshes=(), dynamics=None,
                       visual=True, name="", joint_limits=None, **options):
    from uaibot.simobjects.ball import Ball
    from uaibot.simobjects.box import Box
    from uaibot.simobjects.cylinder import Cylinder

    shapes = {"ball": Ball, "box": Box, "cylinder": Cylinder}
    chain = []
    for number, spec in enumerate(links):
        cfg = dict(spec)
        if cfg.pop("joint_number", number) != number:
            raise ValueError("Link joint_number must match its index in links")
        collisions = cfg.pop("collision_objects", ())
        link_meshes = cfg.pop("meshes", ())
        defaults = dict(theta=0., d=0., alpha=0., a=0., joint_type=0)
        link = Link(
            joint_number=number,
            list_model_3d=[_mesh(spec, asset_base) for spec in link_meshes] if visual else [],
            **(defaults | cfg),
        )
        for spec in collisions:
            shape = dict(spec)
            kind = shape.pop("type")
            if kind not in shapes:
                raise ValueError(f"Unsupported link collision shape: {kind!r}")
            pose = pose_array(shape.pop("htm", np.eye(4)))
            link.attach_col_object(shapes[kind](htm=pose, **shape), pose)
        chain.append(link)
    if not chain:
        raise ValueError("A manipulator definition requires at least one link")
    if joint_limits is not None:
        joint_limits = [
            [float("-inf") if lower is None else lower, float("inf") if upper is None else upper]
            for lower, upper in joint_limits
        ]
    for key in ("htm", "htm_base_0", "htm_n_eef"):
        if key in options:
            options[key] = pose_array(options[key])
    robot = cls(
        name=name, links=chain, joint_limits=joint_limits,
        list_base_3d_obj=[_mesh(spec, asset_base) for spec in meshes] if visual else [],
        **options,
    )
    if dynamics is not None:
        robot.configure_dynamics(**dynamics)
    return robot


def _assign_parameters(native, values, cpp):
    if not isinstance(values, Mapping):
        raise TypeError("parameters must be a mapping")
    for key, value in values.items():
        if not isinstance(key, str) or not isinstance(getattr(type(native), key, None), property):
            raise ValueError(f"Unknown {type(native).__name__} parameter: {key!r}")
        if key == "velocity_control":
            try:
                value = cpp.UAVVelocityControl.__members__[value]
            except KeyError as e:
                raise ValueError(f"Unknown UAV velocity control: {value!r}") from e
        elif key == "measurement_noise":
            noise = cpp.MeasurementNoiseParameters()
            _assign_parameters(noise, value, cpp)
            value = noise
        setattr(native, key, value)


def _build_vehicle(cls, *, asset_base, name="", htm=None, twist=None, dt=None,
                   visual=True, parameters=None, meshes=None, rotors=None,
                   mass=None, inertia=None, control=None, material=None):
    cpp = dynamics_backend()
    params = getattr(cpp, cls._kind + "Parameters")()
    if cls._kind != "UAV" and any(x is not None for x in (rotors, mass, inertia, control, material)):
        raise ValueError("Flat UAV preset fields are only valid for a UAV definition")
    legacy = {"mass": mass, "inertia_at_cg_body": inertia, "velocity_control": control}
    if rotors is not None:
        legacy.update(
            linear_drag_body_at_reference_density=np.zeros(6),
            quadratic_drag_body_at_reference_density=np.zeros(6),
        )
    _assign_parameters(params, {key: value for key, value in legacy.items() if value is not None}, cpp)
    if parameters is not None:
        _assign_parameters(params, parameters, cpp)
    if dt is not None:
        params.dt = dt
    if not np.isfinite(params.dt) or params.dt <= 0:
        raise ValueError("dt must be positive and finite")
    if rotors is not None:
        if not rotors:
            raise ValueError("rotors must contain at least one rotor")
        actuator_keys = {"actuation_matrix_body", "actuator_min", "actuator_max", "actuator_time_constants"}
        if parameters is not None and actuator_keys.intersection(parameters):
            raise ValueError("Specify rotors or the native actuation matrix and limits")
        hardware, lower, upper, lag = [], [], [], []
        for spec in rotors:
            rotor = cpp.UAVRotor()
            rotor.position_body = spec["position_body"]
            rotor.thrust_axis_body = spec["thrust_axis_body"]
            rotor.reaction_moment_per_newton = spec.get("reaction_moment_per_newton", 0.)
            hardware.append(rotor)
            lower.append(spec["thrust_min"])
            upper.append(spec["thrust_max"])
            lag.append(spec.get("time_constant", 0.))
        params.actuation_matrix_body = cls.rotor_allocation_matrix(hardware)
        params.actuator_min, params.actuator_max, params.actuator_time_constants = lower, upper, lag

    models = []
    if visual:
        legacy_material = {"url": material} if material is not None else {}
        if meshes is None:
            meshes = [{"url": "body.obj", "material": legacy_material}] if material is not None else []
        models.extend(_mesh(spec, asset_base) for spec in meshes)
        for spec in rotors or ():
            if "mesh" in spec:
                default_pose = np.eye(4)
                default_pose[:3, 3] = spec["position_body"]
                models.append(_mesh({
                    "url": spec["mesh"], "htm": spec.get("mesh_pose", default_pose),
                    "material": legacy_material,
                }, asset_base))
    return cls(name=name, htm=htm, twist=twist, parameters=params, list_model_3d=models)


def build_robot(cls, definition, asset_base, overrides):
    # Imported lazily because the class definitions use this module.
    from .robot import Manipulator, Robot
    from .vehicles import AUV, UAV

    if not isinstance(definition, Mapping):
        raise TypeError("A robot definition must be a mapping")
    cfg = dict(definition)
    kind = cfg.pop("type", None)
    types = {"robot": Manipulator, "manipulator": Manipulator, "uav": UAV, "auv": AUV}
    if kind is not None:
        if not isinstance(kind, str) or kind.lower() not in types:
            raise ValueError(f"Unknown robot definition type: {kind!r}")
        target = types[kind.lower()]
        if cls is Robot:
            cls = target
        elif not issubclass(cls, target):
            raise ValueError(f"Definition type {kind!r} cannot construct {cls.__name__}")
    elif cls is Robot:
        cls = UAV if "rotors" in cfg else Manipulator
    if issubclass(cls, Manipulator):
        build = _build_manipulator
    elif issubclass(cls, (UAV, AUV)):
        build = _build_vehicle
    else:
        raise TypeError(f"{cls.__name__} does not support robot definitions")
    return build(cls, asset_base=asset_base, **(cfg | overrides))
