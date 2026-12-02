"""Load OBJ/MTL assets in Uaibot's rigid-object viewer."""

from base64 import b64encode
from functools import lru_cache
import gzip
import json
from mimetypes import guess_type
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urljoin
from urllib.request import urlopen

import numpy as np

from uaibot import Model3D, MTLMeshMaterial, UAV


@lru_cache(maxsize=32)
def read_asset(url):
    try:
        with urlopen(url, timeout=30) as response:
            return response.read()
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not read UAV asset: {url}") from exc


def _base64(data):
    return b64encode(data).decode("ascii")


@lru_cache(maxsize=8)
def _material_data(url):
    # The supplied MTL files use plain relative map_Kd paths. Embed the images
    # so the HTML remains portable and works for local files and GitHub URLs.
    lines = []
    for line in read_asset(url).decode("utf-8").splitlines():
        if line.startswith("map_Kd "):
            texture = line.split(maxsplit=1)[1]
            mime = guess_type(texture)[0] or "application/octet-stream"
            encoded = _base64(read_asset(urljoin(url, texture)))
            line = f"map_Kd data:{mime};base64,{encoded}"
        lines.append(line)
    return _base64("\n".join(lines).encode("utf-8"))


@lru_cache(maxsize=16)
def _mesh_data(url):
    return _base64(gzip.compress(read_asset(url), compresslevel=6, mtime=0))


def model_root(asset_base):
    if asset_base is None:
        return (Path(__file__).resolve().parent / "models").as_uri() + "/"
    if isinstance(asset_base, str) and asset_base.startswith(("https://", "http://")):
        return asset_base.rstrip("/") + "/"
    return Path(asset_base).expanduser().resolve().as_uri() + "/"


class PresetOBJ(Model3D):
    def __init__(self, url, material_url, part_name, htm=None):
        super().__init__(
            url=url,
            htm=np.eye(4) if htm is None else np.asarray(htm, dtype=float),
            mesh_material=MTLMeshMaterial(url=material_url),
        )
        self.part_name = part_name

    def gen_code(self, name, port):
        matrix = json.dumps(np.asarray(self.htm).ravel().tolist())
        url = json.dumps(self.url)
        mtl_url = json.dumps(self.mesh_material.url)
        part = json.dumps(self.part_name)
        return (
            f"const htm_{name} = new Matrix4().set(...{matrix});\n"
            f"const object3d_{name} = {{url: {url}, scale: 1, "
            f"matrix: htm_{name}, type: 'obj', presetPart: {part}, "
            f"mesh_material: {{type: 'mtl', url: {mtl_url}}}}};\n"
        )


# Older Uaibot versions support MTL in the manipulator renderer. This adapter
# handles it on a rigid object while using Uaibot's normal playback and pose.
_RIGID_OBJ_MTL = """
class extends RigidObject {
    constructor(frames, assets, meshes, materials) {
        const managed = assets.filter(asset => asset.presetPart);
        super(frames, assets.filter(asset => !asset.presetPart));
        const manager = new LoadingManager();
        const cache = new Map();
        const mtlLoader = new MTLLoader(manager);
        this.presetReady = false;
        manager.onLoad = () => { this.presetReady = true; };
        manager.itemStart('UAV presets');
        Promise.all(managed.map(async asset => {
            const mtl = asset.mesh_material.url;
            const key = JSON.stringify([asset.url, mtl]);
            if (!cache.has(key)) {
                cache.set(key, (async () => {
                    const bytes = await (await fetch('data:application/gzip;base64,' + meshes[asset.url])).blob();
                    const loader = new OBJLoader(manager);
                    const creator = mtlLoader.parse(atob(materials[mtl]), '');
                    creator.preload();
                    loader.setMaterials(creator);
                    const stream = bytes.stream().pipeThrough(new DecompressionStream('gzip'));
                    return loader.parse(await new Response(stream).text());
                })());
            }
            const mesh = (await cache.get(key)).clone();
            mesh.name = asset.presetPart;
            mesh.applyMatrix4(asset.matrix);
            return mesh;
        })).then(meshes => this.shape.add(...meshes))
           .catch(error => console.error('Could not load UAV mesh', error))
           .finally(() => manager.itemEnd('UAV presets'));
    }

    hasLoaded() {
        return this.presetReady && super.hasLoaded();
    }
}
""".strip()


class PresetUAV(UAV):
    def gen_code(self, port):
        code = super().gen_code(port)
        assets = [obj for obj in self.list_model_3d if isinstance(obj, PresetOBJ)]
        if not assets:
            return code
        meshes = {obj.url: _mesh_data(obj.url) for obj in assets}
        materials = {
            obj.mesh_material.url: _material_data(obj.mesh_material.url)
            for obj in assets
        }
        constructor = f"new RigidObject("
        # Retain the standard frame serialization and scene registration.
        code = code.replace(constructor, f"new ({_RIGID_OBJ_MTL})(", 1)
        suffix = f", list_object3d_{self.name});"
        return code.replace(
            suffix,
            f", list_object3d_{self.name}, {json.dumps(meshes)}, {json.dumps(materials)});",
            1,
        )
