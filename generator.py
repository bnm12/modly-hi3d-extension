import gc
import importlib.machinery
import io
import json
import os
import sys
import types
import uuid
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
import trimesh

if os.name == "nt":
    site_pkgs = Path(torch.__file__).resolve().parent.parent
    dll_dirs = [site_pkgs / "torch" / "lib"]
    nvidia_root = site_pkgs / "nvidia"
    if nvidia_root.is_dir():
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                dll_dirs.append(bin_dir)
    for d in dll_dirs:
        if d.is_dir():
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def _install_flash_attn_shim():
    if "flash_attn" in sys.modules:
        return
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass

    def _varlen_qkvpacked(
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        out = torch.empty(
            (qkv.shape[0], qkv.shape[2], qkv.shape[3]),
            device=qkv.device,
            dtype=qkv.dtype,
        )
        seqlens = cu_seqlens.tolist()
        for start, end in zip(seqlens[:-1], seqlens[1:]):
            if end <= start:
                continue
            q = qkv[start:end, 0].transpose(0, 1).unsqueeze(0)
            k = qkv[start:end, 1].transpose(0, 1).unsqueeze(0)
            v = qkv[start:end, 2].transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
            out[start:end] = attn.squeeze(0).transpose(0, 1)
        return out

    def _varlen_kvpacked(
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        out = torch.empty_like(q)
        sq = cu_seqlens_q.tolist()
        sk = cu_seqlens_k.tolist()
        for qs, qe, ks, ke in zip(sq[:-1], sq[1:], sk[:-1], sk[1:]):
            if qe <= qs:
                continue
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = kv[ks:ke, 0].transpose(0, 1).unsqueeze(0)
            vi = kv[ks:ke, 1].transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(
                qi,
                ki,
                vi,
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
            out[qs:qe] = attn.squeeze(0).transpose(0, 1)
        return out

    def _varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        out = torch.empty_like(q)
        sq = cu_seqlens_q.tolist()
        sk = cu_seqlens_k.tolist()
        for qs, qe, ks, ke in zip(sq[:-1], sq[1:], sk[:-1], sk[1:]):
            if qe <= qs:
                continue
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(
                qi,
                ki,
                vi,
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
            out[qs:qe] = attn.squeeze(0).transpose(0, 1)
        return out

    def _attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        return attn.transpose(1, 2)

    mod = types.ModuleType("flash_attn")
    mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None, is_package=True)
    mod.__path__ = []
    mod.__version__ = "2.7.0"
    mod.flash_attn_varlen_qkvpacked_func = _varlen_qkvpacked
    mod.flash_attn_varlen_kvpacked_func = _varlen_kvpacked
    mod.flash_attn_varlen_func = _varlen_func
    mod.flash_attn_func = _attn_func

    iface = types.ModuleType("flash_attn.flash_attn_interface")
    iface.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn.flash_attn_interface", loader=None
    )
    iface.flash_attn_varlen_qkvpacked_func = _varlen_qkvpacked
    iface.flash_attn_varlen_kvpacked_func = _varlen_kvpacked
    iface.flash_attn_varlen_func = _varlen_func
    iface.flash_attn_func = _attn_func

    mod.flash_attn_interface = iface
    sys.modules["flash_attn"] = mod
    sys.modules["flash_attn.flash_attn_interface"] = iface

_install_flash_attn_shim()

try:
    from base_generator import BaseGenerator
except ImportError:
    class BaseGenerator:
        def __init__(self, model_dir=None, workspace_dir=None):
            self.model_dir = model_dir
            self.workspace_dir = workspace_dir


class Hi3DRefinerGenerator(BaseGenerator):
    def __init__(self, model_dir=None, workspace_dir=None):
        super().__init__(model_dir, workspace_dir)
        self.model_dir = Path(model_dir) if isinstance(model_dir, (str, Path)) else None
        self.workspace_dir = Path(workspace_dir) if isinstance(workspace_dir, (str, Path)) else None

        manifest_path = Path(os.path.abspath(__file__)).parent / "manifest.json"
        if manifest_path.is_file():
            with open(manifest_path, "r", encoding="utf-8") as f:
                self.manifest_data = json.load(f)
        elif isinstance(model_dir, dict):
            self.manifest_data = model_dir
        else:
            self.manifest_data = {}

        self.pipe = None
        self.loaded_source = None

    def _resolve_model_source(self, variant_id: str = "hi3d-v1-0") -> str:
        if self.model_dir and self.model_dir.is_dir() and any(self.model_dir.iterdir()):
            return str(self.model_dir)
        meta = self.manifest_data.get("metadata", {})
        return (
            self.manifest_data.get("hf_repo")
            or meta.get("hf_repo")
            or "hi3d-official/Hi3Dv1.0"
        )

    def _effective_node_id(self) -> str:
        node_id = (
            getattr(self, "MODEL_NODE_ID", None)
            or os.environ.get("MODEL_NODE_ID")
            or ""
        )
        return str(node_id).rsplit("/", 1)[-1]

    def is_downloaded(self, variant_id: str = "hi3d-v1-0") -> bool:
        if self._effective_node_id() == "extract-front-view":
            return True
        if self.model_dir and (self.model_dir / "transformer_1024" / "model.safetensors").is_file():
            return True
        try:
            from huggingface_hub import try_to_load_from_cache
            repo = self.manifest_data.get("metadata", {}).get("hf_repo", "hi3d-official/Hi3Dv1.0")
            cached = try_to_load_from_cache(
                repo_id=repo, filename="transformer_1024/model.safetensors"
            )
            return isinstance(cached, str) and os.path.exists(cached)
        except Exception:
            return False

    def load(self, variant_id: str = "hi3d-v1-0", cpu_offload: bool = True):
        _install_flash_attn_shim()
        from sparc3d import Sparc3DPipeline

        source = self._resolve_model_source(variant_id)
        if self.pipe is not None and self.loaded_source == source:
            return self.pipe

        self.unload()
        pipe = Sparc3DPipeline.from_pretrained(source)
        if cpu_offload and hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif torch.cuda.is_available():
            pipe = pipe.to("cuda")

        self.pipe = pipe
        self.loaded_source = source
        return self.pipe

    def unload(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.loaded_source = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _load_image(self, model_input):
        if isinstance(model_input, Image.Image):
            return model_input.convert("RGBA")
        if isinstance(model_input, (bytes, bytearray)):
            return Image.open(io.BytesIO(model_input)).convert("RGBA")
        if isinstance(model_input, (str, Path)) and os.path.exists(model_input):
            return Image.open(model_input).convert("RGBA")
        if isinstance(model_input, dict):
            for key in ("image_bytes", "bytes"):
                val = model_input.get(key)
                if val:
                    return Image.open(io.BytesIO(val)).convert("RGBA")
            for key in ("image_path", "front", "image", "path"):
                val = model_input.get(key)
                if isinstance(val, Image.Image):
                    return val.convert("RGBA")
                if isinstance(val, (str, Path)) and os.path.exists(val):
                    return Image.open(val).convert("RGBA")
        raise ValueError(
            "No reference image connected. Wire a front image into input-0 (Front)."
        )

    def _extract_front_view(self, model_input, params):
        """Select a view cell and save it as an image for downstream workflow nodes."""
        image = self._load_image(model_input)
        layout = str(params.get("layout", "auto"))
        position_names = ("first", "second", "third", "fourth", "fifth", "sixth")
        position = str(params.get("view_position", "first"))
        try:
            slot = position_names.index(position)
        except ValueError:
            slot = int(position) if position.isdigit() else 0

        if layout == "auto":
            ratio = image.width / max(image.height, 1)
            layout = "horizontal_strip" if ratio >= 1.5 else "vertical_strip" if ratio <= 0.67 else "grid_2x2"
        if layout == "single":
            rows, columns = 1, 1
        elif layout == "grid_2x2":
            rows, columns = 2, 2
        elif layout in ("horizontal_strip", "vertical_strip"):
            count = int(params.get("strip_count", 0))
            if count <= 0:
                count = max(1, min(12, round(image.width / image.height if layout == "horizontal_strip" else image.height / image.width)))
            rows, columns = (1, count) if layout == "horizontal_strip" else (count, 1)
        else:
            raise ValueError(f"Unsupported view layout: {layout}")
        if slot < 0 or slot >= rows * columns:
            raise ValueError(f"View slot {slot + 1} is outside this {rows * columns}-view layout.")

        row, column = divmod(slot, columns)
        left, top = round(column * image.width / columns), round(row * image.height / rows)
        right, bottom = round((column + 1) * image.width / columns), round((row + 1) * image.height / rows)
        cell = image.crop((left, top, right, bottom))
        if str(params.get("crop_to_subject", "true")).lower() == "true":
            rgba = cell.convert("RGBA")
            alpha = rgba.getchannel("A")
            # Include non-transparent pixels; for opaque sheets, trim near-uniform border only
            # when a clear contrast from the corner background is present.
            bounds = alpha.point(lambda value: 255 if value > 8 else 0).getbbox()
            if bounds:
                bg = rgba.getpixel((0, 0))
                mask = Image.new("L", rgba.size)
                pixels = rgba.load()
                mask_pixels = mask.load()
                threshold = 36
                for y in range(rgba.height):
                    for x in range(rgba.width):
                        px = pixels[x, y]
                        mask_pixels[x, y] = 255 if sum(abs(px[i] - bg[i]) for i in range(3)) > threshold else 0
                contrast_bounds = mask.getbbox()
                if contrast_bounds:
                    margin = max(0, int(max(cell.size) * int(params.get("padding_percent", 5)) / 100))
                    x0, y0, x1, y1 = contrast_bounds
                    bounds = (max(0, x0-margin), max(0, y0-margin), min(cell.width, x1+margin), min(cell.height, y1+margin))
                cell = rgba.crop(bounds)
        output_dir = (self.workspace_dir or Path(os.path.abspath(__file__)).parent) / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / ("hi3d_front_" + uuid.uuid4().hex[:8] + ".png")
        cell.save(output_path, format="PNG")
        return str(output_path)
    
    def _find_mesh_path(self, obj):
        if isinstance(obj, dict) and obj.get("mesh_path"):
            raw = str(obj["mesh_path"]).strip()
            if raw.startswith("file:///"):
                raw = raw[8:]
            elif raw.startswith("file://"):
                raw = raw[7:]
            raw = raw.strip('"').strip("'")

            p = Path(raw)
            if p.is_file():
                return str(p)

            candidates = []
            if self.workspace_dir:
                candidates.extend([self.workspace_dir / p, self.workspace_dir.parent / p])
            if self.model_dir:
                candidates.extend([
                    self.model_dir / p,
                    self.model_dir.parent / p,
                    self.model_dir.parent.parent / p,
                    self.model_dir.parent.parent.parent / p,
                ])
            docs_modly = Path.home() / "Documents" / "Modly"
            candidates.extend([docs_modly / p, docs_modly / "workspace" / p, Path.cwd() / p])

            for cand in candidates:
                if cand.is_file():
                    return str(cand.resolve())

            raise ValueError(
                "Could not resolve mesh_path="
                + repr(raw)
                + " (workspace_dir="
                + str(self.workspace_dir)
                + ", model_dir="
                + str(self.model_dir)
                + ")"
            )

        mesh_exts = {".glb", ".gltf", ".obj", ".stl", ".ply"}
        if isinstance(obj, (str, Path)):
            p = Path(obj)
            if p.suffix.lower() in mesh_exts and p.is_file():
                return str(p)
        elif isinstance(obj, dict):
            for v in obj.values():
                found = self._find_mesh_path(v)
                if found:
                    return found
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                found = self._find_mesh_path(item)
                if found:
                    return found
        return None

    def generate(
        self,
        model_input,
        params: dict | None = None,
        progress_cb=None,
        cancel_event=None,
        **kwargs,
    ):
        params = params or {}
        node_id = self._effective_node_id() or str(
            kwargs.get("node_id") or params.get("node_id") or ""
        ).rsplit("/", 1)[-1]
        is_front_view_node = node_id == "extract-front-view"
        if not is_front_view_node:
            # Older Modly process runners may omit MODEL_NODE_ID from the request.
            is_front_view_node = "layout" in params and "view_position" in params
        if is_front_view_node:
            return self._extract_front_view(model_input, params)
        mesh_path = (
            self._find_mesh_path(params)
            or self._find_mesh_path(model_input)
            or self._find_mesh_path(kwargs)
        )

        if not mesh_path:
            keys = list(model_input.keys()) if isinstance(model_input, dict) else None
            msg = (
                "No coarse mesh found. model_input="
                + type(model_input).__name__
                + " keys="
                + str(keys)
                + " params_keys="
                + str(list(params.keys()))
            )
            raise ValueError(msg)

        ref_image = self._load_image(model_input)

        resolution = int(params.get("resolution", 1024))
        steps = int(params.get("num_inference_steps", 25))
        seed = int(params.get("seed", 0))
        cpu_offload = bool(params.get("cpu_offload", True))

        if progress_cb:
            progress_cb(0.1, "Loading Hi3D pipeline...")

        pipe = self.load(cpu_offload=cpu_offload)
        coarse_mesh = trimesh.load(mesh_path, force="mesh", process=False)

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Generation cancelled.")

        if progress_cb:
            progress_cb(0.3, "Refining mesh geometry...")

        result = pipe(
            ref_image,
            coarse_mesh,
            resolution=resolution,
            num_inference_steps=steps,
            seed=seed,
        )

        out_dir = (self.workspace_dir or Path(os.path.abspath(__file__)).parent) / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / ("hi3d_" + uuid.uuid4().hex[:8] + ".glb")
        result.mesh.export(str(out_file))

        if progress_cb:
            progress_cb(1.0, "Done")

        return str(out_file)
