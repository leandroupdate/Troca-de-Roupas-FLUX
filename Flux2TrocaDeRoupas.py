# -*- coding: utf-8 -*-
from __future__ import annotations

import copy
import io
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

from PySide6.QtCore import Qt, QThread, Signal, QSize, QRect
from PySide6.QtGui import QPixmap, QFont, QColor, QIcon, QDesktopServices, QPainter, QPen
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QListWidget, QListWidgetItem, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QSlider, QCheckBox, QProgressBar, QMessageBox, QSplitter,
    QSizePolicy, QFrame, QTextEdit, QSpinBox, QComboBox, QDoubleSpinBox,
    QLineEdit, QScrollArea, QAbstractItemView, QDialog
)

APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
APP_HOME = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Flux2TrocaDeRoupas"
APP_HOME.mkdir(parents=True, exist_ok=True)
WORKFLOW_FILE = APP_DIR / "workflow_api.json"
DEFAULT_COMFY_DIR = Path(r"E:\ComfyUI\ComfyUI")
CONFIG_FILE = APP_HOME / "settings.json"
COMFY_URL = "http://127.0.0.1:8188"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
IMAGE_FILTER = "Imagens (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.heic *.heif)"
DEFAULT_PROMPT = "Replace the outfit in Image 1 with the complete outfit and headwear from Image 2. Keep the person's face, body, pose and background unchanged. Keep the subject fully clothed."
EXTRACT_PROMPT = "Create a product image of only the complete clothing outfit and headwear from the reference image on a plain white background, without any person."

def load_app_config():
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"comfy_dir": str(DEFAULT_COMFY_DIR)}

def save_app_config(data):
    APP_HOME.mkdir(parents=True, exist_ok=True)
    temp = CONFIG_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(CONFIG_FILE)

def resolve_comfy_python(comfy_dir):
    root = Path(comfy_dir).expanduser()
    candidates = [
        root / "python_embeded" / "python.exe",
        root.parent / "python_embeded" / "python.exe",
        root / "python_embedded" / "python.exe",
        root / "venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None

def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    n = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1

def load_workflow():
    with open(WORKFLOW_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

import re
from pathlib import Path
DEFAULT_DIFFUSION_MODEL = "flux-2-klein-9b-fp8.safetensors"

def normalize_comfy_dir(comfy_dir):
    root = Path(str(comfy_dir).strip().strip('"')).expanduser()
    if not (root / "main.py").is_file() and (root / "ComfyUI" / "main.py").is_file():
        root = root / "ComfyUI"
    return root.resolve()

def klein_variant(name):
    import re
    name = Path(name).name.lower()
    if "klein" not in name:
        return None
    match = re.search(r"(?<![0-9])(4|9)b(?![a-z0-9])", name)
    return match.group(1) if match else None

def available_klein_models(comfy_dir):
    root = normalize_comfy_dir(comfy_dir) / "models"
    found = set()
    for sub in ("diffusion_models", "unet"):
        folder = root / sub
        if folder.is_dir():
            for file in folder.rglob("*"):
                if file.is_file() and file.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".pth") and klein_variant(file.name):
                    found.add(file.relative_to(folder).as_posix())
    return sorted(found, key=str.casefold)

def klein_encoder(comfy_dir, model):
    if klein_variant(model) != "4":
        return "qwen_3_8b_fp8mixed.safetensors"
    root = normalize_comfy_dir(comfy_dir) / "models"
    names = ("qwen_3_4b.safetensors", "qwen3_4b_fp8_scaled.safetensors")
    for name in names:
        if any((root / folder / name).is_file() for folder in ("text_encoders", "clip")):
            return name
    raise ValueError("Modelo Klein 4B selecionado, mas o text encoder Qwen3 4B não foi encontrado.")

def build_workflow(template, p, image_name, clothing_name):
    wf = copy.deepcopy(template)
    model=p.get("diffusion_model",DEFAULT_DIFFUSION_MODEL)
    wf["340"]["inputs"]["unet_name"]=model
    wf["341"]["inputs"]["clip_name"]=klein_encoder(p.get("comfy_dir",DEFAULT_COMFY_DIR),model)
    variant=klein_variant(model)
    if p.get("use_lora") and klein_variant(p.get("lora_name","")) not in (None,variant):
        raise ValueError("LoRA incompatível com a variante selecionada.")
    wf["418"]["inputs"]["image"] = image_name
    wf["421"]["inputs"]["image"] = clothing_name
    wf["318"]["inputs"]["megapixels"] = float(p["clothing_mp"])
    if p["extract"]:
        def node(id, cls, **inputs):
            wf[id] = {"class_type": cls, "inputs": inputs}
        node("extract_lora", "LoraLoaderModelOnly", model=["340",0], lora_name=p["extract_lora"], strength_model=p["extract_strength"])
        node("extract_text", "CLIPTextEncode", clip=["341",0], text=p["extract_prompt"])
        node("extract_neg", "ConditioningZeroOut", conditioning=["extract_text",0])
        node("extract_encode", "VAEEncode", pixels=["318",0], vae=["343",0])
        node("extract_pos_ref", "ReferenceLatent", conditioning=["extract_text",0], latent=["extract_encode",0])
        node("extract_neg_ref", "ReferenceLatent", conditioning=["extract_neg",0], latent=["extract_encode",0])
        node("extract_latent", "EmptyFlux2LatentImage", width=832, height=1216, batch_size=1)
        node("extract_scheduler", "Flux2Scheduler", steps=4, width=832, height=1216)
        node("extract_noise", "RandomNoise", noise_seed=1)
        node("extract_sampler", "KSamplerSelect", sampler_name="euler")
        node("extract_guide", "CFGGuider", model=["extract_lora",0], positive=["extract_pos_ref",0], negative=["extract_neg_ref",0], cfg=1.0)
        node("extract_sample", "SamplerCustomAdvanced", noise=["extract_noise",0], guider=["extract_guide",0], sampler=["extract_sampler",0], sigmas=["extract_scheduler",0], latent_image=["extract_latent",0])
        node("extract_decode", "VAEDecode", samples=["extract_sample",0], vae=["343",0])
        wf["372:394"]["inputs"]["pixels"] = ["extract_decode",0]
    wf["319"]["inputs"]["megapixels"] = float(p["megapixels"])
    wf["367"]["inputs"]["text"] = p["prompt"]
    wf["366:386"]["inputs"]["noise_seed"] = int(p["seed"])
    wf["366:388"]["inputs"]["steps"] = int(p["steps"])
    wf["366:385"]["inputs"]["cfg"] = float(p["cfg"])
    wf["366:391"]["inputs"]["sampler_name"] = p["sampler"]

    if p["use_lora"]:
        wf["369"]["inputs"]["lora_name"] = p["lora_name"]
        wf["369"]["inputs"]["strength_model"] = float(p["lora_strength"])
    else:
        wf.pop("369", None)
        wf["366:385"]["inputs"]["model"] = ["340", 0]

    result = ["368", 0]
    if p["use_upscale"]:
        wf["420:416"]["inputs"]["model_name"] = p["upscale_model"]
        result = ["420:417", 0]
    else:
        for key in [k for k in wf if k.startswith("420:")]:
            wf.pop(key, None)

    if p["paste_face"]:
        # O grupo de preservação do rosto acompanha a saída escolhida,
        # seja ela o resultado normal ou o resultado com upscale 2x.
        wf["435:423"]["inputs"]["image"] = result
        wf["435:427"]["inputs"]["destination"] = result
        wf["435:429"]["inputs"]["y"] = int(p["face_y"])
        wf["435:425"]["inputs"]["threshold"] = float(p["face_threshold"])
        wf["435:426"]["inputs"]["sigma"] = int(p["face_blur"])
        result = ["435:427", 0]
    else:
        for key in [k for k in wf if k.startswith("435:")]:
            wf.pop(key, None)

    wf["414"]["inputs"]["images"] = result
    wf["414"]["inputs"]["filename_prefix"] = "Flux2TrocaDeRoupas"
    return wf

class ComfyClient:
    def __init__(self, url=COMFY_URL, comfy_dir=None):
        self.url = url.rstrip("/")
        self.comfy_dir = Path(comfy_dir or DEFAULT_COMFY_DIR).expanduser()
        self.session = requests.Session()
        self.client_id = str(uuid.uuid4())

    def ready(self):
        try:
            self.session.get(self.url + "/system_stats", timeout=4).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def ensure_server(self, callback):
        if self.ready():
            return
        python_exe = resolve_comfy_python(self.comfy_dir)
        if not self.comfy_dir.is_dir() or not (self.comfy_dir / "main.py").is_file():
            raise RuntimeError("A pasta selecionada não parece ser a pasta principal do ComfyUI (main.py não encontrado).")
        if python_exe is None:
            raise RuntimeError("Não encontrei o Python do ComfyUI. Verifique se a pasta contém python_embeded\\python.exe ou venv\\Scripts\\python.exe.")
        log = self.comfy_dir / "user" / "flux2_editor_comfyui.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log, "a", encoding="utf-8", errors="replace")
        subprocess.Popen(
            [str(python_exe), "-s", "main.py", "--windows-standalone-build",
             "--listen", "127.0.0.1", "--port", "8188"],
            cwd=str(self.comfy_dir), stdin=subprocess.DEVNULL, stdout=handle,
            stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW, close_fds=True
        )
        callback("Iniciando o ComfyUI em segundo plano…")
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.ready():
                return
            time.sleep(2)
        raise RuntimeError(f"O ComfyUI não iniciou. Consulte o log em: {log}")

    def upload(self, path):
        with Image.open(path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        name = f"flux2_{uuid.uuid4().hex[:12]}.png"
        response = self.session.post(
            self.url + "/upload/image",
            files={"image": (name, buffer, "image/png")},
            data={"type": "input", "overwrite": "true"}, timeout=180
        )
        response.raise_for_status()
        return response.json()["name"]

    def queue(self, workflow):
        response = self.session.post(
            self.url + "/prompt",
            json={"prompt": workflow, "client_id": self.client_id}, timeout=60
        )
        if not response.ok:
            try:
                data = response.json()
                details = data.get("error", {}).get("message", response.text)
                node_errors = data.get("node_errors", {})
                if node_errors:
                    details += "\n" + json.dumps(node_errors, ensure_ascii=False)[:3500]
                raise RuntimeError("ComfyUI recusou o workflow:\n" + str(details))
            except ValueError:
                raise RuntimeError("ComfyUI recusou o workflow:\n" + response.text[:3500])
        return response.json()["prompt_id"]

    def wait(self, prompt_id, callback):
        started = time.time()
        while time.time() - started < 3600:
            response = self.session.get(self.url + f"/history/{prompt_id}", timeout=30)
            response.raise_for_status()
            entry = response.json().get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") in ("error", "failed"):
                    messages = status.get("messages", [])
                    raise RuntimeError("Falha no ComfyUI: " + str(messages)[-3000:])
                if status.get("completed") or status.get("status_str") == "success" or entry.get("outputs"):
                    return entry
            callback(time.time() - started)
            time.sleep(1.2)
        raise TimeoutError("O processamento ultrapassou 60 minutos.")

    def download(self, info):
        response = self.session.get(
            self.url + "/view",
            params={"filename": info["filename"], "subfolder": info.get("subfolder", ""),
                    "type": info.get("type", "output")},
            timeout=180
        )
        response.raise_for_status()
        return response.content

class BatchWorker(QThread):
    progress = Signal(int, int, str)
    status = Signal(str)
    preview = Signal(str, str)
    log = Signal(str)
    finished_ok = Signal(int, float, str)
    failed = Signal(str)

    def __init__(self, files, settings, output_dir, relative_paths=None, parent=None):
        super().__init__(parent)
        self.files = list(files)
        self.settings = dict(settings)
        self.output_dir = Path(output_dir)
        self.relative_paths = dict(relative_paths or {})
        self.stop_after_current = False

    def stop(self):
        self.stop_after_current = True

    def run(self):
        started = time.time()
        completed = 0
        try:
            client = ComfyClient(comfy_dir=self.settings.get("comfy_dir", str(DEFAULT_COMFY_DIR)))
            client.ensure_server(self.status.emit)
            template = load_workflow()
            clothing_name = client.upload(self.settings["clothing_path"])
            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_relatives = [
                Path(self.relative_paths.get(str(Path(item).resolve()), Path(item).name))
                for item in self.files
            ]
            normalized_outputs = [str(item).casefold() for item in output_relatives]
            if len(normalized_outputs) != len(set(normalized_outputs)):
                raise RuntimeError("Há arquivos que seriam salvos no mesmo caminho de saída. Remova os duplicados ou selecione as pastas de origem separadamente.")
            for index, src in enumerate(self.files, 1):
                if self.stop_after_current:
                    break
                source = Path(src)
                self.status.emit(f"Enviando {index}/{len(self.files)}: {source.name}")
                self.log.emit(f"[{index}/{len(self.files)}] {source.name}")
                photo_started = time.time()
                uploaded = client.upload(source)
                params = dict(self.settings)
                params["seed"] = random.randint(0, 2**50) if params.get("random_seed") else int(params["seed"])
                workflow = build_workflow(template, params, uploaded, clothing_name)
                prompt_id = client.queue(workflow)
                self.status.emit(f"Processando {index}/{len(self.files)}: {source.name}")
                entry = client.wait(prompt_id, lambda elapsed: self.status.emit(
                    f"Processando {index}/{len(self.files)}: {source.name} — {elapsed:.0f}s"))
                images = (entry.get("outputs") or {}).get("414", {}).get("images") or []
                if not images:
                    raise RuntimeError("O ComfyUI terminou, mas não retornou imagem no nó de saída 414.")
                raw = client.download(images[0])
                with Image.open(io.BytesIO(raw)) as im:
                    result = ImageOps.exif_transpose(im).copy()
                ext = source.suffix.lower()
                relative_output = Path(self.relative_paths.get(str(source.resolve()), source.name))
                if relative_output.is_absolute() or ".." in relative_output.parts:
                    raise RuntimeError(f"Caminho relativo inválido para salvar: {relative_output}")
                destination = self.output_dir / relative_output
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.resolve() == source.resolve():
                    raise RuntimeError("A pasta de saída é a mesma pasta da imagem original. Escolha outra pasta para não substituir o original.")
                if ext in (".heic", ".heif"):
                    try:
                        import pillow_heif
                        pillow_heif.from_pillow(result).save(str(destination))
                    except Exception as exc:
                        raise RuntimeError(f"Não foi possível salvar mantendo o formato {ext}: {exc}")
                elif ext in (".jpg", ".jpeg"):
                    if result.mode not in ("RGB", "L"):
                        result = result.convert("RGB")
                    result.save(destination, format="JPEG", quality=100, subsampling=0, optimize=True)
                elif ext == ".webp":
                    result.save(destination, format="WEBP", quality=100, method=6)
                elif ext in (".tif", ".tiff"):
                    result.save(destination, format="TIFF")
                elif ext == ".bmp":
                    result.convert("RGB").save(destination, format="BMP")
                else:
                    result.save(destination, format="PNG", optimize=True)
                completed += 1
                self.preview.emit(str(source), str(destination))
                self.progress.emit(index, len(self.files), source.name)
                self.log.emit(f"Concluído em {time.time()-photo_started:.1f}s: {destination}")
                if self.stop_after_current:
                    break
            elapsed = time.time() - started
            self.finished_ok.emit(completed, elapsed, str(self.output_dir))
        except Exception as exc:
            self.failed.emit(str(exc))

class ImagePanel(QFrame):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setObjectName("imagePanel")
        layout = QVBoxLayout(self)
        self.caption = QLabel(title)
        self.caption.setObjectName("panelTitle")
        self.caption.setAlignment(Qt.AlignCenter)
        self.image = QLabel("Nenhuma imagem selecionada")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(240, 220)
        self.image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image.setObjectName("previewImage")
        layout.addWidget(self.caption)
        layout.addWidget(self.image, 1)
        self.path = None

    def set_path(self, path):
        self.path = path
        pix = QPixmap(path)
        if pix.isNull():
            self.image.setText("Não foi possível abrir a imagem")
        else:
            self.image.setPixmap(pix.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.path:
            self.set_path(self.path)


class ComparisonWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.original = QPixmap()
        self.edited = QPixmap()
        self.position = 50
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._drag_mode = None
        self._last_mouse = None
        self._target_rect = None
        self.setMinimumSize(360, 280)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_images(self, original_path, edited_path):
        self.original = QPixmap(original_path) if original_path else QPixmap()
        self.edited = QPixmap(edited_path) if edited_path else QPixmap()
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def set_position(self, value):
        self.position = int(value)
        self.update()

    def _base_rect(self):
        area = self.rect().adjusted(8, 8, -8, -8)
        pix = self.edited if not self.edited.isNull() else self.original
        if pix.isNull():
            return area
        scaled = pix.scaled(area.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        target = scaled.rect()
        target.moveCenter(area.center())
        return target

    def _display_rect(self):
        base = self._base_rect()
        if base.isNull():
            return base
        width = max(1, int(base.width() * self.zoom))
        height = max(1, int(base.height() * self.zoom))
        center_x = base.center().x() + self.pan_x
        center_y = base.center().y() + self.pan_y
        return QRect(int(center_x-width/2), int(center_y-height/2), width, height)

    def _set_split_from_x(self, x):
        target = self._display_rect()
        if target.width() > 0:
            value = round((x-target.left()) * 100 / target.width())
            self.position = max(0, min(100, value))
            window = self.window()
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if not self.original.isNull() and not self.edited.isNull():
                target = self._display_rect()
                split_x = target.left() + target.width() * self.position / 100
                if abs(event.position().x() - split_x) <= 18:
                    self._drag_mode = "split"
                    self._set_split_from_x(event.position().x())
                else:
                    self._drag_mode = "pending"
                self._last_mouse = event.position()
                event.accept()
                return
            self._drag_mode = "pan"
            self._last_mouse = event.position()
            event.accept()
            return
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_mode = "pan"
            self._last_mouse = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_mode == "pending" and self._last_mouse is not None:
            delta = event.position() - self._last_mouse
            if abs(delta.x()) + abs(delta.y()) >= 4:
                self._drag_mode = "pan"
                self.setCursor(Qt.ClosedHandCursor)
        if self._drag_mode == "split":
            self._set_split_from_x(event.position().x())
            event.accept()
            return
        if self._drag_mode == "pan" and self._last_mouse is not None:
            delta = event.position() - self._last_mouse
            self.pan_x += delta.x()
            self.pan_y += delta.y()
            self._last_mouse = event.position()
            self.update()
            event.accept()
            return
        target = self._display_rect()
        split_x = target.left() + target.width() * self.position / 100
        if not self.original.isNull() and not self.edited.isNull() and abs(event.position().x()-split_x) <= 18:
            self.setCursor(Qt.SplitHCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._drag_mode == "pending":
                self._set_split_from_x(event.position().x())
            self._drag_mode = None
            self._last_mouse = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_mode = None
            self._last_mouse = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self.original.isNull() and self.edited.isNull():
            return
        old_zoom = self.zoom
        factor = 1.15 if event.angleDelta().y() > 0 else 1/1.15
        self.zoom = max(1.0, min(6.0, self.zoom * factor))
        if self.zoom == 1.0:
            self.pan_x = 0.0
            self.pan_y = 0.0
        else:
            # Zoom around the pointer so the point under the cursor stays in place.
            base = self._base_rect()
            old_w, old_h = base.width()*old_zoom, base.height()*old_zoom
            new_w, new_h = base.width()*self.zoom, base.height()*self.zoom
            px, py = event.position().x(), event.position().y()
            cx, cy = base.center().x()+self.pan_x, base.center().y()+self.pan_y
            rx = (px-cx) / max(1.0, old_w/2)
            ry = (py-cy) / max(1.0, old_h/2)
            self.pan_x += rx * (old_w-new_w)/2
            self.pan_y += ry * (old_h-new_h)/2
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()
        event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#080e14"))
        if self.original.isNull() and self.edited.isNull():
            painter.setPen(QColor("#647488"))
            painter.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignCenter,
                             "A comparação aparecerá aqui após a edição")
            return

        target = self._display_rect()
        base_image = self.edited if not self.edited.isNull() else self.original
        if not base_image.isNull():
            painter.drawPixmap(target, base_image)

        if not self.original.isNull() and not self.edited.isNull():
            split_x = target.left() + int(target.width() * self.position / 100)
            painter.save()
            painter.setClipRect(target.left(), target.top(), max(0, split_x-target.left()), target.height())
            painter.drawPixmap(target, self.original)
            painter.restore()
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawLine(split_x, target.top(), split_x, target.bottom())
            painter.setBrush(QColor("#1769aa"))
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawEllipse(split_x-9, target.center().y()-9, 18, 18)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(target.adjusted(10, 8, -10, -8), Qt.AlignTop | Qt.AlignLeft, "ORIGINAL")
            painter.drawText(target.adjusted(10, 8, -10, -8), Qt.AlignTop | Qt.AlignRight, "EDITADA")
        if self.zoom > 1.01:
            painter.setPen(QColor("#aebdce"))
            painter.drawText(self.rect().adjusted(0, 0, -12, -10),
                             Qt.AlignBottom | Qt.AlignRight,
                             f"Zoom {self.zoom:.1f}x  •  Arraste com o botão esquerdo para mover  •  Duplo clique para ajustar")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Flux.2 Klein — Troca de Roupas")
        self.setMinimumSize(1120, 760)
        self.resize(1380, 900)
        self.files = []
        self.file_output_relpaths = {}
        self.worker = None
        self.app_config = load_app_config()
        self.last_input_dir = str(self.app_config.get("last_input_dir", Path.home()))
        self.comfy_dir = str(self.app_config.get("comfy_dir", DEFAULT_COMFY_DIR))
        self.saved_output_dir = str(self.app_config.get("output_dir", Path.home() / "Pictures" / "Flux2_Roupas"))
        self._build_ui()
        self._apply_style()
        self.restore_generation()
        self.diffusion_model.currentTextChanged.connect(self.on_klein_changed)
        self.refresh_clothing()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 16, 18, 10)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Troca de Roupas")
        title.setObjectName("appTitle")
        subtitle = QLabel("TROCA DE ROUPAS E ACESSÓRIOS")
        subtitle.setObjectName("subtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)
        self.connection = QLabel("● ComfyUI será iniciado automaticamente")
        self.connection.setObjectName("connection")
        header.addWidget(self.connection, 0, Qt.AlignRight | Qt.AlignVCenter)
        root.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(390)
        left_scroll.setMaximumWidth(520)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(10)

        files_group = QGroupBox("IMAGENS PARA EDITAR")
        files_layout = QVBoxLayout(files_group)
        file_buttons = QHBoxLayout()
        self.add_files_btn = QPushButton("＋ Adicionar imagens")
        self.add_folder_btn = QPushButton("Adicionar pasta")
        self.remove_btn = QPushButton("Remover")
        file_buttons.addWidget(self.add_files_btn)
        file_buttons.addWidget(self.add_folder_btn)
        file_buttons.addWidget(self.remove_btn)
        files_layout.addLayout(file_buttons)
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMinimumHeight(135)
        files_layout.addWidget(self.file_list)
        self.file_count = QLabel("0 imagens selecionadas")
        self.file_count.setObjectName("muted")
        files_layout.addWidget(self.file_count)
        left_layout.addWidget(files_group)
        clothing_group = QGroupBox("ROUPA DE REFERÊNCIA")
        clothing_layout = QVBoxLayout(clothing_group)
        self.clothing_path = QLineEdit(self.app_config.get("clothing_path", ""))
        self.clothing_path.setReadOnly(True)
        self.clothing_btn = QPushButton("Selecionar roupa de referência…")
        self.clothing_preview = QLabel("Nenhuma referência")
        self.clothing_preview.setAlignment(Qt.AlignCenter)
        self.clothing_preview.setMinimumHeight(100)
        clothing_layout.addWidget(self.clothing_btn)
        clothing_layout.addWidget(self.clothing_path)
        clothing_layout.addWidget(self.clothing_preview)
        self.extract = QCheckBox("Extrair roupas e acessórios da referência")
        clothing_layout.addWidget(self.extract)
        self.extract_prompt = QTextEdit(EXTRACT_PROMPT)
        self.extract_prompt.setMaximumHeight(100)
        clothing_layout.addWidget(self.extract_prompt)
        self.extract_prompt.setVisible(False)
        self.extract.toggled.connect(self.extract_prompt.setVisible)
        self.clothing_btn.clicked.connect(self.choose_clothing)
        left_layout.addWidget(clothing_group)

        prompt_group = QGroupBox("PROMPT DE EDIÇÃO")
        prompt_layout = QVBoxLayout(prompt_group)
        self.prompt = QTextEdit()
        self.prompt.setPlainText(DEFAULT_PROMPT)
        self.prompt.setMinimumHeight(150)
        self.prompt.setPlaceholderText("Descreva o que deseja mudar e o que deve permanecer igual…")
        prompt_layout.addWidget(self.prompt)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Exemplos:"))
        self.preset = QComboBox()
        self.presets = {
            "Roupa e acessórios": DEFAULT_PROMPT,
            "Somente roupa": "Replace the clothing in Image 1 with the clothing in Image 2, preserving the face, body, pose, headwear and background. Keep the subject fully clothed.",
        }
        self.preset.addItems(self.presets.keys())
        preset_row.addWidget(self.preset, 1)
        prompt_layout.addLayout(preset_row)
        left_layout.addWidget(prompt_group)

        self.options_dialog = QDialog(self)
        self.options_dialog.setWindowTitle("Opções — Flux.2 Klein Editor")
        self.options_dialog.setMinimumWidth(470)
        options_layout = QVBoxLayout(self.options_dialog)
        settings_group = QGroupBox("CONFIGURAÇÕES DE GERAÇÃO")
        grid = QGridLayout(settings_group)
        self.mp = QDoubleSpinBox()
        self.mp.setRange(0.5, 4.0)
        self.mp.setSingleStep(0.25)
        self.mp.setValue(2.0)
        self.mp.setSuffix(" MP")
        self.clothing_mp = QDoubleSpinBox()
        self.clothing_mp.setRange(0.25, 4.0)
        self.clothing_mp.setSingleStep(0.25)
        self.clothing_mp.setValue(1.0)
        self.clothing_mp.setSuffix(" MP")
        grid.addWidget(QLabel("Resolução da roupa:"), 6, 0)
        grid.addWidget(self.clothing_mp, 6, 1)
        self.steps = QSpinBox()
        self.steps.setRange(1, 30)
        self.steps.setValue(4)
        self.cfg = QDoubleSpinBox()
        self.cfg.setRange(0.1, 6.0)
        self.cfg.setSingleStep(0.1)
        self.cfg.setValue(1.0)
        self.seed = QLineEdit("105160417193334")
        self.random_seed = QCheckBox("Seed aleatória")
        self.random_seed.setChecked(True)
        self.sampler = QComboBox()
        self.sampler.addItem("euler")
        grid.addWidget(QLabel("Tamanho de entrada:"), 0, 0)
        grid.addWidget(self.mp, 0, 1)
        grid.addWidget(QLabel("Passos:"), 1, 0)
        grid.addWidget(self.steps, 1, 1)
        grid.addWidget(QLabel("CFG:"), 2, 0)
        grid.addWidget(self.cfg, 2, 1)
        grid.addWidget(QLabel("Seed:"), 3, 0)
        grid.addWidget(self.seed, 3, 1)
        grid.addWidget(self.random_seed, 4, 1)
        grid.addWidget(QLabel("Sampler:"), 5, 0)
        grid.addWidget(self.sampler, 5, 1)
        options_layout.addWidget(settings_group)

        optional_group = QGroupBox("RECURSOS OPCIONAIS")
        optional = QGridLayout(optional_group)
        self.use_lora = QCheckBox("Ativar LoRA de troca de roupas")
        self.use_lora.setChecked(True)
        self.lora = QComboBox()
        self.lora.addItems(["KleinBase9B_TryOn.safetensors"])
        self.lora_strength = QDoubleSpinBox()
        self.lora_strength.setRange(0.0, 2.0)
        self.lora_strength.setSingleStep(0.05)
        self.lora_strength.setValue(0.49)
        self.lora.setEditable(True)
        self.extract_lora = QLineEdit("KleinBase9B_ProductImage.safetensors")
        self.extract_strength = QDoubleSpinBox()
        self.extract_strength.setRange(0, 2)
        self.extract_strength.setSingleStep(0.05)
        self.extract_strength.setValue(1)
        optional.addWidget(QLabel("LoRA de extração:"), 8, 0)
        optional.addWidget(self.extract_lora, 8, 1)
        optional.addWidget(QLabel("Força de extração:"), 9, 0)
        optional.addWidget(self.extract_strength, 9, 1)
        self.use_upscale = QCheckBox("Upscale 2x no final")
        self.use_upscale.setChecked(True)
        self.paste_face = QCheckBox("Preservar rosto original")
        self.paste_face.setChecked(True)
        self.face_y = QSpinBox()
        self.face_y.setRange(0, 400)
        self.face_y.setValue(120)
        self.face_threshold = QDoubleSpinBox()
        self.face_threshold.setRange(0.1, 0.95)
        self.face_threshold.setSingleStep(0.05)
        self.face_threshold.setValue(0.5)
        self.face_blur = QSpinBox()
        self.face_blur.setRange(1, 60)
        self.face_blur.setValue(20)
        optional.addWidget(self.use_lora, 0, 0, 1, 2)
        optional.addWidget(QLabel("LoRA:"), 1, 0)
        optional.addWidget(self.lora, 1, 1)
        optional.addWidget(QLabel("Força:"), 2, 0)
        optional.addWidget(self.lora_strength, 2, 1)
        optional.addWidget(self.use_upscale, 3, 0, 1, 2)
        optional.addWidget(self.paste_face, 4, 0, 1, 2)
        optional.addWidget(QLabel("Deslocamento da máscara:"), 5, 0)
        optional.addWidget(self.face_y, 5, 1)
        optional.addWidget(QLabel("Confiança do detector:"), 6, 0)
        optional.addWidget(self.face_threshold, 6, 1)
        optional.addWidget(QLabel("Suavização da borda:"), 7, 0)
        optional.addWidget(self.face_blur, 7, 1)
        options_layout.addWidget(optional_group)

        comfy_group = QGroupBox("PASTA DO COMFYUI")
        comfy_layout = QHBoxLayout(comfy_group)
        self.comfy_dir_edit = QLineEdit(self.comfy_dir)
        self.comfy_browse_btn = QPushButton("Selecionar…")
        comfy_layout.addWidget(self.comfy_dir_edit, 1)
        comfy_layout.addWidget(self.comfy_browse_btn)
        options_layout.addWidget(comfy_group)
        options_note = QLabel("Selecione a pasta principal do ComfyUI, onde fica o arquivo main.py.")
        options_note.setObjectName("muted")
        options_layout.addWidget(options_note)
        options_buttons = QHBoxLayout()
        options_buttons.addStretch(1)
        self.options_close_btn = QPushButton("Fechar")
        options_buttons.addWidget(self.options_close_btn)
        options_layout.addLayout(options_buttons)

        output_group = QGroupBox("PASTA DE SAÍDA")
        output_layout = QHBoxLayout(output_group)
        self.output_dir = QLineEdit(self.saved_output_dir)
        self.choose_output_btn = QPushButton("Escolher…")
        output_layout.addWidget(self.output_dir, 1)
        output_layout.addWidget(self.choose_output_btn)
        left_layout.addWidget(output_group)
        left_layout.addStretch(1)
        left_scroll.setWidget(left)
        splitter.addWidget(left_scroll)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        preview_header = QHBoxLayout()
        preview_title = QLabel("PRÉ-VISUALIZAÇÃO")
        preview_title.setObjectName("sectionTitle")
        preview_header.addWidget(preview_title)
        preview_header.addStretch(1)
        self.preview_hint = QLabel("Selecione uma imagem na lista")
        self.preview_hint.setObjectName("muted")
        preview_header.addWidget(self.preview_hint)
        right_layout.addLayout(preview_header)
        comparison_container = QWidget()
        comparison_layout = QVBoxLayout(comparison_container)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        self.comparison = ComparisonWidget()
        comparison_layout.addWidget(self.comparison, 1)
        right_layout.addWidget(comparison_container, 1)

        exec_group = QGroupBox("PROCESSAMENTO")
        exec_layout = QVBoxLayout(exec_group)
        self.status = QLabel("Aguardando imagens")
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(130)
        self.log_box.setPlaceholderText("O andamento do processamento aparecerá aqui.")
        exec_layout.addWidget(self.status)
        exec_layout.addWidget(self.progress)
        exec_layout.addWidget(self.log_box)
        right_layout.addWidget(exec_group)
        splitter.addWidget(right)
        splitter.setSizes([440, 850])
        root.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.start_btn = QPushButton("▶  INICIAR EDIÇÃO")
        self.start_btn.setObjectName("primaryButton")
        self.stop_btn = QPushButton("Parar após a imagem atual")
        self.stop_btn.setEnabled(False)
        self.open_output_btn = QPushButton("Abrir pasta de saída")
        self.diffusion_model=QComboBox()
        self.diffusion_model.addItems(available_klein_models(self.comfy_dir))
        wanted=self.app_config.get("generation",{}).get("diffusion_model",DEFAULT_DIFFUSION_MODEL)
        self.diffusion_model.setCurrentText(wanted)
        footer.addWidget(QLabel("Modelo FLUX:"))
        footer.addWidget(self.diffusion_model)
        footer.addWidget(self.start_btn)
        footer.addWidget(self.stop_btn)
        self.defaults_btn=QPushButton("Restaurar padrões")
        self.defaults_btn.clicked.connect(self.restore_defaults)
        footer.addWidget(self.defaults_btn)
        footer.addStretch(1)
        footer.addWidget(self.open_output_btn)
        root.addLayout(footer)

        credit = QLabel('© 2026 <b>Criado por</b> <a href="https://www.instagram.com/leandro.update/" style="color:#3297ff;text-decoration:none;">leandro.update</a>')
        credit.setTextFormat(Qt.RichText)
        credit.setOpenExternalLinks(True)
        credit.setAlignment(Qt.AlignCenter)
        credit.setObjectName("credit")
        root.addWidget(credit)
        

        options_menu = self.menuBar().addMenu("Opções")
        options_action = options_menu.addAction("Configurações de geração e recursos opcionais…")
        options_action.triggered.connect(lambda: self.options_dialog.exec())
        self.comfy_browse_btn.clicked.connect(self.choose_comfy_dir)
        self.options_close_btn.clicked.connect(self.options_dialog.accept)

        self.add_files_btn.clicked.connect(self.add_files)
        self.add_folder_btn.clicked.connect(self.add_folder)
        self.remove_btn.clicked.connect(self.remove_selected)
        self.file_list.currentRowChanged.connect(self.show_selected)
        self.preset.currentTextChanged.connect(self.apply_preset)
        self.choose_output_btn.clicked.connect(self.choose_output)
        self.output_dir.editingFinished.connect(self.save_output_dir)
        self.open_output_btn.clicked.connect(self.open_output)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)

    def choose_clothing(self):
        path, _ = QFileDialog.getOpenFileName(self, "Selecionar roupa", str(Path(self.clothing_path.text()).parent), IMAGE_FILTER)
        if path:
            self.clothing_path.setText(path)
            self.app_config["clothing_path"] = path
            save_app_config(self.app_config)
            self.refresh_clothing()

    def refresh_clothing(self):
        try:
            with Image.open(self.clothing_path.text()) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((320, 160))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
            pix = QPixmap()
            pix.loadFromData(buf.getvalue())
            self.clothing_preview.setPixmap(pix)
        except Exception:
            self.clothing_preview.setText("Nenhuma referência válida")

    def restore_defaults(self):
        if getattr(self,"worker",None) and self.worker.isRunning(): return
        if QMessageBox.question(self,"Restaurar padrões","Restaurar os parâmetros de geração? Fotos, pastas e prompt serão preservados.") != QMessageBox.StandardButton.Yes: return
        self.mp.setValue(2)
        self.clothing_mp.setValue(1)
        self.steps.setValue(4)
        self.cfg.setValue(1)
        self.sampler.setCurrentText("euler")
        self.seed.setText("105160417193334")
        self.random_seed.setChecked(True)
        self.use_upscale.setChecked(True)
        self.paste_face.setChecked(True)
        self.face_threshold.setValue(.5)
        self.diffusion_model.setCurrentText(DEFAULT_DIFFUSION_MODEL)
        self.use_lora.setChecked(True)
        self.lora.setCurrentText("KleinBase9B_TryOn.safetensors")
        self.lora_strength.setValue(.49)
        self.extract.setChecked(False)
        self.extract_strength.setValue(1)
        self.extract_lora.setText("KleinBase9B_ProductImage.safetensors")
        self.face_y.setValue(120)
        self.face_blur.setValue(20)
        self.persist_generation()

    def on_klein_changed(self,model):
        variant=klein_variant(model)
        if variant:
            self.lora.setCurrentText(f"KleinBase{variant}B_TryOn.safetensors")
            self.extract_lora.setText(f"KleinBase{variant}B_ProductImage.safetensors")
        self.persist_generation()

    def restore_generation(self):
        cfg = self.app_config.get("generation", {})
        for key, widget in {"megapixels":self.mp,"clothing_mp":self.clothing_mp,"steps":self.steps,"cfg":self.cfg,"lora_strength":self.lora_strength,"extract_strength":self.extract_strength,"face_y":self.face_y,"face_threshold":self.face_threshold,"face_blur":self.face_blur}.items():
            if key in cfg:
                widget.setValue(cfg[key])
            widget.valueChanged.connect(self.persist_generation)
        for key, widget in {"extract":self.extract,"use_lora":self.use_lora,"use_upscale":self.use_upscale,"paste_face":self.paste_face,"random_seed":self.random_seed}.items():
            if key in cfg:
                widget.setChecked(bool(cfg[key]))
            widget.toggled.connect(self.persist_generation)
        for key, widget in {"seed":self.seed,"extract_lora":self.extract_lora}.items():
            if key in cfg:
                widget.setText(str(cfg[key]))
            widget.editingFinished.connect(self.persist_generation)
        self.lora.setCurrentText(cfg.get("lora_name", self.lora.currentText()))
        self.prompt.setPlainText(cfg.get("prompt", DEFAULT_PROMPT))
        self.extract_prompt.setPlainText(cfg.get("extract_prompt", EXTRACT_PROMPT))
        self.lora.currentTextChanged.connect(self.persist_generation)
        self.prompt.textChanged.connect(self.persist_generation)
        self.extract_prompt.textChanged.connect(self.persist_generation)

    def persist_generation(self, *_):
        try:
            self.app_config["generation"] = self.settings()
            save_app_config(self.app_config)
        except ValueError:
            pass

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#111821; color:#e8edf4; font-family:'Segoe UI'; font-size:10pt; }
            QLabel#appTitle { color:#f4f7fb; font-size:22pt; font-weight:800; letter-spacing:1px; }
            QLabel#subtitle { color:#8493a5; font-size:8pt; }
            QLabel#connection { color:#8bc7a5; font-size:9pt; }
            QLabel#sectionTitle { color:#f1f5f9; font-size:12pt; font-weight:700; }
            QLabel#panelTitle { color:#9eacbd; font-size:9pt; font-weight:700; padding:5px; }
            QLabel#muted { color:#8d9bad; font-size:8pt; }
            QLabel#credit { color:#7f8b99; font-size:9pt; padding-top:5px; }
            QGroupBox { border:1px solid #2b3948; border-radius:9px; margin-top:12px; padding:12px 9px 9px 9px; font-weight:700; color:#a9bad0; }
            QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 5px; }
            QPushButton { background:#263443; border:1px solid #3a4b5e; border-radius:6px; padding:8px 11px; color:#e8edf4; }
            QPushButton:hover { background:#34475c; border-color:#5a718b; }
            QPushButton:disabled { color:#687585; background:#1a2530; }
            QPushButton#primaryButton { background:#1769aa; border:1px solid #2389d1; color:white; font-weight:800; padding:11px 18px; }
            QPushButton#primaryButton:hover { background:#2183c9; }
            QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget { background:#0c131b; border:1px solid #344354; border-radius:5px; padding:6px; selection-background-color:#1769aa; }
            QTextEdit { padding:8px; }
            QComboBox::drop-down { border:0; width:22px; }
            QCheckBox { spacing:7px; color:#d8e0ea; }
            QCheckBox::indicator { width:16px; height:16px; }
            QProgressBar { background:#0b1219; border:1px solid #344354; border-radius:5px; height:14px; text-align:center; }
            QProgressBar::chunk { background:#2186c5; border-radius:4px; }
            QFrame#imagePanel { background:#0b1219; border:1px solid #2c3a49; border-radius:8px; }
            QLabel#previewImage { background:#080e14; border:1px solid #263443; border-radius:5px; color:#647488; }
            QSplitter::handle { background:#263443; width:5px; }
            QScrollArea { border:0; }
        """)

    def _save_last_input_dir(self, folder):
        if folder:
            self.last_input_dir = str(Path(folder))
            self.app_config["last_input_dir"] = self.last_input_dir
            save_app_config(self.app_config)

    def add_files(self):
        start_dir = self.last_input_dir if Path(self.last_input_dir).is_dir() else str(Path.home())
        paths, _ = QFileDialog.getOpenFileNames(self, "Adicionar imagens", start_dir, IMAGE_FILTER)
        if paths:
            self._save_last_input_dir(Path(paths[0]).parent)
            self._add(paths)

    def add_folder(self):
        start_dir = self.last_input_dir if Path(self.last_input_dir).is_dir() else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Selecionar pasta com imagens", start_dir)
        if not folder:
            return
        self._save_last_input_dir(folder)
        allowed = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
        root = Path(folder)
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)
        self._add([str(p) for p in paths], input_root=root)

    def _add(self, paths, input_root=None):
        known = {str(Path(p).resolve()) for p in self.files}
        for path in paths:
            p = Path(path)
            resolved = str(p.resolve())
            if p.is_file() and resolved not in known:
                self.files.append(str(p))
                self.file_list.addItem(QListWidgetItem(p.name))
                if input_root is not None:
                    self.file_output_relpaths[resolved] = str(p.relative_to(input_root))
                else:
                    self.file_output_relpaths[resolved] = p.name
                known.add(resolved)
        self.file_count.setText(f"{len(self.files)} imagens selecionadas")
        if self.file_list.count() and self.file_list.currentRow() < 0:
            self.file_list.setCurrentRow(0)

    def remove_selected(self):
        rows = sorted({self.file_list.row(item) for item in self.file_list.selectedItems()}, reverse=True)
        for row in rows:
            self.file_list.takeItem(row)
            removed = self.files.pop(row)
            self.file_output_relpaths.pop(str(Path(removed).resolve()), None)
        self.file_count.setText(f"{len(self.files)} imagens selecionadas")
        if self.files:
            self.file_list.setCurrentRow(min(rows[-1] if rows else 0, len(self.files)-1))
        else:
            self.comparison.set_images(None, None)

    def show_selected(self, row):
        if 0 <= row < len(self.files):
            self.comparison.set_images(self.files[row], None)
            self.preview_hint.setText(Path(self.files[row]).name)

    def apply_preset(self, name):
        if name in self.presets:
            self.prompt.setPlainText(self.presets[name])

    def save_output_dir(self):
        folder = self.output_dir.text().strip()
        if folder:
            self.app_config["output_dir"] = folder
            save_app_config(self.app_config)

    def choose_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Escolher pasta de saída", self.output_dir.text())
        if folder:
            self.output_dir.setText(folder)
            self.save_output_dir()

    def choose_comfy_dir(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Selecionar pasta principal do ComfyUI", self.comfy_dir_edit.text()
        )
        if folder:
            self.comfy_dir_edit.setText(folder)
            self.comfy_dir = folder
            self.app_config["comfy_dir"] = folder
            save_app_config(self.app_config)

    def open_output(self):
        folder = Path(self.output_dir.text())
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def settings(self):
        if not self.seed.text().strip().isdigit():
            raise ValueError("A seed precisa ser um número inteiro.")
        return {
            "diffusion_model": self.diffusion_model.currentText(),
            "prompt": self.prompt.toPlainText().strip(),
            "clothing_path": self.clothing_path.text(),
            "clothing_mp": self.clothing_mp.value(),
            "extract": self.extract.isChecked(),
            "extract_prompt": self.extract_prompt.toPlainText().strip(),
            "extract_lora": self.extract_lora.text().strip(),
            "extract_strength": self.extract_strength.value(),
            "megapixels": self.mp.value(),
            "steps": self.steps.value(),
            "cfg": self.cfg.value(),
            "seed": int(self.seed.text()),
            "random_seed": self.random_seed.isChecked(),
            "sampler": self.sampler.currentText(),
            "use_lora": self.use_lora.isChecked(),
            "lora_name": self.lora.currentText(),
            "lora_strength": self.lora_strength.value(),
            "use_upscale": self.use_upscale.isChecked(),
            "upscale_model": "2xLexicaRRDBNet_Sharp.pth",
            "paste_face": self.paste_face.isChecked(),
            "face_y": self.face_y.value(),
            "face_threshold": self.face_threshold.value(),
            "face_blur": self.face_blur.value(),
            "comfy_dir": self.comfy_dir_edit.text().strip() or str(DEFAULT_COMFY_DIR),
        }

    def start(self):
        if self.worker and self.worker.isRunning():
            return
        if not self.files:
            QMessageBox.warning(self, "Imagens", "Adicione pelo menos uma imagem.")
            return
        if not Path(self.clothing_path.text()).is_file():
            QMessageBox.warning(self, "Roupa", "Selecione uma imagem de roupa válida.")
            return
        if not self.prompt.toPlainText().strip():
            QMessageBox.warning(self, "Prompt", "Escreva o que deseja editar.")
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            QMessageBox.warning(self, "Configuração", str(exc))
            return
        output = self.output_dir.text().strip()
        if not output:
            QMessageBox.warning(self, "Saída", "Escolha uma pasta para salvar os resultados.")
            return
        self.comfy_dir = settings["comfy_dir"]
        self.app_config["comfy_dir"] = self.comfy_dir
        self.app_config["output_dir"] = output
        save_app_config(self.app_config)
        self.worker = BatchWorker(self.files, settings, output, self.file_output_relpaths, self)
        self.worker.status.connect(self.status.setText)
        self.worker.progress.connect(self.on_progress)
        self.worker.log.connect(self.add_log)
        self.worker.preview.connect(self.on_preview)
        self.worker.finished_ok.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.progress.setMaximum(len(self.files))
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.connection.setText("● Conectando ao ComfyUI…")
        self.worker.start()

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.stop_btn.setEnabled(False)
            self.status.setText("A fila será interrompida após a imagem atual…")

    def on_progress(self, current, total, name):
        self.progress.setMaximum(total)
        self.progress.setValue(current)
        self.status.setText(f"Concluídas {current}/{total}: {name}")

    def on_preview(self, original, edited):
        self.comparison.set_images(original, edited)
        self.preview_hint.setText(Path(edited).name)

    def add_log(self, message):
        self.log_box.append(message)

    def on_finished(self, count, elapsed, output):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.connection.setText("● ComfyUI conectado")
        minutes, seconds = divmod(int(elapsed), 60)
        self.status.setText(f"Concluído: {count} imagem(ns) em {minutes} min {seconds} s")
        self.log_box.append(f"Tempo total: {minutes} min {seconds} s")
        self.log_box.append(f"Arquivos salvos em: {output}")
        QMessageBox.information(self, "Processamento concluído",
            f"{count} imagem(ns) processada(s).\nTempo total: {minutes} min {seconds} s.\n\nSaída:\n{output}")

    def on_failed(self, message):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.connection.setText("● Verifique o ComfyUI")
        self.status.setText("Ocorreu um erro")
        self.log_box.append("ERRO: " + message)
        QMessageBox.critical(self, "Erro no processamento", message)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            answer = QMessageBox.question(self, "Processamento em andamento",
                "O processamento ainda está em andamento. Deseja fechar o aplicativo?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.stop()
            event.ignore()
            return
        event.accept()

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Flux2TrocaDeRoupas")
    app.setOrganizationName("leandro.update")
    window = MainWindow()
    window.setWindowIcon(QIcon(str(APP_DIR / "app.ico")))
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
