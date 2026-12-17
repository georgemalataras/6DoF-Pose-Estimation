#!/home/lms/miniforge3/envs/qwen_vl/bin/python3
"""
Qwen2.5-VL-3B-Instruct (4-bit NF4) Visual Grounding TCP-RPC Server (Port 5557).

Given an RGB image of the tabletop + a natural-language user command, returns:
  - `bbox_2d`: [x0, y0, x1, y1] in original image pixel coordinates
  - `label`: short semantic description of the grounded object
  - `raw_text`: raw model response
  - `vlm_ms`: inference latency (ms)
  - `vram_mb`: peak VRAM used (MB)
"""

import gc
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import pickle
import re
import socket
import struct
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

HOST = "127.0.0.1"
PORT = int(os.environ.get("QWEN_SERVER_PORT", "5557"))
MODEL_ID = os.environ.get("QWEN_VL_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")

# Multiples of 28 (Qwen2.5-VL patch*merge factor) so input pixel coords == model pixel coords!
IN_W = 644
IN_H = 476


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict:
    raw_len = recv_exact(conn, 4)
    (msg_len,) = struct.unpack(">I", raw_len)
    return pickle.loads(recv_exact(conn, msg_len))


def send_msg(conn: socket.socket, obj: dict):
    payload = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack(">I", len(payload)) + payload)


def _scale_box(b, in_w: int, in_h: int, orig_w: int, orig_h: int):
    x0, y0, x1, y1 = [float(v) for v in b]
    if max(x0, x1) > in_w * 1.15 or max(y0, y1) > in_h * 1.15:
        sx, sy = orig_w / 1000.0, orig_h / 1000.0
    elif max(x0, y0, x1, y1) <= 1.05:
        sx, sy = float(orig_w), float(orig_h)
    else:
        sx, sy = orig_w / float(in_w), orig_h / float(in_h)
    x0_o = max(0, min(orig_w - 2, int(round(x0 * sx))))
    y0_o = max(0, min(orig_h - 2, int(round(y0 * sy))))
    x1_o = max(x0_o + 2, min(orig_w - 1, int(round(x1 * sx))))
    y1_o = max(y0_o + 2, min(orig_h - 1, int(round(y1 * sy))))
    return [x0_o, y0_o, x1_o, y1_o]


def _box_iou(a: list, b: list) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def parse_candidates_from_text(text: str, in_w: int, in_h: int, orig_w: int, orig_h: int):
    """Extract 1..3 distinct candidates (IoU < 0.30) from Qwen2.5-VL JSON response."""
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean)
    clean = re.sub(r"\s*```$", "", clean)
    raw_cands = []
    try:
        j_match = re.search(r"\{.*\}", clean, re.DOTALL)
        if j_match:
            data = json.loads(j_match.group(0))
            if isinstance(data, dict):
                if isinstance(data.get("candidates"), list) and data["candidates"]:
                    for c in data["candidates"]:
                        if isinstance(c, dict):
                            b = c.get("bbox_2d") or c.get("bbox") or c.get("box")
                            if isinstance(b, list) and len(b) == 4:
                                raw_cands.append({"bbox_2d": _scale_box(b, in_w, in_h, orig_w, orig_h), "label": str(c.get("label", "")).strip()})
                else:
                    b = data.get("bbox_2d") or data.get("bbox") or data.get("box")
                    if isinstance(b, list) and len(b) == 4:
                        raw_cands.append({"bbox_2d": _scale_box(b, in_w, in_h, orig_w, orig_h), "label": str(data.get("label", "")).strip()})
    except Exception:
        pass

    if not raw_cands:
        bbox, lbl = parse_bbox_from_text(text, in_w, in_h, orig_w, orig_h)
        if bbox is not None:
            raw_cands.append({"bbox_2d": bbox, "label": lbl})

    # Deduplicate overlapping boxes (IoU >= 0.30 -> same physical object!)
    dedup = []
    for c in raw_cands:
        if all(_box_iou(c["bbox_2d"], k["bbox_2d"]) < 0.30 for k in dedup):
            dedup.append(c)
        if len(dedup) >= 6:
            break
    return dedup


def parse_bbox_from_text(text: str, in_w: int, in_h: int, orig_w: int, orig_h: int):
    """Extract [x0, y0, x1, y1] and label from Qwen2.5-VL JSON or free-form response."""
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean)
    clean = re.sub(r"\s*```$", "", clean)

    bbox = None
    label = ""

    # 1. Try JSON parse
    try:
        j_match = re.search(r"\{.*\}", clean, re.DOTALL)
        if j_match:
            data = json.loads(j_match.group(0))
            if isinstance(data, dict):
                b = data.get("bbox_2d") or data.get("bbox") or data.get("box")
                if isinstance(b, list) and len(b) == 4:
                    bbox = [float(v) for v in b]
                label = str(data.get("label", ""))
    except Exception:
        pass

    # 2. Fallback regex for [x0, y0, x1, y1]
    if bbox is None:
        m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", clean)
        if m:
            bbox = [float(m.group(i)) for i in range(1, 5)]

    if bbox is None:
        return None, label

    x0, y0, x1, y1 = bbox
    # Handle normalized 0..1000 fallback if model returned > input bounds
    if max(x0, x1) > in_w * 1.15 or max(y0, y1) > in_h * 1.15:
        sx, sy = orig_w / 1000.0, orig_h / 1000.0
    elif max(x0, y0, x1, y1) <= 1.05:
        sx, sy = float(orig_w), float(orig_h)
    else:
        sx, sy = orig_w / float(in_w), orig_h / float(in_h)

    x0_o = max(0, min(orig_w - 2, int(round(x0 * sx))))
    y0_o = max(0, min(orig_h - 2, int(round(y0 * sy))))
    x1_o = max(x0_o + 2, min(orig_w - 1, int(round(x1 * sx))))
    y1_o = max(y0_o + 2, min(orig_h - 1, int(round(y1 * sy))))
    return [x0_o, y0_o, x1_o, y1_o], label


class QwenVLGrounder:
    def __init__(self):
        self.processor = None
        self.model = None
        self.cold_load_time_s = 0.0
        self.peak_vram_mb = 0.0
        self._ensure_loaded()

    def _ensure_loaded(self):
        if self.model is not None:
            return
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        print(f"[QwenVLServer] Loading {MODEL_ID} (4-bit NF4, offline)...", flush=True)

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(
                MODEL_ID,
                min_pixels=IN_W * IN_H,
                max_pixels=IN_W * IN_H,
                local_files_only=True,
            )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="cuda:0",
            torch_dtype=torch.float16,
            local_files_only=True,
            use_kernels=False,
        )
        self.model.eval()

        self.cold_load_time_s = time.perf_counter() - t0
        self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(
            f"[QwenVLServer] Ready in {self.cold_load_time_s:.2f}s | VRAM: {self.peak_vram_mb:.1f} MB",
            flush=True,
        )

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[QwenVLServer] Unloaded from GPU to free VRAM for FoundationPose.", flush=True)

    @torch.inference_mode()
    def ground(self, rgb: np.ndarray, prompt: str) -> dict:
        self._ensure_loaded()
        t0 = time.perf_counter()
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        orig_h, orig_w = rgb_u8.shape[:2]
        pil_img = Image.fromarray(rgb_u8).resize((IN_W, IN_H), Image.BILINEAR)

        sys_text = (
            "You are a precise robotic visual grounding system looking at objects on a tabletop. "
            "Locate ALL distinct objects that genuinely match the user's request (1 if unambiguous, or up to 6 "
            "if multiple visually similar objects match the request). "
            "Pay careful attention to fine geometric differences (e.g., screw holes/cutouts vs. smooth solid surfaces) "
            "AND spatial cues (left, right, top, bottom, center). "
            "Respond ONLY with valid JSON: "
            "{\"candidates\": [{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"short description + position\"}]} "
            "where [x1, y1, x2, y2] are tight pixel coordinates."
        )
        user_text = f"Target object to pick: {prompt}"

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_text}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text_in],
            images=[pil_img],
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")

        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=240,
            do_sample=False,
        )
        trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        candidates = parse_candidates_from_text(raw_text, IN_W, IN_H, orig_w, orig_h)
        bbox = candidates[0]["bbox_2d"] if candidates else None
        label = (candidates[0]["label"] or prompt) if candidates else prompt
        vlm_ms = (time.perf_counter() - t0) * 1000.0
        vram_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        torch.cuda.empty_cache()

        return {
            "bbox_2d": bbox,
            "label": label,
            "candidates": candidates,
            "raw_text": raw_text,
            "vlm_ms": vlm_ms,
            "vram_mb": vram_mb,
        }

    @torch.inference_mode()
    def describe_numbered_objects(self, raw_rgb: np.ndarray, bboxes: list, aspect_ratios: list = None) -> dict:
        """
        Build a crisp, zoomed-in 4x2 contact sheet (672x336, exact multiples of 28) of the 100% UNTOUCHED
        raw RGB crops of each object (with a clean '#1'..'#N' header ABOVE each crop) so Qwen2.5-VL sees
        every object at 4x higher resolution with ZERO mask color pollution and names ALL N objects accurately!
        """
        self._ensure_loaded()
        t0 = time.perf_counter()
        from PIL import ImageDraw

        rgb_u8 = np.ascontiguousarray(raw_rgb, dtype=np.uint8)
        H, W = rgb_u8.shape[:2]
        n = len(bboxes)
        cols = min(4, max(1, n))
        rows = (n + cols - 1) // cols
        cell_w, cell_h = 168, 168  # 168 = 6 * 28 -> grid is exact multiple of 28!
        hdr_h = 24
        grid_img = Image.new("RGB", (cols * cell_w, rows * cell_h), (15, 23, 42))
        draw = ImageDraw.Draw(grid_img)

        for idx, b in enumerate(bboxes):
            r, c = divmod(idx, cols)
            gx0, gy0 = c * cell_w, r * cell_h
            x0, y0, x1, y1 = [int(v) for v in b]
            # Add generous padding around the tight bbox and make square crop from RAW RGB
            bw, bh = max(8, x1 - x0), max(8, y1 - y0)
            pad = max(10, int(0.25 * max(bw, bh)))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            half = max(bw, bh) // 2 + pad
            sx0, sy0 = max(0, cx - half), max(0, cy - half)
            sx1, sy1 = min(W, cx + half), min(H, cy + half)
            crop = Image.fromarray(rgb_u8[sy0:sy1, sx0:sx1]).resize((cell_w - 6, cell_h - hdr_h - 4), Image.BICUBIC)
            grid_img.paste(crop, (gx0 + 3, gy0 + hdr_h + 1))
            draw.rectangle([gx0 + 1, gy0 + 1, gx0 + cell_w - 2, gy0 + cell_h - 2], outline=(71, 85, 105), width=1)
            draw.text((gx0 + 8, gy0 + 5), f"Object #{idx + 1}", fill=(248, 250, 252))

        nums_str = ", ".join(str(i) for i in range(1, n + 1))
        sys_text = (
            "You are a precise robotic vision system inspecting zoomed-in photos of individual tabletop parts "
            "arranged in a grid labeled 'Object #1', 'Object #2', etc. "
            "For EVERY numbered object, describe ONLY what is inside its panel using its TRUE color and shape "
            "in 2 to 5 words (e.g., 'green rectangular circuit board', 'blue angled plastic bracket', "
            "'white electrical circuit breaker', 'black industrial contactor', 'black elongated hinge', "
            "'grey three-armed starfish'). Do NOT repeat the same label for visually different objects. "
            "Respond ONLY with a valid JSON object: {\"1\": \"...\", \"2\": \"...\"}."
        )
        user_text = f"Give an accurate, distinct semantic title for each panel: {nums_str}"

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_text}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": grid_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text_in],
            images=[grid_img],
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")

        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=280,
            do_sample=False,
        )
        trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        clean = re.sub(r"^```(?:json)?\s*", "", raw_text)
        clean = re.sub(r"\s*```$", "", clean)
        labels = {}
        try:
            jm = re.search(r"\{.*\}", clean, re.DOTALL)
            if jm:
                parsed = json.loads(jm.group(0))
                if isinstance(parsed, dict):
                    for idx in range(1, n + 1):
                        v = parsed.get(str(idx)) or parsed.get(f"Object #{idx}") or parsed.get(f"obj_{idx}")
                        if v:
                            labels[f"obj_{idx}"] = str(v).strip()
        except Exception:
            pass
        for idx in range(1, n + 1):
            labels.setdefault(f"obj_{idx}", f"tabletop object {idx}")

        # If Qwen gave two different objects the exact same title (e.g. Hinge & SIRIUS both "black rectangular object"),
        # disambiguate FIRST by visual aspect ratio ("long thin ..." vs "compact ...", which Qwen grounds reliably!),
        # and fall back to spatial position ("on the left" / "on the right") only if shapes are similar!
        by_title = {}
        for idx in range(1, n + 1):
            k = f"obj_{idx}"
            by_title.setdefault(labels[k].lower(), []).append(idx)
        for _tl, idxs in by_title.items():
            if len(idxs) < 2:
                continue
            if len(idxs) == 2:
                i0, i1 = idxs
                b0, b1 = bboxes[i0 - 1], bboxes[i1 - 1]
                if aspect_ratios and len(aspect_ratios) >= max(i0, i1):
                    ar0, ar1 = float(aspect_ratios[i0 - 1]), float(aspect_ratios[i1 - 1])
                else:
                    ar0 = max(b0[2] - b0[0], b0[3] - b0[1]) / max(1.0, min(b0[2] - b0[0], b0[3] - b0[1]))
                    ar1 = max(b1[2] - b1[0], b1[3] - b1[1]) / max(1.0, min(b1[2] - b1[0], b1[3] - b1[1]))
                if max(ar0, ar1) >= 1.75 and abs(ar0 - ar1) >= 0.50:
                    long_i, comp_i = (i0, i1) if ar0 > ar1 else (i1, i0)
                    labels[f"obj_{long_i}"] = f"long thin {labels[f'obj_{long_i}']}"
                    labels[f"obj_{comp_i}"] = f"compact {labels[f'obj_{comp_i}']}"
                    continue
            centers = {i: (0.5 * (bboxes[i - 1][0] + bboxes[i - 1][2]), 0.5 * (bboxes[i - 1][1] + bboxes[i - 1][3])) for i in idxs}
            xs = [centers[i][0] for i in idxs]
            ys = [centers[i][1] for i in idxs]
            use_x = (max(xs) - min(xs)) >= (max(ys) - min(ys))
            ordered = sorted(idxs, key=lambda i: centers[i][0] if use_x else centers[i][1])
            if len(ordered) == 2:
                quals = ["on the left", "on the right"] if use_x else ["at the top", "at the bottom"]
            else:
                quals = (["far left", "middle", "far right"] if use_x else ["top", "middle", "bottom"])[:len(ordered)]
                while len(quals) < len(ordered):
                    quals.append(f"#{len(quals) + 1}")
            for i_o, q_str in zip(ordered, quals):
                labels[f"obj_{i_o}"] = f"{labels[f'obj_{i_o}']} {q_str}"

        vlm_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.empty_cache()
        return {"labels": labels, "raw_text": raw_text, "vlm_ms": vlm_ms}

    @torch.inference_mode()
    def ground_som(self, raw_rgb: np.ndarray, bboxes: list, prompt: str, titles: list = None) -> dict:
        """Set-of-Mark (SoM) grounding: renders numbered zoomed crops (#1..#N) and selects the exact object ID."""
        self._ensure_loaded()
        t0 = time.perf_counter()
        from PIL import ImageDraw

        rgb_u8 = np.ascontiguousarray(raw_rgb, dtype=np.uint8)
        H, W = rgb_u8.shape[:2]
        n = len(bboxes)
        cols = min(4, max(1, n))
        rows = (n + cols - 1) // cols
        cell_w, cell_h = 168, 168
        hdr_h = 24
        grid_img = Image.new("RGB", (cols * cell_w, rows * cell_h), (15, 23, 42))
        draw = ImageDraw.Draw(grid_img)

        desc_lines = []
        for idx, b in enumerate(bboxes):
            r, c = divmod(idx, cols)
            gx0, gy0 = c * cell_w, r * cell_h
            x0, y0, x1, y1 = [int(v) for v in b]
            bw, bh = max(8, x1 - x0), max(8, y1 - y0)
            pad = max(10, int(0.25 * max(bw, bh)))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            half = max(bw, bh) // 2 + pad
            sx0, sy0 = max(0, cx - half), max(0, cy - half)
            sx1, sy1 = min(W, cx + half), min(H, cy + half)
            crop = Image.fromarray(rgb_u8[sy0:sy1, sx0:sx1]).resize((cell_w - 6, cell_h - hdr_h - 4), Image.BICUBIC)
            grid_img.paste(crop, (gx0 + 3, gy0 + hdr_h + 1))
            draw.rectangle([gx0 + 1, gy0 + 1, gx0 + cell_w - 2, gy0 + cell_h - 2], outline=(71, 85, 105), width=1)
            t_str = f" ({titles[idx]})" if (titles and idx < len(titles) and titles[idx]) else ""
            draw.text((gx0 + 6, gy0 + 5), f"#{idx + 1}", fill=(56, 189, 248))
            desc_lines.append(f"#{idx + 1}{t_str}")

        sys_text = (
            "You are a precise robotic vision system. You see a grid of zoomed-in tabletop objects labeled #1 through #"
            f"{n}. Choose the SINGLE object number that best matches the user's pick request. "
            "Respond ONLY with JSON: {\"id\": <integer 1..N>, \"label\": \"short description\"}."
        )
        user_text = f"Objects: {', '.join(desc_lines)}\nUser request: \"{prompt}\"\nWhich single object # matches best?"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_text}]},
            {"role": "user", "content": [{"type": "image", "image": grid_img}, {"type": "text", "text": user_text}]},
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_in], images=[grid_img], padding=True, return_tensors="pt").to("cuda:0")
        gen_ids = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        chosen_idx = None
        chosen_lbl = prompt
        try:
            jm = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if jm:
                obj = json.loads(jm.group(0))
                cid = int(obj.get("id", 0))
                if 1 <= cid <= n:
                    chosen_idx = cid - 1
                if obj.get("label"):
                    chosen_lbl = str(obj["label"]).strip()
        except Exception:
            m = re.search(r"\b(\d+)\b", raw_text)
            if m:
                cid = int(m.group(1))
                if 1 <= cid <= n:
                    chosen_idx = cid - 1

        vlm_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.empty_cache()
        bbox_out = list(bboxes[chosen_idx]) if chosen_idx is not None else None
        return {"index": chosen_idx, "bbox_2d": bbox_out, "label": chosen_lbl, "raw_text": raw_text, "vlm_ms": vlm_ms}


def main():
    grounder = QwenVLGrounder()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[QwenVLServer] Listening on {HOST}:{PORT}...", flush=True)

    while True:
        conn, _ = srv.accept()
        try:
            req = recv_msg(conn)
            cmd = req.get("cmd", "ping")
            if cmd == "ping":
                send_msg(conn, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "cold_load_time_s": grounder.cold_load_time_s,
                    "peak_vram_mb": grounder.peak_vram_mb,
                })
            elif cmd == "ground":
                res = grounder.ground(rgb=req["rgb"], prompt=req["prompt"])
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "ground_som":
                res = grounder.ground_som(
                    raw_rgb=req["rgb"], bboxes=req["bboxes"], prompt=req["prompt"], titles=req.get("titles")
                )
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "describe_numbered_objects":
                res = grounder.describe_numbered_objects(
                    raw_rgb=req["rgb"], bboxes=req["bboxes"], aspect_ratios=req.get("aspect_ratios")
                )
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "unload":
                grounder.unload()
                send_msg(conn, {"status": "ok"})
            elif cmd == "shutdown":
                send_msg(conn, {"status": "bye"})
                conn.close()
                srv.close()
                os._exit(0)
            else:
                send_msg(conn, {"status": "error", "error": f"Unknown cmd: {cmd}"})
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                send_msg(conn, {"status": "error", "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
