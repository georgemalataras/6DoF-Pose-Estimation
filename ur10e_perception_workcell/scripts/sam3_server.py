#!/usr/bin/env python3
"""
Persistent Offline FP16 SAM 3 (Segment Anything with Concepts) GPU Server
=========================================================================
Runs inside `/home/lms/miniforge3/envs/qwen_vl` (transformers 5.27+ with native
`Sam3Model` & `Sam3Processor`). Listens on localhost:5559 via length-prefixed
pickle RPC.

Commands:
  - `ping`
  - `segment_by_text`  : Concept-level text prompt (e.g. "green circuit board")
                         -> returns ranked binary masks, boxes, and confidence scores!
  - `segment_by_boxes` : Geometric box prompt(s) -> returns pixel-accurate masks + scores
  - `unload`           : Frees ~2.0 GB VRAM immediately for FoundationPose / GraspGen
  - `shutdown`
"""

import gc
import os
import pickle
import socket
import struct
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

HOST = "127.0.0.1"
PORT = int(os.environ.get("SAM3_SERVER_PORT", "5559"))
MODEL_ID = "facebook/sam3"


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        c = conn.recv(n - len(buf))
        if not c:
            raise ConnectionError("Client disconnected")
        buf.extend(c)
    return bytes(buf)


def send_msg(conn, obj):
    data = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack("!I", len(data)) + data)


class Sam3Engine:
    def __init__(self):
        self.processor = None
        self.model = None
        self._ensure_loaded()

    def _ensure_loaded(self):
        if self.model is not None:
            return
        t0 = time.perf_counter()
        print("[SAM3Server] Loading facebook/sam3 (FP16, offline)...", flush=True)
        self.processor = Sam3Processor.from_pretrained(MODEL_ID, local_files_only=True)
        self.model = Sam3Model.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, local_files_only=True
        ).to("cuda").eval()
        vram = torch.cuda.memory_allocated() / 1e6
        print(f"[SAM3Server] Ready in {time.perf_counter() - t0:.2f}s | VRAM: {vram:.0f} MB", flush=True)

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[SAM3Server] Unloaded from GPU to free VRAM.", flush=True)

    def _to_fp16_cuda(self, inputs):
        inputs = inputs.to("cuda")
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(torch.float16)
        return inputs

    def segment_by_text(self, rgb: np.ndarray, text: str, threshold: float = 0.28) -> dict:
        self._ensure_loaded()
        t0 = time.perf_counter()
        H, W = rgb.shape[:2]
        pil_img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
        inputs = self._to_fp16_cuda(self.processor(images=pil_img, text=text, return_tensors="pt"))
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            outputs, threshold=float(threshold), mask_threshold=0.5, target_sizes=[(H, W)]
        )[0]
        masks_t = res["masks"]
        boxes_t = res["boxes"]
        scores_t = res["scores"]
        order = torch.argsort(scores_t, descending=True)
        packed = []
        boxes = []
        scores = []
        for idx in order.tolist():
            m = masks_t[idx].detach().cpu().numpy().astype(np.uint8) > 0
            packed.append(np.packbits(m.astype(np.uint8)))
            boxes.append([float(v) for v in boxes_t[idx].detach().cpu().tolist()])
            scores.append(float(scores_t[idx].detach().cpu().item()))
        return {
            "packed_masks": packed,
            "boxes": boxes,
            "scores": scores,
            "shape": (H, W),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def segment_by_boxes(self, rgb: np.ndarray, input_boxes: list, threshold: float = 0.25) -> dict:
        """
        input_boxes: list of [x1, y1, x2, y2] boxes (1 per target).
        Returns 1 best binary mask per input box.
        """
        self._ensure_loaded()
        t0 = time.perf_counter()
        H, W = rgb.shape[:2]
        pil_img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
        packed = []
        scores = []
        for box in input_boxes:
            b = [float(v) for v in box]
            inputs = self._to_fp16_cuda(
                self.processor(
                    images=pil_img,
                    input_boxes=[[b]],
                    input_boxes_labels=[[1]],
                    return_tensors="pt",
                )
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
            res = self.processor.post_process_instance_segmentation(
                outputs, threshold=float(threshold), mask_threshold=0.5, target_sizes=[(H, W)]
            )[0]
            if len(res["masks"]) > 0:
                best = int(torch.argmax(res["scores"]).item())
                m = res["masks"][best].detach().cpu().numpy().astype(np.uint8) > 0
                sc = float(res["scores"][best].detach().cpu().item())
            else:
                m = np.zeros((H, W), dtype=bool)
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                m[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = True
                sc = 0.0
            packed.append(np.packbits(m.astype(np.uint8)))
            scores.append(sc)
        return {
            "packed_masks": packed,
            "scores": scores,
            "shape": (H, W),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def main():
    engine = Sam3Engine()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[SAM3Server] Listening on {HOST}:{PORT}...", flush=True)
    while True:
        conn, _ = srv.accept()
        try:
            n = struct.unpack("!I", recv_exact(conn, 4))[0]
            req = pickle.loads(recv_exact(conn, n))
            cmd = req.get("cmd")
            if cmd == "ping":
                send_msg(conn, {"status": "ok"})
            elif cmd == "unload":
                engine.unload()
                send_msg(conn, {"status": "ok"})
            elif cmd == "shutdown":
                send_msg(conn, {"status": "ok"})
                conn.close()
                break
            elif cmd == "segment_by_text":
                out = engine.segment_by_text(req["rgb"], req["text"], req.get("threshold", 0.28))
                send_msg(conn, {"status": "ok", "result": out})
            elif cmd == "segment_by_boxes":
                out = engine.segment_by_boxes(req["rgb"], req["boxes"], req.get("threshold", 0.25))
                send_msg(conn, {"status": "ok", "result": out})
            else:
                send_msg(conn, {"status": "error", "error": f"Unknown cmd: {cmd}"})
        except Exception as e:
            try:
                send_msg(conn, {"status": "error", "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()
    srv.close()


if __name__ == "__main__":
    main()
