"""TensorRT-based detector for Jetson Nano (Python 3.6, no Ultralytics dependency).

Loads a TensorRT .engine file built from the YOLOv11 ONNX export and runs
inference on the Jetson GPU. Post-processing (box decode + NMS) is done in
NumPy so there is zero dependency on ultralytics at runtime.

Usage (from the pipeline):
    detector = TRTDetector("best.engine", conf=0.30, iou=0.6, imgsz=640)
    dets = detector.infer(bgr_frame)
"""

import numpy as np
import cv2


class Detection(object):
    """Mirror of src.detection.detector.Detection, Python 3.6 compatible."""

    __slots__ = ("cls_name", "confidence", "xyxy")

    def __init__(self, cls_name, confidence, xyxy):
        # type: (str, float, tuple) -> None
        self.cls_name = cls_name
        self.confidence = confidence
        self.xyxy = xyxy  # (x1, y1, x2, y2) pixel coords

    @property
    def cx(self):
        # type: () -> float
        return (self.xyxy[0] + self.xyxy[2]) / 2.0

    @property
    def cy(self):
        # type: () -> float
        return (self.xyxy[1] + self.xyxy[3]) / 2.0


class TRTDetector(object):
    """YOLOv11 detector backed by a native TensorRT engine."""

    # YOLOv11 class names — must match the training order
    CLASS_NAMES = {0: "tufek", 1: "tabanca", 2: "sarjor"}

    def __init__(self, engine_path, conf=0.35, iou=0.5, imgsz=640, class_names=None):
        # type: (str, float, float, int, dict) -> None
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401 — initialises the CUDA context

        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        if class_names is not None:
            self.CLASS_NAMES = class_names

        # Load the serialised engine
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()

        # Allocate host + device buffers for every binding
        self._inputs = []
        self._outputs = []
        self._d_inputs = []
        self._d_outputs = []
        self._bindings = []
        self._stream = cuda.Stream()

        for i in range(self.engine.num_bindings):
            shape = self.engine.get_binding_shape(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            size = int(np.prod(shape))
            host_buf = cuda.pagelocked_empty(size, dtype)
            dev_buf = cuda.mem_alloc(host_buf.nbytes)
            self._bindings.append(int(dev_buf))

            if self.engine.binding_is_input(i):
                self._inputs.append(host_buf)
                self._d_inputs.append(dev_buf)
            else:
                self._outputs.append(host_buf)
                self._d_outputs.append(dev_buf)

        # Cache output shape for reshaping later
        out_idx = 1  # first output binding index
        self._out_shape = tuple(self.engine.get_binding_shape(out_idx))

    # ------------------------------------------------------------------
    # Pre-processing (Accelerated)
    # ------------------------------------------------------------------
    def _preprocess(self, frame):
        """Fast resize + pad (letterbox) + normalise using OpenCV C++ NEON."""
        ih, iw = frame.shape[:2]
        if ih == self.imgsz and iw == self.imgsz:
            blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
            return blob, 1.0, 0, 0

        scale = min(self.imgsz / float(iw), self.imgsz / float(ih))
        nw, nh = int(iw * scale), int(ih * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        dx, dy = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        return blob, scale, dx, dy

    # ------------------------------------------------------------------
    # Post-processing (Accelerated with cv2.dnn.NMSBoxes)
    # ------------------------------------------------------------------
    def _postprocess(self, raw, scale, dx, dy, orig_h, orig_w):
        """Decode YOLOv11 output tensor into a list of Detection objects."""
        preds = raw.reshape(self._out_shape)
        if preds.ndim == 3:
            preds = preds[0]  # remove batch
        preds = preds.T  # (4+C, N) -> (N, 4+C)

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        mask = confidences >= self.conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert cx, cy, w, h to top-left x, y, w, h for cv2.dnn.NMSBoxes
        boxes_tlwh = []
        for i in range(len(boxes_xywh)):
            cx, cy, w, h = boxes_xywh[i]
            boxes_tlwh.append([int(cx - w / 2.0), int(cy - h / 2.0), int(w), int(h)])

        indices = cv2.dnn.NMSBoxes(boxes_tlwh, confidences.tolist(), self.conf, self.iou)
        if len(indices) == 0:
            return []

        detections = []
        for idx in indices.flatten():
            cx, cy, w, h = boxes_xywh[idx]
            x1 = (cx - w / 2.0 - dx) / scale
            y1 = (cy - h / 2.0 - dy) / scale
            x2 = (cx + w / 2.0 - dx) / scale
            y2 = (cy + h / 2.0 - dy) / scale

            x1 = float(max(0, min(x1, orig_w)))
            y1 = float(max(0, min(y1, orig_h)))
            x2 = float(max(0, min(x2, orig_w)))
            y2 = float(max(0, min(y2, orig_h)))

            cls_id = int(class_ids[idx])
            cls_name = self.CLASS_NAMES.get(cls_id, "class_{}".format(cls_id))
            detections.append(Detection(cls_name, float(confidences[idx]), (x1, y1, x2, y2)))

        return detections

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def infer(self, frame):
        """Run detection on a single BGR frame (numpy array)."""
        import pycuda.driver as cuda

        orig_h, orig_w = frame.shape[:2]
        blob, scale, dx, dy = self._preprocess(frame)

        # Copy input directly to device without extra host copy
        cuda.memcpy_htod_async(self._d_inputs[0], blob, self._stream)

        # Run inference
        self.context.execute_async_v2(
            bindings=self._bindings, stream_handle=self._stream.handle
        )

        # Copy output back to host
        cuda.memcpy_dtoh_async(self._outputs[0], self._d_outputs[0], self._stream)
        self._stream.synchronize()

        return self._postprocess(self._outputs[0], scale, dx, dy, orig_h, orig_w)
