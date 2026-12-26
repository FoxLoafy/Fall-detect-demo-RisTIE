from collections import deque
import cv2
import numpy as np
import onnxruntime as ort


def format_video_timestamp(seconds: float) -> str:
    total_sec = int(max(0, seconds))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def compute_iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter)


def letterbox(img, new_w, new_h, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_w / w, new_h / h)
    rw, rh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)

    dw = (new_w - rw) / 2.0
    dh = (new_h - rh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, dw, dh


class FallDetector:
    def __init__(
        self,
        model_path: str,
        conf_thr: float = 0.35,
        iou_thr: float = 0.45,
        ratio_up: float = 1.6,
        ratio_lying: float = 0.80,
        fall_window: float = 1.2,
        fall_speed_thr: float = 1.1,
        fall_min_drop: float = 0.55,
        fall_min_dy_ratio: float = 0.06,
        match_dist_ratio: float = 0.20,
        min_iou_match: float = 0.15,
        fall_hold_sec: float = 3.0,
        fall_log_cooldown_sec: float = 10.0,
        ema_alpha: float = 0.35,
        lying_confirm_frames: int = 4,
        max_box_area_ratio: float = 0.45,
        min_box_area_ratio: float = 0.015,
        max_area_jump: float = 1.7,
    ):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        input_shape = input_meta.shape
        self.img_h = input_shape[2] if isinstance(input_shape[2], int) else 416
        self.img_w = input_shape[3] if isinstance(input_shape[3], int) else 416

        self.conf_thr = conf_thr
        self.iou_thr = iou_thr
        self.ratio_up = ratio_up
        self.ratio_lying = ratio_lying
        self.fall_window = fall_window
        self.fall_speed_thr = fall_speed_thr
        self.fall_min_drop = fall_min_drop
        self.fall_min_dy_ratio = fall_min_dy_ratio
        self.match_dist_ratio = match_dist_ratio
        self.min_iou_match = min_iou_match
        self.fall_hold_sec = fall_hold_sec
        self.fall_log_cooldown_sec = fall_log_cooldown_sec
        self.ema_alpha = ema_alpha
        self.lying_confirm_frames = lying_confirm_frames
        self.max_box_area_ratio = max_box_area_ratio
        self.min_box_area_ratio = min_box_area_ratio
        self.max_area_jump = max_area_jump

        self.reset()

    def reset(self):
        self.histories = {}
        self.smooth_state = {}
        self.lying_streak = {}
        self.last_centers = {}
        self.last_boxes = {}
        self.fall_until = {}
        self.last_fall_logged = {}
        self.last_seen = {}
        self.next_id = 1
        self.fall_count = 0

    def detect_onnx(self, frame: np.ndarray):
        fh, fw = frame.shape[:2]
        frame_area = float(fh * fw)
        padded, scale, dw, dh = letterbox(frame, self.img_w, self.img_h)

        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs)

        boxes_xywh, scores = [], []

        if preds.ndim == 2 and preds.shape[1] == 6:
            for row in preds:
                x1, y1, x2, y2, conf, _ = row
                if conf < self.conf_thr:
                    continue
                x1 = (x1 - dw) / scale
                y1 = (y1 - dh) / scale
                x2 = (x2 - dw) / scale
                y2 = (y2 - dh) / scale
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(conf))
        else:
            if preds.shape[0] < preds.shape[1]:
                preds = preds.T
            class_scores = preds[:, 4:]
            confs = np.max(class_scores, axis=1)
            mask = confs >= self.conf_thr
            preds = preds[mask]
            confs = confs[mask]

            for row, conf in zip(preds, confs):
                cx, cy, w, h = row[:4]
                x1 = (cx - w / 2.0 - dw) / scale
                y1 = (cy - h / 2.0 - dh) / scale
                bw = w / scale
                bh = h / scale
                boxes_xywh.append([x1, y1, bw, bh])
                scores.append(float(conf))

        detections = []
        if boxes_xywh:
            indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_thr, self.iou_thr)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    bx, by, bw, bh = boxes_xywh[idx]
                    conf = scores[idx]
                    x1 = max(0, min(fw - 1, int(bx)))
                    y1 = max(0, min(fh - 1, int(by)))
                    x2 = max(0, min(fw - 1, int(bx + bw)))
                    y2 = max(0, min(fh - 1, int(by + bh)))
                    if x2 > x1 and y2 > y1:
                        area = (x2 - x1) * (y2 - y1)
                        if area / frame_area < self.min_box_area_ratio:
                            continue
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        detections.append(((x1, y1, x2, y2), (cx, cy), conf))
        return detections

    def process_frame(self, frame: np.ndarray, timestamp_sec: float):
        annotated = frame.copy()
        frame_h, frame_w = annotated.shape[:2]
        frame_area = float(frame_h * frame_w)
        fall_min_dy = frame_h * self.fall_min_dy_ratio
        match_dist = frame_w * self.match_dist_ratio

        detections = self.detect_onnx(annotated)

        # Pencocokan ID global (prioritaskan IoU tinggi & jarak dekat)
        candidates = []
        for d_idx, (d_box, (dcx, dcy), _) in enumerate(detections):
            for tid, p_box in self.last_boxes.items():
                pcx, pcy = self.last_centers[tid]
                dist = np.hypot(dcx - pcx, dcy - pcy)
                iou = compute_iou(d_box, p_box)
                if iou >= self.min_iou_match or dist < match_dist:
                    score = (1.0 - iou) * 100.0 + dist * 0.5
                    candidates.append((score, d_idx, tid))

        candidates.sort(key=lambda x: x[0])
        assigned_det, used_tids = {}, set()
        for _, d_idx, tid in candidates:
            if d_idx not in assigned_det and tid not in used_tids:
                assigned_det[d_idx] = tid
                used_tids.add(tid)

        active_states = []
        new_events = []

        for d_idx, ((x1, y1, x2, y2), (cx, cy), conf) in enumerate(detections):
            track_id = assigned_det.get(d_idx)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.histories[track_id] = deque()
                self.lying_streak[track_id] = 0
                self.fall_until[track_id] = -1.0
                self.last_fall_logged[track_id] = -999.0

            self.last_boxes[track_id] = (x1, y1, x2, y2)
            self.last_centers[track_id] = (cx, cy)
            self.last_seen[track_id] = timestamp_sec

            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            area = float(w * h)
            raw_ratio = h / w

            if track_id not in self.smooth_state:
                s_ratio, s_cy = raw_ratio, cy
            else:
                prev_r, prev_cy = self.smooth_state[track_id]
                s_ratio = self.ema_alpha * raw_ratio + (1.0 - self.ema_alpha) * prev_r
                s_cy = self.ema_alpha * cy + (1.0 - self.ema_alpha) * prev_cy
            self.smooth_state[track_id] = (s_ratio, s_cy)

            if s_ratio > self.ratio_up:
                base_state = "UP"
            elif s_ratio >= self.ratio_lying:
                base_state = "BENDING"
            else:
                base_state = "LYING"

            self.lying_streak[track_id] = (
                self.lying_streak[track_id] + 1 if base_state == "LYING" else 0
            )

            hist = self.histories[track_id]
            hist.append((timestamp_sec, base_state, s_ratio, s_cy, area))
            while hist and (timestamp_sec - hist[0][0]) > self.fall_window:
                hist.popleft()

            d_ratio_dt, ratio_drop, dy, area_jump = 0.0, 0.0, 0.0, 1.0
            was_up = any(item[1] == "UP" for item in hist)

            if len(hist) >= 2:
                t_old, _, r_old, cy_old, area_old = hist[0]
                dt = max(0.05, timestamp_sec - t_old)
                ratio_drop = r_old - s_ratio
                d_ratio_dt = (s_ratio - r_old) / dt
                dy = s_cy - cy_old
                area_jump = area / max(1.0, area_old)

            too_close = (area / frame_area) > self.max_box_area_ratio
            likely_merged = area_jump > self.max_area_jump

            fall_detected_now = (
                base_state == "LYING"
                and self.lying_streak[track_id] >= self.lying_confirm_frames
                and was_up
                and ratio_drop >= self.fall_min_drop
                and d_ratio_dt <= -self.fall_speed_thr
                and dy >= fall_min_dy
                and not too_close
                and not likely_merged
            )

            if fall_detected_now:
                is_new_event = (
                    timestamp_sec >= self.fall_until[track_id]
                    and (timestamp_sec - self.last_fall_logged[track_id]) >= self.fall_log_cooldown_sec
                )
                self.fall_until[track_id] = timestamp_sec + self.fall_hold_sec
                if is_new_event:
                    self.fall_count += 1
                    self.last_fall_logged[track_id] = timestamp_sec
                    new_events.append({
                        "event_id": self.fall_count,
                        "timestamp": format_video_timestamp(timestamp_sec),
                        "seconds": round(timestamp_sec, 2),
                        "track_id": track_id,
                        "confidence": round(conf, 2),
                    })

            if timestamp_sec < self.fall_until[track_id]:
                state, color = "FALL", (0, 0, 255)
            elif base_state == "LYING":
                state, color = "LYING", (0, 140, 255)
            elif base_state == "BENDING":
                state, color = "BENDING", (0, 255, 255)
            else:
                state, color = "UP", (0, 255, 0)

            active_states.append(state)

            # Bounding box + label berlatar gelap agar selalu terbaca
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"ID {track_id}: {state} ({conf:.2f})"
            info = f"H/W:{s_ratio:.2f} v:{d_ratio_dt:.2f}/s"
            top_y = max(44, y1)
            cv2.rectangle(annotated, (x1, top_y - 42), (x1 + 210, top_y), (0, 0, 0), -1)
            cv2.putText(annotated, label, (x1 + 4, top_y - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(annotated, info, (x1 + 4, top_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Bersihkan riwayat orang yang hilang > 2.5 detik
        for tid in list(self.last_seen.keys()):
            if timestamp_sec - self.last_seen[tid] > 2.5:
                for store in (
                    self.histories, self.smooth_state, self.lying_streak,
                    self.last_centers, self.last_boxes, self.fall_until,
                    self.last_fall_logged, self.last_seen,
                ):
                    store.pop(tid, None)

        # Overlay counter di pojok kiri atas
        cv2.rectangle(annotated, (5, 5), (200, 48), (0, 0, 0), -1)
        cv2.putText(annotated, f"Falls: {self.fall_count}", (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 140, 255), 2)

        if "FALL" in active_states:
            cv2.rectangle(annotated, (5, 54), (305, 94), (0, 0, 180), -1)
            cv2.putText(annotated, "FALL TERDETEKSI!", (12, 83),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        for ev in new_events:
            ev["snapshot"] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        return annotated, new_events