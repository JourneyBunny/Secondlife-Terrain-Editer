# sl_raw_terrain_editor.py
# Requirements: pip install opencv-python numpy
# Also tkinter for folder dialog; OpenCV hasn't got one
import os
import cv2 as cv
import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False

# RAW I/O

def read_sl_raw(path, width=256, height=256, channels=13):
    """
    Reads an SL terrain RAW: 256x256, 13 channels, 8-bit, interleaved, no header.
    Returns data as uint8 array (H,W,C).
    """
    data = np.fromfile(path, dtype=np.uint8)
    expected = width * height * channels
    if data.size != expected:
        raise ValueError(
            f"File size {data.size} != expected {expected} bytes "
            f"({width}x{height}x{channels}, 8-bit, interleaved)."
        )
    return data.reshape((height, width, channels))

def write_sl_raw(path, arr):
    """Writes (H,W,C) uint8 as interleaved no-header RAW."""
    if arr.dtype != np.uint8:
        raise ValueError("RAW must be uint8.")
    arr.tofile(path)

# Bilinear smoothing

def triangle_kernel_1d(radius):
    """1D triangular (tent) kernel with integer radius (>=1)."""
    r = int(max(1, radius))
    left = np.arange(1, r + 1)
    right = np.arange(r, 0, -1)
    k = np.concatenate([left, [r + 1], right]).astype(np.float32)
    k /= k.sum()
    return k

def smooth_triangle(img, radius):
    """Separable triangle filter using sepFilter2D."""
    if radius <= 0:
        return img.copy()
    k = triangle_kernel_1d(radius)
    return cv.sepFilter2D(img, ddepth=-1, kernelX=k, kernelY=k, borderType=cv.BORDER_REPLICATE)

# File utilities

def list_raw_files(dirpath):
    try:
        items = [f for f in os.listdir(dirpath) if f.lower().endswith(".raw")]
    except FileNotFoundError:
        return []
    return sorted(items)

def choose_folder_dialog(start_dir):
    if not TK_AVAILABLE:
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    new_dir = filedialog.askdirectory(initialdir=start_dir or os.getcwd())
    root.destroy()
    return new_dir or None

def make_copy_path(src_path):
    base, ext = os.path.splitext(src_path)
    if ext == "":
        ext = ".raw"
    candidate = f"{base}_copy{ext}"
    n = 2
    while os.path.exists(candidate):
        candidate = f"{base}_copy{n}{ext}"
        n += 1
    return candidate

# Editor

class Editor:
    def __init__(self):
        self.raw = None             # uint8 (H, W, 13)
        self.path = None
        self.h, self.w = 256, 256

        # selection & painting
        self.sel_start = None
        self.sel_end = None
        self.drawing = False
        self.delta = 2              # meters per raise/lower / brush step
        self.brush_size = 5         # radius in pixels
        self.brushing = False
        self.smooth_radius = 3

        # display
        self.show_water = True
        self.window = "SL RAW Terrain Editor"
        self.view_w = 512           # image preview area width
        self.view_h = 512           # image preview area height
        self.hud_h  = 150           # top HUD bar height (text/instructions live here)
        self.last_dir = os.getcwd()

        # in-window file picker
        self.picker_visible = False
        self.picker_scroll = 0   # reserved for future scrolling
        self.picker_items = []
        self.picker_rects = []   # list of (name, (x0,y0,x1,y1))
        self.btn_rects = {}      # clickable buttons: name -> rect

    # Channels: 0=R (height), 1=G (mult), 2=B (water)
    @property
    def R(self):
        return self.raw[..., 0]

    @property
    def G(self):
        return self.raw[..., 1]

    @property
    def B(self):
        return self.raw[..., 2]

    def effective_height(self):
        r = self.R.astype(np.float32)
        g = np.maximum(self.G.astype(np.float32), 1.0)
        return (r * g) / 128.0  # meters

    # Map preview/window coords to image coords 
    def _to_img_coords(self, x, y):
        # If click is in HUD area, return a clipped image coord (ignored by callers)
        if y < self.hud_h:
            return 0, 0
        y_adj = y - self.hud_h
        sx = self.view_w / float(self.w)
        sy = self.view_h / float(self.h)
        xi = int(round(x / sx))
        yi = int(round(y_adj / sy))
        xi = max(0, min(self.w - 1, xi))
        yi = max(0, min(self.h - 1, yi))
        return xi, yi

    # ============ UI drawing ===========

    def _draw_hud(self, canvas):
        # Dark strip
        cv.rectangle(canvas, (0, 0), (self.view_w, self.hud_h), (32, 32, 32), thickness=-1)

        # Buttons/labels on HUD
        pad = 8
        y = 22
        lines = [
            "[O]pen [S]ave | delta (+/-): "
            f"{self.delta} m  smooth amt (</>): {self.smooth_radius}",
            "Selection: [R]aise   [F]all   [K] smooth    ",
            "Brush: hold [B] + drag, size ([/]): " + str(self.brush_size) + " px",
            f"[W]ater overlay: {'on' if self.show_water else 'off'}    ",
            "Double-click: clear selection    ESC: quit"
        ]
        for i, t in enumerate(lines):
            # shadow
            cv.putText(canvas, t, (pad, y + i*28), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 3)
            # text
            cv.putText(canvas, t, (pad, y + i*28), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # When picker is visible, draw a centered panel with options
        if self.picker_visible:
            self._draw_picker_panel(canvas)

    def _draw_picker_panel(self, canvas):
        self.picker_items = list_raw_files(self.last_dir)
        self.picker_rects.clear()
        self.btn_rects.clear()

        H, W = canvas.shape[:2]
        panel_w = int(W * 0.86)
        panel_h = min(int(H * 0.78), 420)
        x0 = (W - panel_w) // 2
        y0 = (H - panel_h) // 2
        x1 = x0 + panel_w
        y1 = y0 + panel_h

        # panel background
        cv.rectangle(canvas, (x0, y0), (x1, y1), (245, 245, 245), thickness=-1)
        cv.rectangle(canvas, (x0, y0), (x1, y1), (50, 50, 50), thickness=2)

        # title
        title = "Open .raw"
        cv.putText(canvas, title, (x0 + 16, y0 + 32), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

        # current directory
        dir_text = f"Folder: {self.last_dir}"
        cv.putText(canvas, dir_text, (x0 + 16, y0 + 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, (30,30,30), 1)

        # buttons: Change Folder…, Cancel
        btn_h = 30
        btn_w = 160
        btn_gap = 10
        btn_y = y1 - btn_h - 14
        btn_x1 = x1 - btn_w - 16
        btn_x0 = btn_x1 - btn_w - btn_gap

        self._draw_button(canvas, "Change Folder…", (btn_x0, btn_y, btn_x0 + btn_w, btn_y + btn_h))
        self._draw_button(canvas, "Cancel", (btn_x1, btn_y, btn_x1 + btn_w, btn_y + btn_h))

        # list area
        list_x = x0 + 16
        list_y = y0 + 90
        line_h = 26
        max_rows = (btn_y - list_y - 8) // line_h
        items_to_show = self.picker_items[:max_rows]

        if not items_to_show:
            cv.putText(canvas, "(No .raw files found in this folder.)",
                       (list_x, list_y + 4 + line_h),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (60,60,60), 1)
        else:
            for i, name in enumerate(items_to_show):
                ty = list_y + 4 + i * line_h
                # clickable line rect
                rect = (list_x - 4, ty - 18, x1 - 18, ty + 8)
                # line background
                cv.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), (255,255,255), thickness=-1)
                cv.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), (220,220,220), thickness=1)
                # text
                cv.putText(canvas, f"{i+1}. {name}", (list_x, ty),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (20,20,20), 1)
                self.picker_rects.append((name, rect))

    def _draw_button(self, canvas, label, rect):
        (x0, y0, x1, y1) = rect
        cv.rectangle(canvas, (x0, y0), (x1, y1), (230, 230, 230), thickness=-1)
        cv.rectangle(canvas, (x0, y0), (x1, y1), (120, 120, 120), thickness=1)
        txt_size, _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        tx = x0 + (x1 - x0 - txt_size[0]) // 2
        ty = y0 + (y1 - y0 + txt_size[1]) // 2
        cv.putText(canvas, label, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, (30,30,30), 1)
        self.btn_rects[label] = rect

    # Rendering 

    def show(self):
        # Build a blank window: HUD on top, image area below
        canvas = np.zeros((self.hud_h + self.view_h, self.view_w, 3), np.uint8)

        if self.raw is not None:
            eff = self.effective_height()
            v = np.clip(eff, 0, 255).astype(np.uint8)
            vis = cv.cvtColor(v, cv.COLOR_GRAY2BGR)

            # Water overlay (Option A)
            if self.show_water:
                water_level = int(np.median(self.B))
                band = 1.0
                mask = np.abs(eff - water_level) <= band
                vis[mask, 0] = 255  # blue channel

            # Draw selection rectangle on image (pre-resize)
            if self.sel_start and self.sel_end:
                x0, y0 = self.sel_start
                x1, y1 = self.sel_end
                cv.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 1)

            # Resize image into the lower part of the canvas
            vis_resized = cv.resize(vis, (self.view_w, self.view_h), interpolation=cv.INTER_NEAREST)
            canvas[self.hud_h:self.hud_h + self.view_h, 0:self.view_w] = vis_resized

        # Draw HUD and (if visible) the picker overlay
        self._draw_hud(canvas)

        cv.imshow(self.window, canvas)

    # Selection / Edits

    def _roi(self):
        if not (self.sel_start and self.sel_end):
            return None
        x0, y0 = self.sel_start
        x1, y1 = self.sel_end
        x0, x1 = sorted((np.clip(x0, 0, self.w - 1), np.clip(x1, 0, self.w - 1)))
        y0, y1 = sorted((np.clip(y0, 0, self.h - 1), np.clip(y1, 0, self.h - 1)))
        if x1 == x0 or y1 == y0:
            return None
        return (x0, y0, x1, y1)

    def apply_delta_to_roi(self, delta):
        roi = self._roi()
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        patch = self.R[y0:y1, x0:x1].astype(np.int16) + int(delta)
        self.R[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)

    def smooth_roi(self, radius):
        roi = self._roi()
        if roi is None or radius <= 0:
            return
        x0, y0, x1, y1 = roi
        sub = self.R[y0:y1, x0:x1]
        self.R[y0:y1, x0:x1] = smooth_triangle(sub, radius)

    def paint(self, x, y, delta):
        rr = int(max(1, self.brush_size))
        yy, xx = np.ogrid[:self.h, :self.w]
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= rr * rr
        r = self.R.astype(np.int16)
        r[mask] = np.clip(r[mask] + int(delta), 0, 255)
        self.raw[..., 0] = r.astype(np.uint8)

    # Mouse

    def _point_in_rect(self, x, y, rect):
        x0, y0, x1, y1 = rect
        return (x0 <= x <= x1) and (y0 <= y <= y1)

    def _handle_picker_click(self, x, y):
        # Check buttons first
        for label, rect in self.btn_rects.items():
            if self._point_in_rect(x, y, rect):
                if label == "Cancel":
                    self.picker_visible = False
                    return
                if label == "Change Folder…":
                    new_dir = choose_folder_dialog(self.last_dir)
                    if new_dir:
                        self.last_dir = new_dir
                    return

        # Check each file row
        for name, rect in self.picker_rects:
            if self._point_in_rect(x, y, rect):
                full = os.path.join(self.last_dir, name)
                try:
                    self.raw = read_sl_raw(full)
                    self.path = full
                    self.h, self.w = self.raw.shape[:2]
                    print("Opened:", full)
                    self.picker_visible = False
                except Exception as e:
                    print("Open error:", e)
                return

    def on_mouse(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDBLCLK:
            if self.picker_visible:
                # ignore double-click in picker
                return
            self.sel_start = None
            self.sel_end = None
            return

        if self.picker_visible:
            if event == cv.EVENT_LBUTTONDOWN:
                self._handle_picker_click(x, y)
            return

        if self.raw is None:
            return

        xi, yi = self._to_img_coords(x, y)

        # Ignore interactions that happen within the HUD area for normal editing
        if y < self.hud_h:
            return

        # Brush while holding 'B'
        if self.brushing and event in (cv.EVENT_MOUSEMOVE, cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN):
            if flags & cv.EVENT_FLAG_LBUTTON:
                self.paint(xi, yi, self.delta)
            elif flags & cv.EVENT_FLAG_RBUTTON:
                self.paint(xi, yi, -self.delta)

        # Rectangle selection with LMB (when not brushing)
        if not self.brushing:
            if event == cv.EVENT_LBUTTONDOWN:
                self.drawing = True
                self.sel_start = (xi, yi)
                self.sel_end = (xi, yi)
            elif event == cv.EVENT_MOUSEMOVE and self.drawing:
                self.sel_end = (xi, yi)
            elif event == cv.EVENT_LBUTTONUP and self.drawing:
                self.drawing = False
                self.sel_end = (xi, yi)

    # Keyboard loop 

    def run(self):
        cv.namedWindow(self.window, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.window, self.on_mouse)

        while True:
            self.show()
            k = cv.waitKey(20) & 0xFF

            if k == 27:  # ESC
                if self.picker_visible:
                    self.picker_visible = False
                else:
                    break

            elif k in (ord('o'), ord('O')):
                self.picker_visible = not self.picker_visible
                # refresh file list when opening picker
                if self.picker_visible:
                    self.picker_items = list_raw_files(self.last_dir)

            elif k in (ord('s'), ord('S')):
                if self.raw is not None and self.path:
                    out = make_copy_path(self.path)
                    try:
                        write_sl_raw(out, self.raw)
                        print("Saved:", out)
                    except Exception as e:
                        print("Save error:", e)

            elif k in (ord('w'), ord('W')):
                self.show_water = not self.show_water

            elif k == ord('r'):
                self.apply_delta_to_roi(self.delta)
            elif k == ord('f'):
                self.apply_delta_to_roi(-self.delta)
            elif k == ord('k'):
                self.smooth_roi(self.smooth_radius)

            elif k == ord('b'):
                self.brushing = True

            elif k in (ord('='), ord('+')):
                self.delta = min(50, self.delta + 1)
            elif k in (ord('-'), ord('_')):
                self.delta = max(1, self.delta - 1)

            elif k == ord(']'):
                self.brush_size = min(64, self.brush_size + 1)
            elif k == ord('['):
                self.brush_size = max(1, self.brush_size - 1)

            elif k == ord('.'):
                self.smooth_radius = min(32, self.smooth_radius + 1)
            elif k == ord(','):
                self.smooth_radius = max(1, self.smooth_radius - 1)

            # release brush mode when key up
            if k != ord('b'):
                self.brushing = False

        cv.destroyAllWindows()

if __name__ == "__main__":
    Editor().run()
