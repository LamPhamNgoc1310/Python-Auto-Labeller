import cv2
import os
import time
import shutil
import zipfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext, simpledialog
from pathlib import Path
from PIL import Image, ImageTk
from ultralytics import YOLO
from datetime import datetime
import threading
from multiprocessing import Process, freeze_support
import json
import subprocess
import sys

# Import custom modules
import AutoLabelEngine
import TrainModel

# Fix for potential path issues
import pathlib
pathlib.PosixPath = pathlib.WindowsPath

# Dynamic runtime root anchor (handles both dev and PyInstaller compiled environments)
if getattr(sys, 'frozen', False):
    APP_ROOT = Path(sys.executable).resolve().parent
else:
    APP_ROOT = Path(__file__).resolve().parent

DEFAULT_TRAIN_PARAMS = {
    "epochs": 100,
    "batch": 8,
    "patience": 30,
    "workers": 0,
    "cos_lr": "true",
    "lr0": 0.01,
    "lrf": 0.01,
    "imgsz": 640,
    "rect": "false",
    "device": "-1",
    "box": 10.0,
    "dfl": 2.5,
    "close_mosaic": 20,
    "freeze": 0,
    "mosaic": 1.0,
    "mixup": 0.0,
    "fliplr": 0.5,
    "scale": 0.5,
    "translate": 0.1,
    "degrees": 12,
    "perspective": 0.001,
    "shear": 2.0,
}

COMMON_HYPERPARAM_SUGGESTIONS = [
    "hsv_h", "hsv_s", "hsv_v", "erasing", "copy_paste", "cutmix",
    "cls", "kobj", "optimizer", "weight_decay", "momentum",
    "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
    "cache", "amp", "single_cls", "dropout", "iou", "max_det",
    "flipud", "bgr", "multi_scale", "seed"
]


class LabelMakerPro:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Active Learning Suite - Multi-Engine Edition")
        self.root.geometry("1500x950")

        # --- Variables ---
        self.model_path = tk.StringVar(value="yolov8s.pt")
        self.autolabel_model_path = tk.StringVar(value="")
        self.export_dir = tk.StringVar(value=str(APP_ROOT / "export"))
        self.model_dir = tk.StringVar(value=str(APP_ROOT / "model"))
        self.video_files = []

        # Ensure base directories exist on launch
        os.makedirs(self.export_dir.get(), exist_ok=True)
        os.makedirs(self.model_dir.get(), exist_ok=True)

        self.db_path = APP_ROOT / "tasks_db.json"
        self.tasks = self.load_tasks_db()
        self.oversample_factor = tk.StringVar(value="1")

        self.training_session_path = None
        self.image_list = []
        self.current_img_idx = 0

        self.class_names = {0: "object"}
        self.current_class_id = tk.IntVar(value=0)
        self.class_colors = [
            "#2ecc71", "#e74c3c", "#3498db", "#f1c40f",
            "#9b59b6", "#e67e22", "#1abc9c", "#e84393", "#34495e"
        ]

        self.undo_stack = []
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-Z>", lambda e: self.undo())
        self.root.bind("<Control-0>", lambda e: self.reset_zoom())
        self.is_dirty = False

        # --- Editor, Zoom & Crosshair State ---
        self.boxes = []
        self.selected_box_idx = -1
        self.drawing_box = None
        self.resizing = False
        self.train_proc = None

        self.orig_pil_img = None
        self.base_w = 800
        self.base_h = 600
        self.zoom_level = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.is_panning = False
        self.pan_start_x = 0.0
        self.pan_start_y = 0.0
        self.mouse_in_canvas = False
        self.last_mouse_pos = (0, 0)

        # --- Hyperparameters ---
        self.train_params = DEFAULT_TRAIN_PARAMS.copy()
        self.hyper_rows = []  # List of dicts: {"key_var", "val_var", "row_frame"}
        self.train_split_ratio = tk.DoubleVar(value=0.85)
        self.extraction_interval = tk.StringVar(value="5")
        self.num_split_parts = tk.StringVar(value="1")

        self.create_widgets()
        self.refresh_task_list()

    def load_tasks_db(self):
        if self.db_path.exists():
            with open(self.db_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_task_to_db(self, name, path, task_type="import", classes=None):
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        if classes is None:
            classes = {0: "object"}

        new_task = {
            "name": name,
            "path": str(path),
            "date": now,
            "type": task_type,
            "edited": now,
            "classes": {str(k): v for k, v in classes.items()}
        }

        self.tasks.append(new_task)
        self.save_json()

    def write_data_yaml(self, task_dir, classes_dict):
        yaml_path = Path(task_dir) / "data.yaml"
        with open(yaml_path, "w", encoding='utf-8') as f:
            f.write("train: images\n")
            f.write("val: images\n\n")
            f.write("names:\n")
            for c_id in sorted([int(k) for k in classes_dict.keys()]):
                f.write(f"  {c_id}: {classes_dict[c_id]}\n")

    # ==========================================
    # UI ARCHITECTURE
    # ==========================================
    def create_widgets(self):
        header = tk.Frame(self.root, bg="#2c3e50", pady=10)
        header.pack(fill="x")
        tk.Label(header, text="YOLO ACTIVE LEARNING SUITE", fg="white",
                 bg="#2c3e50", font=("Arial", 12, "bold")).pack()

        paned = tk.PanedWindow(self.root, orient="horizontal",
                               sashwidth=12, sashpad=2,
                               bg="#7f8c8d", showhandle=True)
        paned.pack(fill="both", expand=True)

        # ------------------------------------------
        # LEFT PANEL: DATA, TASKS, IMPORT/EXPORT & NAV
        # ------------------------------------------
        left_panel = tk.Frame(paned, padx=5, pady=5)
        paned.add(left_panel, width=390)

        task_frame = tk.LabelFrame(left_panel, text="Task Database (Ctrl+Click to select multiple)", padx=5, pady=5)
        task_frame.pack(fill="both", expand=True, pady=(0, 5))

        cols = ("idx", "name", "weight", "created", "edited")
        self.task_tree = ttk.Treeview(task_frame, columns=cols, show="headings", selectmode="extended")

        self.task_tree.heading("idx", text="#")
        self.task_tree.heading("name", text="Name")
        self.task_tree.heading("weight", text="W(x)")
        self.task_tree.heading("created", text="Added")
        self.task_tree.heading("edited", text="Edited")

        self.task_tree.column("idx", width=30, anchor="center")
        self.task_tree.column("name", width=120)
        self.task_tree.column("weight", width=45, anchor="center")
        self.task_tree.column("created", width=80)
        self.task_tree.column("edited", width=80)

        self.task_tree.pack(fill="both", expand=True)
        self.task_tree.bind("<<TreeviewSelect>>", self.on_task_select)

        sel_frame = tk.Frame(task_frame)
        sel_frame.pack(fill="x", pady=2)
        tk.Button(sel_frame, text="☑ Select All", command=self.select_all_tasks).pack(side="left", expand=True, fill="x", padx=(0, 2))
        tk.Button(sel_frame, text="☒ Clear", command=self.clear_task_selection).pack(side="left", expand=True, fill="x", padx=(2, 0))

        data_frame = tk.LabelFrame(left_panel, text="YOLO Import & Export", padx=5, pady=5)
        data_frame.pack(fill="x", pady=5)
        tk.Button(data_frame, text="📦 Bulk Import Standard YOLO (.zip)", command=self.import_zip, bg="#9b59b6", fg="white").pack(fill="x", pady=2)
        tk.Button(data_frame, text="📤 Bulk Export Selected Tasks (.zip)", bg="#2980b9", fg="white", command=self.export_task).pack(fill="x", pady=2)

        # Task Organization Actions
        action_frame = tk.LabelFrame(left_panel, text="Task Actions & Dataset Organizer", padx=5, pady=5)
        action_frame.pack(fill="x", pady=5)

        btn_r1 = tk.Frame(action_frame)
        btn_r1.pack(fill="x", pady=2)
        tk.Button(btn_r1, text="➕ New Empty Task", bg="#27ae60", fg="white", font=("Arial", 8, "bold"),
                  command=self.create_empty_task).pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(btn_r1, text="⚖ Weight", bg="#16a085", fg="white",
                  command=self.set_task_weight).pack(side="left", fill="x", expand=True, padx=(2, 0))

        btn_r2 = tk.Frame(action_frame)
        btn_r2.pack(fill="x", pady=2)
        tk.Button(btn_r2, text="🔗 Merge Selected", bg="#8e44ad", fg="white", font=("Arial", 8, "bold"),
                  command=self.merge_tasks).pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(btn_r2, text="✂ Split Selected", bg="#d35400", fg="white", font=("Arial", 8, "bold"),
                  command=self.split_task).pack(side="left", fill="x", expand=True, padx=(2, 0))

        btn_r3 = tk.Frame(action_frame)
        btn_r3.pack(fill="x", pady=2)
        tk.Button(btn_r3, text="✏ Rename", command=self.rename_task).pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(btn_r3, text="🗑 Delete Task", bg="#c0392b", fg="white", command=self.delete_task).pack(side="left", fill="x", expand=True, padx=(2, 0))

        # Navigation & Image Manipulation
        nav_frame = tk.LabelFrame(left_panel, text="Editor Navigation", padx=5, pady=5, bg="#34495e", fg="white")
        nav_frame.pack(fill="x", pady=5)

        nav_top = tk.Frame(nav_frame, bg="#34495e")
        nav_top.pack(fill="x", pady=2)
        tk.Button(nav_top, text="◀ PREV", command=self.prev_img, width=8).pack(side="left", padx=5)
        self.idx_lbl = tk.Label(nav_top, text="0/0", fg="white", bg="#34495e", font=("Arial", 10, "bold"))
        self.idx_lbl.pack(side="left", expand=True)
        tk.Button(nav_top, text="NEXT ▶", command=self.next_img, width=8).pack(side="right", padx=5)

        img_mod_frame = tk.Frame(nav_frame, bg="#34495e")
        img_mod_frame.pack(fill="x", pady=3)
        tk.Button(img_mod_frame, text="➕ Add", bg="#27ae60", fg="white", font=("Arial", 8, "bold"),
                  command=self.add_images_to_task).pack(side="left", fill="x", expand=True, padx=(1, 1))
        tk.Button(img_mod_frame, text="➡ Move 1", bg="#2980b9", fg="white", font=("Arial", 8, "bold"),
                  command=self.move_current_image).pack(side="left", fill="x", expand=True, padx=(1, 1))
        tk.Button(img_mod_frame, text="🚚 Transfer Range", bg="#8e44ad", fg="white", font=("Arial", 8, "bold"),
                  command=self.transfer_range_dialog).pack(side="left", fill="x", expand=True, padx=(1, 1))
        tk.Button(img_mod_frame, text="🗑 Delete", bg="#c0392b", fg="white", font=("Arial", 8, "bold"),
                  command=self.delete_current_image).pack(side="left", fill="x", expand=True, padx=(1, 1))

        tk.Button(nav_frame, text="⚡ SPOT-LABEL CURRENT IMAGE", bg="#3498db", fg="white", command=self.autolabel_current_view).pack(fill="x", padx=5, pady=5)
        tk.Label(nav_frame, text="Auto-Save Enabled | Wheel: Zoom | Mid-Drag: Pan", fg="#2ecc71", bg="#34495e", font=("Arial", 8, "italic")).pack(pady=2)

        # ------------------------------------------
        # MIDDLE PANEL: PIPELINES & HYPERPARAMS
        # ------------------------------------------
        mid_frame = tk.Frame(paned, padx=10, pady=10)
        paned.add(mid_frame, width=420)

        self.ctrl_tabs = ttk.Notebook(mid_frame)
        self.ctrl_tabs.pack(fill="both", expand=True)

        self.pipe_tab = tk.Frame(self.ctrl_tabs, padx=5, pady=5)
        self.hyper_tab = tk.Frame(self.ctrl_tabs, padx=5, pady=5)
        self.ctrl_tabs.add(self.pipe_tab, text="Pipelines")
        self.ctrl_tabs.add(self.hyper_tab, text="Hyperparams")

        self.build_pipeline_ui()
        self.build_scrollable_hyper_tab()

        # ------------------------------------------
        # RIGHT PANEL: CANVAS EDITOR
        # ------------------------------------------
        right_frame = tk.Frame(paned, bg="#34495e")
        paned.add(right_frame)

        cls_f = tk.Frame(right_frame, bg="#34495e", pady=5)
        cls_f.pack(fill="x")
        tk.Label(cls_f, text="Active Class:", fg="white", bg="#34495e").pack(side="left", padx=(10, 4))

        self.cls_dropdown = ttk.Combobox(cls_f, state="readonly", width=15)
        self.cls_dropdown.pack(side="left", padx=4)
        self.cls_dropdown.bind("<<ComboboxSelected>>", self.update_active_class)

        tk.Button(cls_f, text="+ Add", bg="#2ecc71", fg="white", font=("Arial", 8, "bold"),
                  command=self.add_class).pack(side="left", padx=3)
        tk.Button(cls_f, text="- Del", bg="#e74c3c", fg="white", font=("Arial", 8, "bold"),
                  command=self.delete_class).pack(side="left", padx=3)
        tk.Button(cls_f, text="📥 From Model", bg="#3498db", fg="white", font=("Arial", 8, "bold"),
                  command=self.import_classes_from_model).pack(side="left", padx=3)

        # Zoom controls on right side of toolbar
        zoom_f = tk.Frame(cls_f, bg="#34495e")
        zoom_f.pack(side="right", padx=10)
        tk.Button(zoom_f, text="🔍-", bg="#2c3e50", fg="white", font=("Arial", 8, "bold"),
                  command=lambda: self.zoom_at_center(1 / 1.2)).pack(side="left", padx=2)
        self.zoom_lbl = tk.Button(zoom_f, text="100%", bg="#2c3e50", fg="#00e5ff", font=("Arial", 8, "bold"),
                                  width=6, command=self.reset_zoom)
        self.zoom_lbl.pack(side="left", padx=2)
        tk.Button(zoom_f, text="🔍+", bg="#2c3e50", fg="white", font=("Arial", 8, "bold"),
                  command=lambda: self.zoom_at_center(1.2)).pack(side="left", padx=2)

        self.refresh_class_dropdown()

        self.editor_canvas = tk.Canvas(right_frame, bg="#1e1e1e", cursor="cross", highlightthickness=0)
        self.editor_canvas.pack(fill="both", expand=True, padx=10, pady=10)

        # Bounding box & pan interactions
        self.editor_canvas.bind("<ButtonPress-1>", self.on_button_press)
        self.editor_canvas.bind("<B1-Motion>", self.on_move_press)
        self.editor_canvas.bind("<ButtonRelease-1>", self.on_button_release)
        self.editor_canvas.bind("<Button-3>", self.on_right_click)

        # Pan with Middle Mouse Button
        self.editor_canvas.bind("<ButtonPress-2>", self.on_pan_start)
        self.editor_canvas.bind("<B2-Motion>", self.on_pan_drag)
        self.editor_canvas.bind("<ButtonRelease-2>", self.on_pan_end)
        self.editor_canvas.bind("<Double-Button-2>", lambda e: self.reset_zoom())

        # Zoom to pointer (Windows/macOS MouseWheel + Linux Button-4/5)
        self.editor_canvas.bind("<MouseWheel>", self.on_canvas_wheel)
        self.editor_canvas.bind("<Button-4>", lambda e: self.zoom_at_point(e.x, e.y, 1.15))
        self.editor_canvas.bind("<Button-5>", lambda e: self.zoom_at_point(e.x, e.y, 1 / 1.15))

        # Canvas-only crosshair & resize listeners
        self.editor_canvas.bind("<Enter>", self.on_canvas_enter)
        self.editor_canvas.bind("<Motion>", self.on_canvas_motion)
        self.editor_canvas.bind("<Leave>", self.on_canvas_leave)
        self.editor_canvas.bind("<Configure>", lambda e: self.render_canvas())

    # ==========================================
    # CANVAS ZOOM, PAN & CROSSHAIR ENGINE
    # ==========================================
    def img_to_canvas(self, ix, iy):
        return (
            self.pan_x + ix * self.zoom_level,
            self.pan_y + iy * self.zoom_level
        )

    def canvas_to_img(self, cx, cy):
        return (
            (cx - self.pan_x) / self.zoom_level,
            (cy - self.pan_y) / self.zoom_level
        )

    def on_canvas_enter(self, event):
        self.mouse_in_canvas = True
        self.last_mouse_pos = (event.x, event.y)
        self.update_crosshair(event.x, event.y)

    def on_canvas_motion(self, event):
        self.mouse_in_canvas = True
        self.last_mouse_pos = (event.x, event.y)
        self.update_crosshair(event.x, event.y)

    def on_canvas_leave(self, event):
        self.mouse_in_canvas = False
        self.editor_canvas.delete("crosshair")

    def update_crosshair(self, x, y):
        self.editor_canvas.delete("crosshair")
        if not self.mouse_in_canvas:
            return
        cw = max(1, self.editor_canvas.winfo_width())
        ch = max(1, self.editor_canvas.winfo_height())
        if 0 <= x <= cw and 0 <= y <= ch:
            self.editor_canvas.create_line(
                0, y, cw, y, fill="#00e5ff", dash=(4, 4), width=1, tags="crosshair"
            )
            self.editor_canvas.create_line(
                x, 0, x, ch, fill="#00e5ff", dash=(4, 4), width=1, tags="crosshair"
            )

    def on_canvas_wheel(self, event):
        if not self.orig_pil_img:
            return
        factor = 1.15 if event.delta > 0 else (1.0 / 1.15)
        self.zoom_at_point(event.x, event.y, factor)

    def zoom_at_center(self, factor):
        if not self.orig_pil_img:
            return
        cw = max(1, self.editor_canvas.winfo_width())
        ch = max(1, self.editor_canvas.winfo_height())
        self.zoom_at_point(cw / 2.0, ch / 2.0, factor)

    def zoom_at_point(self, cx, cy, factor):
        if not self.orig_pil_img:
            return
        new_zoom = max(0.25, min(12.0, self.zoom_level * factor))
        if abs(new_zoom - self.zoom_level) < 1e-6:
            return

        # Anchor image coordinate under pointer (cx, cy)
        ix, iy = self.canvas_to_img(cx, cy)
        self.zoom_level = new_zoom
        self.pan_x = cx - ix * self.zoom_level
        self.pan_y = cy - iy * self.zoom_level

        self.zoom_lbl.config(text=f"{int(round(self.zoom_level * 100))}%")
        self.render_canvas()

    def reset_zoom(self):
        self.zoom_level = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        if hasattr(self, "zoom_lbl"):
            self.zoom_lbl.config(text="100%")
        self.render_canvas()

    def on_pan_start(self, event):
        self.is_panning = True
        self.pan_start_x = event.x - self.pan_x
        self.pan_start_y = event.y - self.pan_y
        self.editor_canvas.config(cursor="fleur")

    def on_pan_drag(self, event):
        self.mouse_in_canvas = True
        self.last_mouse_pos = (event.x, event.y)
        if self.is_panning:
            self.pan_x = event.x - self.pan_start_x
            self.pan_y = event.y - self.pan_start_y
            self.render_canvas()
        else:
            self.update_crosshair(event.x, event.y)

    def on_pan_end(self, event):
        self.is_panning = False
        self.editor_canvas.config(cursor="cross")
        self.update_crosshair(event.x, event.y)

    def render_canvas(self):
        self.editor_canvas.delete("bg_img")
        if self.orig_pil_img is not None:
            cw = max(1, self.editor_canvas.winfo_width())
            ch = max(1, self.editor_canvas.winfo_height())
            if cw <= 1:
                cw = self.base_w
            if ch <= 1:
                ch = self.base_h

            disp_w = self.base_w * self.zoom_level
            disp_h = self.base_h * self.zoom_level

            vis_x1 = max(0.0, self.pan_x)
            vis_y1 = max(0.0, self.pan_y)
            vis_x2 = min(float(cw), self.pan_x + disp_w)
            vis_y2 = min(float(ch), self.pan_y + disp_h)

            if vis_x2 > vis_x1 and vis_y2 > vis_y1:
                nat_w, nat_h = self.orig_pil_img.size
                u1 = (vis_x1 - self.pan_x) / disp_w
                v1 = (vis_y1 - self.pan_y) / disp_h
                u2 = (vis_x2 - self.pan_x) / disp_w
                v2 = (vis_y2 - self.pan_y) / disp_h

                crop_x1 = max(0, int(round(u1 * nat_w)))
                crop_y1 = max(0, int(round(v1 * nat_h)))
                crop_x2 = min(nat_w, max(crop_x1 + 1, int(round(u2 * nat_w))))
                crop_y2 = min(nat_h, max(crop_y1 + 1, int(round(v2 * nat_h))))

                target_w = max(1, int(round(vis_x2 - vis_x1)))
                target_h = max(1, int(round(vis_y2 - vis_y1)))

                cropped = self.orig_pil_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                resized = cropped.resize((target_w, target_h), Image.Resampling.BILINEAR)
                self.tk_img = ImageTk.PhotoImage(resized)
                self.editor_canvas.create_image(
                    vis_x1, vis_y1, anchor="nw", image=self.tk_img, tags="bg_img"
                )
                self.editor_canvas.tag_lower("bg_img")

        self.redraw()
        if self.mouse_in_canvas:
            self.update_crosshair(*self.last_mouse_pos)

    def build_pipeline_ui(self):
        ext_box = tk.LabelFrame(self.pipe_tab, text="Pipeline A1: Video Frame Extraction (No Model)", pady=8, padx=8)
        ext_box.pack(fill="x", pady=4)

        tk.Label(ext_box, text="Video Queue:").pack(anchor="w")
        v_list_frame = tk.Frame(ext_box)
        v_list_frame.pack(fill="x", pady=2)

        self.v_listbox = tk.Listbox(v_list_frame, height=4, font=("Arial", 8))
        self.v_listbox.pack(side="left", fill="x", expand=True)
        v_scroll = tk.Scrollbar(v_list_frame, orient="vertical", command=self.v_listbox.yview)
        v_scroll.pack(side="right", fill="y")
        self.v_listbox.config(yscrollcommand=v_scroll.set)

        v_btn_f = tk.Frame(ext_box)
        v_btn_f.pack(fill="x", pady=2)
        tk.Button(v_btn_f, text="+ Add Video(s)", command=self.browse_videos).pack(side="left", expand=True, fill="x")
        tk.Button(v_btn_f, text="- Remove Selected", command=self.remove_selected_video).pack(side="left", expand=True, fill="x")

        f_opts = tk.Frame(ext_box)
        f_opts.pack(fill="x", pady=2)
        tk.Label(f_opts, text="Every (sec):").pack(side="left")
        tk.Entry(f_opts, textvariable=self.extraction_interval, width=6).pack(side="left", padx=5)
        tk.Label(f_opts, text="Split into parts:").pack(side="left", padx=(10, 0))
        tk.Entry(f_opts, textvariable=self.num_split_parts, width=4).pack(side="left", padx=5)

        self.extract_btn = tk.Button(ext_box, text="🎞 EXTRACT FRAMES TO NEW TASK", bg="#16a085", fg="white", font=("Arial", 9, "bold"), command=self.start_frame_extraction)
        self.extract_btn.pack(fill="x", pady=4)

        auto_box = tk.LabelFrame(self.pipe_tab, text="Pipeline A2: Batch Auto-Labeling (Target Selected Task)", pady=8, padx=8)
        auto_box.pack(fill="x", pady=4)

        tk.Label(auto_box, text="Inference Model (.pt):").pack(anchor="w")
        m_frame = tk.Frame(auto_box)
        m_frame.pack(fill="x", pady=2)
        tk.Entry(m_frame, textvariable=self.autolabel_model_path).pack(side="left", fill="x", expand=True)
        tk.Button(m_frame, text="...", command=self.browse_autolabel_model).pack(side="right")

        self.autolabel_task_btn = tk.Button(auto_box, text="⚡ AUTO-LABEL SELECTED TASK", bg="#3498db", fg="white", font=("Arial", 9, "bold"), command=self.start_batch_autolabel)
        self.autolabel_task_btn.pack(fill="x", pady=4)

        train_box = tk.LabelFrame(self.pipe_tab, text="Pipeline B: Model Training", pady=8, padx=8)
        train_box.pack(fill="x", pady=4)

        tk.Label(train_box, text="BASE MODEL TO TRAIN:").pack(anchor="w")
        m_frame2 = tk.Frame(train_box)
        m_frame2.pack(fill="x", pady=2)
        tk.Entry(m_frame2, textvariable=self.model_path).pack(side="left", fill="x", expand=True)
        tk.Button(m_frame2, text="...", command=self.browse_model).pack(side="right", padx=2)

        self.train_btn = tk.Button(train_box, text="🔥 START TRAINING", bg="#e67e22", fg="white", height=2, command=self.start_training)
        self.train_btn.pack(fill="x", pady=10)

        tk.Button(train_box, text="🛑 CANCEL TRAINING", bg="#c0392b", fg="white", command=self.stop_training).pack(fill="x", pady=2)

        tk.Label(self.pipe_tab, text="Activity Log:").pack(anchor="w", pady=(6, 0))
        self.log_area = scrolledtext.ScrolledText(self.pipe_tab, height=8, font=("Consolas", 8))
        self.log_area.pack(fill="both", expand=True)

    def select_all_tasks(self):
        for item in self.task_tree.get_children():
            self.task_tree.selection_add(item)

    def clear_task_selection(self):
        self.task_tree.selection_remove(self.task_tree.get_children())
        self.training_session_path = None
        self.orig_pil_img = None
        self.image_list = []
        self.boxes = []
        self.editor_canvas.delete("all")
        self.idx_lbl.config(text="0/0")

    # ==========================================
    # PIPELINE EXECUTION (EXTRACTION & AUTO-LABEL)
    # ==========================================
    def start_frame_extraction(self):
        if not self.video_files:
            return messagebox.showwarning("Warning", "Please add at least one video to the queue!")
        threading.Thread(target=self._exec_frame_extraction, daemon=True).start()

    def _exec_frame_extraction(self):
        self.extract_btn.config(state="disabled")
        try:
            interval = float(self.extraction_interval.get())
            parts_count = int(self.num_split_parts.get())
            if interval <= 0:
                interval = 1.0

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = Path(self.export_dir.get()) / f"extracted_{ts}"
            images_dir = session_dir / "images"
            labels_dir = session_dir / "labels"
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(labels_dir, exist_ok=True)

            total_frames = 0
            for v_path_str in self.video_files:
                v_path = Path(v_path_str)
                cap = cv2.VideoCapture(str(v_path))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_step = max(1, int(fps * interval))

                frame_idx = 0
                saved_count = 0
                self.log(f"Extracting frames from: {v_path.name} (every {interval}s)...")

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_step == 0:
                        img_name = f"{v_path.stem}_f{frame_idx:06d}.jpg"
                        cv2.imwrite(str(images_dir / img_name), frame)
                        (labels_dir / f"{v_path.stem}_f{frame_idx:06d}.txt").touch()
                        saved_count += 1
                        total_frames += 1
                    frame_idx += 1
                cap.release()
                self.log(f"Extracted {saved_count} frames from {v_path.name}")

            if total_frames == 0:
                self.log("Extraction finished with 0 frames.")
                shutil.rmtree(session_dir, ignore_errors=True)
                return

            self.write_data_yaml(session_dir, self.class_names)

            if parts_count > 1:
                all_imgs = sorted(list(images_dir.glob("*.jpg")))
                chunk_size = (len(all_imgs) + parts_count - 1) // parts_count

                for part_idx in range(parts_count):
                    part_chunk = all_imgs[part_idx * chunk_size : (part_idx + 1) * chunk_size]
                    if not part_chunk:
                        continue
                    part_dir = Path(self.export_dir.get()) / f"{session_dir.name}_part{part_idx + 1}"
                    p_img_dir = part_dir / "images"
                    p_lbl_dir = part_dir / "labels"
                    os.makedirs(p_img_dir, exist_ok=True)
                    os.makedirs(p_lbl_dir, exist_ok=True)

                    for img_f in part_chunk:
                        shutil.move(str(img_f), str(p_img_dir / img_f.name))
                        lbl_f = labels_dir / f"{img_f.stem}.txt"
                        if lbl_f.exists():
                            shutil.move(str(lbl_f), str(p_lbl_dir / lbl_f.name))
                        else:
                            (p_lbl_dir / f"{img_f.stem}.txt").touch()

                    self.write_data_yaml(part_dir, self.class_names)
                    self.save_task_to_db(part_dir.name, part_dir, "extracted_part", classes=self.class_names)

                shutil.rmtree(session_dir, ignore_errors=True)
                self.log(f"Frame extraction split into {parts_count} tasks.")
            else:
                self.save_task_to_db(session_dir.name, session_dir, "extracted", classes=self.class_names)
                self.training_session_path = session_dir
                self.load_previews()
                self.log(f"Frame extraction complete: {total_frames} frames registered.")

        except Exception as e:
            self.log(f"Extraction Error: {e}")
        finally:
            self.extract_btn.config(state="normal")
            self.refresh_task_list()

    def start_batch_autolabel(self):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return messagebox.showwarning("Warning", "Select a task from the Task Database to auto-label!")

        model_p = self.autolabel_model_path.get()
        if not model_p or not os.path.exists(model_p):
            return messagebox.showerror("Error", "Please select a valid Inference Model (.pt) first.")

        threading.Thread(target=self._exec_batch_autolabel, args=(selected_iids[0], model_p), daemon=True).start()

    def _exec_batch_autolabel(self, iid, model_path):
        self.autolabel_task_btn.config(state="disabled")
        try:
            actual_idx = int(self.task_tree.item(iid)['values'][0])
            task = self.tasks[actual_idx]
            task_path = APP_ROOT / task['path']
            images_dir = task_path / "images"
            labels_dir = task_path / "labels"
            os.makedirs(labels_dir, exist_ok=True)

            img_list = []
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                img_list.extend(list(images_dir.glob(ext)))

            if not img_list:
                self.log(f"No images found in {task['name']} to label.")
                return

            self.log(f"Loading model {Path(model_path).name} for batch auto-labeling...")
            model = YOLO(model_path)

            task_classes = {int(k): v for k, v in task.get("classes", {}).items()}
            if not task_classes:
                task_classes = {0: "object"}

            for i, img_p in enumerate(img_list):
                results = model.predict(source=str(img_p), conf=0.45, save=False, verbose=False)[0]
                label_txt = labels_dir / f"{img_p.stem}.txt"

                with open(label_txt, 'w', encoding='utf-8') as f:
                    for box in results.boxes:
                        cls = int(box.cls[0])
                        # Strict filtering: ignore any class ID not defined in this task
                        if cls not in task_classes:
                            continue

                        if task_classes[cls] == "object":
                            task_classes[cls] = model.names.get(cls, "object")

                        xywhn = box.xywhn[0].tolist()
                        f.write(f"{cls} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f}\n")

                if (i + 1) % 10 == 0 or (i + 1) == len(img_list):
                    self.log(f"Auto-labeled {i + 1}/{len(img_list)} images in {task['name']}")

            self.tasks[actual_idx]["classes"] = {str(k): v for k, v in task_classes.items()}
            self.tasks[actual_idx]["edited"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.save_json()
            self.write_data_yaml(task_path, task_classes)

            if self.training_session_path and self.training_session_path.resolve() == task_path.resolve():
                self.class_names = task_classes
                self.refresh_class_dropdown()
                self.show_image()

            self.log(f"Batch auto-labeling completed for task: {task['name']}")
        except Exception as e:
            self.log(f"Batch Auto-Label Error: {e}")
        finally:
            self.autolabel_task_btn.config(state="normal")
            self.refresh_task_list()

    # ==========================================
    # DATASET CLASSIFICATION, SPLIT & MERGE
    # ==========================================
    def create_empty_task(self):
        name = simpledialog.askstring("New Task", "Enter name for the new empty task:")
        if not name or not name.strip():
            return
        name = name.strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_dir = Path(self.export_dir.get()) / f"task_{ts}"
        (task_dir / "images").mkdir(parents=True, exist_ok=True)
        (task_dir / "labels").mkdir(parents=True, exist_ok=True)

        classes = self.class_names.copy() if self.class_names else {0: "object"}
        self.write_data_yaml(task_dir, classes)

        try:
            rel_path = task_dir.relative_to(APP_ROOT)
        except ValueError:
            rel_path = task_dir

        self.save_task_to_db(name, rel_path, "manual", classes=classes)
        self.refresh_task_list()
        self.log(f"Created empty task: {name}")

    def move_current_image(self):
        if not self.image_list or not self.training_session_path:
            return messagebox.showwarning("Warning", "No image currently loaded to move.")

        self.save_boxes()
        current_path_resolved = self.training_session_path.resolve()

        candidate_tasks = []
        for idx, t in enumerate(self.tasks):
            t_p = (APP_ROOT / t['path']).resolve()
            if t_p != current_path_resolved and t_p.exists():
                candidate_tasks.append((idx, t['name'], t_p))

        if not candidate_tasks:
            return messagebox.showinfo("Info", "No other tasks found. Use '➕ New Empty Task' first!")

        dialog = tk.Toplevel(self.root)
        dialog.title("Move Image to Task")
        dialog.geometry("360x380")
        dialog.transient(self.root)
        dialog.grab_set()

        img_p = self.image_list[self.current_img_idx]
        tk.Label(dialog, text=f"Move '{img_p.name}' to:", font=("Arial", 9, "bold")).pack(pady=8)

        lb_frame = tk.Frame(dialog)
        lb_frame.pack(fill="both", expand=True, padx=10, pady=5)

        listbox = tk.Listbox(lb_frame, font=("Arial", 9))
        listbox.pack(side="left", fill="both", expand=True)
        scroller = ttk.Scrollbar(lb_frame, orient="vertical", command=listbox.yview)
        scroller.pack(side="right", fill="y")
        listbox.config(yscrollcommand=scroller.set)

        for _, name, _ in candidate_tasks:
            listbox.insert("end", name)
        listbox.selection_set(0)

        def do_move():
            sel = listbox.curselection()
            if not sel:
                return
            t_idx, target_name, target_dir = candidate_tasks[sel[0]]
            dialog.destroy()
            self._execute_image_move(t_idx, target_dir, target_name)

        btn_f = tk.Frame(dialog)
        btn_f.pack(fill="x", pady=10)
        tk.Button(btn_f, text="Move", bg="#2980b9", fg="white", font=("Arial", 9, "bold"), width=12, command=do_move).pack(side="left", padx=25)
        tk.Button(btn_f, text="Cancel", width=10, command=dialog.destroy).pack(side="right", padx=25)

    def _execute_image_move(self, target_idx, target_dir, target_name):
        try:
            img_p = self.image_list[self.current_img_idx]
            dst_img_dir = target_dir / "images"
            dst_lbl_dir = target_dir / "labels"
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)

            dest_img = dst_img_dir / img_p.name
            if dest_img.exists():
                ts = datetime.now().strftime("%H%M%S_%f")[:8]
                dest_img = dst_img_dir / f"{img_p.stem}_{ts}{img_p.suffix}"

            dest_txt = dst_lbl_dir / f"{dest_img.stem}.txt"
            src_txt = self.training_session_path / "labels" / f"{img_p.stem}.txt"
            if not src_txt.exists():
                src_txt = img_p.with_suffix('.txt')

            target_classes = {int(k): v for k, v in self.tasks[target_idx].get("classes", {}).items()}
            target_class_rev = {v: k for k, v in target_classes.items()}
            updated_target_classes = False

            if src_txt.exists():
                new_lines = []
                with open(src_txt, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            c = int(parts[0])
                            c_name = self.class_names.get(c, f"class_{c}")

                            if c_name in target_class_rev:
                                new_c = target_class_rev[c_name]
                            else:
                                new_c = max(target_classes.keys(), default=-1) + 1
                                target_classes[new_c] = c_name
                                target_class_rev[c_name] = new_c
                                updated_target_classes = True

                            new_lines.append(f"{new_c} " + " ".join(parts[1:]))

                with open(dest_txt, 'w', encoding='utf-8') as f:
                    f.write("\n".join(new_lines) + "\n")
                os.remove(src_txt)
            else:
                dest_txt.touch()

            shutil.move(str(img_p), str(dest_img))

            if updated_target_classes:
                self.tasks[target_idx]["classes"] = {str(k): v for k, v in target_classes.items()}
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.tasks[target_idx]["edited"] = now_str
            self.write_data_yaml(target_dir, target_classes)

            selected = self.task_tree.selection()
            if selected:
                curr_idx = int(self.task_tree.item(selected[0])['values'][0])
                self.tasks[curr_idx]["edited"] = now_str
                self.task_tree.set(selected[0], column="edited", value=now_str)

            self.save_json()

            self.image_list.pop(self.current_img_idx)
            self.log(f"Moved {img_p.name} -> {target_name}")

            if not self.image_list:
                self.orig_pil_img = None
                self.boxes = []
                self.editor_canvas.delete("all")
                self.idx_lbl.config(text="0/0")
            else:
                if self.current_img_idx >= len(self.image_list):
                    self.current_img_idx = len(self.image_list) - 1
                self.show_image()

            self.update_stats()

        except Exception as e:
            self.log(f"Move Error: {e}")
            messagebox.showerror("Error", f"Could not move image: {e}")

    # --- RANGE TRANSFER FEATURE ---
    def transfer_range_dialog(self):
        if not self.image_list or not self.training_session_path:
            return messagebox.showwarning("Warning", "No images available in active task.")

        self.save_boxes()
        current_path_resolved = self.training_session_path.resolve()

        candidate_tasks = []
        for idx, t in enumerate(self.tasks):
            t_p = (APP_ROOT / t['path']).resolve()
            if t_p != current_path_resolved and t_p.exists():
                candidate_tasks.append((idx, t['name'], t_p))

        if not candidate_tasks:
            return messagebox.showinfo("Info", "No other tasks found. Use '➕ New Empty Task' first!")

        dialog = tk.Toplevel(self.root)
        dialog.title("Transfer Range of Images")
        dialog.geometry("380x480")
        dialog.transient(self.root)
        dialog.grab_set()

        total_imgs = len(self.image_list)
        tk.Label(dialog, text=f"Transfer Images (Total: {total_imgs})", font=("Arial", 10, "bold")).pack(pady=(10, 4))

        range_f = tk.Frame(dialog)
        range_f.pack(fill="x", padx=15, pady=5)

        tk.Label(range_f, text="From (#):").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        start_var = tk.StringVar(value=str(self.current_img_idx + 1))
        start_entry = tk.Entry(range_f, textvariable=start_var, width=8)
        start_entry.grid(row=0, column=1, padx=4, pady=2)

        tk.Label(range_f, text=f"To (#, max {total_imgs}):").grid(row=0, column=2, sticky="w", padx=4, pady=2)
        end_var = tk.StringVar(value=str(total_imgs))
        end_entry = tk.Entry(range_f, textvariable=end_var, width=8)
        end_entry.grid(row=0, column=3, padx=4, pady=2)

        mode_var = tk.StringVar(value="move")
        mode_f = tk.LabelFrame(dialog, text="Mode", padx=10, pady=4)
        mode_f.pack(fill="x", padx=15, pady=6)
        tk.Radiobutton(mode_f, text="Move (remove from current task)", variable=mode_var, value="move").pack(anchor="w")
        tk.Radiobutton(mode_f, text="Copy (keep in current task)", variable=mode_var, value="copy").pack(anchor="w")

        tk.Label(dialog, text="Destination Task:", font=("Arial", 9, "bold")).pack(anchor="w", padx=15, pady=(6, 2))
        lb_frame = tk.Frame(dialog)
        lb_frame.pack(fill="both", expand=True, padx=15, pady=2)

        listbox = tk.Listbox(lb_frame, font=("Arial", 9))
        listbox.pack(side="left", fill="both", expand=True)
        scroller = ttk.Scrollbar(lb_frame, orient="vertical", command=listbox.yview)
        scroller.pack(side="right", fill="y")
        listbox.config(yscrollcommand=scroller.set)

        for _, name, _ in candidate_tasks:
            listbox.insert("end", name)
        listbox.selection_set(0)

        def do_transfer():
            sel = listbox.curselection()
            if not sel:
                return
            try:
                s_idx = int(start_var.get())
                e_idx = int(end_var.get())
            except ValueError:
                return messagebox.showerror("Error", "Range must be valid integer numbers.")

            if s_idx < 1 or e_idx > total_imgs or s_idx > e_idx:
                return messagebox.showerror("Error", f"Invalid range! Must be between 1 and {total_imgs}.")

            t_idx, target_name, target_dir = candidate_tasks[sel[0]]
            action_mode = mode_var.get()
            dialog.destroy()
            self._execute_range_transfer(s_idx - 1, e_idx, t_idx, target_dir, target_name, action_mode)

        btn_f = tk.Frame(dialog)
        btn_f.pack(fill="x", pady=10)
        tk.Button(btn_f, text="Transfer", bg="#8e44ad", fg="white", font=("Arial", 9, "bold"), width=12, command=do_transfer).pack(side="left", padx=25)
        tk.Button(btn_f, text="Cancel", width=10, command=dialog.destroy).pack(side="right", padx=25)

    def _execute_range_transfer(self, start_idx, end_idx, target_idx, target_dir, target_name, mode):
        try:
            dst_img_dir = target_dir / "images"
            dst_lbl_dir = target_dir / "labels"
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)

            target_classes = {int(k): v for k, v in self.tasks[target_idx].get("classes", {}).items()}
            target_class_rev = {v: k for k, v in target_classes.items()}
            updated_target_classes = False

            images_to_process = self.image_list[start_idx:end_idx]
            transferred_count = 0

            for img_p in images_to_process:
                dest_img = dst_img_dir / img_p.name
                if dest_img.exists():
                    ts = datetime.now().strftime("%H%M%S_%f")[:8]
                    dest_img = dst_img_dir / f"{img_p.stem}_{ts}{img_p.suffix}"

                dest_txt = dst_lbl_dir / f"{dest_img.stem}.txt"
                src_txt = self.training_session_path / "labels" / f"{img_p.stem}.txt"
                if not src_txt.exists():
                    src_txt = img_p.with_suffix('.txt')

                if src_txt.exists():
                    new_lines = []
                    with open(src_txt, 'r', encoding='utf-8') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                c = int(parts[0])
                                c_name = self.class_names.get(c, f"class_{c}")
                                if c_name in target_class_rev:
                                    new_c = target_class_rev[c_name]
                                else:
                                    new_c = max(target_classes.keys(), default=-1) + 1
                                    target_classes[new_c] = c_name
                                    target_class_rev[c_name] = new_c
                                    updated_target_classes = True
                                new_lines.append(f"{new_c} " + " ".join(parts[1:]))

                    with open(dest_txt, 'w', encoding='utf-8') as f:
                        f.write("\n".join(new_lines) + "\n")
                else:
                    dest_txt.touch()

                if mode == "move":
                    shutil.move(str(img_p), str(dest_img))
                    if src_txt.exists():
                        try:
                            os.remove(src_txt)
                        except Exception:
                            pass
                else:
                    shutil.copy(str(img_p), str(dest_img))

                transferred_count += 1

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            if updated_target_classes:
                self.tasks[target_idx]["classes"] = {str(k): v for k, v in target_classes.items()}
            self.tasks[target_idx]["edited"] = now_str
            self.write_data_yaml(target_dir, target_classes)

            selected = self.task_tree.selection()
            if selected:
                curr_idx = int(self.task_tree.item(selected[0])['values'][0])
                self.tasks[curr_idx]["edited"] = now_str
                self.task_tree.set(selected[0], column="edited", value=now_str)

            self.save_json()

            action_verb = "Moved" if mode == "move" else "Copied"
            self.log(f"{action_verb} {transferred_count} image(s) [{start_idx+1}:{end_idx}] -> {target_name}")

            if mode == "move":
                del self.image_list[start_idx:end_idx]
                if not self.image_list:
                    self.orig_pil_img = None
                    self.boxes = []
                    self.editor_canvas.delete("all")
                    self.idx_lbl.config(text="0/0")
                else:
                    if self.current_img_idx >= len(self.image_list):
                        self.current_img_idx = len(self.image_list) - 1
                    self.show_image()

            self.update_stats()
            messagebox.showinfo("Transfer Complete", f"Successfully {action_verb.lower()} {transferred_count} image(s) to '{target_name}'.")

        except Exception as e:
            self.log(f"Range Transfer Error: {e}")
            messagebox.showerror("Error", f"Failed to transfer range: {e}")

    def merge_tasks(self):
        selected_iids = self.task_tree.selection()
        if len(selected_iids) < 2:
            return messagebox.showwarning("Warning", "Select 2 or more tasks to merge!")

        new_name = simpledialog.askstring("Merge Tasks", "Enter a name for the merged task:")
        if not new_name or not new_name.strip():
            return
        new_name = new_name.strip()

        delete_originals = messagebox.askyesno("Confirm", "Delete original tasks after merging?")

        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            merged_dir = Path(self.export_dir.get()) / f"merged_{ts}"
            merged_img_dir = merged_dir / "images"
            merged_lbl_dir = merged_dir / "labels"
            merged_img_dir.mkdir(parents=True, exist_ok=True)
            merged_lbl_dir.mkdir(parents=True, exist_ok=True)

            unified_classes = {}
            unified_rev = {}
            for iid in selected_iids:
                idx = int(self.task_tree.item(iid)['values'][0])
                task = self.tasks[idx]
                t_classes = {int(k): v for k, v in task.get("classes", {0: "object"}).items()}
                for _, name in sorted(t_classes.items()):
                    if name not in unified_rev:
                        new_id = len(unified_classes)
                        unified_classes[new_id] = name
                        unified_rev[name] = new_id

            total_images = 0
            for iid in selected_iids:
                idx = int(self.task_tree.item(iid)['values'][0])
                task = self.tasks[idx]
                task_path = APP_ROOT / task['path']
                t_classes = {int(k): v for k, v in task.get("classes", {0: "object"}).items()}

                img_dir = task_path / "images"
                lbl_dir = task_path / "labels"
                if not img_dir.exists():
                    continue

                for img_p in sorted(list(img_dir.glob("*.*"))):
                    if img_p.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                        continue

                    dest_img = merged_img_dir / img_p.name
                    if dest_img.exists():
                        dest_img = merged_img_dir / f"{task_path.stem}_{img_p.name}"

                    shutil.copy(str(img_p), str(dest_img))

                    src_txt = lbl_dir / f"{img_p.stem}.txt"
                    dest_txt = merged_lbl_dir / f"{dest_img.stem}.txt"
                    if src_txt.exists():
                        remap_lines = []
                        with open(src_txt, 'r', encoding='utf-8') as f:
                            for line in f:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    c_name = t_classes.get(int(parts[0]), "object")
                                    new_c = unified_rev[c_name]
                                    remap_lines.append(f"{new_c} " + " ".join(parts[1:]))
                        with open(dest_txt, 'w', encoding='utf-8') as f:
                            f.write("\n".join(remap_lines) + "\n")
                    else:
                        dest_txt.touch()

                    total_images += 1

            self.write_data_yaml(merged_dir, unified_classes)

            try:
                rel_path = merged_dir.relative_to(APP_ROOT)
            except ValueError:
                rel_path = merged_dir

            self.save_task_to_db(new_name, rel_path, "merge", classes=unified_classes)
            self.log(f"Merged {len(selected_iids)} tasks into '{new_name}' ({total_images} images, {len(unified_classes)} classes).")

            if delete_originals:
                indices_to_remove = sorted([int(self.task_tree.item(iid)['values'][0]) for iid in selected_iids], reverse=True)
                for idx in indices_to_remove:
                    t_path = APP_ROOT / self.tasks[idx]['path']
                    if t_path.exists() and t_path.resolve() != merged_dir.resolve():
                        shutil.rmtree(t_path, ignore_errors=True)
                    self.tasks.pop(idx)
                self.save_json()

            self.refresh_task_list()
            messagebox.showinfo("Merge Complete", f"Successfully created '{new_name}' with {total_images} images!")

        except Exception as e:
            self.log(f"Merge Error: {e}")
            messagebox.showerror("Error", f"Failed to merge tasks: {e}")

    def split_task(self):
        selected_iids = self.task_tree.selection()
        if len(selected_iids) != 1:
            return messagebox.showwarning("Warning", "Please select exactly ONE task to split.")

        idx = int(self.task_tree.item(selected_iids[0])['values'][0])
        task = self.tasks[idx]
        task_path = APP_ROOT / task['path']
        img_dir = task_path / "images"
        lbl_dir = task_path / "labels"

        if not img_dir.exists():
            return messagebox.showerror("Error", "Selected task has no images/ folder.")

        all_imgs = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
            all_imgs.extend(sorted(list(img_dir.glob(ext))))

        if len(all_imgs) < 2:
            return messagebox.showwarning("Warning", "Task needs at least 2 images to be split.")

        num_parts = simpledialog.askinteger("Split Task", f"Task has {len(all_imgs)} images.\nSplit into how many parts (2-{min(20, len(all_imgs))}):", minvalue=2, maxvalue=len(all_imgs))
        if not num_parts:
            return

        delete_original = messagebox.askyesno("Confirm", "Delete original task after splitting?")

        try:
            chunk_size = (len(all_imgs) + num_parts - 1) // num_parts
            t_classes = {int(k): v for k, v in task.get("classes", {0: "object"}).items()}

            for part_idx in range(num_parts):
                chunk = all_imgs[part_idx * chunk_size : (part_idx + 1) * chunk_size]
                if not chunk:
                    continue

                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                part_dir = Path(self.export_dir.get()) / f"part_{part_idx + 1}_{ts}"
                p_img = part_dir / "images"
                p_lbl = part_dir / "labels"
                p_img.mkdir(parents=True, exist_ok=True)
                p_lbl.mkdir(parents=True, exist_ok=True)

                for img_p in chunk:
                    shutil.copy(str(img_p), str(p_img / img_p.name))
                    txt_p = lbl_dir / f"{img_p.stem}.txt"
                    if txt_p.exists():
                        shutil.copy(str(txt_p), str(p_lbl / txt_p.name))
                    else:
                        (p_lbl / f"{img_p.stem}.txt").touch()

                self.write_data_yaml(part_dir, t_classes)

                try:
                    rel_path = part_dir.relative_to(APP_ROOT)
                except ValueError:
                    rel_path = part_dir

                part_name = f"{task['name']}_p{part_idx + 1}"
                self.save_task_to_db(part_name, rel_path, "split", classes=t_classes)

            if delete_original:
                if task_path.exists():
                    shutil.rmtree(task_path, ignore_errors=True)
                self.tasks.pop(idx)
                self.save_json()

            self.refresh_task_list()
            self.log(f"Split task '{task['name']}' into {num_parts} parts.")
            messagebox.showinfo("Split Complete", f"Successfully split into {num_parts} sub-tasks!")

        except Exception as e:
            self.log(f"Split Error: {e}")
            messagebox.showerror("Error", f"Failed to split task: {e}")

    def import_zip(self):
        paths = filedialog.askopenfilenames(filetypes=[("Zip files", "*.zip")], title="Select one or more YOLO Zips")
        if not paths:
            return

        imported_count = 0

        for p in paths:
            p = Path(p)
            ts = datetime.now().strftime("%H%M%S_%f")[:10]
            staging_dir = Path(self.export_dir.get()) / f"staging_{ts}"
            os.makedirs(staging_dir, exist_ok=True)

            self.log(f"Unpacking archive: {p.name}...")
            try:
                with zipfile.ZipFile(p, 'r') as z:
                    z.extractall(staging_dir)

                nested_zips = list(staging_dir.rglob("*.zip"))
                for nz in nested_zips:
                    try:
                        with zipfile.ZipFile(nz, 'r') as sub_z:
                            extract_sub = nz.parent / nz.stem
                            sub_z.extractall(extract_sub)
                        os.remove(nz)
                    except Exception as e:
                        self.log(f"Failed to unpack nested zip {nz.name}: {e}")

                found_yamls = list(staging_dir.rglob("data.yaml")) + list(staging_dir.rglob("dataset.yaml"))

                if not found_yamls:
                    self.log(f"No valid YOLO datasets (missing data.yaml) found in {p.name}")
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    continue

                for yaml_path in found_yamls:
                    base_dir = yaml_path.parent

                    if base_dir == staging_dir:
                        task_name = p.stem
                    else:
                        task_name = base_dir.name

                    task_classes = {}
                    with open(yaml_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                        in_names = False
                        for line in lines:
                            stripped = line.strip()
                            if stripped.startswith("names:"):
                                in_names = True
                                continue
                            if in_names:
                                if not line.startswith(" ") and not line.startswith("-") and stripped.endswith(":"):
                                    in_names = False
                                    continue
                                if stripped.startswith("-"):
                                    task_classes[len(task_classes)] = stripped.replace("-", "", 1).strip().strip("\"'")
                                elif ":" in stripped:
                                    parts = stripped.split(":", 1)
                                    if parts[0].strip().isdigit():
                                        task_classes[int(parts[0].strip())] = parts[1].strip().strip("\"'")

                    if not task_classes:
                        task_classes = {0: "object"}

                    src_img_dir = base_dir / "images"
                    src_lbl_dir = base_dir / "labels"

                    if not src_img_dir.exists():
                        loose_images = []
                        for ext in ["*.jpg", "*.jpeg", "*.png"]:
                            loose_images.extend(list(base_dir.glob(ext)))
                        if not loose_images:
                            self.log(f"Skipping {task_name}: No images found.")
                            continue

                        os.makedirs(src_img_dir, exist_ok=True)
                        for img in loose_images:
                            shutil.move(str(img), str(src_img_dir / img.name))

                    final_ts = datetime.now().strftime("%H%M%S_%f")[:10]
                    final_task_dir = Path(self.export_dir.get()) / f"yolo_{final_ts}"
                    os.makedirs(final_task_dir, exist_ok=True)

                    target_img_dir = final_task_dir / "images"
                    target_lbl_dir = final_task_dir / "labels"
                    os.makedirs(target_img_dir, exist_ok=True)
                    os.makedirs(target_lbl_dir, exist_ok=True)

                    for item in src_img_dir.glob("*"):
                        shutil.move(str(item), str(target_img_dir / item.name))

                    if src_lbl_dir.exists():
                        for item in src_lbl_dir.glob("*"):
                            shutil.move(str(item), str(target_lbl_dir / item.name))

                    self.write_data_yaml(final_task_dir, task_classes)

                    try:
                        rel_path = final_task_dir.relative_to(APP_ROOT)
                    except ValueError:
                        rel_path = final_task_dir

                    self.save_task_to_db(task_name, rel_path, "import", classes=task_classes)
                    self.log(f"Imported task: {task_name} ({len(task_classes)} classes)")
                    imported_count += 1

            except Exception as e:
                self.log(f"YOLO Import Error on {p.name}: {e}")
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)

        if imported_count > 0:
            messagebox.showinfo("Import Complete", f"Successfully extracted and imported {imported_count} task(s)!")
        self.refresh_task_list()

    def export_task(self):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return messagebox.showwarning("!", "Select one or more tasks to export.")

        if len(selected_iids) == 1:
            idx = int(self.task_tree.item(selected_iids[0])['values'][0])
            task = self.tasks[idx]
            task_path = APP_ROOT / task['path']

            file_path = filedialog.asksaveasfilename(
                defaultextension=".zip",
                initialfile=f"{task['name']}_yolo.zip",
                filetypes=[("Zip files", "*.zip")]
            )
            if not file_path:
                return

            try:
                classes = {int(k): v for k, v in task.get("classes", {0: "object"}).items()}
                self.write_data_yaml(task_path, classes)

                base_name = str(file_path).replace('.zip', '')
                shutil.make_archive(base_name, 'zip', task_path)

                self.log(f"Exported YOLO task to: {file_path}")
                messagebox.showinfo("Export Complete", "Standard YOLO dataset package exported successfully!")
            except Exception as e:
                self.log(f"YOLO Export Failed: {e}")
                messagebox.showerror("Export Error", f"Failed to export: {e}")

        else:
            out_dir = filedialog.askdirectory(title=f"Select Output Folder for {len(selected_iids)} tasks")
            if not out_dir:
                return

            out_dir = Path(out_dir)
            self.log(f"Starting bulk export of {len(selected_iids)} tasks...")
            success_count = 0

            for iid in selected_iids:
                try:
                    idx = int(self.task_tree.item(iid)['values'][0])
                    task = self.tasks[idx]
                    task_path = APP_ROOT / task['path']

                    classes = {int(k): v for k, v in task.get("classes", {0: "object"}).items()}
                    self.write_data_yaml(task_path, classes)

                    zip_base_path = out_dir / f"{task['name']}_yolo"
                    shutil.make_archive(str(zip_base_path), 'zip', task_path)

                    success_count += 1
                    self.log(f"Exported: {task['name']}_yolo.zip")
                except Exception as e:
                    self.log(f"Failed to export '{task['name']}': {e}")

            messagebox.showinfo("Bulk Export Complete", f"Successfully exported {success_count}/{len(selected_iids)} tasks to:\n{out_dir}")

    def add_images_to_task(self):
        if not self.training_session_path or not self.training_session_path.exists():
            return messagebox.showwarning("Warning", "Please select an active task to add images to.")

        file_paths = filedialog.askopenfilenames(
            title="Select Image(s) to Add to Dataset",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not file_paths:
            return

        images_dir = self.training_session_path / "images"
        labels_dir = self.training_session_path / "labels"
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)

        added_paths = []
        for src_str in file_paths:
            src_p = Path(src_str)
            dest_p = images_dir / src_p.name

            if dest_p.exists():
                ts = datetime.now().strftime("%H%M%S_%f")[:10]
                dest_p = images_dir / f"{src_p.stem}_{ts}{src_p.suffix}"

            shutil.copy(str(src_p), str(dest_p))

            lbl_p = labels_dir / f"{dest_p.stem}.txt"
            if not lbl_p.exists():
                lbl_p.touch()

            added_paths.append(dest_p)

        self.image_list.extend(added_paths)
        self.log(f"Added {len(added_paths)} image(s) to {self.training_session_path.name}.")

        selected = self.task_tree.selection()
        if selected:
            idx = int(self.task_tree.item(selected[0])['values'][0])
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.tasks[idx]['edited'] = now_str
            self.save_json()
            self.task_tree.set(selected[0], column="edited", value=now_str)

        self.update_stats()
        self.current_img_idx = len(self.image_list) - len(added_paths)
        self.show_image()

    def delete_current_image(self):
        if not self.image_list or not self.training_session_path:
            return messagebox.showwarning("Warning", "No image is currently loaded to delete.")

        img_p = self.image_list[self.current_img_idx]

        if messagebox.askyesno("Delete Image", f"Permanently delete '{img_p.name}' and its labels from disk?"):
            try:
                if img_p.exists():
                    os.remove(img_p)

                lbl_p = self.training_session_path / "labels" / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    os.remove(lbl_p)

                sibling_txt = img_p.with_suffix('.txt')
                if sibling_txt.exists():
                    os.remove(sibling_txt)

                deleted_name = img_p.name
                self.image_list.pop(self.current_img_idx)
                self.log(f"Permanently deleted image from disk: {deleted_name}")

                selected = self.task_tree.selection()
                if selected:
                    idx = int(self.task_tree.item(selected[0])['values'][0])
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                    self.tasks[idx]['edited'] = now_str
                    self.save_json()
                    self.task_tree.set(selected[0], column="edited", value=now_str)

                if not self.image_list:
                    self.orig_pil_img = None
                    self.boxes = []
                    self.editor_canvas.delete("all")
                    self.idx_lbl.config(text="0/0")
                else:
                    if self.current_img_idx >= len(self.image_list):
                        self.current_img_idx = len(self.image_list) - 1
                    self.show_image()

                self.update_stats()

            except Exception as e:
                self.log(f"Error deleting image: {e}")
                messagebox.showerror("Error", f"Failed to delete image: {e}")

    # ==========================================
    # EDITOR & TASK ACTIONS
    # ==========================================
    def refresh_class_dropdown(self):
        values = [f"{k}: {v}" for k, v in self.class_names.items()]
        self.cls_dropdown['values'] = values

        if values:
            if self.current_class_id.get() in self.class_names:
                idx = list(self.class_names.keys()).index(self.current_class_id.get())
                self.cls_dropdown.current(idx)
            else:
                self.cls_dropdown.current(0)
                self.current_class_id.set(list(self.class_names.keys())[0])
        else:
            self.cls_dropdown.set('')
            self.current_class_id.set(-1)

    def add_class(self):
        new_name = simpledialog.askstring("Add Class", "Enter class name:")
        if new_name:
            new_id = max(self.class_names.keys()) + 1 if self.class_names else 0
            self.class_names[new_id] = new_name

            selected = self.task_tree.selection()
            if selected:
                idx = int(self.task_tree.item(selected[0])['values'][0])
                self.tasks[idx]["classes"] = {str(k): v for k, v in self.class_names.items()}
                self.save_json()
                if self.training_session_path:
                    self.write_data_yaml(self.training_session_path, self.class_names)

            self.current_class_id.set(new_id)
            self.refresh_class_dropdown()
            self.log(f"Class created: {new_id} -> {new_name}")

    def delete_class(self):
        if not self.class_names:
            return
        curr_id = self.current_class_id.get()
        curr_name = self.class_names.get(curr_id, "Unknown")

        if messagebox.askyesno("Delete Class", f"Delete class '{curr_id}: {curr_name}'?"):
            del self.class_names[curr_id]
            selected = self.task_tree.selection()
            if selected:
                idx = int(self.task_tree.item(selected[0])['values'][0])
                self.tasks[idx]["classes"] = {str(k): v for k, v in self.class_names.items()}
                self.save_json()
                if self.training_session_path:
                    self.write_data_yaml(self.training_session_path, self.class_names)

            original_len = len(self.boxes)
            self.boxes = [b for b in self.boxes if int(b[0]) != curr_id]
            if len(self.boxes) < original_len:
                self.is_dirty = True
                self.save_boxes()
                self.redraw()

            self.refresh_class_dropdown()
            self.log(f"Class deleted: {curr_name}")

    def import_classes_from_model(self):
        init_dir = self.model_dir.get() if Path(self.model_dir.get()).exists() else None
        p = filedialog.askopenfilename(
            title="Select Model to Copy Classes From",
            initialdir=init_dir,
            filetypes=[("YOLO Model", "*.pt")]
        )
        if not p:
            return

        if not messagebox.askyesno(
            "Overwrite Task Classes?",
            f"Replace current task classes with classes from '{Path(p).name}'?"
        ):
            return

        try:
            m = YOLO(p)
            self.class_names = m.names.copy()

            selected = self.task_tree.selection()
            if selected:
                idx = int(self.task_tree.item(selected[0])['values'][0])
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                self.tasks[idx]["classes"] = {str(k): v for k, v in self.class_names.items()}
                self.tasks[idx]["edited"] = now_str
                self.save_json()
                self.task_tree.set(selected[0], column="edited", value=now_str)
                if self.training_session_path:
                    self.write_data_yaml(self.training_session_path, self.class_names)

            self.refresh_class_dropdown()
            self.redraw()
            self.log(f"Imported {len(self.class_names)} classes from {Path(p).name}")
        except Exception as e:
            self.log(f"Class Import Error: {e}")
            messagebox.showerror("Error", f"Failed to load classes from model: {e}")

    def refresh_task_list(self):
        for item in self.task_tree.get_children():
            self.task_tree.delete(item)

        for i, task in enumerate(self.tasks):
            t_weight = task.get('weight', 1)
            self.task_tree.insert("", "end", values=(
                i,
                task['name'],
                f"{t_weight}x",
                task.get('date', "N/A"),
                task.get('edited', "N/A")
            ))

    def set_task_weight(self):
        selected = self.task_tree.selection()
        if not selected:
            return
        new_w = tk.simpledialog.askinteger("Weight", "Enter multiplier (1-50):", initialvalue=1, minvalue=1, maxvalue=50)
        if new_w:
            for iid in selected:
                idx = int(self.task_tree.item(iid)['values'][0])
                self.tasks[idx]['weight'] = new_w
                self.tasks[idx]['edited'] = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.save_json()
            self.refresh_task_list()

    def on_task_select(self, event):
        selected = self.task_tree.selection()
        if not selected:
            return

        idx = int(self.task_tree.item(selected[0])['values'][0])
        task = self.tasks[idx]
        self.training_session_path = APP_ROOT / task['path']

        if "classes" in task:
            self.class_names = {int(k): v for k, v in task["classes"].items()}
        else:
            self.class_names = {0: "object"}

        self.refresh_class_dropdown()
        self.update_stats()
        self.load_previews()

    def rename_task(self):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return

        idx = int(self.task_tree.item(selected_iids[0])['values'][0])
        old_name = self.tasks[idx]['name']
        new_name = tk.simpledialog.askstring("Rename", "New task name:", initialvalue=old_name)

        if new_name:
            self.tasks[idx]['name'] = new_name
            self.tasks[idx]['edited'] = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.save_json()
            self.refresh_task_list()

    def delete_task(self):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return messagebox.showwarning("!", "Please select a task to delete.")

        if messagebox.askyesno("Confirm Delete", f"Delete {len(selected_iids)} task(s) from disk?"):
            indices = [int(self.task_tree.item(iid)['values'][0]) for iid in selected_iids]
            indices.sort(reverse=True)
            for idx in indices:
                if 0 <= idx < len(self.tasks):
                    try:
                        task_path = APP_ROOT / self.tasks[idx]['path']
                        if task_path.exists():
                            shutil.rmtree(task_path, ignore_errors=True)
                    except Exception as e:
                        self.log(f"Disk Delete Error: {e}")
                    self.tasks.pop(idx)

            self.save_json()
            self.refresh_task_list()

            if self.training_session_path and not self.training_session_path.exists():
                self.training_session_path = None
                self.orig_pil_img = None
                self.image_list = []
                self.boxes = []
                self.editor_canvas.delete("all")
                self.idx_lbl.config(text="0/0")

    def remove_selected_video(self):
        selection = self.v_listbox.curselection()
        if not selection:
            return
        for index in reversed(selection):
            self.video_files.pop(index)
            self.v_listbox.delete(index)

    # ==========================================
    # HYPERPARAMETERS: ADD, EDIT & DELETE
    # ==========================================
    def build_scrollable_hyper_tab(self):
        self.hyper_canvas = tk.Canvas(self.hyper_tab, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.hyper_tab, orient="vertical", command=self.hyper_canvas.yview)
        self.scrollable_frame = tk.Frame(self.hyper_canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.hyper_canvas.configure(scrollregion=self.hyper_canvas.bbox("all"))
        )
        self.hyper_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.hyper_canvas.configure(yscrollcommand=scrollbar.set)

        # Scope wheel scrolling exclusively to Hyperparams tab so it never hijacks Canvas Zoom
        def _on_hyper_wheel(event):
            self.hyper_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.hyper_canvas.bind("<Enter>", lambda e: self.hyper_canvas.bind_all("<MouseWheel>", _on_hyper_wheel))
        self.hyper_canvas.bind("<Leave>", lambda e: self.hyper_canvas.unbind_all("<MouseWheel>"))

        stats_frame = tk.LabelFrame(self.scrollable_frame, text="Dataset Distribution", padx=10, pady=8)
        stats_frame.pack(fill="x", padx=8, pady=5)

        tk.Label(stats_frame, text="Train/Val Split Ratio:").pack(side="left")
        split_slider = tk.Scale(stats_frame, from_=0.5, to_=0.95, resolution=0.05,
                                orient="horizontal", variable=self.train_split_ratio, command=self.update_stats)
        split_slider.pack(side="left", fill="x", expand=True, padx=5)

        self.stats_lbl = tk.Label(stats_frame, text="Total: 0 | Train: 0 | Val: 0", fg="#3498db", font=("Arial", 9, "bold"))
        self.stats_lbl.pack(fill="x", pady=3)

        # Add New Hyperparameter Box
        add_frame = tk.LabelFrame(self.scrollable_frame, text="Add / Update Hyperparameter", padx=8, pady=6)
        add_frame.pack(fill="x", padx=8, pady=4)

        self.new_param_key = ttk.Combobox(add_frame, values=COMMON_HYPERPARAM_SUGGESTIONS, width=15)
        self.new_param_key.pack(side="left", padx=(0, 4))
        self.new_param_key.set("hsv_h")

        self.new_param_val = tk.Entry(add_frame, width=11)
        self.new_param_val.pack(side="left", padx=4)
        self.new_param_val.insert(0, "0.015")
        self.new_param_val.bind("<Return>", lambda e: self.add_hyperparam())

        tk.Button(add_frame, text="+ Add", bg="#27ae60", fg="white", font=("Arial", 8, "bold"),
                  command=self.add_hyperparam).pack(side="left", padx=(4, 2))
        tk.Button(add_frame, text="↺ Reset", bg="#7f8c8d", fg="white", font=("Arial", 8, "bold"),
                  command=self.reset_hyperparams).pack(side="right", padx=2)

        # Active Hyperparameters List (Editable Key, Editable Value, Delete Button)
        list_header = tk.Frame(self.scrollable_frame)
        list_header.pack(fill="x", padx=12, pady=(6, 2))
        tk.Label(list_header, text="Parameter Name", font=("Arial", 8, "bold"), width=16, anchor="w").pack(side="left")
        tk.Label(list_header, text="Value", font=("Arial", 8, "bold"), width=14, anchor="w").pack(side="left", padx=(6, 0))
        tk.Label(list_header, text="Del", font=("Arial", 8, "bold"), width=4).pack(side="right")

        self.hyper_list_container = tk.Frame(self.scrollable_frame)
        self.hyper_list_container.pack(fill="x", padx=10, pady=2)

        self.rebuild_hyperparam_rows(self.train_params)

        self.hyper_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def rebuild_hyperparam_rows(self, params_dict):
        for row in self.hyper_rows:
            row["row_frame"].destroy()
        self.hyper_rows.clear()

        for k, v in params_dict.items():
            self._insert_hyperparam_row(k, v)

        self.scrollable_frame.update_idletasks()
        self.hyper_canvas.configure(scrollregion=self.hyper_canvas.bbox("all"))

    def _insert_hyperparam_row(self, key_str, val_str):
        row_frame = tk.Frame(self.hyper_list_container)
        row_frame.pack(fill="x", pady=2)

        key_var = tk.StringVar(value=str(key_str))
        val_var = tk.StringVar(value=str(val_str))

        key_entry = tk.Entry(row_frame, textvariable=key_var, width=17, font=("Consolas", 9))
        key_entry.pack(side="left", padx=(0, 6))

        val_entry = tk.Entry(row_frame, textvariable=val_var, width=15, font=("Consolas", 9))
        val_entry.pack(side="left", padx=(0, 6))

        row_record = {"key_var": key_var, "val_var": val_var, "row_frame": row_frame}

        del_btn = tk.Button(
            row_frame,
            text="✕",
            bg="#c0392b",
            fg="white",
            font=("Arial", 8, "bold"),
            width=3,
            command=lambda r=row_record: self.delete_hyperparam(r)
        )
        del_btn.pack(side="right")

        self.hyper_rows.append(row_record)

    def add_hyperparam(self):
        k = self.new_param_key.get().strip()
        v = self.new_param_val.get().strip()
        if not k:
            return messagebox.showwarning("Warning", "Enter a hyperparameter name first.")
        if v == "":
            return messagebox.showwarning("Warning", f"Enter a value for '{k}'.")

        # If parameter already exists, update its value in place
        for row in self.hyper_rows:
            if row["key_var"].get().strip() == k:
                row["val_var"].set(v)
                self.log(f"Updated hyperparameter: {k} = {v}")
                return

        self._insert_hyperparam_row(k, v)
        self.scrollable_frame.update_idletasks()
        self.hyper_canvas.configure(scrollregion=self.hyper_canvas.bbox("all"))
        self.hyper_canvas.yview_moveto(1.0)
        self.log(f"Added hyperparameter: {k} = {v}")

    def delete_hyperparam(self, row_record):
        k = row_record["key_var"].get().strip()
        if row_record in self.hyper_rows:
            self.hyper_rows.remove(row_record)
        row_record["row_frame"].destroy()
        self.scrollable_frame.update_idletasks()
        self.hyper_canvas.configure(scrollregion=self.hyper_canvas.bbox("all"))
        if k:
            self.log(f"Removed hyperparameter: {k}")

    def reset_hyperparams(self):
        if messagebox.askyesno("Reset Hyperparameters", "Restore default YOLO hyperparameters?"):
            self.rebuild_hyperparam_rows(DEFAULT_TRAIN_PARAMS)
            self.log("Hyperparameters reset to defaults.")

    def update_stats(self, *args):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return
        total_count = 0
        for iid in selected_iids:
            actual_idx = int(self.task_tree.item(iid)['values'][0])
            task_path = APP_ROOT / self.tasks[actual_idx]['path']
            img_dir = task_path / "images"
            if img_dir.exists():
                for ext in ["*.jpg", "*.jpeg", "*.png"]:
                    total_count += len(list(img_dir.glob(ext)))

        ratio = self.train_split_ratio.get()
        train_count = int(total_count * ratio)
        self.stats_lbl.config(text=f"Total: {total_count} | Train: {train_count} | Val: {total_count - train_count}")

    def save_boxes(self):
        if not self.image_list or not self.training_session_path:
            return
        img_p = self.image_list[self.current_img_idx]
        dw, dh = 1.0 / self.base_w, 1.0 / self.base_h

        labels_dir = self.training_session_path / "labels"
        os.makedirs(labels_dir, exist_ok=True)
        txt_p = labels_dir / f"{img_p.stem}.txt"

        with open(txt_p, 'w', encoding='utf-8') as f:
            for cls, x1, y1, x2, y2 in self.boxes:
                cx, cy = ((x1 + x2) / 2.0) * dw, ((y1 + y2) / 2.0) * dh
                nw, nh = abs(x2 - x1) * dw, abs(y2 - y1) * dh
                cx, cy = max(0, min(cx, 1)), max(0, min(cy, 1))
                nw, nh = max(0, min(nw, 1)), max(0, min(nh, 1))
                f.write(f"{int(cls)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        if self.is_dirty:
            selected = self.task_tree.selection()
            if selected:
                idx = int(self.task_tree.item(selected[0])['values'][0])
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                self.tasks[idx]['edited'] = now_str
                self.save_json()
                self.task_tree.set(selected[0], column="edited", value=now_str)
            self.is_dirty = False

    def save_json(self):
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.tasks, f, indent=4)

    def update_active_class(self, event):
        self.current_class_id.set(int(self.cls_dropdown.get().split(":")[0]))

    def on_button_press(self, event):
        if not self.orig_pil_img:
            return
        self.save_snapshot()

        # Check resize handles in canvas space (always 10px hit target regardless of zoom)
        for i, (cls, x1, y1, x2, y2) in enumerate(self.boxes):
            _, cy1 = self.img_to_canvas(min(x1, x2), min(y1, y2))
            cx2, cy2 = self.img_to_canvas(max(x1, x2), max(y1, y2))
            if abs(event.x - cx2) < 10 and abs(event.y - cy2) < 10:
                self.selected_box_idx, self.resizing = i, True
                return

        self.start_cx, self.start_cy = event.x, event.y
        self.drawing_box = self.editor_canvas.create_rectangle(
            self.start_cx, self.start_cy, event.x, event.y, outline="cyan", width=2
        )

    def on_move_press(self, event):
        self.mouse_in_canvas = True
        self.last_mouse_pos = (event.x, event.y)

        if self.resizing:
            ix, iy = self.canvas_to_img(event.x, event.y)
            ix = max(0.0, min(ix, float(self.base_w)))
            iy = max(0.0, min(iy, float(self.base_h)))
            cls, x1, y1, _, _ = self.boxes[self.selected_box_idx]
            self.boxes[self.selected_box_idx] = [cls, x1, y1, ix, iy]
            self.redraw()
        elif self.drawing_box:
            self.editor_canvas.coords(self.drawing_box, self.start_cx, self.start_cy, event.x, event.y)

        self.update_crosshair(event.x, event.y)

    def on_button_release(self, event):
        if self.resizing:
            self.resizing = False
            cls, x1, y1, x2, y2 = self.boxes[self.selected_box_idx]
            self.boxes[self.selected_box_idx] = [cls, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            self.is_dirty = True
            self.redraw()
            self.save_boxes()
        elif self.drawing_box:
            self.editor_canvas.delete(self.drawing_box)
            self.drawing_box = None

            ix1, iy1 = self.canvas_to_img(self.start_cx, self.start_cy)
            ix2, iy2 = self.canvas_to_img(event.x, event.y)

            ix1 = max(0.0, min(ix1, float(self.base_w)))
            iy1 = max(0.0, min(iy1, float(self.base_h)))
            ix2 = max(0.0, min(ix2, float(self.base_w)))
            iy2 = max(0.0, min(iy2, float(self.base_h)))

            screen_w = abs(event.x - self.start_cx)
            screen_h = abs(event.y - self.start_cy)

            if screen_w > 5 and screen_h > 5 and abs(ix2 - ix1) > 1 and abs(iy2 - iy1) > 1:
                self.boxes.append([
                    self.current_class_id.get(),
                    min(ix1, ix2), min(iy1, iy2),
                    max(ix1, ix2), max(iy1, iy2)
                ])
                self.is_dirty = True
                self.redraw()
                self.save_boxes()
            else:
                self.redraw()

        self.update_crosshair(event.x, event.y)

    def on_right_click(self, event):
        if not self.orig_pil_img:
            return
        self.save_snapshot()
        ix, iy = self.canvas_to_img(event.x, event.y)
        for i, (cls, x1, y1, x2, y2) in enumerate(self.boxes):
            if min(x1, x2) <= ix <= max(x1, x2) and min(y1, y2) <= iy <= max(y1, y2):
                self.boxes.pop(i)
                self.is_dirty = True
                self.redraw()
                self.save_boxes()
                return

    def redraw(self):
        self.editor_canvas.delete("box")
        for i, (cls, x1, y1, x2, y2) in enumerate(self.boxes):
            cx1, cy1 = self.img_to_canvas(min(x1, x2), min(y1, y2))
            cx2, cy2 = self.img_to_canvas(max(x1, x2), max(y1, y2))

            color = self.class_colors[int(cls) % len(self.class_colors)]
            self.editor_canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=color, width=2, tags="box")

            h_size = 5
            self.editor_canvas.create_rectangle(
                cx2 - h_size, cy2 - h_size, cx2 + h_size, cy2 + h_size,
                fill="white", outline="black", tags="box"
            )

            cls_name = self.class_names.get(int(cls), f"Class {int(cls)}")
            self.editor_canvas.create_text(
                cx1, cy1 - 8, text=f"{cls_name}",
                fill=color, tags="box", anchor="sw", font=("Arial", 10, "bold")
            )

        if self.mouse_in_canvas:
            self.editor_canvas.tag_raise("crosshair")

    def start_training(self):
        selected_iids = self.task_tree.selection()
        if not selected_iids:
            return messagebox.showwarning("!", "Select one or more tasks.")

        model_pt = self.model_path.get()
        cleaned_params = {}
        auto_rect = False

        for row in self.hyper_rows:
            k = row["key_var"].get().strip()
            val = row["val_var"].get().strip()
            if not k:
                continue

            if k == "device" and "," in val:
                cleaned_params[k] = val
            elif k == "imgsz":
                raw_dims = val.strip("[]() ")
                if "," in raw_dims:
                    try:
                        dims = [int(float(x.strip())) for x in raw_dims.split(",") if x.strip()]
                        cleaned_params["imgsz"] = max(dims)
                        auto_rect = True
                    except ValueError:
                        return messagebox.showerror("Invalid imgsz", f"Could not parse imgsz: '{val}'")
                else:
                    try:
                        cleaned_params["imgsz"] = int(float(raw_dims))
                    except ValueError:
                        return messagebox.showerror("Invalid imgsz", f"Could not parse imgsz: '{val}'")
            elif val.lower() == "true":
                cleaned_params[k] = True
            elif val.lower() == "false":
                cleaned_params[k] = False
            else:
                try:
                    cleaned_params[k] = float(val) if "." in val else int(val)
                except ValueError:
                    cleaned_params[k] = val

        if auto_rect:
            cleaned_params["rect"] = True
            self.log(f"Rectangular resolution requested: configured imgsz={cleaned_params['imgsz']}, rect=True")

        cleaned_params["model_dir"] = self.model_dir.get()

        task_data = []
        for iid in selected_iids:
            actual_idx = int(self.task_tree.item(iid)['values'][0])
            task = self.tasks[actual_idx]
            p = str((APP_ROOT / task['path']).absolute())
            w = int(task.get('weight', 1))
            task_data.append((p, w))

        # Dynamic routing: handles compiled executable and normal Python dev runs
        if getattr(sys, 'frozen', False):
            cmd = [
                sys.executable,
                "--train-worker",
                model_pt,
                json.dumps(task_data),
                json.dumps(cleaned_params),
                str(self.train_split_ratio.get())
            ]
        else:
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--train-worker",
                model_pt,
                json.dumps(task_data),
                json.dumps(cleaned_params),
                str(self.train_split_ratio.get())
            ]

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"

        self.train_proc = subprocess.Popen(cmd, env=env)
        self.log(f"Training started (Standalone Mode). Output target: /model/<date>/run-N. PID: {self.train_proc.pid}")
        self.train_btn.config(state="disabled", text="⌛ Training...")
        threading.Thread(target=self._monitor_training, daemon=True).start()

    def _monitor_training(self):
        while self.train_proc and self.train_proc.poll() is None:
            time.sleep(1)
        self.root.after(0, self._finalize_training_state)

    def _finalize_training_state(self):
        self.train_btn.config(state="normal", text="🔥 START TRAINING")
        self.train_proc = None
        self.log("Training engine finished.")

    def stop_training(self):
        if self.train_proc and self.train_proc.poll() is None:
            if messagebox.askyesno("Confirm", "Stop training?"):
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(self.train_proc.pid)])
                self.train_proc = None
                self._finalize_training_state()
                self.log("Training terminated.")

    def autolabel_current_view(self):
        if not self.image_list:
            return messagebox.showwarning("!", "No image loaded to label.")
        model_p = self.autolabel_model_path.get()
        if not model_p or not os.path.exists(model_p):
            return messagebox.showerror("Error", "Select a valid Inference Model (.pt).")

        try:
            self.save_snapshot()
            img_path = self.image_list[self.current_img_idx]
            self.log(f"Running spot-labeling on: {img_path.name}")

            model = YOLO(model_p)
            results = model.predict(source=str(img_path), conf=0.45, save=False)[0]

            self.boxes = []
            updated_classes = False

            for box in results.boxes:
                cls = int(box.cls[0])
                # Strict filtering: ignore any class ID not defined in this task
                if cls not in self.class_names:
                    continue

                if self.class_names[cls] == "object":
                    self.class_names[cls] = model.names.get(cls, "object")
                    updated_classes = True

                xyxy = box.xyxy[0].tolist()
                orig_h, orig_w = results.orig_shape
                scale_x = self.base_w / orig_w
                scale_y = self.base_h / orig_h

                x1, y1 = xyxy[0] * scale_x, xyxy[1] * scale_y
                x2, y2 = xyxy[2] * scale_x, xyxy[3] * scale_y
                self.boxes.append([cls, x1, y1, x2, y2])

            if updated_classes:
                self.refresh_class_dropdown()
                selected = self.task_tree.selection()
                if selected:
                    idx = int(self.task_tree.item(selected[0])['values'][0])
                    self.tasks[idx]["classes"] = {str(k): v for k, v in self.class_names.items()}
                    self.save_json()
                    if self.training_session_path:
                        self.write_data_yaml(self.training_session_path, self.class_names)

            self.is_dirty = True
            self.redraw()
            self.save_boxes()
            self.log("Spot-labeling complete.")
        except Exception as e:
            self.log(f"Spot-labeling Error: {e}")

    def load_previews(self):
        if not self.training_session_path or not self.training_session_path.exists():
            self.log("Error: Task session path not found.")
            return

        images_dir = self.training_session_path / "images"
        self.image_list = []
        if images_dir.exists():
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                self.image_list.extend(sorted(list(images_dir.glob(ext))))

        if self.image_list:
            self.current_img_idx = 0
            self.show_image()
            self.log(f"Loaded {len(self.image_list)} images from task.")
        else:
            self.orig_pil_img = None
            self.editor_canvas.delete("all")
            self.idx_lbl.config(text="0/0")
            self.log("No images found in images/ directory.")

    def show_image(self):
        if not self.image_list:
            return
        img_p = self.image_list[self.current_img_idx]

        with Image.open(img_p) as img_file:
            self.orig_pil_img = img_file.convert("RGB")

        self.base_w = 800
        self.base_h = int(self.orig_pil_img.height * (800 / self.orig_pil_img.width))
        self.zoom_level = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        if hasattr(self, "zoom_lbl"):
            self.zoom_lbl.config(text="100%")

        self.boxes = []

        txt_p = (self.training_session_path / "labels" / f"{img_p.stem}.txt")
        updated_classes = False
        if txt_p.exists():
            with open(txt_p, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        c = int(parts[0])
                        if c not in self.class_names:
                            self.class_names[c] = f"class_{c}"
                            updated_classes = True

                        c, cx, cy, nw, nh = map(float, parts)
                        x1, y1 = (cx - nw / 2) * self.base_w, (cy - nh / 2) * self.base_h
                        x2, y2 = (cx + nw / 2) * self.base_w, (cy + nh / 2) * self.base_h
                        self.boxes.append([c, x1, y1, x2, y2])

        if updated_classes:
            self.refresh_class_dropdown()
            selected = self.task_tree.selection()
            if selected:
                idx = int(self.task_tree.item(selected[0])['values'][0])
                self.tasks[idx]["classes"] = {str(k): v for k, v in self.class_names.items()}
                self.save_json()
                self.write_data_yaml(self.training_session_path, self.class_names)

        self.render_canvas()
        self.is_dirty = False
        self.idx_lbl.config(text=f"{self.current_img_idx+1}/{len(self.image_list)}")

    def next_img(self):
        if self.current_img_idx < len(self.image_list) - 1:
            self.save_boxes()
            self.current_img_idx += 1
            self.show_image()

    def prev_img(self):
        if self.current_img_idx > 0:
            self.save_boxes()
            self.current_img_idx -= 1
            self.show_image()

    def browse_model(self):
        init_dir = self.model_dir.get() if Path(self.model_dir.get()).exists() else None
        p = filedialog.askopenfilename(initialdir=init_dir, filetypes=[("YOLO Model", "*.pt")])
        if p:
            self.model_path.set(p)
            self.log(f"Base training model set to: {Path(p).name}")

    def browse_autolabel_model(self):
        init_dir = self.model_dir.get() if Path(self.model_dir.get()).exists() else None
        p = filedialog.askopenfilename(initialdir=init_dir, filetypes=[("YOLO Model", "*.pt")])
        if p:
            self.autolabel_model_path.set(p)
            self.log(f"Inference model set to: {Path(p).name}")

    def browse_videos(self):
        paths = filedialog.askopenfilenames(
            filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov")]
        )
        if paths:
            for p in paths:
                if p not in self.video_files:
                    self.video_files.append(p)
                    self.v_listbox.insert(tk.END, Path(p).name)
            self.log(f"Added {len(paths)} video(s). Total in queue: {len(self.video_files)}")

    def log(self, msg):
        self.log_area.insert(tk.END, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        self.log_area.see(tk.END)

    def save_snapshot(self):
        self.undo_stack.append([list(box) for box in self.boxes])
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.boxes = self.undo_stack.pop()
            self.is_dirty = True
            self.redraw()
            self.save_boxes()
            self.log("Undo performed.")


if __name__ == "__main__":
    freeze_support()

    # Headless worker execution (runs training without spinning up a GUI)
    if len(sys.argv) > 1 and sys.argv[1] == "--train-worker":
        import torch
        from ultralytics import YOLO

        # Flush cached validation VRAM after every epoch without triggering stdout GC
        _orig_yolo_init = YOLO.__init__
        def _patched_yolo_init(self, *args, **kwargs):
            _orig_yolo_init(self, *args, **kwargs)
            def _clear_vram_cache(trainer):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.add_callback("on_fit_epoch_end", _clear_vram_cache)
        YOLO.__init__ = _patched_yolo_init

        model_pt = sys.argv[2]
        task_data = json.loads(sys.argv[3])
        params = json.loads(sys.argv[4])
        split_ratio = float(sys.argv[5])
        TrainModel.run_training_process(model_pt, task_data, params, split_ratio)
        sys.exit(0)

    # Standard execution: Launch UI
    root = tk.Tk()
    app = LabelMakerPro(root)
    root.mainloop()