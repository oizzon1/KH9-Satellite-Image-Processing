#!/usr/bin/env python3
"""KH-9 Processing Pipeline GUI — simplified batch-oriented interface.

Layout:
  - Top: pair selection + run scope + essential controls
  - Middle (tabs): Stage A | Stage B | Stage C | Stage D | Paths
  - Bottom: interactive output with stdin input bar
"""
from __future__ import annotations

import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText


REPO_ROOT = Path(__file__).resolve().parent
PIPELINE = REPO_ROOT / "KH_pipeline.py"
STAGE_D1 = REPO_ROOT / "kh_modules" / "kh_ortho_postprocessing" / "stage_d1_ortho_validation.py"
STAGE_D2 = REPO_ROOT / "kh_modules" / "kh_ortho_postprocessing" / "stage_d2_lso_tiling.py"

# Visual palette (petrol-based)
PETROL_BG = "#0D3B46"
PETROL_BG_DARK = "#082A32"
PETROL_PANEL = "#0E4653"
TEXT_MAIN = "#E9F1F7"
TEXT_MUTED = "#B8CAD4"
TEXT_STEP = "#8BAAB8"
ACCENT = "#2EC4B6"
ACCENT_DARK = "#1D8F86"
ACCENT_WARN = "#E8A838"
ACCENT_RUN = "#27AE60"
ACCENT_STOP = "#C0392B"
ACCENT_PURPLE = "#9B59B6"
ACCENT_PURPLE_HOVER = "#AF7AC5"

# Stage tracker colours
# ANSI SGR code → tkinter tag name + foreground colour.
# Covers the codes used by the pipeline's CLR_* constants.
ANSI_COLOUR_MAP: dict[int, tuple[str, str]] = {
    0:  ("ansi_reset",   ""),           # reset
    1:  ("ansi_bold",    ""),           # bold (handled via font)
    30: ("ansi_black",   "#4A4A4A"),
    31: ("ansi_red",     "#E74C3C"),
    32: ("ansi_green",   "#2ECC71"),
    33: ("ansi_yellow",  "#F1C40F"),
    34: ("ansi_blue",    "#3498DB"),
    35: ("ansi_magenta", "#9B59B6"),
    36: ("ansi_cyan",    "#1ABC9C"),
    37: ("ansi_white",   "#ECF0F1"),
}
# Regex matching a single ANSI SGR escape sequence.
_ANSI_RE = re.compile(r"\033\[([0-9;]*)m")

STAGE_PENDING = "#C0392B"      # red — not yet run
STAGE_RUNNING = "#F1C40F"      # yellow — in progress
STAGE_DONE = "#27AE60"         # green — completed
STAGE_SKIPPED = "#7F8C8D"      # grey — skipped

# Ordered list of all pipeline stages with detection patterns.
# Each tuple: (stage_id, short_label, regex matching the section() header)
PIPELINE_STAGES = [
    ("A1", "Extract TGZ",           r"Stage A1"),
    ("A2", "Build Footprints",      r"Stage A2"),
    ("A3", "Crop / Rotate",         r"Stage A3"),
    ("A4", "Build Mosaics",         r"Stage A4"),
    ("B1", "Pair Selection",        r"Stage B1"),
    ("B2", "Pair Refinement / BA",  r"Stage B2"),
    ("C1", "NITF / RPC Gen",        r"Stage C1"),
    ("C2", "RPC Refinement",        r"Stage C2"),
]


class PipelineGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("KH-9 Processing Pipeline")
        self.root.geometry("1280x780")
        self.root.minsize(900, 560)
        self.root.configure(bg=PETROL_BG)

        self.proc: subprocess.Popen[str] | None = None
        self.out_q: queue.Queue[str] = queue.Queue()
        self._run_start: float | None = None

        self._build_vars()
        self._resolve_fonts()
        self._setup_style()
        self._build_ui()
        self._set_scope_preset(self.scope_var.get())
        self._refresh_command_preview()

    # ------------------------------------------------------------------
    # Variables
    # ------------------------------------------------------------------

    def _build_vars(self) -> None:
        self.python_bin = tk.StringVar(value=sys.executable)
        self.mode_var = tk.StringVar(value="mosaic")
        self.scope_var = tk.StringVar(value="Full pipeline")

        self.img1_var = tk.StringVar(value="")
        self.img2_var = tk.StringVar(value="")

        # General
        self.resume_var = tk.BooleanVar(value=True)
        self.dry_run_var = tk.BooleanVar(value=False)

        # Stage skip flags
        self.skip_pre_var = tk.BooleanVar(value=False)
        self.skip_proc_var = tk.BooleanVar(value=False)
        self.skip_post_var = tk.BooleanVar(value=False)

        # Stage B
        self.use_gcp_var = tk.BooleanVar(value=False)
        self.post_translate_var = tk.BooleanVar(value=False)
        self.use_dem2gcp_var = tk.BooleanVar(value=False)
        self.processing_srs_var = tk.StringVar(value="")

        # Stage C
        self.no_rpc_refine_var = tk.BooleanVar(value=False)
        self.rpc_order_var = tk.StringVar(value="1")
        self.aoi_path_var = tk.StringVar(value="")
        self.aoi_overlap_m_var = tk.StringVar(value="3000")
        self.tile_F_cam_var = tk.BooleanVar(value=True)
        self.tile_A_cam_var = tk.BooleanVar(value=False)

        # GCP Picker
        self.gcp_basemap_var = tk.StringVar(value="ESRI WorldImagery")
        self.gcp_custom_basemap_var = tk.StringVar(value="")
        self.gcp_dem_var = tk.StringVar(value="")

        # Stage D
        self.d1_orthos_dir_var = tk.StringVar(value="/mnt/d/Work/KH9_BaseMaps_GR/Orthos")
        self.d1_out_dir_var = tk.StringVar(value="/mnt/d/Work/KH9_BaseMaps_GR/kh_refined_ortho_QC")
        self.d1_basemap_var = tk.StringVar(value="")
        self.d1_expected_epsg_var = tk.StringVar(value="2100")
        self.d1_compute_ce90_var = tk.BooleanVar(value=True)

        self.d2_aoi_path_var = tk.StringVar(value="")
        self.d2_lso_scheme_var = tk.StringVar(
            value=str(REPO_ROOT / "data" / "aux_files" / "LSO_Tile_Scheme" / "LSO_EGSA.shp")
        )
        self.d2_out_dir_var = tk.StringVar(
            value="/mnt/d/Work/KH9_BaseMaps_GR/Deliverable_Tiles_LSO_Scheme"
        )
        self.d2_target_epsg_var = tk.StringVar(value="2100")
        self.d2_jp2_quality_var = tk.StringVar(value="25")
        self.d2_overwrite_var = tk.BooleanVar(value=False)

        # Paths (only the ones a user may actually need to change)
        self.source_dem_var = tk.StringVar(value="")
        self.pair_config_var = tk.StringVar(
            value=str(REPO_ROOT / "data" / "aux_files" / "pair_config.yaml")
        )
        self.final_nitf_root_var = tk.StringVar(
            value="/mnt/d/Work/KH9_BaseMaps_GR/NITFs"
        )
        self.gcp_dir_var = tk.StringVar(
            value=str(REPO_ROOT / "data" / "aux_files" / "GCPs")
        )

        # Extra args for anything not exposed
        self.extra_args_var = tk.StringVar(value="")
        self.cmd_preview_var = tk.StringVar(value="")

    # ------------------------------------------------------------------
    # Fonts / Style
    # ------------------------------------------------------------------

    def _resolve_fonts(self) -> None:
        fixed = tkfont.nametofont("TkFixedFont")
        default_fam = fixed.cget("family")
        sz = int(fixed.cget("size"))
        preferred = [
            "JetBrains Mono", "Cascadia Code", "Fira Code",
            "Source Code Pro", "Ubuntu Mono", "Consolas",
            "DejaVu Sans Mono", default_fam,
        ]
        available = {name.lower(): name for name in tkfont.families()}
        fam = default_fam
        for cand in preferred:
            if cand.lower() in available:
                fam = available[cand.lower()]
                break
        self.font_base = (fam, sz)
        self.font_title = (fam, sz, "bold")
        self.font_small = (fam, max(sz - 1, 8))

    def _setup_style(self) -> None:
        self.style = ttk.Style(self.root)
        try:
            themes = set(self.style.theme_names())
            self.style.theme_use("plastique" if "plastique" in themes else "clam")
        except Exception:
            pass

        self.style.configure(".", background=PETROL_BG, foreground=TEXT_MAIN, font=self.font_base)
        self.style.configure("App.TFrame", background=PETROL_BG)
        self.style.configure("Panel.TFrame", background=PETROL_PANEL)

        self.style.configure("App.TLabel", background=PETROL_BG, foreground=TEXT_MAIN, font=self.font_base)
        self.style.configure("Panel.TLabel", background=PETROL_PANEL, foreground=TEXT_MAIN, font=self.font_base)
        self.style.configure("Step.TLabel", background=PETROL_PANEL, foreground=TEXT_STEP, font=self.font_small)
        self.style.configure("Muted.TLabel", background=PETROL_BG, foreground=TEXT_MUTED, font=self.font_small)
        self.style.configure("Status.TLabel", background=PETROL_BG_DARK, foreground=ACCENT, font=self.font_base, padding=4)

        self.style.configure("App.TLabelframe", background=PETROL_BG, bordercolor=ACCENT, relief="groove")
        self.style.configure("App.TLabelframe.Label", background=PETROL_BG, foreground=ACCENT, font=self.font_title)
        self.style.configure("Panel.TLabelframe", background=PETROL_PANEL, bordercolor=ACCENT, relief="groove")
        self.style.configure("Panel.TLabelframe.Label", background=PETROL_PANEL, foreground=ACCENT, font=self.font_title)

        self.style.configure("App.TButton", background=ACCENT_DARK, foreground=TEXT_MAIN, padding=6, borderwidth=1)
        self.style.map("App.TButton", background=[("active", ACCENT)])
        self.style.configure("Run.TButton", background=ACCENT_RUN, foreground=TEXT_MAIN, padding=8, borderwidth=1)
        self.style.map("Run.TButton", background=[("active", "#2ECC71")])
        self.style.configure("Stop.TButton", background=ACCENT_STOP, foreground=TEXT_MAIN, padding=8, borderwidth=1)
        self.style.map("Stop.TButton", background=[("active", "#E74C3C")])
        self.style.configure("GCP.TButton", background=ACCENT_PURPLE, foreground=TEXT_MAIN, padding=6, borderwidth=1)
        self.style.map("GCP.TButton", background=[("active", ACCENT_PURPLE_HOVER)])
        self.style.configure("D.TButton", background=ACCENT_PURPLE, foreground=TEXT_MAIN, padding=6, borderwidth=1)
        self.style.map("D.TButton", background=[("active", ACCENT_PURPLE_HOVER)])

        self.style.configure("App.TEntry", fieldbackground=PETROL_BG_DARK, foreground=TEXT_MAIN)
        self.style.configure(
            "App.TCombobox",
            fieldbackground=PETROL_BG_DARK, foreground=TEXT_MAIN,
            background=PETROL_BG_DARK, arrowcolor=TEXT_MAIN,
        )
        self.style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", PETROL_BG_DARK), ("!disabled", PETROL_BG_DARK)],
            foreground=[("readonly", TEXT_MAIN), ("!disabled", TEXT_MAIN)],
            background=[("readonly", PETROL_BG_DARK), ("!disabled", PETROL_BG_DARK)],
            selectbackground=[("readonly", ACCENT_DARK)],
            selectforeground=[("readonly", TEXT_MAIN)],
        )
        self.style.configure("App.TNotebook", background=PETROL_BG, borderwidth=0)
        self.style.configure("App.TNotebook.Tab", background=PETROL_BG_DARK, foreground=TEXT_MUTED, padding=(12, 5))
        self.style.map("App.TNotebook.Tab", background=[("selected", PETROL_PANEL)], foreground=[("selected", TEXT_MAIN)])

        self.root.option_add("*TCombobox*Listbox.background", PETROL_BG_DARK)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT_MAIN)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DARK)
        self.root.option_add("*TCombobox*Listbox.selectForeground", TEXT_MAIN)

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, style="App.TFrame", padding=8)
        top.pack(fill=tk.BOTH, expand=True)

        # ── Row 1: Pair + Scope (left) | GCP Picker (right) ────────
        top_row = ttk.Frame(top, style="App.TFrame")
        top_row.pack(fill=tk.X, pady=(0, 4))

        # Left: pair selection + scope
        pair_frame = ttk.LabelFrame(top_row, text="Pair Selection", style="App.TLabelframe", padding=8)
        pair_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        r = 0
        ttk.Label(pair_frame, text="img1 (F-cam)", style="App.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(pair_frame, textvariable=self.img1_var, width=32, style="App.TEntry").grid(row=r, column=1, sticky="we", padx=4, pady=2)
        ttk.Button(pair_frame, text="Browse", style="App.TButton", command=lambda: self._pick_image_id(self.img1_var)).grid(row=r, column=2, padx=4, pady=2)
        ttk.Label(pair_frame, text="img2 (A-cam)", style="App.TLabel").grid(row=r, column=3, sticky="w", padx=(12, 4), pady=2)
        ttk.Entry(pair_frame, textvariable=self.img2_var, width=32, style="App.TEntry").grid(row=r, column=4, sticky="we", padx=4, pady=2)
        ttk.Button(pair_frame, text="Browse", style="App.TButton", command=lambda: self._pick_image_id(self.img2_var)).grid(row=r, column=5, padx=4, pady=2)
        r += 1

        ttk.Label(pair_frame, text="Run scope", style="App.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        scope_cb = ttk.Combobox(
            pair_frame, textvariable=self.scope_var,
            values=[
                "Full pipeline",
                "Preprocess only (A)",
                "Process + Postprocess (B+C)",
                "Postprocess only (C)",
                "Regenerate NITFs (C1 only)",
                "RPC refinement only (C2 only)",
                "Custom",
            ],
            state="readonly", width=32, style="App.TCombobox",
        )
        scope_cb.grid(row=r, column=1, sticky="w", padx=4, pady=2)
        scope_cb.bind("<<ComboboxSelected>>", lambda _e: self._set_scope_preset(self.scope_var.get()))

        ttk.Label(pair_frame, text="Mode", style="App.TLabel").grid(row=r, column=3, sticky="w", padx=(12, 4), pady=2)
        mode_cb = ttk.Combobox(pair_frame, textvariable=self.mode_var, values=["mosaic", "tile"], state="readonly", width=12, style="App.TCombobox")
        mode_cb.grid(row=r, column=4, sticky="w", padx=4, pady=2)
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_command_preview())

        pair_frame.columnconfigure(1, weight=1)
        pair_frame.columnconfigure(4, weight=1)

        # Right: GCP Picker panel
        gcp_frame = ttk.LabelFrame(top_row, text="GCP Picker", style="App.TLabelframe", padding=8)
        gcp_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))

        ttk.Button(
            gcp_frame, text="Launch GCP Picker", style="GCP.TButton",
            command=self._run_gcp_picker,
        ).grid(row=0, column=0, columnspan=3, sticky="we", padx=4, pady=(0, 6))

        ttk.Label(gcp_frame, text="Basemap", style="App.TLabel").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        basemap_cb = ttk.Combobox(
            gcp_frame, textvariable=self.gcp_basemap_var,
            values=["ESRI WorldImagery", "Custom raster..."],
            state="readonly", width=22, style="App.TCombobox",
        )
        basemap_cb.grid(row=1, column=1, columnspan=2, sticky="w", padx=4, pady=2)
        basemap_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_gcp_basemap_change())

        self.gcp_custom_entry = ttk.Entry(gcp_frame, textvariable=self.gcp_custom_basemap_var, width=22, style="App.TEntry")
        self.gcp_custom_entry.grid(row=2, column=1, sticky="we", padx=4, pady=2)
        self.gcp_custom_entry.grid_remove()
        self.gcp_custom_browse = ttk.Button(
            gcp_frame, text="...", style="App.TButton",
            command=lambda: self._pick_file(self.gcp_custom_basemap_var),
        )
        self.gcp_custom_browse.grid(row=2, column=2, padx=4, pady=2)
        self.gcp_custom_browse.grid_remove()

        # DEM picker (optional — if empty, gcp_picker uses default from data/dem/)
        ttk.Label(gcp_frame, text="DEM", style="App.TLabel").grid(row=3, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(gcp_frame, textvariable=self.gcp_dem_var, width=22, style="App.TEntry").grid(
            row=3, column=1, sticky="we", padx=4, pady=2,
        )
        ttk.Button(
            gcp_frame, text="Browse", style="App.TButton",
            command=lambda: self._pick_file(self.gcp_dem_var),
        ).grid(row=3, column=2, padx=4, pady=2)

        ttk.Button(
            gcp_frame, text="Clear Cache", style="App.TButton",
            command=self._clear_gcp_picker_cache,
        ).grid(row=4, column=2, sticky="e", padx=4, pady=(4, 0))

        # ── Row 2: Stage tabs ────────────────────────────────────────
        notebook = ttk.Notebook(top, style="App.TNotebook")
        notebook.pack(fill=tk.X, pady=(0, 4))

        tab_a = ttk.Frame(notebook, style="Panel.TFrame", padding=10)
        tab_b = ttk.Frame(notebook, style="Panel.TFrame", padding=10)
        tab_c = ttk.Frame(notebook, style="Panel.TFrame", padding=10)
        tab_d = ttk.Frame(notebook, style="Panel.TFrame", padding=0)
        tab_paths = ttk.Frame(notebook, style="Panel.TFrame", padding=10)
        notebook.add(tab_a, text="A - Preprocessing")
        notebook.add(tab_b, text="B - Stereo / BA")
        notebook.add(tab_c, text="C - NITF / RPC")
        notebook.add(tab_d, text="D - Ortho QC / Tiling")
        notebook.add(tab_paths, text="Paths")

        self._build_tab_a(tab_a)
        self._build_tab_b(tab_b)
        self._build_tab_c(tab_c)
        tab_d_inner = self._make_scrollable_tab(tab_d)
        self._build_tab_d(tab_d_inner)
        self._build_tab_paths(tab_paths)

        # ── Row 3: Command preview + action buttons ──────────────────
        cmd_frame = ttk.LabelFrame(top, text="Command", style="App.TLabelframe", padding=4)
        cmd_frame.pack(fill=tk.X, pady=(0, 4))

        cmd_row = ttk.Frame(cmd_frame, style="App.TFrame")
        cmd_row.pack(fill=tk.X)

        cmd_entry = ttk.Entry(cmd_row, textvariable=self.cmd_preview_var, style="App.TEntry")
        cmd_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 4), pady=2)

        ttk.Button(cmd_row, text="Run", style="Run.TButton", command=self._run_pipeline).pack(side=tk.LEFT, padx=2)
        ttk.Button(cmd_row, text="Stop", style="Stop.TButton", command=self._stop_pipeline).pack(side=tk.LEFT, padx=2)
        ttk.Button(cmd_row, text="Copy Cmd", style="App.TButton", command=self._copy_command).pack(side=tk.LEFT, padx=2)
        ttk.Button(cmd_row, text="Report", style="D.TButton", command=self._view_processing_report).pack(side=tk.LEFT, padx=2)
        ttk.Button(cmd_row, text="Clear", style="App.TButton", command=self._clear_output).pack(side=tk.LEFT, padx=2)

        # Extra args row
        extra_row = ttk.Frame(cmd_frame, style="App.TFrame")
        extra_row.pack(fill=tk.X)
        ttk.Label(extra_row, text="Extra args:", style="App.TLabel").pack(side=tk.LEFT, padx=4)
        extra_ent = ttk.Entry(extra_row, textvariable=self.extra_args_var, style="App.TEntry")
        extra_ent.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=2)
        extra_ent.bind("<KeyRelease>", lambda _e: self._refresh_command_preview())

        # ── Row 4: Output (3/4) + Stage tracker (1/4) ────────────────
        bottom_pane = ttk.Frame(top, style="App.TFrame")
        bottom_pane.pack(fill=tk.BOTH, expand=True)

        # Left 3/4: terminal output
        out_box = ttk.LabelFrame(bottom_pane, text="Pipeline Output", style="App.TLabelframe", padding=4)
        out_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        # Interactive stdin input bar — packed FIRST (at bottom) so it is
        # always visible even when the window is small.
        input_frame = ttk.Frame(out_box, style="App.TFrame")
        input_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        ttk.Label(input_frame, text="Input:", style="App.TLabel").pack(side=tk.LEFT, padx=4)
        self.stdin_var = tk.StringVar()
        self.stdin_entry = ttk.Entry(input_frame, textvariable=self.stdin_var, style="App.TEntry")
        self.stdin_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.stdin_entry.bind("<Return>", lambda _e: self._send_stdin())
        ttk.Button(input_frame, text="Send", style="App.TButton", command=self._send_stdin).pack(side=tk.LEFT, padx=4)
        ttk.Button(input_frame, text="y", style="App.TButton", command=lambda: self._send_stdin_text("y")).pack(side=tk.LEFT, padx=2)
        ttk.Button(input_frame, text="n", style="App.TButton", command=lambda: self._send_stdin_text("n")).pack(side=tk.LEFT, padx=2)

        self.output = ScrolledText(
            out_box, wrap=tk.NONE, height=12,
            bg=PETROL_BG_DARK, fg=TEXT_MAIN,
            insertbackground=ACCENT, selectbackground=ACCENT_DARK,
            font=self.font_base, relief="flat", borderwidth=0,
        )
        self.output.pack(fill=tk.BOTH, expand=True)

        # Configure ANSI colour tags on the text widget.
        for code, (tag_name, fg) in ANSI_COLOUR_MAP.items():
            if not tag_name or tag_name == "ansi_reset":
                continue
            kwargs: dict[str, object] = {}
            if fg:
                kwargs["foreground"] = fg
            if tag_name == "ansi_bold" or code == 1:
                kwargs["font"] = (*self.font_base, "bold")
            if kwargs:
                self.output.tag_configure(tag_name, **kwargs)
        # Combined bold+colour tags (the pipeline uses "\033[1;32m" = bold+green etc.)
        for code, (tag_name, fg) in ANSI_COLOUR_MAP.items():
            if not fg:
                continue
            bold_tag = f"{tag_name}_bold"
            self.output.tag_configure(bold_tag, foreground=fg, font=(*self.font_base, "bold"))

        # Right 1/4: stage tracker panel
        self._build_stage_tracker(bottom_pane)

        # ── Status bar ───────────────────────────────────────────────
        status_bar = ttk.Frame(top, style="App.TFrame")
        status_bar.pack(fill=tk.X, pady=(2, 0))
        self.status_label = ttk.Label(status_bar, text="Idle", style="Status.TLabel")
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(
            status_bar,
            text="P. Fragkos, PhDc | NTUA/SRSE-GE/Photogrammetry Lab, 2026",
            style="Muted.TLabel", anchor="e",
        ).pack(side=tk.RIGHT)

        self.root.after(100, self._drain_output_queue)

    # ------------------------------------------------------------------
    # Stage tabs
    # ------------------------------------------------------------------

    def _make_scrollable_tab(self, parent: ttk.Frame) -> ttk.Frame:
        """Wrap tab content in a scrollable canvas for tall tabs."""
        canvas = tk.Canvas(
            parent, bg=PETROL_PANEL, highlightthickness=0, bd=0, relief="flat",
        )
        vbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, style="Panel.TFrame", padding=10)

        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_config(_event: tk.Event) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_config(event: tk.Event) -> None:
            canvas.itemconfigure(inner_id, width=event.width)

        inner.bind("<Configure>", _on_inner_config)
        canvas.bind("<Configure>", _on_canvas_config)
        canvas.configure(yscrollcommand=vbar.set)

        # Mousewheel scrolling
        def _on_mousewheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_enter(_event: tk.Event) -> None:
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-3, "units"))
            canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(3, "units"))

        def _on_leave(_event: tk.Event) -> None:
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        canvas.bind("<Enter>", _on_enter)
        canvas.bind("<Leave>", _on_leave)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        return inner

    def _make_checkbox(self, parent: tk.Widget, text: str, var: tk.BooleanVar,
                       command: object = None) -> tk.Checkbutton:
        bg = PETROL_PANEL
        cb = tk.Checkbutton(
            parent, text=text, variable=var,
            command=command or self._on_flag_change,
            bg=bg, fg=TEXT_MAIN,
            activebackground=bg, activeforeground=TEXT_MAIN,
            selectcolor=PETROL_BG_DARK, highlightthickness=0, bd=0,
            font=self.font_base,
        )
        return cb

    def _add_step_list(self, frame: ttk.Frame, steps: list[str],
                       start_row: int, col: int = 0, colspan: int = 4) -> int:
        """Add a formatted step list (a., b., c., ...) to a frame. Returns next row."""
        for i, step_text in enumerate(steps):
            letter = chr(ord("a") + i)
            ttk.Label(
                frame,
                text=f"  {letter}.  {step_text}",
                style="Step.TLabel",
            ).grid(row=start_row + i, column=col, columnspan=colspan, sticky="w", padx=12, pady=0)
        return start_row + len(steps)

    def _build_tab_a(self, frame: ttk.Frame) -> None:
        """Stage A — Preprocessing."""
        self._make_checkbox(frame, "Skip preprocessing (reuse existing mosaics)", self.skip_pre_var).grid(
            row=0, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 8)
        )
        ttk.Label(frame, text="Processing chain:", style="Panel.TLabel").grid(
            row=1, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 2)
        )
        self._add_step_list(frame, [
            "Extract raw .tgz archives to individual subsets",
            "Crop and rotate subsets (correct film orientation)",
            "Build full-resolution mosaics from cropped subsets",
            "Build sub16 downsampled mosaics for stereo processing",
            "Generate initial footprints from image metadata",
            "Auto-pair selection based on overlap (writes pair_config.yaml)",
        ], start_row=2)

    def _build_tab_b(self, frame: ttk.Frame) -> None:
        """Stage B — Stereo processing / BA."""
        r = 0
        self._make_checkbox(frame, "Skip processing (reuse existing cameras)", self.skip_proc_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 2)
        )
        r += 1
        self._make_checkbox(frame, "Use measured GCPs in BA (from GCP dir)", self.use_gcp_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=2
        )
        r += 1
        self._make_checkbox(frame, "Post-translate cameras (shift via GCPs for absolute positioning)", self.post_translate_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=2
        )
        r += 1
        self._make_checkbox(frame, "Use dem2gcp dense GCPs (stereo between BA passes)", self.use_dem2gcp_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=2
        )
        r += 1
        ttk.Label(frame, text="Processing SRS", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(frame, textvariable=self.processing_srs_var, width=16, style="App.TEntry").grid(row=r, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(frame, text="EPSG code (e.g. 2100) — empty = auto", style="Panel.TLabel").grid(row=r, column=2, sticky="w", padx=4, pady=2)
        r += 1
        ttk.Label(frame, text="Source DEM", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(frame, textvariable=self.source_dem_var, width=60, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(frame, text="Browse", style="App.TButton", command=lambda: self._pick_file(self.source_dem_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1

        # Separator
        ttk.Separator(frame, orient="horizontal").grid(row=r, column=0, columnspan=4, sticky="we", padx=4, pady=6)
        r += 1

        ttk.Label(frame, text="Processing chain:", style="Panel.TLabel").grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 2)
        )
        r += 1
        self._add_step_list(frame, [
            "cam_gen: generate initial cameras from corner coordinates + sample TSAI",
            "mapproject: project sub16 images onto DEM using initial cameras",
            "BA pass 1: bundle adjustment (extrinsics only) with interest point matching",
            "dem2gcp: stereo + triangulation for dense GCP extraction (if enabled)",
            "BA pass 2: bundle adjustment with intrinsics floating + dense GCPs",
            "Infer full-resolution cameras from refined sub16 cameras",
            "Generate BA quality report (.md) with convergence + residual statistics",
        ], start_row=r)
        frame.columnconfigure(2, weight=1)

    def _build_tab_c(self, frame: ttk.Frame) -> None:
        """Stage C — NITF / RPC generation + refinement."""
        r = 0
        self._make_checkbox(frame, "Skip postprocessing (no NITF generation)", self.skip_post_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 2)
        )
        r += 1
        self._make_checkbox(frame, "Skip RPC refinement (C2)", self.no_rpc_refine_var).grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=2
        )
        r += 1
        ttk.Label(frame, text="RPC refinement order", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        order_cb = ttk.Combobox(
            frame, textvariable=self.rpc_order_var,
            values=["1 - Affine", "2 - 2nd order", "3 - 3rd order"],
            state="readonly", width=18, style="App.TCombobox",
        )
        order_cb.grid(row=r, column=1, sticky="w", padx=4, pady=2)
        order_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_command_preview())
        r += 1
        ttk.Label(frame, text="AOI vector", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(frame, textvariable=self.aoi_path_var, width=60, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(frame, text="Browse", style="App.TButton", command=lambda: self._pick_file(self.aoi_path_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(frame, text="Tile overlap (m)", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(frame, textvariable=self.aoi_overlap_m_var, width=10, style="App.TEntry").grid(row=r, column=1, sticky="w", padx=4, pady=2)
        r += 1
        ttk.Label(frame, text="Create NITF from", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        _nitf_cam_frame = ttk.Frame(frame)
        _nitf_cam_frame.grid(row=r, column=1, columnspan=2, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(_nitf_cam_frame, text="F-Images", variable=self.tile_F_cam_var,
                        command=self._refresh_command_preview).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(_nitf_cam_frame, text="A-Images", variable=self.tile_A_cam_var,
                        command=self._refresh_command_preview).pack(side="left")
        r += 1
        ttk.Label(frame, text="NITF export dir", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(frame, textvariable=self.final_nitf_root_var, width=60, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(frame, text="Browse", style="App.TButton", command=lambda: self._pick_dir(self.final_nitf_root_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1

        ttk.Separator(frame, orient="horizontal").grid(row=r, column=0, columnspan=4, sticky="we", padx=4, pady=6)
        r += 1

        ttk.Label(frame, text="Processing chain:", style="Panel.TLabel").grid(
            row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 2)
        )
        r += 1
        self._add_step_list(frame, [
            "C1: Compute full-res cameras from refined sub16 cameras (pitch, ICC scaling)",
            "C1: cam2rpc — convert TSAI cameras to RPC rational polynomial model",
            "C1: Export NITF tiles with RPC00B TRE (512x512 blocking, ERDAS-compatible)",
            "C1: Generate NITF footprint shapefiles per image",
            "C2: Parse dem2gcp GCPs and convert sub16 pixel coords to NITF tile coords",
            "C2: Fit polynomial correction model (affine / 2nd / 3rd order) to GCP residuals",
            "C2: Refit RPC numerator coefficients with correction absorbed",
            "C2: Write refined NITF with updated RPC00B + export to final directory",
        ], start_row=r)
        frame.columnconfigure(2, weight=1)

    def _build_tab_d(self, frame: ttk.Frame) -> None:
        """Stage D — Ortho postprocessing (validation + LSO tiling)."""
        # ── D1: Ortho Validation ─────────────────────────────────────
        d1_frame = ttk.LabelFrame(frame, text="D1 — Ortho Validation & QC", style="Panel.TLabelframe", padding=8)
        d1_frame.pack(fill=tk.X, padx=4, pady=(0, 8))

        r = 0
        ttk.Label(d1_frame, text="Orthos directory", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d1_frame, textvariable=self.d1_orthos_dir_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d1_frame, text="Browse", style="App.TButton", command=lambda: self._pick_dir(self.d1_orthos_dir_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d1_frame, text="QC output dir", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d1_frame, textvariable=self.d1_out_dir_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d1_frame, text="Browse", style="App.TButton", command=lambda: self._pick_dir(self.d1_out_dir_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d1_frame, text="Reference basemap", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d1_frame, textvariable=self.d1_basemap_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d1_frame, text="Browse", style="App.TButton", command=lambda: self._pick_file(self.d1_basemap_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d1_frame, text="Expected EPSG", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d1_frame, textvariable=self.d1_expected_epsg_var, width=10, style="App.TEntry").grid(row=r, column=1, sticky="w", padx=4, pady=2)
        self._make_checkbox(d1_frame, "Compute CE90 (dense matching)", self.d1_compute_ce90_var, command=lambda: None).grid(
            row=r, column=2, sticky="w", padx=12, pady=2
        )
        ttk.Button(d1_frame, text="Run D1", style="D.TButton", command=self._run_d1).grid(row=r, column=3, padx=4, pady=2)
        r += 1

        ttk.Label(d1_frame, text="Steps:", style="Panel.TLabel").grid(row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 0))
        r += 1
        for i, step in enumerate([
            "Scan ortho directory for refined ortho rasters",
            "Validate CRS, pixel size, geotransform, nodata, valid fraction",
            "Compute RMSE / CE90 via dense phase-correlation matching against basemap",
            "Generate per-ortho QC report (JSON + summary)",
        ]):
            letter = chr(ord("a") + i)
            ttk.Label(d1_frame, text=f"  {letter}.  {step}", style="Step.TLabel").grid(
                row=r + i, column=0, columnspan=4, sticky="w", padx=12, pady=0
            )
        d1_frame.columnconfigure(2, weight=1)

        # ── D2: LSO Tiling ───────────────────────────────────────────
        d2_frame = ttk.LabelFrame(frame, text="D2 — LSO Delivery Tiling", style="Panel.TLabelframe", padding=8)
        d2_frame.pack(fill=tk.X, padx=4, pady=(0, 4))

        r = 0
        ttk.Label(d2_frame, text="AOI vector", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d2_frame, textvariable=self.d2_aoi_path_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d2_frame, text="Browse", style="App.TButton", command=lambda: self._pick_file(self.d2_aoi_path_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d2_frame, text="LSO scheme", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d2_frame, textvariable=self.d2_lso_scheme_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d2_frame, text="Browse", style="App.TButton", command=lambda: self._pick_file(self.d2_lso_scheme_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d2_frame, text="Output dir", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d2_frame, textvariable=self.d2_out_dir_var, width=56, style="App.TEntry").grid(row=r, column=1, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(d2_frame, text="Browse", style="App.TButton", command=lambda: self._pick_dir(self.d2_out_dir_var)).grid(row=r, column=3, padx=4, pady=2)
        r += 1
        ttk.Label(d2_frame, text="Target EPSG", style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(d2_frame, textvariable=self.d2_target_epsg_var, width=10, style="App.TEntry").grid(row=r, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(d2_frame, text="JP2 quality", style="Panel.TLabel").grid(row=r, column=2, sticky="e", padx=4, pady=2)
        ttk.Entry(d2_frame, textvariable=self.d2_jp2_quality_var, width=6, style="App.TEntry").grid(row=r, column=2, sticky="w", padx=(80, 4), pady=2)
        self._make_checkbox(d2_frame, "Overwrite", self.d2_overwrite_var, command=lambda: None).grid(
            row=r, column=2, sticky="e", padx=(0, 60), pady=2
        )
        ttk.Button(d2_frame, text="Run D2", style="D.TButton", command=self._run_d2).grid(row=r, column=3, padx=4, pady=2)
        r += 1

        ttk.Label(d2_frame, text="Steps:", style="Panel.TLabel").grid(row=r, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 0))
        r += 1
        for i, step in enumerate([
            "Intersect AOI with LSO tile scheme to find required tiles",
            "For each LSO tile: mosaic overlapping orthos, clip to tile bounds",
            "Reproject to target CRS and export as JPEG2000 deliverables",
            "Generate tile index shapefile + delivery manifest CSV",
        ]):
            letter = chr(ord("a") + i)
            ttk.Label(d2_frame, text=f"  {letter}.  {step}", style="Step.TLabel").grid(
                row=r + i, column=0, columnspan=4, sticky="w", padx=12, pady=0
            )
        d2_frame.columnconfigure(2, weight=1)

    def _build_tab_paths(self, frame: ttk.Frame) -> None:
        """Paths tab — only paths the user may need to override."""
        rows = [
            ("Pair config", self.pair_config_var, "file"),
            ("GCP directory", self.gcp_dir_var, "dir"),
            ("Python interpreter", self.python_bin, "file"),
        ]
        for r, (label, var, kind) in enumerate(rows):
            ttk.Label(frame, text=label, style="Panel.TLabel").grid(row=r, column=0, sticky="w", padx=4, pady=3)
            ent = ttk.Entry(frame, textvariable=var, width=80, style="App.TEntry")
            ent.grid(row=r, column=1, sticky="we", padx=4, pady=3)
            ent.bind("<FocusOut>", lambda _e, v=var: self._normalize_path_var(v))
            if kind == "dir":
                cmd = lambda v=var: self._pick_dir(v)
            else:
                cmd = lambda v=var: self._pick_file(v)
            ttk.Button(frame, text="Browse", style="App.TButton", command=cmd).grid(row=r, column=2, padx=4, pady=3)

        r = len(rows)
        gen_frame = ttk.LabelFrame(frame, text="General", style="Panel.TLabelframe", padding=6)
        gen_frame.grid(row=r, column=0, columnspan=3, sticky="we", padx=4, pady=8)
        self._make_checkbox(gen_frame, "Resume from checkpoints", self.resume_var).grid(row=0, column=0, sticky="w", padx=8, pady=2)
        self._make_checkbox(gen_frame, "Dry run (no execution)", self.dry_run_var).grid(row=0, column=1, sticky="w", padx=8, pady=2)

        frame.columnconfigure(1, weight=1)

    # ------------------------------------------------------------------
    # Stage tracker (right 1/4 of bottom panel)
    # ------------------------------------------------------------------

    def _build_stage_tracker(self, parent: ttk.Frame) -> None:
        """Build the stage progress panel on the right side of the output area."""
        outer = ttk.LabelFrame(parent, text="Stage Progress", style="App.TLabelframe", padding=0)
        outer.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(0, 0))

        # Scrollable canvas so the tracker works at any window height
        canvas = tk.Canvas(
            outer, bg=PETROL_BG, highlightthickness=0, bd=0, width=220,
        )
        vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        tracker = tk.Frame(canvas, bg=PETROL_BG)

        tracker_win = canvas.create_window((0, 0), window=tracker, anchor="nw")

        def _on_tracker_config(_event: tk.Event) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_config(event: tk.Event) -> None:
            canvas.itemconfigure(tracker_win, width=event.width)

        tracker.bind("<Configure>", _on_tracker_config)
        canvas.bind("<Configure>", _on_canvas_config)

        # Mouse wheel scrolling
        def _on_mousewheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_mousewheel_linux(event: tk.Event) -> None:
            if event.num == 4:
                canvas.yview_scroll(-3, "units")
            elif event.num == 5:
                canvas.yview_scroll(3, "units")

        canvas.bind("<MouseWheel>", _on_mousewheel)
        canvas.bind("<Button-4>", _on_mousewheel_linux)
        canvas.bind("<Button-5>", _on_mousewheel_linux)
        tracker.bind("<MouseWheel>", _on_mousewheel)
        tracker.bind("<Button-4>", _on_mousewheel_linux)
        tracker.bind("<Button-5>", _on_mousewheel_linux)

        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # State: {stage_id: "pending"|"running"|"done"|"skipped"}
        self._stage_states: dict[str, str] = {}
        self._stage_labels: dict[str, tk.Label] = {}
        self._stage_time_labels: dict[str, tk.Label] = {}
        self._stage_start_times: dict[str, float] = {}
        self._stage_elapsed: dict[str, float] = {}
        self._completed_stages_duration: float = 0.0
        self._tracker_canvas = canvas
        self._tracker_inner = tracker

        # Module group headers
        groups = [
            ("A - Preprocessing", ["A1", "A2", "A3", "A4"]),
            ("B - Stereo / BA", ["B1", "B2"]),
            ("C - NITF / RPC", ["C1", "C2"]),
        ]
        stage_map = {sid: label for sid, label, _ in PIPELINE_STAGES}

        row = 0
        for group_title, stage_ids in groups:
            # Group header
            hdr = tk.Label(
                tracker, text=group_title, font=self.font_title,
                bg=PETROL_BG, fg=ACCENT, anchor="w",
            )
            hdr.grid(row=row, column=0, columnspan=2, sticky="w", padx=2, pady=(6, 1))
            row += 1

            for sid in stage_ids:
                lbl = tk.Label(
                    tracker, text=f"  {sid}  {stage_map[sid]}",
                    font=self.font_base, bg=PETROL_BG, fg=STAGE_PENDING, anchor="w",
                )
                lbl.grid(row=row, column=0, sticky="w", padx=(8, 4), pady=1)

                time_lbl = tk.Label(
                    tracker, text="", font=self.font_small,
                    bg=PETROL_BG, fg=TEXT_MUTED, anchor="e", width=10,
                )
                time_lbl.grid(row=row, column=1, sticky="e", padx=(0, 4), pady=1)

                self._stage_states[sid] = "pending"
                self._stage_labels[sid] = lbl
                self._stage_time_labels[sid] = time_lbl
                row += 1

        # Separator before ETA
        ttk.Separator(tracker, orient="horizontal").grid(
            row=row, column=0, columnspan=2, sticky="we", padx=4, pady=6,
        )
        row += 1

        self._eta_stage_label = tk.Label(
            tracker, text="Stage ETA: --", font=self.font_small,
            bg=PETROL_BG, fg=TEXT_MUTED, anchor="w",
        )
        self._eta_stage_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=4, pady=1)
        row += 1

        self._eta_total_label = tk.Label(
            tracker, text="Total ETA: --", font=self.font_small,
            bg=PETROL_BG, fg=TEXT_MUTED, anchor="w",
        )
        self._eta_total_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=4, pady=1)
        row += 1

        self._elapsed_label = tk.Label(
            tracker, text="Elapsed: --", font=self.font_small,
            bg=PETROL_BG, fg=TEXT_MUTED, anchor="w",
        )
        self._elapsed_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=4, pady=1)

    def _reset_stage_tracker(self) -> None:
        """Reset all stages to pending (red) before a new run."""
        self._stage_start_times.clear()
        self._stage_elapsed.clear()
        self._completed_stages_duration = 0.0
        for sid in self._stage_states:
            self._stage_states[sid] = "pending"
            self._stage_labels[sid].configure(fg=STAGE_PENDING)
            self._stage_time_labels[sid].configure(text="")
        self._eta_stage_label.configure(text="Stage ETA: --")
        self._eta_total_label.configure(text="Total ETA: --")
        self._elapsed_label.configure(text="Elapsed: --")

    def _set_stage(self, stage_id: str, state: str) -> None:
        """Update a single stage's visual state."""
        if stage_id not in self._stage_labels:
            return
        self._stage_states[stage_id] = state
        color_map = {
            "pending": STAGE_PENDING,
            "running": STAGE_RUNNING,
            "done": STAGE_DONE,
            "skipped": STAGE_SKIPPED,
        }
        self._stage_labels[stage_id].configure(fg=color_map.get(state, STAGE_PENDING))

        if state == "running":
            self._stage_start_times[stage_id] = time.time()
        elif state == "done":
            start = self._stage_start_times.get(stage_id)
            if start is not None:
                elapsed = time.time() - start
                self._stage_elapsed[stage_id] = elapsed
                self._completed_stages_duration += elapsed
                self._stage_time_labels[stage_id].configure(text=self._fmt_dur(elapsed))

    def _mark_skipped_detected(self, stage_id: str) -> None:
        """Mark a stage as done (skipped from previous run) with grey-green."""
        if stage_id not in self._stage_labels:
            return
        self._stage_states[stage_id] = "done"
        self._stage_labels[stage_id].configure(fg=STAGE_DONE)
        self._stage_time_labels[stage_id].configure(text="(prev)")

    def _detect_stage_from_line(self, line: str) -> None:
        """Parse a pipeline output line for stage transitions."""
        # Strip ANSI colour codes for matching.
        clean = re.sub(r"\033\[[0-9;]*m", "", line)

        # Detect skipped stages (from --resume or --skip-* flags).
        # These show up as warn() messages like "Skipping Stage B2 for ..."
        # or in timing summary like "Stage A1-A4 ... [SKIPPED: mosaic exists]"
        if "SKIPPED" in clean or "Skipping Stage" in clean:
            for sid, _, pattern in PIPELINE_STAGES:
                if re.search(pattern, clean):
                    self._mark_skipped_detected(sid)
            # Handle compound skips like "Stage A1-A4" — mark all in range.
            m = re.search(r"Stage ([A-C])(\d)-\1(\d)", clean)
            if m:
                prefix = m.group(1)
                start = int(m.group(2))
                end = int(m.group(3))
                for n in range(start, end + 1):
                    self._mark_skipped_detected(f"{prefix}{n}")
            return

        # Detect "===" section headers (stage start).
        for sid, _, pattern in PIPELINE_STAGES:
            if re.search(pattern, clean):
                # Mark previous running stage as done.
                for prev_sid in self._stage_states:
                    if self._stage_states[prev_sid] == "running":
                        self._set_stage(prev_sid, "done")
                # Mark this stage as running.
                self._set_stage(sid, "running")
                # Extract current pair name if present (e.g. "Stage B2 - Pair F023_A024").
                pm = re.search(r"Pair\s+(\S+)", clean)
                if pm:
                    self._set_status(f"Pipeline running... | Pair: {pm.group(1)}")
                return

        # Detect pipeline completion.
        if "Pipeline Complete" in clean:
            for sid in self._stage_states:
                if self._stage_states[sid] == "running":
                    self._set_stage(sid, "done")

    def _update_eta(self) -> None:
        """Update ETA labels based on completed stages."""
        if self._run_start is None:
            return

        total_elapsed = time.time() - self._run_start
        self._elapsed_label.configure(text=f"Elapsed: {self._fmt_dur(total_elapsed)}")

        # Count stages.
        done_count = sum(1 for s in self._stage_states.values() if s == "done")
        remaining_count = sum(1 for s in self._stage_states.values() if s in ("pending", "running"))

        # Current stage ETA.
        running_sid = None
        for sid, state in self._stage_states.items():
            if state == "running":
                running_sid = sid
                break
        if running_sid and running_sid in self._stage_start_times:
            stage_elapsed = time.time() - self._stage_start_times[running_sid]
            # Estimate from average completed stage duration.
            if done_count > 0 and self._completed_stages_duration > 0:
                avg_stage = self._completed_stages_duration / done_count
                stage_eta = max(0.0, avg_stage - stage_elapsed)
                self._eta_stage_label.configure(text=f"Stage ETA: ~{self._fmt_dur(stage_eta)}")
            else:
                self._eta_stage_label.configure(text=f"Stage: {self._fmt_dur(stage_elapsed)}")
        else:
            self._eta_stage_label.configure(text="Stage ETA: --")

        # Total ETA.
        if done_count > 0 and self._completed_stages_duration > 0 and remaining_count > 0:
            avg_stage = self._completed_stages_duration / done_count
            total_eta = avg_stage * remaining_count
            self._eta_total_label.configure(text=f"Total ETA: ~{self._fmt_dur(total_eta)}")
        elif remaining_count == 0:
            self._eta_total_label.configure(text="Total ETA: done")
        else:
            self._eta_total_label.configure(text="Total ETA: --")

    @staticmethod
    def _fmt_dur(seconds: float) -> str:
        s = int(max(0, seconds))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h:
            return f"{h}h {m}m {sec}s"
        if m:
            return f"{m}m {sec}s"
        return f"{s}s"

    # ------------------------------------------------------------------
    # Scope presets
    # ------------------------------------------------------------------

    def _set_scope_preset(self, scope: str) -> None:
        presets = {
            "Full pipeline":                     (False, False, False, False),
            "Preprocess only (A)":               (False, True,  True,  True),
            "Process + Postprocess (B+C)":       (True,  False, False, False),
            "Postprocess only (C)":              (True,  True,  False, False),
            "Regenerate NITFs (C1 only)":        (True,  True,  False, True),
            "RPC refinement only (C2 only)":     (True,  True,  False, False),
        }
        if scope in presets:
            skip_a, skip_b, skip_c, no_rpc = presets[scope]
            self.skip_pre_var.set(skip_a)
            self.skip_proc_var.set(skip_b)
            self.skip_post_var.set(skip_c)
            self.no_rpc_refine_var.set(no_rpc)
        self._refresh_command_preview()

    def _on_flag_change(self) -> None:
        if self.scope_var.get() != "Custom":
            self.scope_var.set("Custom")
        self._refresh_command_preview()

    def _on_gcp_basemap_change(self) -> None:
        choice = self.gcp_basemap_var.get()
        if choice == "Custom raster...":
            self.gcp_custom_entry.grid()
            self.gcp_custom_browse.grid()
        else:
            self.gcp_custom_entry.grid_remove()
            self.gcp_custom_browse.grid_remove()

    # ------------------------------------------------------------------
    # Command builder (stages A-C via KH_pipeline.py)
    # ------------------------------------------------------------------

    def _build_cmd(self) -> list[str]:
        py = self._to_wsl_path(self.python_bin.get().strip()) or sys.executable
        cmd: list[str] = [py, str(PIPELINE)]

        def add(flag: str, val: str) -> None:
            v = val.strip()
            if v:
                cmd.extend([flag, v])

        cmd.extend(["--mode", self.mode_var.get().strip() or "mosaic"])
        add("--img1", self.img1_var.get())
        add("--img2", self.img2_var.get())

        add("--source-dem", self._to_wsl_path(self.source_dem_var.get()))
        add("--pair-config", self._to_wsl_path(self.pair_config_var.get()))
        add("--final-nitf-root", self._to_wsl_path(self.final_nitf_root_var.get()))
        add("--gcp-dir", self._to_wsl_path(self.gcp_dir_var.get()))
        add("--aoi-path", self._to_wsl_path(self.aoi_path_var.get()))
        add("--aoi-overlap-m", self.aoi_overlap_m_var.get())
        cmd.append("--tile-F-cam" if self.tile_F_cam_var.get() else "--no-tile-F-cam")
        cmd.append("--tile-A-cam" if self.tile_A_cam_var.get() else "--no-tile-A-cam")
        add("--processing-srs", self.processing_srs_var.get())

        order_raw = self.rpc_order_var.get().strip()
        order_num = order_raw[0] if order_raw else "1"
        add("--rpc-refinement-order", order_num)

        cmd.append("--resume" if self.resume_var.get() else "--no-resume")
        if self.skip_pre_var.get():
            cmd.append("--skip-preprocess")
        if self.skip_proc_var.get():
            cmd.append("--skip-process")
        if self.skip_post_var.get():
            cmd.append("--skip-postprocess")
        if self.no_rpc_refine_var.get():
            cmd.append("--no-rpc-refinement")
        if self.use_gcp_var.get():
            cmd.append("--use-gcp")
        if self.post_translate_var.get():
            cmd.append("--post-translate")
        if self.use_dem2gcp_var.get():
            cmd.append("--use-dem2gcp")
        if self.dry_run_var.get():
            cmd.append("--dry-run")

        extra = self.extra_args_var.get().strip()
        if extra:
            cmd.extend(shlex.split(extra))

        return cmd

    def _build_d1_cmd(self) -> list[str]:
        py = self._to_wsl_path(self.python_bin.get().strip()) or sys.executable
        cmd = [py, str(STAGE_D1)]
        cmd.extend(["--orthos-dir", self._to_wsl_path(self.d1_orthos_dir_var.get())])
        cmd.extend(["--out-dir", self._to_wsl_path(self.d1_out_dir_var.get())])
        basemap = self._to_wsl_path(self.d1_basemap_var.get())
        if basemap:
            cmd.extend(["--basemap", basemap])
        cmd.extend(["--expected-epsg", self.d1_expected_epsg_var.get().strip() or "2100"])
        if not self.d1_compute_ce90_var.get():
            cmd.append("--no-compute-ce90")
        aoi = self._to_wsl_path(self.aoi_path_var.get())
        if aoi:
            cmd.extend(["--aoi-path", aoi])
        return cmd

    def _build_d2_cmd(self) -> list[str]:
        py = self._to_wsl_path(self.python_bin.get().strip()) or sys.executable
        cmd = [py, str(STAGE_D2)]
        aoi = self._to_wsl_path(self.d2_aoi_path_var.get())
        if aoi:
            cmd.extend(["--aoi-path", aoi])
        cmd.extend(["--orthos-dir", self._to_wsl_path(self.d1_orthos_dir_var.get())])
        cmd.extend(["--lso-scheme", self._to_wsl_path(self.d2_lso_scheme_var.get())])
        cmd.extend(["--out-dir", self._to_wsl_path(self.d2_out_dir_var.get())])
        cmd.extend(["--target-epsg", self.d2_target_epsg_var.get().strip() or "2100"])
        cmd.extend(["--jp2-quality", self.d2_jp2_quality_var.get().strip() or "25"])
        if self.d2_overwrite_var.get():
            cmd.append("--overwrite")
        if self.dry_run_var.get():
            cmd.append("--dry-run")
        return cmd

    def _refresh_command_preview(self) -> None:
        self.cmd_preview_var.set(shlex.join(self._build_cmd()))

    def _copy_command(self) -> None:
        """Copy the current command preview to the system clipboard."""
        cmd_text = self.cmd_preview_var.get()
        if not cmd_text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(cmd_text)
        self._set_status("Command copied to clipboard")

    def _view_processing_report(self) -> None:
        """Show the unified processing report in a new window."""
        report_path = REPO_ROOT / "results_kh_derivatives" / "processing_report.md"
        if not report_path.is_file():
            messagebox.showinfo("No Report", f"Processing report not found:\n{report_path}")
            return
        content = report_path.read_text(encoding="utf-8", errors="replace")
        win = tk.Toplevel(self.root)
        win.title("Processing Report")
        win.geometry("900x600")
        win.configure(bg=PETROL_BG_DARK)
        txt = ScrolledText(
            win, wrap=tk.NONE, font=("Consolas", 10),
            bg=PETROL_BG_DARK, fg=TEXT_MAIN,
            insertbackground=TEXT_MAIN,
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        txt.insert(tk.END, content)
        txt.config(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Interactive stdin
    # ------------------------------------------------------------------

    def _send_stdin(self) -> None:
        text = self.stdin_var.get()
        self._send_stdin_text(text)

    def _send_stdin_text(self, text: str) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if self.proc.stdin is None:
            self._append_output("[warn] stdin not available for this process\n")
            return
        try:
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()
            self._append_output(f">>> {text}\n")
            self.stdin_var.set("")
        except OSError as exc:
            self._append_output(f"[stdin error] {exc}\n")

    # ------------------------------------------------------------------
    # File/dir pickers
    # ------------------------------------------------------------------

    def _pick_file(self, var: tk.StringVar) -> None:
        start = self._browse_initial_dir(var.get())
        p = filedialog.askopenfilename(initialdir=start)
        if p:
            var.set(self._to_wsl_path(os.path.realpath(p)))
            self._refresh_command_preview()

    def _pick_dir(self, var: tk.StringVar) -> None:
        start = self._browse_initial_dir(var.get())
        p = filedialog.askdirectory(initialdir=start)
        if p:
            var.set(self._to_wsl_path(os.path.realpath(p)))
            self._refresh_command_preview()

    def _pick_image_id(self, var: tk.StringVar) -> None:
        mosaics = str(REPO_ROOT / "data" / "images" / "mosaics")
        start = mosaics if os.path.isdir(mosaics) else self._browse_initial_dir(var.get())
        p = filedialog.askopenfilename(
            initialdir=start,
            filetypes=[("Raster files", "*.tif *.tiff *.ntf *.nitf"), ("All files", "*.*")],
        )
        if p:
            wsl_path = self._to_wsl_path(os.path.realpath(p))
            var.set(self._infer_image_id(wsl_path))
            self._refresh_command_preview()

    def _browse_initial_dir(self, current_value: str) -> str:
        browse_root = self._ensure_browse_root()
        if browse_root and os.path.isdir(browse_root):
            return browse_root
        if os.path.isdir("/mnt"):
            return "/mnt"
        return str(REPO_ROOT)

    def _ensure_browse_root(self) -> str:
        root = REPO_ROOT / ".kh_pipeline_gui_browse_root"
        root.mkdir(parents=True, exist_ok=True)

        desired: dict[str, str] = {}
        if os.path.isdir("/mnt"):
            for entry in os.scandir("/mnt"):
                if entry.is_dir(follow_symlinks=False) and re.match(r"^[A-Za-z]$", entry.name):
                    desired[entry.name.lower()] = f"/mnt/{entry.name.lower()}"
        desired["wsl"] = "/"

        existing = {p.name: p for p in root.iterdir()}
        for name, path_obj in existing.items():
            if name not in desired:
                try:
                    if path_obj.is_symlink() or path_obj.is_file():
                        path_obj.unlink()
                    elif path_obj.is_dir():
                        path_obj.rmdir()
                except Exception:
                    pass
        for name, target in desired.items():
            link_path = root / name
            try:
                if link_path.is_symlink():
                    if os.path.realpath(str(link_path)) == os.path.realpath(target):
                        continue
                    link_path.unlink()
                elif link_path.exists():
                    continue
                os.symlink(target, link_path)
            except Exception:
                pass
        return str(root)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_wsl_path(self, value: str) -> str:
        s = value.strip().strip("\"'")
        if not s:
            return s
        m = re.match(r"^([A-Za-z]):[\\/]*(.*)$", s)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace("\\", "/").lstrip("/")
            return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"
        return s

    def _infer_image_id(self, image_path: str) -> str:
        p = Path(image_path)
        name = p.name
        parent = p.parent.name
        if parent and name.startswith(parent):
            return parent
        m = re.match(r"^(D\d+C\d+-\d+[AF]\d+)", name)
        if m:
            return m.group(1)
        base = p.stem
        for delim in ("_mosaic", "_tile_", "_sub", "_"):
            if delim in base:
                return base.split(delim, 1)[0]
        return base

    def _normalize_path_var(self, var: tk.StringVar) -> None:
        original = var.get()
        normalized = self._to_wsl_path(original)
        if normalized != original:
            var.set(normalized)
            self._refresh_command_preview()

    # ------------------------------------------------------------------
    # Preflight
    # ------------------------------------------------------------------

    def _required_modules(self) -> list[tuple[str, str]]:
        return [
            ("numpy", "numpy"),
            ("osgeo", "gdal"),
            ("yaml", "PyYAML"),
            ("rasterio", "rasterio"),
            ("shapely", "shapely"),
        ]

    def _check_interpreter_requirements(self, py: str) -> tuple[bool, list[str], list[str]]:
        missing_imports: list[str] = []
        missing_install_names: list[str] = []
        for import_name, install_name in self._required_modules():
            cp = subprocess.run(
                [py, "-c", f"import {import_name}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if cp.returncode != 0:
                missing_imports.append(import_name)
                missing_install_names.append(install_name)
        return (len(missing_imports) == 0, missing_imports, missing_install_names)

    # ------------------------------------------------------------------
    # Run / Stop
    # ------------------------------------------------------------------

    def _append_output(self, text: str) -> None:
        """Insert text into the output widget, interpreting ANSI colour codes."""
        parts = _ANSI_RE.split(text)
        # parts alternates: [plain, sgr_params, plain, sgr_params, ...]
        active_tags: list[str] = []
        is_bold = False
        for i, part in enumerate(parts):
            if i % 2 == 1:
                # SGR parameter string (e.g. "1;32" or "0")
                codes = [int(c) for c in part.split(";") if c.isdigit()] if part else [0]
                for c in codes:
                    if c == 0:
                        active_tags.clear()
                        is_bold = False
                    elif c == 1:
                        is_bold = True
                    elif c in ANSI_COLOUR_MAP:
                        tag_name, fg = ANSI_COLOUR_MAP[c]
                        if fg:
                            # Use bold variant if bold flag is set.
                            active_tags = [f"{tag_name}_bold" if is_bold else tag_name]
            else:
                if part:
                    if active_tags:
                        self.output.insert(tk.END, part, tuple(active_tags))
                    else:
                        self.output.insert(tk.END, part)
        self.output.see(tk.END)

    def _launch_subprocess(self, cmd: list[str], status_label: str, reset_tracker: bool = False) -> None:
        """Common subprocess launcher for pipeline, D1, D2, GCP picker."""
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("Process running", "A process is already running. Stop it first.")
            return

        if reset_tracker:
            self._reset_stage_tracker()
            self._run_start = time.time()

        self._append_output(f"\n$ {shlex.join(cmd)}\n\n")
        self._set_status(status_label)

        try:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self.proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=True, bufsize=1, env=env,
            )
        except Exception as exc:
            messagebox.showerror("Run failed", str(exc))
            self._set_status("Idle")
            return

        threading.Thread(target=self._reader_thread, daemon=True).start()

    def _run_pipeline(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("Pipeline running", "A pipeline process is already running.")
            return
        if not PIPELINE.is_file():
            messagebox.showerror("Missing script", f"Cannot find {PIPELINE}")
            return

        cmd = self._build_cmd()
        py = cmd[0]

        self._append_output(f"[preflight] checking requirements: {py}\n")
        ok, missing_imports, missing_install_names = self._check_interpreter_requirements(py)
        if not ok:
            self._append_output("[preflight] missing modules:\n")
            for m in missing_imports:
                self._append_output(f"  - {m}\n")
            self._append_output(f"  Install: {py} -m pip install {' '.join(set(missing_install_names))}\n")
            if "osgeo" in missing_imports:
                self._append_output("  (for gdal prefer: conda install -c conda-forge gdal)\n")
            self._append_output("[preflight] cancelled.\n\n")
            messagebox.showwarning("Missing requirements", "See output for install commands.")
            return

        self.cmd_preview_var.set(shlex.join(cmd))
        self._launch_subprocess(cmd, "Pipeline running...", reset_tracker=True)

    def _run_d1(self) -> None:
        if not STAGE_D1.is_file():
            messagebox.showerror("Missing script", f"Cannot find {STAGE_D1}")
            return
        cmd = self._build_d1_cmd()
        self._launch_subprocess(cmd, "D1 Ortho Validation running...")

    def _run_d2(self) -> None:
        if not STAGE_D2.is_file():
            messagebox.showerror("Missing script", f"Cannot find {STAGE_D2}")
            return
        aoi = self._to_wsl_path(self.d2_aoi_path_var.get())
        if not aoi:
            messagebox.showwarning("Missing AOI", "D2 requires an AOI vector. Set it in the D2 section.")
            return
        cmd = self._build_d2_cmd()
        self._launch_subprocess(cmd, "D2 LSO Tiling running...")

    def _run_gcp_picker(self) -> None:
        gcp_picker = REPO_ROOT / "gcp_picker.py"
        if not gcp_picker.is_file():
            messagebox.showerror("Missing script", f"Cannot find {gcp_picker}")
            return

        img1 = self._infer_image_id(self._to_wsl_path(self.img1_var.get().strip()))
        img2 = self._infer_image_id(self._to_wsl_path(self.img2_var.get().strip()))

        # Ensure F-camera is img1 if both are given
        if img1 and img2:
            if re.search(r"F\d+$", img2) and re.search(r"A\d+$", img1):
                img1, img2 = img2, img1

        py = self._to_wsl_path(self.python_bin.get().strip()) or sys.executable
        cmd = [
            py, str(gcp_picker),
            "--out-dir", self._to_wsl_path(self.gcp_dir_var.get()),
        ]
        # Only pass --pair if both images are set; otherwise let gcp_picker
        # show its interactive pair selection dialogue.
        if img1 and img2:
            cmd.extend(["--pair", f"{img1}_{img2}"])

        pair_cfg = self._to_wsl_path(self.pair_config_var.get())
        if pair_cfg:
            cmd.extend(["--pair-config", pair_cfg])

        # Basemap selection
        basemap_choice = self.gcp_basemap_var.get()
        if basemap_choice == "Custom raster...":
            custom = self._to_wsl_path(self.gcp_custom_basemap_var.get())
            if custom:
                cmd.extend(["--ref-raster", custom])
        else:
            cmd.append("--esri-basemap")

        # DEM override (if set)
        dem_path = self._to_wsl_path(self.gcp_dem_var.get())
        if dem_path:
            cmd.extend(["--dem-raster", dem_path])

        self._launch_subprocess(cmd, "GCP Picker running...")

    def _clear_gcp_picker_cache(self) -> None:
        """Remove GCP picker cache, sub-mosaics (except sub16), and other aux files."""
        import shutil

        removed_items = 0
        freed_bytes = 0

        # 1. Basemap VRT cache
        cache_dir = REPO_ROOT / "data" / "Basemaps" / ".gcp_picker_cache"
        if cache_dir.is_dir():
            for f in cache_dir.iterdir():
                try:
                    sz = f.stat().st_size if f.is_file() else 0
                    if f.is_file():
                        f.unlink()
                    elif f.is_dir():
                        sz = sum(p.stat().st_size for p in f.rglob("*") if p.is_file())
                        shutil.rmtree(f)
                    freed_bytes += sz
                    removed_items += 1
                except OSError:
                    pass

        # 2. Sub-mosaics (sub4, sub6, sub2, sub8 — anything except sub16 and full-res)
        mosaics_dir = REPO_ROOT / "data" / "images" / "mosaics"
        if mosaics_dir.is_dir():
            for img_dir in mosaics_dir.iterdir():
                if not img_dir.is_dir():
                    continue
                for f in img_dir.glob("*_mosaic_sub[0-9]*.tif"):
                    if "_mosaic_sub16" in f.name:
                        continue
                    try:
                        freed_bytes += f.stat().st_size
                        f.unlink()
                        removed_items += 1
                    except OSError:
                        pass

        freed_mb = freed_bytes / (1024 * 1024)
        messagebox.showinfo(
            "Cache Cleared",
            f"Removed {removed_items} item(s), freed {freed_mb:.1f} MB.\n\n"
            "Cleared: basemap VRT cache, sub-mosaics (except sub16).",
        )

    def _reader_thread(self) -> None:
        assert self.proc is not None
        if self.proc.stdout is None:
            return
        for line in self.proc.stdout:
            self.out_q.put(line)
        rc = self.proc.wait()
        status = "Done" if rc == 0 else f"Failed (exit {rc})"
        self.out_q.put(f"\n[process exited with code {rc}]\n")
        self.out_q.put(f"\x00STATUS:{status}")

    def _drain_output_queue(self) -> None:
        try:
            while True:
                line = self.out_q.get_nowait()
                if line.startswith("\x00STATUS:"):
                    self._set_status(line.split(":", 1)[1])
                else:
                    self._append_output(line)
                    self._detect_stage_from_line(line)
        except queue.Empty:
            pass
        # Update ETA periodically while a process is running.
        if self.proc is not None and self.proc.poll() is None:
            self._update_eta()
        self.root.after(100, self._drain_output_queue)

    def _stop_pipeline(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()
            self._append_output("\n[terminate signal sent]\n")
            self._set_status("Stopped")
        except Exception as exc:
            self._append_output(f"\n[failed to terminate: {exc}]\n")

    def _clear_output(self) -> None:
        self.output.delete("1.0", tk.END)

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    # ------------------------------------------------------------------


def main() -> int:
    root = tk.Tk()
    PipelineGui(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
