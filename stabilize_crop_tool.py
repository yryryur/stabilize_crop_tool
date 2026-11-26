"""
画像シーケンスの位置合わせ(ドリフト補正)+crop GUIツール。

crop領域(切り出したい範囲)と基準領域(ズレ検出に使う特徴点のある範囲)を、
矩形の「指定(add)」「除去(subtract)」の組み合わせでGUI上に描画して指定し、
バッチで全フレームを処理する。

重要な設計上の制約:
- ピクセル値の解析(ズレ量推定)は numpy のみで行い、cv2は一切使わない。
- 実際のcrop(ファイル書き出し)は ImageMagick の `magick` コマンドのみで行う。
  指定(add)領域の画素は -crop のみで抜き出すため無変質。除去(subtract)
  領域だけを塗りつぶす。
詳細は my_module/stabilize_crop_core.py を参照。
"""

import copy
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_module.stabilize_crop_core import Rect, RegionSpec, SearchConfig, process_sequence

MODE_CROP = "crop"
MODE_REF = "ref"
DRAW_ADD = "add"
DRAW_SUBTRACT = "subtract"

ADD_COLOR = "#2ecc71"
SUBTRACT_COLOR = "#e74c3c"


class StabilizeCropApp:
    def __init__(self, root):
        self.root = root
        self.root.title("位置合わせ+crop ツール")
        self.root.geometry("1200x800")

        self.image_paths = []
        self.current_index = 0
        self.original_image = None  # PIL.Image (先頭フレーム, 領域指定用プレビュー)
        self.display_photo = None
        self.scale_factor = 1.0
        self.canvas_width = 800
        self.canvas_height = 600
        self.offset_x = 0
        self.offset_y = 0

        # region_mode -> RegionSpec
        self.regions = {MODE_CROP: RegionSpec(), MODE_REF: RegionSpec()}
        self.region_mode = tk.StringVar(value=MODE_CROP)
        self.draw_mode = tk.StringVar(value=DRAW_ADD)

        self.rect_start = None
        self.cur_rect_id = None
        self.worker_thread = None

        self.setup_gui()

    # ------------------------------------------------------------------
    # GUI構築
    # ------------------------------------------------------------------
    def setup_gui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(control_frame, text="画像を選択", command=self.select_images).pack(side=tk.LEFT, padx=(0, 5))

        ttk.Label(control_frame, text="領域:").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Radiobutton(control_frame, text="Crop領域", variable=self.region_mode,
                         value=MODE_CROP, command=self.redraw_regions).pack(side=tk.LEFT)
        ttk.Radiobutton(control_frame, text="基準領域", variable=self.region_mode,
                         value=MODE_REF, command=self.redraw_regions).pack(side=tk.LEFT)

        ttk.Label(control_frame, text="描画:").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Radiobutton(control_frame, text="指定(add)", variable=self.draw_mode,
                         value=DRAW_ADD).pack(side=tk.LEFT)
        ttk.Radiobutton(control_frame, text="除去(subtract)", variable=self.draw_mode,
                         value=DRAW_SUBTRACT).pack(side=tk.LEFT)

        ttk.Button(control_frame, text="選択中の矩形を削除", command=self.delete_selected_rect).pack(side=tk.LEFT, padx=(10, 5))

        display_frame = ttk.Frame(main_frame)
        display_frame.pack(fill=tk.BOTH, expand=True)

        canvas_frame = ttk.Frame(display_frame, relief=tk.SUNKEN, borderwidth=2)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height,
                                 bg="lightgray", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Configure>", self.on_canvas_configure)

        info_frame = ttk.Frame(display_frame, width=320)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y)
        info_frame.pack_propagate(False)

        ttk.Label(info_frame, text="矩形一覧(選択中の領域):").pack(anchor=tk.W, pady=(0, 5))
        self.rect_listbox = tk.Listbox(info_frame, height=8)
        self.rect_listbox.pack(fill=tk.X, pady=(0, 10))

        settings_frame = ttk.LabelFrame(info_frame, text="設定", padding=5)
        settings_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(settings_frame, text="探索範囲(px):").grid(row=0, column=0, sticky=tk.W)
        self.max_shift_var = tk.StringVar(value="50")
        ttk.Entry(settings_frame, textvariable=self.max_shift_var, width=8).grid(row=0, column=1, sticky=tk.W)

        ttk.Label(settings_frame, text="JPG背景色:").grid(row=1, column=0, sticky=tk.W)
        self.bg_color_var = tk.StringVar(value="white")
        ttk.Entry(settings_frame, textvariable=self.bg_color_var, width=8).grid(row=1, column=1, sticky=tk.W)

        ttk.Label(settings_frame, text="出力フォルダ:").grid(row=2, column=0, sticky=tk.W)
        self.output_dir_var = tk.StringVar(value="")
        ttk.Entry(settings_frame, textvariable=self.output_dir_var, width=18).grid(row=2, column=1, sticky=tk.W)
        ttk.Button(settings_frame, text="参照", command=self.select_output_dir).grid(row=2, column=2)

        self.run_button = ttk.Button(info_frame, text="実行", command=self.run_pipeline)
        self.run_button.pack(fill=tk.X, pady=(0, 10))

        self.progress = ttk.Progressbar(info_frame, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(info_frame, text="ログ:").pack(anchor=tk.W)
        self.log_text = tk.Text(info_frame, height=14, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            info_frame,
            text="※JPG入力は再エンコードが発生するため真の無変質は保証できません。"
                 "無変質が必要な場合はtiff/pngを使用してください。",
            wraplength=300, foreground="#555"
        ).pack(anchor=tk.W, pady=(10, 0))

        self.show_initial_message()

    def show_initial_message(self):
        self.canvas.create_text(self.canvas_width // 2, self.canvas_height // 2,
                                 text="画像を選択してください", fill="black", font=("Arial", 16))

    # ------------------------------------------------------------------
    # 画像読み込み・表示
    # ------------------------------------------------------------------
    def select_images(self):
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.tiff *.tif"),
            ("All files", "*.*"),
        ]
        files = filedialog.askopenfilenames(title="画像ファイルを選択(撮影順に選択してください)", filetypes=file_types)
        if not files:
            return
        self.image_paths = list(files)
        self.regions = {MODE_CROP: RegionSpec(), MODE_REF: RegionSpec()}
        self.load_preview_image()
        if not self.output_dir_var.get():
            default_out = os.path.join(os.path.dirname(self.image_paths[0]), "stabilized_crop")
            self.output_dir_var.set(default_out)

    def load_preview_image(self):
        if not self.image_paths:
            return
        try:
            self.original_image = Image.open(self.image_paths[0]).convert("RGB")
        except Exception as e:
            messagebox.showerror("エラー", f"画像を読み込めませんでした: {e}")
            return
        self.resize_image_for_display()
        self.redraw_regions()

    def on_canvas_configure(self, event):
        self.canvas_width = event.width
        self.canvas_height = event.height
        if self.original_image is not None:
            self.resize_image_for_display()
            self.redraw_regions()

    def resize_image_for_display(self):
        if self.original_image is None:
            return
        w, h = self.original_image.size
        margin = 20
        scale_w = (self.canvas_width - margin * 2) / w
        scale_h = (self.canvas_height - margin * 2) / h
        self.scale_factor = min(scale_w, scale_h, 1.0)

        new_w, new_h = int(w * self.scale_factor), int(h * self.scale_factor)
        resized = self.original_image.resize((new_w, new_h))
        self.display_photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.offset_x = (self.canvas_width - new_w) // 2
        self.offset_y = (self.canvas_height - new_h) // 2
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.display_photo)
        self.canvas.create_rectangle(self.offset_x, self.offset_y,
                                      self.offset_x + new_w, self.offset_y + new_h,
                                      outline="blue", width=1)

    # ------------------------------------------------------------------
    # 矩形描画(Canvas座標 <-> 元画像座標)
    # ------------------------------------------------------------------
    def to_image_coords(self, cx, cy):
        return (cx - self.offset_x) / self.scale_factor, (cy - self.offset_y) / self.scale_factor

    def to_canvas_coords(self, ix, iy):
        return ix * self.scale_factor + self.offset_x, iy * self.scale_factor + self.offset_y

    def current_region(self) -> RegionSpec:
        return self.regions[self.region_mode.get()]

    def on_canvas_press(self, event):
        if self.original_image is None:
            return
        self.rect_start = (event.x, event.y)
        self.cur_rect_id = None

    def on_canvas_drag(self, event):
        if self.rect_start is None:
            return
        color = ADD_COLOR if self.draw_mode.get() == DRAW_ADD else SUBTRACT_COLOR
        if self.cur_rect_id is not None:
            self.canvas.delete(self.cur_rect_id)
        x0, y0 = self.rect_start
        self.cur_rect_id = self.canvas.create_rectangle(x0, y0, event.x, event.y, outline=color, width=2)

    def on_canvas_release(self, event):
        if self.rect_start is None or self.original_image is None:
            return
        x0, y0 = self.rect_start
        x1, y1 = event.x, event.y
        self.rect_start = None
        if self.cur_rect_id is not None:
            self.canvas.delete(self.cur_rect_id)
            self.cur_rect_id = None

        if abs(x1 - x0) < 3 or abs(y1 - y0) < 3:
            return  # クリックのみ(ドラッグなし)は無視

        ix0, iy0 = self.to_image_coords(x0, y0)
        ix1, iy1 = self.to_image_coords(x1, y1)
        w, h = self.original_image.size
        ix0, ix1 = sorted((max(0, min(w, ix0)), max(0, min(w, ix1))))
        iy0, iy1 = sorted((max(0, min(h, iy0)), max(0, min(h, iy1))))
        rect = Rect.make(int(ix0), int(iy0), int(ix1), int(iy1))

        region = self.current_region()
        if self.draw_mode.get() == DRAW_ADD:
            region.add.append(rect)
        else:
            region.subtract.append(rect)

        self.redraw_regions()

    def redraw_regions(self):
        if self.original_image is None:
            return
        self.resize_image_for_display()
        region = self.current_region()
        self.rect_listbox.delete(0, tk.END)

        for i, r in enumerate(region.add):
            self._draw_rect(r, ADD_COLOR)
            self.rect_listbox.insert(tk.END, f"[add] ({r.x1},{r.y1})-({r.x2},{r.y2})")
        for i, r in enumerate(region.subtract):
            self._draw_rect(r, SUBTRACT_COLOR)
            self.rect_listbox.insert(tk.END, f"[sub] ({r.x1},{r.y1})-({r.x2},{r.y2})")

    def _draw_rect(self, rect: Rect, color: str):
        x0, y0 = self.to_canvas_coords(rect.x1, rect.y1)
        x1, y1 = self.to_canvas_coords(rect.x2, rect.y2)
        self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)

    def delete_selected_rect(self):
        sel = self.rect_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        region = self.current_region()
        if idx < len(region.add):
            del region.add[idx]
        else:
            del region.subtract[idx - len(region.add)]
        self.redraw_regions()

    def select_output_dir(self):
        d = filedialog.askdirectory(title="出力フォルダを選択")
        if d:
            self.output_dir_var.set(d)

    # ------------------------------------------------------------------
    # 実行
    # ------------------------------------------------------------------
    def log(self, msg: str):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.update_idletasks()

    def run_pipeline(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            messagebox.showinfo("実行中", "処理が実行中です。完了までお待ちください。")
            return
        if not self.image_paths:
            messagebox.showerror("エラー", "画像が選択されていません。")
            return
        crop_region = self.regions[MODE_CROP]
        ref_region = self.regions[MODE_REF]
        if not crop_region.add:
            messagebox.showerror("エラー", "Crop領域の指定(add)矩形が1つも描画されていません。")
            return
        if not ref_region.add:
            messagebox.showerror("エラー", "基準領域の指定(add)矩形が1つも描画されていません。")
            return

        try:
            max_shift = int(self.max_shift_var.get())
        except ValueError:
            messagebox.showerror("エラー", "探索範囲(px)は整数で入力してください。")
            return

        output_dir = self.output_dir_var.get().strip()
        if not output_dir:
            messagebox.showerror("エラー", "出力フォルダを指定してください。")
            return

        cfg = SearchConfig(max_shift_px=max_shift)
        bg_color = self.bg_color_var.get().strip() or "white"

        self.progress["value"] = 0
        self.progress["maximum"] = len(self.image_paths)
        self.log_text.delete(1.0, tk.END)

        # 処理中にCanvasで矩形を追加・削除しても途中のフレームから結果が変わらないよう、
        # 領域指定と対象ファイル一覧のスナップショットをワーカーに渡す。
        crop_snapshot = copy.deepcopy(crop_region)
        ref_snapshot = copy.deepcopy(ref_region)
        paths_snapshot = list(self.image_paths)

        self.run_button.state(["disabled"])
        self.worker_thread = threading.Thread(
            target=self._run_pipeline_worker,
            args=(paths_snapshot, crop_snapshot, ref_snapshot, cfg, output_dir, bg_color),
            daemon=True,
        )
        self.worker_thread.start()

    def _run_pipeline_worker(self, paths, crop_region, ref_region, cfg, output_dir, bg_color):
        def progress_cb(done, total):
            self.root.after(0, lambda: self._update_progress(done, total))

        def log_cb(msg):
            self.root.after(0, lambda: self.log(msg))

        try:
            result = process_sequence(
                paths, crop_region, ref_region, cfg,
                output_dir, bg_color=bg_color, progress_cb=progress_cb, log_cb=log_cb,
            )
        except Exception as e:
            # except節を抜けると変数eは削除されるため、after()で後から参照すると
            # NameErrorになりエラーダイアログが出なくなる。ここで文字列化しておく。
            error_message = str(e)
            self.root.after(0, lambda: self._finish_error(error_message))
            return

        self.root.after(0, lambda: self._finish_success(result))

    def _finish_error(self, error_message: str):
        self.run_button.state(["!disabled"])
        messagebox.showerror("エラー", f"処理中にエラーが発生しました: {error_message}")

    def _finish_success(self, result):
        self.run_button.state(["!disabled"])
        warn_count = len(result["warnings"])
        messagebox.showinfo(
            "完了",
            f"処理が完了しました。\n保存先: {result['output_dir']}\n"
            f"ログ: {result['log_path']}\n警告件数: {warn_count}",
        )

    def _update_progress(self, done, total):
        self.progress["maximum"] = total
        self.progress["value"] = done


def main():
    root = tk.Tk()
    app = StabilizeCropApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
