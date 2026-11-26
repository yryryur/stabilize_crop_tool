"""
画像シーケンスの位置合わせ(ドリフト補正)+crop のコアロジック。

設計方針:
- ピクセル値の解析(ズレ量推定)は numpy のみで行う(cv2は一切使わない。
  cv2.imread はEXIF自動回転や再エンコードで画素値が変わりうるため、
  出力ファイルの無変質性を保証できない)。
- 実際にファイルへcrop結果を書き出す処理は、全て ImageMagick の `magick`
  コマンドをsubprocessで呼び出して行う。add(指定)領域の画素は
  `-crop` のみで抜き出し、一切再描画しない(無変質)。subtract(除去)
  領域だけを `-draw "rectangle"` で塗りつぶす。
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image

from my_module.magick_utils import find_magick, run_magick


# --------------------------------------------------------------------------
# Rect / Region
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Rect:
    """画像座標系(x=列, y=行)での矩形。x1<x2, y1<y2に正規化して保持する。"""
    x1: int
    y1: int
    x2: int
    y2: int

    @staticmethod
    def make(x1: int, y1: int, x2: int, y2: int) -> "Rect":
        return Rect(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    def shifted(self, dx: int, dy: int) -> "Rect":
        return Rect(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def clipped(self, width: int, height: int) -> Optional["Rect"]:
        x1, y1 = max(self.x1, 0), max(self.y1, 0)
        x2, y2 = min(self.x2, width), min(self.y2, height)
        if x1 >= x2 or y1 >= y2:
            return None
        return Rect(x1, y1, x2, y2)


@dataclass
class RegionSpec:
    """add(指定)矩形とsubtract(除去)矩形の組み合わせで表す領域。"""
    add: List[Rect] = field(default_factory=list)
    subtract: List[Rect] = field(default_factory=list)

    def bbox(self) -> Rect:
        if not self.add:
            raise ValueError("add矩形が1つも指定されていません")
        x1 = min(r.x1 for r in self.add)
        y1 = min(r.y1 for r in self.add)
        x2 = max(r.x2 for r in self.add)
        y2 = max(r.y2 for r in self.add)
        return Rect(x1, y1, x2, y2)

    def keep_mask(self, bbox: Rect) -> np.ndarray:
        """bbox内(ローカル座標, shape=(h,w))で、保持する画素=Trueのマスクを返す。"""
        mask = np.zeros((bbox.h, bbox.w), dtype=bool)
        for r in self.add:
            local = _clip_to_local(r, bbox)
            if local is not None:
                lx1, ly1, lx2, ly2 = local
                mask[ly1:ly2, lx1:lx2] = True
        for r in self.subtract:
            local = _clip_to_local(r, bbox)
            if local is not None:
                lx1, ly1, lx2, ly2 = local
                mask[ly1:ly2, lx1:lx2] = False
        return mask


def _clip_to_local(rect: Rect, bbox: Rect) -> Optional[Tuple[int, int, int, int]]:
    """rectをbbox基準のローカル座標にクリップする。重なりがなければNone。"""
    x1 = max(rect.x1, bbox.x1) - bbox.x1
    y1 = max(rect.y1, bbox.y1) - bbox.y1
    x2 = min(rect.x2, bbox.x2) - bbox.x1
    y2 = min(rect.y2, bbox.y2) - bbox.y1
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


# --------------------------------------------------------------------------
# 画像読み込み(解析専用。cv2は使わない)
# --------------------------------------------------------------------------

def load_luma(path: str) -> np.ndarray:
    """PILで読み込み、輝度(float64, shape=(H,W))に変換する。解析専用。"""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def image_size(path: str) -> Tuple[int, int]:
    """(width, height) を返す。"""
    with Image.open(path) as im:
        return im.size


# --------------------------------------------------------------------------
# ズレ量推定(粗探索→密探索のブルートフォース, numpyのみ)
# --------------------------------------------------------------------------

@dataclass
class SearchConfig:
    max_shift_px: int = 50
    coarse_step_px: int = 4
    fine_step_px: int = 1
    coarse_downscale: int = 4
    min_valid_fraction: float = 0.5  # keepマスクのうち画像範囲内に収まる割合の下限


def _masked_sse(ref: np.ndarray, cur: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return np.inf
    diff = ref[mask] - cur[mask]
    return float(np.dot(diff, diff) / diff.size)


def _extract_patch(
    luma: np.ndarray, bbox: Rect, dx: int, dy: int
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """luma上でbboxをdx,dyシフトした位置から切り出す。画像範囲外は無効画素としてマスクする。"""
    h_img, w_img = luma.shape
    shifted = bbox.shifted(dx, dy)
    patch = np.zeros((bbox.h, bbox.w), dtype=np.float64)
    valid = np.zeros((bbox.h, bbox.w), dtype=bool)

    src_x1, src_y1 = max(shifted.x1, 0), max(shifted.y1, 0)
    src_x2, src_y2 = min(shifted.x2, w_img), min(shifted.y2, h_img)
    if src_x1 >= src_x2 or src_y1 >= src_y2:
        return None

    dst_x1, dst_y1 = src_x1 - shifted.x1, src_y1 - shifted.y1
    dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)

    patch[dst_y1:dst_y2, dst_x1:dst_x2] = luma[src_y1:src_y2, src_x1:src_x2]
    valid[dst_y1:dst_y2, dst_x1:dst_x2] = True
    return patch, valid


def estimate_shift(
    ref_luma: np.ndarray,
    cur_luma: np.ndarray,
    bbox: Rect,
    keep_mask: np.ndarray,
    base_dx: int,
    base_dy: int,
    cfg: SearchConfig,
) -> Tuple[int, int, bool]:
    """
    ref_luma(前フレーム)の (bbox + base_dx,base_dy) にある内容が、
    cur_luma(現フレーム)のどこに移動したかを探索し、相対シフト(rel_dx, rel_dy)を返す。

    戻り値: (rel_dx, rel_dy, ok)。okがFalseのときは推定に失敗しており、
    返される(0, 0)は「ズレなし」ではなく「推定できなかった」ことを意味する。
    """
    ref_extracted = _extract_patch(ref_luma, bbox, base_dx, base_dy)
    if ref_extracted is None:
        return 0, 0, False
    ref_patch, ref_valid = ref_extracted
    mask = keep_mask & ref_valid
    if mask.sum() < keep_mask.sum() * cfg.min_valid_fraction:
        return 0, 0, False  # 追跡対象が画像範囲外に出すぎている

    def search(dx_range, dy_range, downscale):
        best_score = np.inf
        best = (0, 0)
        if downscale > 1:
            ref_small = ref_patch[::downscale, ::downscale]
            mask_small = mask[::downscale, ::downscale]
        else:
            ref_small = ref_patch
            mask_small = mask
        for ddy in dy_range:
            for ddx in dx_range:
                cur_extracted = _extract_patch(
                    cur_luma, bbox, base_dx + ddx, base_dy + ddy
                )
                if cur_extracted is None:
                    continue
                cur_patch, cur_valid = cur_extracted
                local_mask = mask & cur_valid
                if local_mask.sum() < mask.sum() * cfg.min_valid_fraction:
                    continue
                if downscale > 1:
                    cur_small = cur_patch[::downscale, ::downscale]
                    local_mask_small = local_mask[::downscale, ::downscale]
                else:
                    cur_small = cur_patch
                    local_mask_small = local_mask
                score = _masked_sse(ref_small, cur_small, mask_small & local_mask_small)
                if score < best_score:
                    best_score = score
                    best = (ddx, ddy)
        # 全候補がスキップされた場合、best=(0,0)は探索結果ではないので区別する
        return best, bool(np.isfinite(best_score))

    max_shift = max(1, cfg.max_shift_px)
    coarse_step = max(1, cfg.coarse_step_px)
    coarse_range = range(-max_shift, max_shift + 1, coarse_step)
    (coarse_dx, coarse_dy), coarse_ok = search(coarse_range, coarse_range, cfg.coarse_downscale)
    if not coarse_ok:
        return 0, 0, False

    fine_radius = max(1, coarse_step)
    fine_step = max(1, cfg.fine_step_px)
    fine_dx_range = range(coarse_dx - fine_radius, coarse_dx + fine_radius + 1, fine_step)
    fine_dy_range = range(coarse_dy - fine_radius, coarse_dy + fine_radius + 1, fine_step)
    (fine_dx, fine_dy), fine_ok = search(fine_dx_range, fine_dy_range, 1)
    if not fine_ok:
        # 密探索は全候補スキップ。粗探索の結果は有効なのでそれを採用する。
        return coarse_dx, coarse_dy, True

    return fine_dx, fine_dy, True


def accumulate_shifts(
    paths: List[str],
    ref_region: RegionSpec,
    cfg: SearchConfig,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    track_fail_cb: Optional[Callable[[int, str], None]] = None,
) -> List[Tuple[int, int]]:
    """先頭フレームを基準(0,0)として、各フレームの累積シフト量(cum_dx,cum_dy)を返す。

    推定に失敗したフレームは直前の累積シフト量をそのまま引き継ぐが、
    黙って同じ位置を使い続けると以降の全フレームが古いオフセットでcropされるため、
    track_fail_cb(index, path) で呼び出し元へ通知する。"""
    if not paths:
        return []

    bbox = ref_region.bbox()
    keep_mask = ref_region.keep_mask(bbox)

    offsets: List[Tuple[int, int]] = [(0, 0)]
    prev_luma = load_luma(paths[0])
    cum_dx, cum_dy = 0, 0

    for i in range(1, len(paths)):
        cur_luma = load_luma(paths[i])
        rel_dx, rel_dy, ok = estimate_shift(
            prev_luma, cur_luma, bbox, keep_mask, cum_dx, cum_dy, cfg
        )
        if not ok and track_fail_cb is not None:
            track_fail_cb(i, paths[i])
        cum_dx += rel_dx
        cum_dy += rel_dy
        offsets.append((cum_dx, cum_dy))
        prev_luma = cur_luma
        if progress_cb:
            progress_cb(i, len(paths))

    return offsets


_ALPHA_CAPABLE_EXTS = {".png", ".tif", ".tiff"}


def build_crop_args(
    input_path: str,
    output_path: str,
    crop_region: RegionSpec,
    base_bbox: Rect,
    dx: int,
    dy: int,
    img_w: int,
    img_h: int,
    bg_color: str,
) -> Tuple[List[str], Rect, bool]:
    """
    1フレーム分のmagickコマンド引数を組み立てる。
    戻り値: (引数リスト, 実際に使われたクリップ後のRect, クリップが発生したか)
    """
    target = base_bbox.shifted(dx, dy)
    clipped = target.clipped(img_w, img_h)
    was_clipped = clipped is None or clipped != target
    if clipped is None:
        raise RuntimeError(
            f"crop領域が画像範囲外に出たため処理できません: {input_path}"
        )

    args = [
        input_path,
        "-crop",
        f"{clipped.w}x{clipped.h}+{clipped.x1}+{clipped.y1}",
        "+repage",
    ]

    ext = os.path.splitext(output_path)[1].lower()
    is_alpha_capable = ext in _ALPHA_CAPABLE_EXTS

    # 画像端でクリップされた場合は、全フレームの画素サイズを揃えるために
    # base_bboxと同じ大きさまで埋め戻す(alpha可能な形式は透明、それ以外は背景色)。
    # サイズがフレームごとに変わると後段のスタック/動画化で扱えなくなる。
    # 埋め戻し後は、cropされた画像のローカル座標 = base_bboxローカル座標になる。
    offset_x = clipped.x1 - target.x1
    offset_y = clipped.y1 - target.y1
    if was_clipped:
        if is_alpha_capable:
            args += ["-alpha", "set", "-background", "none"]
        else:
            args += ["-background", bg_color]
        args += [
            "-extent",
            f"{base_bbox.w}x{base_bbox.h}-{offset_x}-{offset_y}",
            "+repage",
        ]

    # subtract矩形をbase_bboxローカル座標に変換して描画する
    draw_rects = []
    for r in crop_region.subtract:
        local = _clip_to_local(r, base_bbox)
        if local is None:
            continue
        lx1, ly1, lx2, ly2 = local
        lx1, ly1 = max(lx1, 0), max(ly1, 0)
        lx2, ly2 = min(lx2, base_bbox.w), min(ly2, base_bbox.h)
        if lx1 < lx2 and ly1 < ly2:
            draw_rects.append((lx1, ly1, lx2 - 1, ly2 - 1))

    if draw_rects:
        if is_alpha_capable:
            # -fill none / -compose clear / -channel A のいずれを使っても、
            # -draw では画素を透明にできない(前者は何も起きず、後者は黒で
            # 塗りつぶされてしまう)。そのため、アルファチャンネルを複製して
            # そこに黒矩形を描き、CopyOpacityで書き戻すことで確実に消す。
            args += ["-alpha", "set", "(", "+clone", "-alpha", "extract", "-fill", "black"]
            for (lx1, ly1, lx2, ly2) in draw_rects:
                args += ["-draw", f"rectangle {lx1},{ly1} {lx2},{ly2}"]
            args += [")", "-alpha", "off", "-compose", "CopyOpacity", "-composite"]
        else:
            args += ["-fill", bg_color]
            for (lx1, ly1, lx2, ly2) in draw_rects:
                args += ["-draw", f"rectangle {lx1},{ly1} {lx2},{ly2}"]

    args.append(output_path)
    return args, clipped, was_clipped


# --------------------------------------------------------------------------
# バッチ処理本体
# --------------------------------------------------------------------------

def process_sequence(
    paths: List[str],
    crop_region: RegionSpec,
    ref_region: RegionSpec,
    cfg: SearchConfig,
    output_dir: str,
    bg_color: str = "white",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    全フレームに対して位置ズレ推定+crop(ImageMagick)を実行し、結果サマリを返す。
    """
    def log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    if not paths:
        raise ValueError("画像が指定されていません")

    os.makedirs(output_dir, exist_ok=True)

    warnings: List[str] = []
    track_failed = set()

    def on_track_fail(index: int, path: str) -> None:
        msg = (
            f"{os.path.basename(path)}: ズレ量を推定できませんでした"
            "(直前フレームの位置をそのまま使用します)"
        )
        track_failed.add(index)
        warnings.append(msg)
        log(f"警告: {msg}")

    log("ズレ量を推定しています...")
    offsets = accumulate_shifts(paths, ref_region, cfg, progress_cb, on_track_fail)

    base_bbox = crop_region.bbox()
    w0, h0 = image_size(paths[0])

    log_rows = []

    for i, (path, (dx, dy)) in enumerate(zip(paths, offsets)):
        out_path = os.path.join(output_dir, os.path.basename(path))
        img_w, img_h = image_size(path)
        args, clipped_rect, was_clipped = build_crop_args(
            path, out_path, crop_region, base_bbox, dx, dy, img_w, img_h, bg_color
        )
        run_magick(args)
        if was_clipped:
            msg = (
                f"{os.path.basename(path)}: crop範囲が画像端でクリップされたため、"
                "不足分を背景で埋めて出力サイズを揃えました"
            )
            warnings.append(msg)
            log(f"警告: {msg}")
        log_rows.append(
            {
                "file": os.path.basename(path),
                "dx": dx,
                "dy": dy,
                "clipped": was_clipped,
                "track_failed": i in track_failed,
            }
        )
        log(f"[{i+1}/{len(paths)}] {os.path.basename(path)} -> dx={dx}, dy={dy}")
        if progress_cb:
            progress_cb(i + 1, len(paths))

    log_path = os.path.join(output_dir, "offsets_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "dx", "dy", "clipped", "track_failed"]
        )
        writer.writeheader()
        writer.writerows(log_rows)

    return {
        "output_dir": output_dir,
        "log_path": log_path,
        "warnings": warnings,
        "offsets": offsets,
    }
