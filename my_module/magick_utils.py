"""
ImageMagick(`magick`コマンド)呼び出しの共通ヘルパー。

画素値を変化させうる処理(crop以外の変形も含め、ファイルへの実際の書き出し)は
cv2ではなく必ずこのモジュール経由でImageMagickに行わせる方針を、
stabilize_crop_tool.py / trapezoid_correction.py の両方で共有するために切り出した。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import List, Optional

_MAGICK_EXE: Optional[str] = None


def find_magick() -> str:
    """magickコマンドの実行パスを探す。PATHが未反映のプロセスでも動くよう、
    Program Files配下の既定インストール先もフォールバックとして探索する。"""
    global _MAGICK_EXE
    if _MAGICK_EXE is None:
        exe = shutil.which("magick")
        if exe is None:
            for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
                base = os.environ.get(env_var)
                if not base or not os.path.isdir(base):
                    continue
                for name in os.listdir(base):
                    if name.lower().startswith("imagemagick"):
                        candidate = os.path.join(base, name, "magick.exe")
                        if os.path.isfile(candidate):
                            exe = candidate
                            break
                if exe:
                    break
        if exe is None:
            raise RuntimeError(
                "ImageMagick (magick コマンド) が見つかりません。"
                "インストールしてPATHを通すか、ターミナルを再起動してください。"
            )
        _MAGICK_EXE = exe
    return _MAGICK_EXE


def run_magick(args: List[str]) -> None:
    exe = find_magick()
    result = subprocess.run(
        [exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ImageMagick実行に失敗しました: {' '.join(args)}\n{result.stderr}"
        )
