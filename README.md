# stabilize_crop_tool

画像シーケンス(tiff/png/jpg)の位置合わせ(ドリフト補正)+cropを行うGUIツール.createdbyclaudAI

カメラがわずかに動く/ズレる定点観測の時系列画像から、常に同じ対象物の同じ範囲を
切り出すためのツールです。切り出したい範囲(crop領域)と、画像間のズレ量を検出する
ために追跡する特徴点のある範囲(基準領域)を、矩形の「指定(add)」「除去(subtract)」の
組み合わせでGUI上に描画して指定し、全フレームをバッチ処理します。

## 必要環境
- Python 3.8以上
- `pip install Pillow numpy`(`setup.py` 参照)
- **ImageMagick** (`magick` コマンド)がインストールされ、PATHが通っている必要があります
  (https://imagemagick.org/script/download.php からインストールしてください)

## 使い方
```
python stabilize_crop_tool.py
```
1. 「画像を選択」で撮影順に複数の画像を選択
2. 「Crop領域」でキャンバス上をドラッグして矩形を描画(指定=緑/除去=赤を切り替え可能)
3. 「基準領域」に切り替えて、追従させたい特徴点のある範囲を同様に指定
4. 出力フォルダ・探索範囲(px)を確認し「実行」

## 設計方針(無変質性について)
- ピクセル値の解析(ズレ量推定)は **numpyのみ** で行い、OpenCV(cv2)は一切使いません。
  cv2.imreadはEXIF自動回転や再エンコードで画素値が変わりうるため、解析専用の読み込みは
  `PIL.Image.open` を使っています。
- 実際にファイルへcrop結果を書き出す処理は、全て **ImageMagick** の `magick` コマンドを
  subprocessで呼び出して行います。指定(add)領域の画素は `-crop` のみで抜き出すため、
  その部分の画素値は元画像と完全に一致します(無変質)。除去(subtract)領域だけを
  `-draw "rectangle"` で塗りつぶします。

詳細は `my_module/stabilize_crop_core.py` のコメントを参照してください。

## 既知の制約
- JPG出力は再エンコードが発生するため真の無変質は保証できません(tiff/png推奨)。
- crop領域が画像端をはみ出す場合はクリップされ、出力フォルダの `offsets_log.csv` に
  警告として記録されます。
