import cv2
import os

# ディレクトリパスを設定
image_dir = '/home/ubuntu/output/test2'
out_path = '/home/ubuntu/output/output_video.avi'

# 画像ファイル名を取得
image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('_bbox.jpg') and not f.endswith('_bev.jpg')])

# 最初の画像を読み込むことで動画のサイズを決定
img_sample = cv2.imread(os.path.join(image_dir, image_files[0]))
height_2d, _, _ = img_sample.shape

# 動画書き込みのための初期設定
# 出力動画のサイズは後で設定します
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None

# 各フレームの2D画像と鳥観図画像を連結して動画に追加
for image_file in image_files:
     # 2D画像のファイル名から鳥観図のファイル名を取得
    bev_file = image_file.rsplit('_bbox.', 1)[0] + '_bev.jpg'

    img = cv2.imread(os.path.join(image_dir, image_file))
    bev_image = cv2.imread(os.path.join(image_dir, bev_file))

    # 鳥観図画像をリサイズ
    aspect_ratio_bev = bev_image.shape[1] / bev_image.shape[0]
    new_width_bev = int(aspect_ratio_bev * height_2d)
    resized_bev = cv2.resize(bev_image, (new_width_bev, height_2d))

    # 2つの画像を横方向に連結
    combined = cv2.hconcat([img, resized_bev])

    # 動画のサイズを設定
    if out is None:
        height_combined, width_combined, _ = combined.shape
        out = cv2.VideoWriter(out_path, fourcc, 30.0, (width_combined, height_combined))

    # 連結画像を動画に追加
    out.write(combined)

# 動画の保存を終了
if out:
    out.release()

cv2.destroyAllWindows()
