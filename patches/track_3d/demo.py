import os
import cv2
from argparse import ArgumentParser

from track3d import Track3D

parser = ArgumentParser()
parser.add_argument('--det_3d_model', default="/home/ubuntu/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune.py",help='')
parser.add_argument('--det_3d_weights', default="/home/ubuntu/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth",help='')
parser.add_argument('--reid_weights', default="/home/ubuntu/osnet_x0_25_msmt17.pt",help='')
parser.add_argument('--video_path', default="/home/ubuntu/2020-04-11-14h-02m-58s_F_normal.mp4",help='')
parser.add_argument('--output_dir', default="/home/ubuntu/output/test",help='')

def main(det_3d_model,det_3d_weights,reid_weights,video_path,output_dir):
    # ビデオキャプチャオブジェクトを作成
    cap = cv2.VideoCapture(video_path)
    
    # 出力ディレクトリが存在しない場合は作成
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    track3d = Track3D(det_3d_model,det_3d_weights,reid_weights)
    frame_count = 0
    while True:
        # フレームを読む
        ret, frame = cap.read()
        if not ret:
            break  # フレームがない場合、ループを終了

        # 画像ファイル名を作成
        image_file = os.path.join(output_dir, f'frame{frame_count:04d}.jpg')
        
        # 画像を保存 (mmdetでcv image渡しができれば不要)
        cv2.imwrite(image_file, frame)
                
        track3d.pipeline(image_file)

        track3d.visualize(output_dir,frame_count,frame)

        frame_count += 1
        

if __name__ == '__main__':

    main(**vars(parser.parse_args()))
