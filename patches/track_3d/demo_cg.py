import os
import cv2
from argparse import ArgumentParser

from track3d import Track3D

parser = ArgumentParser()
parser.add_argument('--det_3d_model', default="/track_3d/mmdetection3d/configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune.py",help='')
parser.add_argument('--det_3d_weights', default="/track_3d/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth",help='')
parser.add_argument('--reid_weights', default="/track_3d/osnet_x0_25_msmt17.pt",help='')
parser.add_argument('--video_path', default="/track_3d/inputs/s1/video/cam_1_00.mp4",help='')
parser.add_argument('--output_path', default="/track_3d/outputs/s1/cam_1",help='')

def main(det_3d_model,det_3d_weights,reid_weights,video_path,output_path):
    # resize factor

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    track3d = Track3D(det_3d_model,det_3d_weights,reid_weights,
                focal_len_src= 1.2664172e+03,
                focal_len_tgt= 0.64e+03,
                cx = 6.4000000e+02,
                cy = 3.6000000e+02,
                img_width = 1280,
                img_height = 720,
                det_3d_score_th=0.09,
                det_3d_near_z_th=4.0,
                det_3d_far_z_th=100.0,)
    
    frame_count = 0

    # ビデオキャプチャオブジェクトを作成
    cap = cv2.VideoCapture(video_path)
    while True:
        # フレームを読む
        ret, frame = cap.read()
        if not ret:
            break  # フレームがない場合、ループを終了

        #frame = cv2.resize(frame,(1920//div,1080//div))

        # 画像ファイル名を作成
        image_file = os.path.join(output_path, f'{frame_count:04d}.jpg')
        
        # 画像を保存 (mmdetでcv image渡しができれば不要)
        cv2.imwrite(image_file, frame)
                
        track3d.pipeline(image_file)

        #track3d.visualize(output_path,frame_count,frame)

        track3d.log(output_path,frame_count)

        os.remove(image_file)

        frame_count += 1
    

if __name__ == '__main__':

    main(**vars(parser.parse_args()))
