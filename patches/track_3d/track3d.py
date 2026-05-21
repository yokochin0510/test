import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
import json

# for mono 3d detection
from mmdetection3d.mmdet3d.apis import MonoDet3DInferencer
# for re-id
from yolo_tracking.boxmot.appearance.reid_auto_backend import ReidAutoBackend
# for tracking
from deep_sort_3d.deep_sort import nn_matching
from deep_sort_3d.deep_sort.detection import Detection
from deep_sort_3d.deep_sort.tracker import Tracker

import utils

class Track3D():
    def __init__(self,
            det_3d_model,
            det_3d_weights,
            reid_weights,
            device = 'cuda:0',
            focal_len_src=1.2664172e+03,
            focal_len_tgt=1.2664172e+03,
            cx = 6.4000000e+02,
            cy = 3.6000000e+02,
            img_width = 1280,
            img_height = 720,
            det_3d_score_th=0.2,
            det_3d_near_z_th=4.0,
            det_3d_far_z_th=100.0,
            deepsort_max_cosine_distance=1.0, # reidマッチングコスト許容最大
            deepsort_nn_budget=None,
            deepsort_max_iou_distance=0.99,
            deepsort_max_age=5,
            deepsort_n_init=3
        ):

        # カメラ内部パラメータ
        self.focal_len_src=focal_len_src
        self.focal_len_tgt=focal_len_tgt
        self.cx=cx
        self.cy=cy
        self.img_width=img_width
        self.img_height=img_height

        # 閾値
        self.det_3d_near_z_th=det_3d_near_z_th
        self.det_3d_far_z_th=det_3d_far_z_th
        self.det_3d_score_th=det_3d_score_th

        self.MonoDetinferencer = MonoDet3DInferencer(det_3d_model,det_3d_weights,device)
        
        cam2img = np.asarray([[focal_len_src, 0.0000000e+00, cx],
                                [0.0000000e+00, focal_len_src, cy],
                                [0.0000000e+00, 0.0000000e+00, 1.0000000e+00]],dtype=np.float32)


        self.call_args ={
                'cam_type': "",
                'pred_score_thr': self.det_3d_score_th,
                'out_dir': "",
                'show': False,
                'wait_time': -1,
                'no_save_vis': True,
                'no_save_pred': True,
                'print_result': False,
                'inputs': {
                    'img': "",
                    'cam2img':cam2img
                    }
            }

        # re-id setting
        model_weights = Path(reid_weights) # which ReID model to use
        self.reid_model = ReidAutoBackend(weights=model_weights, device=device).get_backend()

        # deepsort3d setting
        metric = nn_matching.NearestNeighborDistanceMetric(
            "cosine", deepsort_max_cosine_distance, deepsort_nn_budget)

        self.tracker = Tracker(metric,max_cost_distance=deepsort_max_iou_distance, max_age=deepsort_max_age, n_init=deepsort_n_init)

    def _detection_3d(self,img_path):
        self.call_args['inputs']['img'] = img_path
        
        preds = self.MonoDetinferencer(**self.call_args)

        return preds
    
    def _threshold_3d_boxes(self,preds):
        #閾値処理はここでまとめて
        bboxes_3d = preds['predictions'][0]['bboxes_3d']
        scores_3d = preds['predictions'][0]['scores_3d']
        classes_3d = preds['predictions'][0]['labels_3d']
        filted_bboxes_3d = []
        filted_scores_3d = []
        filted_classes_3d = []
        for score_3d,bbox_3d,class_3d in zip(scores_3d,bboxes_3d,classes_3d):
            if score_3d > self.det_3d_score_th:
                if self.det_3d_near_z_th < bbox_3d[2] and bbox_3d[2] < self.det_3d_far_z_th:
                    filted_bboxes_3d.append(bbox_3d)
                    filted_scores_3d.append(score_3d)
                    filted_classes_3d.append(class_3d)

        return filted_bboxes_3d,filted_scores_3d,filted_classes_3d
    
    def _bboxes_3d_to_2d(self,bboxes_3d):
        bboxes_2d = []
        for bbox_3d in bboxes_3d:
            bbox_2d = utils.transform_3d_to_img2d(bbox_3d[:7],self.focal_len_src,self.cx,self.cy,self.img_width,self.img_height)
            bboxes_2d.append(bbox_2d)

        return bboxes_2d
        
    def _extract_reid_features(self,image_file,bboxes_2d):
        img = cv2.imread(image_file)
        features = []
        for bbox_2d in bboxes_2d:
            feature = self.reid_model.get_features(np.array([bbox_2d]), img)
            features.append(feature[0].tolist())
        
        return features

    def _tracking_3d(self,bboxes_3d,scores_3d,classes_3d,features):
        # detection
        detection_list = []
        for bbox_3d,score_3d,class_3d, feature in zip(bboxes_3d,scores_3d,classes_3d, features):
            # 焦点距離補正
            bbox_3d_shift = utils.adapt_cam(self.focal_len_src,self.focal_len_tgt,bbox_3d[:7])
            
            detection_list.append(Detection(bbox_3d_shift, score_3d, feature,class_3d))
        
        # Predict tracker.
        self.tracker.predict()

        # Update tracker.
        self.tracker.update(detection_list)

    def pipeline(self,img_path,show_time=True):
        # mono detection 3d
        start_time = time.perf_counter()

        preds = self._detection_3d(img_path)
        bboxes_3d,scores_3d,classes_3d = self._threshold_3d_boxes(preds)

        end_time = time.perf_counter()
        det_time_ms = (end_time - start_time) * 1000  # ミリ秒単位で計測

        # bboxes 3d to 2d
        start_time = time.perf_counter()

        bboxes_2d = self._bboxes_3d_to_2d(bboxes_3d)

        end_time = time.perf_counter()
        transbox_time_ms = (end_time - start_time) * 1000  # ミリ秒単位で計測
        
        # re-id
        start_time = time.perf_counter()

        features = self._extract_reid_features(img_path,bboxes_2d)

        end_time = time.perf_counter()
        reid_time_ms = (end_time - start_time) * 1000  # ミリ秒単位で計測

        # track
        start_time = time.perf_counter()

        self._tracking_3d(bboxes_3d,scores_3d,classes_3d,features)

        end_time = time.perf_counter()
        track_time_ms = (end_time - start_time) * 1000  # ミリ秒単位で計測
        
        if show_time:
            print(f'det:{det_time_ms:.2f}ms',f'trans2d:{transbox_time_ms:.2f}ms',f'reid:{reid_time_ms:.2f}ms',f'track:{track_time_ms:.2f}ms',f'{len(bboxes_3d)}box',sep=' ')

    def visualize(self,output_dir,frame_count,img,frame_rate=30):
        # 鳥観図
        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        ax.set_xlim([-20, 20])
        ax.set_ylim([0, 60])

        output_img_bev = os.path.join(output_dir, f'{frame_count:04d}_bev.jpg')
        utils.vis_track_on_bev(ax,self.tracker,'orange',text=True,frate=frame_rate)
        plt.savefig(output_img_bev)

        # 画像上に検出結果描画
        output_img_bbox = os.path.join(output_dir, f'{frame_count:04d}_bbox.jpg')
        img_with_bbox = utils.vis_track_on_img(img, self.tracker,col=(0,165,255),text=True,frate=frame_rate,
                                               focal_len_tgt=self.focal_len_tgt,
                                               cx = self.cx,cy=self.cy)
        cv2.imwrite(output_img_bbox, img_with_bbox)

    def log(self,output_dir,frame_count,frame_rate=30,out_json=True):
        
        log_dict = {"bboxes3d":[]}

        for track in self.tracker.tracks:
            bbox3d = {"track":{},"detection":{}}            
            # track            
            bbox3d["track"]["id"] = track.track_id
            bbox3d["track"]["age"] = track.age
            bbox3d["track"]["time_since_update"] = track.time_since_update
            bbox3d["track"]["state"] = track.state
            bbox3d["track"]["x"], bbox3d["track"]["y"], bbox3d["track"]["z"], bbox3d["track"]["l"], bbox3d["track"]["h"], bbox3d["track"]["w"], bbox3d["track"]["yaw"] = track.mean[:7]
            bbox3d["track"]["vx"] = track.mean[7] * frame_rate * 3.6
            bbox3d["track"]["vz"] = track.mean[8] * frame_rate * 3.6

            # detection
            bbox3d["detection"]["x"], bbox3d["detection"]["y"], bbox3d["detection"]["z"], bbox3d["detection"]["l"], bbox3d["detection"]["h"], bbox3d["detection"]["w"], bbox3d["detection"]["yaw"] = track.detection.xyzlhwyaw
            bbox3d["detection"]["class_id"] = track.detection.class_id
            bbox3d["detection"]["confidence"] = track.detection.confidence
            #bbox3d["detection"]["feature"] =  track.detection.feature.tolist()
            
            log_dict["bboxes3d"].append(bbox3d)
        
        if out_json:
            # json dump
            json_file_name = str(frame_count).zfill(4) + ".json"
            output_json_file = os.path.join(output_dir,json_file_name)

            with open(output_json_file, mode="wt", encoding="utf-8") as f:
                json.dump(log_dict, f, ensure_ascii=False, indent=2)
        
        return log_dict

            


