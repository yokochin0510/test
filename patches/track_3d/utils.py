import cv2
import numpy as np
import matplotlib.pyplot as plt

"""
鳥観図上にtrack描画
"""
def vis_track_on_bev(ax, tracker,col,text=False,frate=30):
    for track in tracker.tracks:            
        rotated_corners = track.to_corners()
        # Draw the bounding box on the BEV plot
        ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor=col))

        # Draw a line indicating the front of the bounding box
        front_line_start = rotated_corners[1, [0, 2]]
        front_line_end = rotated_corners[2, [0, 2]]
        ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color=col, linewidth=2)

        if track.time_since_update == 0 and track.is_confirmed():
            rotated_corners = track.detection.to_corners()
            # Draw the bounding box on the BEV plot
            ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor='blue'))

            # Draw a line indicating the front of the bounding box
            front_line_start = rotated_corners[1, [0, 2]]
            front_line_end = rotated_corners[2, [0, 2]]
            ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color='blue', linewidth=1)
            

        if text:
            vz = track.mean[8]
            x = track.mean[0]
            z = track.mean[2]
            ax.text(x, z - 0.05, track.track_id, ha='left', va='bottom')
            ax.text(x, z - 0.05, format(vz*frate*3.6,'.1f'), ha='left', va='top')

"""
画像上にtrack描画
"""
def vis_track_on_img(img, tracker,col,text=False,frate=30, focal_len_src=1266.417203046554,focal_len_tgt=1266.417203046554,cx=640.0,cy= 360.0):
    camera_matrix = np.array([[focal_len_tgt, 0.0, cx], [0.0, focal_len_tgt, cy], [0.0, 0.0, 1.0]])

    for track in tracker.tracks:            
        rotated_corners = track.to_corners()
        
        # Zで除算
        corners_2d_normalized = rotated_corners[:, :2] / rotated_corners[:, 2, np.newaxis]
        
        # 同次座標に拡張
        corners_2d_homogeneous = np.hstack((corners_2d_normalized, np.ones((corners_2d_normalized.shape[0], 1))))
        
        # カメラの内部パラメータ行列を使用して2D点を計算
        corners_2d = np.dot(corners_2d_homogeneous, camera_matrix.T)

        # Draw lines between the projected corners
        lines = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # top face
            (0, 4), (1, 5), (2, 6), (3, 7)   # vertical lines
        ]
        for line in lines:
            pt1 = tuple(corners_2d[line[0], :2].astype(int))
            pt2 = tuple(corners_2d[line[1], :2].astype(int))
            cv2.line(img, pt1, pt2, col, 1)

        if text:
            vz = track.mean[8]
            id = track.track_id
            age = track.age
 
            # xとzの座標を別々のリストに分ける
            x_coords = [coord for coord in corners_2d[:,0]]
            y_coords = [coord for coord in corners_2d[:,1]]

            # 最小値と最大値を計算
            x_min = min(x_coords)
            y_max = max(y_coords)

            pt1 = (x_min.astype(int),y_max.astype(int))
            pt2 = (pt1[0],pt1[1]+19)
            pt3 = (pt2[0],pt2[1]+19)
            vz_kmh = vz*frate*3.6
 
            cv2.putText(img, f"id:{id}", pt1, cv2.FONT_HERSHEY_SIMPLEX  ,0.7, (255,255,255), 1)
            cv2.putText(img, f"age:{age}", pt2, cv2.FONT_HERSHEY_SIMPLEX  ,0.7, (255,255,255), 1)
            cv2.putText(img, f"vz:{vz_kmh:.0f}", pt3, cv2.FONT_HERSHEY_SIMPLEX  ,0.7, (255,255,255), 1)

    return img


"""
鳥観図上にdetection描画
"""
def vis_det_on_bev(ax, dets):
    for det in dets:
        rotated_corners = det.to_corners()
        # Draw the bounding box on the BEV plot
        ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor='gray'))

        # Draw a line indicating the front of the bounding box
        front_line_start = rotated_corners[1, [0, 2]]
        front_line_end = rotated_corners[2, [0, 2]]
        ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color='gray', linewidth=2)


"""
学習環境焦点距離(src)と適応先焦点距離(tgt)の比で距離を調整する
"""
def adapt_cam(focal_length_src,focal_length_tgt,bbox_3d):
    "bbox_3d: x y z l h w yaw"

    #補正
    bbox_shift = bbox_3d
    bbox_shift[2] = bbox_shift[2] * focal_length_tgt / focal_length_src # z * kitti CAM2 / nuScenes Front

    return bbox_shift

"""
3D→画像2D変換
"""
def transform_3d_to_img2d(bbox_3d,focal_len_src,cx,cy,wmax,hmax):
    def limit_value(value, min_value, max_value):
        return max(min_value, min(value, max_value))
    
    x, y, z, l,  h,w, yaw = bbox_3d
    camera_matrix = np.array([[focal_len_src, 0.0, cx], [0.0, focal_len_src, cy], [0.0, 0.0, 1.0]])

    # Compute the corners of the 3D bounding box
    half_w, half_l = w / 2, l / 2
    corners = np.array([
        [x - half_w, y, z - half_l],
        [x + half_w, y, z - half_l],
        [x + half_w, y, z + half_l],
        [x - half_w, y, z + half_l],
        [x - half_w, y - h, z - half_l],
        [x + half_w, y - h, z - half_l],
        [x + half_w, y - h, z + half_l],
        [x - half_w, y - h, z + half_l]
    ])

    # Apply rotation around yaw axis (assuming it's the z-axis)
    yaw = yaw + np.pi/2.0
    rot_matrix = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    rotated_corners = np.dot(corners - np.array([x, y, z]), rot_matrix.T) + np.array([x, y, z])

    # Zで除算
    corners_2d_normalized = rotated_corners[:, :2] / rotated_corners[:, 2, np.newaxis]
    
    # 同次座標に拡張
    corners_2d_homogeneous = np.hstack((corners_2d_normalized, np.ones((corners_2d_normalized.shape[0], 1))))
    
    # カメラの内部パラメータ行列を使用して2D点を計算
    corners_2d = np.dot(corners_2d_homogeneous, camera_matrix.T)

    # xとyの座標を別々のリストに分ける
    x_coords = [coord[0] for coord in corners_2d]
    y_coords = [coord[1] for coord in corners_2d]

    # 最小値と最大値を計算
    x_min = limit_value(min(x_coords),0,wmax)
    x_max = limit_value(max(x_coords),0,wmax)
    y_min = limit_value(min(y_coords),0,hmax)
    y_max = limit_value(max(y_coords),0,hmax)

    return [x_min,y_min,x_max,y_max]
