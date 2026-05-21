import json
import requests

URL = "http://127.0.0.1:8000/ingest"

with open("cam_102/0040.json", "rb") as f_img, open("cam_102/0040.json", "r", encoding="utf-8") as f_meta:
    files = {
        "image": ("0001.jpg", f_img, "image/jpeg"),
    }
    data = {
        "camera_id": "102",
        "role": "static",
        "global_frame_index": "40",
        "frame_name": "cam_102/0040.jpg",
        "fps": "5",
        "lookback_frames": "5",
        "meta": f_meta.read(),
        "intrinsics": json.dumps({
            "focal_len_tgt": 1195.347674374848,
            "cx": 640.0,
            "cy": 360.0,
            "img_width": 1280,
            "img_height": 720,
        }),
        "detection3d": json.dumps({
            "det_3d_near_z_th": 4.0,
            "det_3d_far_z_th": 100.0,
            "det_3d_score_th": 0.09,
        }),
        "output_dir": "output/test/",
    }

    r = requests.post(URL, data=data, files=files, timeout=30)
    print(r.status_code)
    print(r.text)