import argparse
from datetime import datetime
import json
import logging
import math
import os
import time

import traci
import requests   #★ 7-2 追加

from junction_behaviour_controller import JunctionBehaviourController
from sumo_integration.sumo_simulation import SumoPedestrian, SumoSimulation, SumoVehicle
from unrealcv_connector import CVConnector
from detection_http_server import DetectionHttpServer #★ 先ほど作成したHTTP受信用クラス読み込み


class SimulationSynchronization(object):
    """
    SimulationSynchronization class is responsible for the synchronization of sumo and unrealcv
    simulations.
    """

    def __init__(self,
                 sumo_simulation: SumoSimulation,
                 cv_connector: CVConnector,
                 sync_vehicle_color=False,
                 sync_vehicle_lights=False,
                 disable_safe_driving_mode=False,
                 output_folder=None,
                 captured_vehicle_ids=None,
                 captured_fixed_cam_ids=None,
                 extra_cfg=None,
                 detection_json=None, #★
                 detection_http_port=None, #★                
                 frame_push_url=None,       #★ 7-2 追加
                 frame_push_cameras=None,   #★ 7-2 追加
                 ):

        self.sumo = sumo_simulation
        self.cv_connector = cv_connector
        self.output_folder = os.path.abspath(output_folder or 'output')
        self.being_vehicles_captured_id = []
        self.sync_vehicle_color = sync_vehicle_color
        self.sync_vehicle_lights = sync_vehicle_lights
        self.disable_safe_driving_mode = disable_safe_driving_mode
        self.detection_json = detection_json #★
        self.detection_http_port = detection_http_port #★
        self.frame_push_url = frame_push_url #★ 7-2 追加
        self.frame_push_cameras = frame_push_cameras or [] #★ 7-2 追加

        #★ HTTPサーバー用変数追加
        self.detection_http_server = None
        # ポートが指定された場合のみHTTPサーバー起動
        if self.detection_http_port:
            self.detection_http_server = DetectionHttpServer(port=self.detection_http_port)
            self.detection_http_server.start()
        
        self.last_detected_pedestrian_ids = set() #★

        self.captured_vehicle_ids = captured_vehicle_ids or []
        self.captured_fixed_cam_ids = captured_fixed_cam_ids or []
        self.captured_vehicle_output_paths = [
            f'{self.output_folder}/vehicle.{vehicle_id}.mp4' for vehicle_id in self.captured_vehicle_ids
        ]
        self.captured_fixed_cam_output_paths = [
            f'{self.output_folder}/fixed.{cam_id}.mp4' for cam_id in self.captured_fixed_cam_ids
        ]

        self.step = 0
        self.bp_class: dict = None

        self.is_inited = False
        self.current_time = datetime.now().timestamp()
        self.sumo_time = 0.0
        self.meta_of_classes: list[dict] = []
        self.metadata_fixed_cameras: dict[str, list[dict]] = {}
        self.metadata_vehicle_cams: dict[str, list[dict]] = {}

        if extra_cfg:
            extra_cfg_json = json.load(open(extra_cfg, 'r'))
        self.junction_behaviour_controller = JunctionBehaviourController(
            cfg=extra_cfg_json if extra_cfg else {},
            default_speed_mode=127 if disable_safe_driving_mode else 31,
        )

    # ★ mock detection json loader
    def load_detection_input(self) -> set:
        # 疑似検知JSONが未指定なら空を返す。
        if not self.detection_json:
            return set()

        try:
            # ローカルの疑似検知JSONを読み込む。
            with open(self.detection_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load detection json: {e}")
            return set()

        detected_pedestrian_ids = set()
        
        detections = data.get("detections", [])
        if not isinstance(detections, list):
            logging.warning("Invalid detection json: detections must be a list")
            return set()

        for item in detections:
            if not isinstance(item, dict):
                continue

            if not item.get("detected", False):
                continue

            pedestrian_id = item.get("pedestrian_id")
            if not pedestrian_id and item.get("object_type") == "pedestrian":
                pedestrian_id = item.get("object_id")

            if pedestrian_id:
                detected_pedestrian_ids.add(pedestrian_id)

        # # detected=true の歩行者IDだけを収集する。
        # for item in data.get("detections", []):
        #     if not item.get("detected", False):
        #         continue

        #     pedestrian_id = item.get("pedestrian_id")
        #     # if pedestrian_id:
        #     #     detected_pedestrian_ids.add(pedestrian_id)
        #     if not pedestrian_id and item.get("object_type") == "pedestrian":
        #         pedestrian_id = item.get("object_id")

        #     if pedestrian_id:
        #         detected_pedestrian_ids.add(pedestrian_id)

        return detected_pedestrian_ids
    
    def pickup_vehicle_blueprint(self, actor: SumoVehicle) -> str:
        """
        Picks up the vehicle blueprint based on the actor type.

        Args:
            actor (SumoVehicle): The SumoVehicle instance.

        Returns:
            str: The class name of the blueprint.
        """
        if actor.vclass == 'passenger':
            return 'DEFAULT_VEHTYPE'
        elif actor.vclass == 'bicycle':
            return 'DEFAULT_BIKETYPE'
        elif actor.vclass == 'bus':
            return 'DEFAULT_BUSTYPE'
        elif actor.vclass == 'truck':
            return 'DEFAULT_TRUCKTYPE'
        else:
            raise ValueError(f"Unknown vehicle class: {actor.vclass}")

    def pickup_pedestrian_blueprint(self, actor: SumoPedestrian) -> str:
        """
        Picks up the pedestrian blueprint based on the actor type.

        Args:
            actor (SumoVehicle): The SumoVehicle instance.

        Returns:
            str: The class name of the blueprint.
        """
        if actor.type_id == 'pedestrian':
            return 'DEFAULT_PEDTYPE'
        else:
            raise ValueError(f"Unknown pedestrian class: {actor.type_id}")

    def spawn_vehicles_actors(self) -> list:
        """
        Spawns vehicles actors in unrealcv from sumo simulation.
        """
        spawned_data = []
        sumo_spawned_actors = self.sumo.spawned_actors
        for sumo_actor_id in sumo_spawned_actors:
            if self.disable_safe_driving_mode:
                speed_mode = traci.vehicle.getSpeedMode(sumo_actor_id)
                speed_mode = speed_mode | 96
                traci.vehicle.setSpeedMode(sumo_actor_id, speed_mode)

            self.sumo.subscribe(sumo_actor_id)
            sumo_actor = self.sumo.get_vehicle(sumo_actor_id)
            sumo_actor_dict = sumo_actor._asdict()
            blueprint_class = self.pickup_vehicle_blueprint(sumo_actor)
            sumo_actor_dict['class'] = blueprint_class
            spawned_data.append(sumo_actor_dict)
        # Check if the very vehicles are being captured.In not being captured, we need to add them.
        if self.captured_vehicle_ids is None:
            return spawned_data
        for id in self.captured_vehicle_ids:
            is_id_exist = False
            for being_captured_id in self.being_vehicles_captured_id:  # f_0.x
                if id == being_captured_id.split(".")[0]:
                    is_id_exist = True
                    break
            # If there is a vehicle which id is right being captured,skip it
            if is_id_exist:
                continue
            for sumo_actor_id in sumo_spawned_actors:
                if id == sumo_actor_id.split(".")[0]:
                    self.being_vehicles_captured_id.append(sumo_actor_id)
                    break
        return spawned_data

    def destroy_vehicles_actors(self) -> list:
        """
        Destroys vehicles actors in unrealcv from sumo simulation.
        """
        destroyed_data = []
        for sumo_actor_id in self.sumo.destroyed_actors:
            destroyed_data.append(sumo_actor_id)

        for id in self.being_vehicles_captured_id:
            for destroyed_id in destroyed_data:
                if id == destroyed_id:
                    self.being_vehicles_captured_id.remove(id)
        return destroyed_data

    def update_vehicles_actors(self) -> list:
        """
        Updates vehicles actors in unrealcv from sumo simulation.
        """
        actors = self.sumo.get_all_vehicles()
        updated_data = [actor._asdict() for actor in actors]

        return updated_data

    def spawn_pedestrians_actors(self) -> list:
        """
        Spawns pedestrian actors in unrealcv from sumo simulation.
        """
        spawned_data = []
        sumo_spawned_pedestrians = self.sumo.spawned_pedestrians
        for sumo_person_id in sumo_spawned_pedestrians:
            self.sumo.subscribe_pedestrian(sumo_person_id)
            sumo_actor = self.sumo.get_pedestrian(sumo_person_id)
            sumo_actor_dict = sumo_actor._asdict()
            blueprint_class = self.pickup_pedestrian_blueprint(sumo_actor)
            sumo_actor_dict['class'] = blueprint_class
            spawned_data.append(sumo_actor_dict)

        return spawned_data

    def destroy_pedestrians_actors(self) -> list:
        """
        Destroys pedestrian actors in unrealcv from sumo simulation.
        """
        destroyed_data = []
        for sumo_person_id in self.sumo.destroyed_pedestrians:
            destroyed_data.append(sumo_person_id)

        return destroyed_data

    def update_pedestrians_actors(self) -> list:
        """
        Updates pedestrian actors in unrealcv from sumo simulation.
        """
        pedestrians = self.sumo.get_all_pedestrians()
        updated_data = [pedestrian._asdict() for pedestrian in pedestrians]

        return updated_data

    def update_traffic_lights(self) -> list:
        """
        Updates traffic lights actors in unrealcv from sumo simulation.
        """
        updated_data = self.sumo.traffic_light_manager.get_all_current_states()

        return updated_data

    def collect_classes_meta(self, vehicles_data: dict, pedestrians_data: dict) -> None:
        """
        Collects metadata of classes for logging.

        Args:
            vehicles_data (dict): Data of vehicles.
            pedestrians_data (dict): Data of pedestrians.
            sumo_time (float): Current simulation time.
        """
        car_meta = []
        bus_meta = []
        truck_meta = []
        bicycle_meta = []
        for vehicle in vehicles_data:
            vehicle_meta = {
                'uuid': vehicle['actor_id'],
                '3d-bounding-box': {
                    'transformation': {
                        'world-position': {
                            'x': vehicle['transform']['location']['x'] * 0.01,
                            'y': -vehicle['transform']['location']['y'] * 0.01,
                            'z': vehicle['transform']['location']['z'] * 0.01,
                        },
                        'world-euler': {
                            'rot_x': 0.0,
                            'rot_y': 0.0,
                            'rot_z': math.radians((270 - vehicle['transform']['rotation']['Yaw']) % 360),
                        },
                    },
                    'width': vehicle['extent']['y'] * 2,
                    'length': vehicle['extent']['x'] * 2,
                    'height': vehicle['extent']['z'] * 2,
                },
            }
            if vehicle['vclass'] == 'car' or vehicle['vclass'] == 'passenger':
                car_meta.append(vehicle_meta)
            elif vehicle['vclass'] == 'bus':
                bus_meta.append(vehicle_meta)
            elif vehicle['vclass'] == 'truck':
                truck_meta.append(vehicle_meta)
            elif vehicle['vclass'] == 'bicycle':
                bicycle_meta.append(vehicle_meta)

        pedestrian_meta = []
        for pedestrian in pedestrians_data:
            pedestrian_meta.append({
                'uuid': pedestrian['actor_id'],
                '3d-bounding-box': {
                    'transformation': {
                        'world-position': {
                            'x': pedestrian['transform']['location']['x'] * 0.01,
                            'y': -pedestrian['transform']['location']['y'] * 0.01,
                            'z': pedestrian['transform']['location']['z'] * 0.01,
                        },
                        'world-euler': {
                            'rot_x': 0.0,
                            'rot_y': 0.0,
                            'rot_z': math.radians((270 - pedestrian['transform']['rotation']['Yaw']) % 360),
                        },
                    },
                    'width': pedestrian['extent']['y'] * 2,
                    'length': pedestrian['extent']['x'] * 2,
                    'height': pedestrian['extent']['z'] * 2,
                },
            })

        self.meta_of_classes.append({
            'frame_number': len(self.meta_of_classes),
            'timestamp': self.current_time,
            'sumo_time': self.sumo_time,
            'classes': {
                'Car': car_meta,
                'Bus': bus_meta,
                'Truck': truck_meta,
                'Bicycle': bicycle_meta,
                'Pedestrian': pedestrian_meta,
            },
        })

    def collect_cameras_meta(self, metadata_fixed_cams: list, metadata_vehicle_cams: list) -> None:
        """
        Collects metadata of cameras for logging.

        Args:
            metadata_fixed_cams (list[dict]): List of fixed camera metadata dictionaries.
            metadata_vehicle_cams (list[dict]): List of vehicle camera metadata dictionaries.
        """
        for camera_meta in metadata_fixed_cams:
            camera_id = camera_meta['id']
            if camera_id not in self.metadata_fixed_cameras:
                self.metadata_fixed_cameras[camera_id] = []

            self.metadata_fixed_cameras[camera_id].append({
                'frame_number': len(self.metadata_fixed_cameras[camera_id]),
                'timestamp': self.current_time,
                'sumo_time': self.sumo_time,
                'name': camera_id,
                'resolution': [camera_meta['width'], camera_meta['height']],
                'focal_length': 0,
                'cx': camera_meta['width'] / 2,
                'cy': camera_meta['height'] / 2,
                'world-position': {
                    'x': camera_meta['location']['x'],
                    'y': -camera_meta['location']['y'],
                    'z': camera_meta['location']['z'],
                },
                'world-euler': {
                    'rot_x': 0.0,
                    'rot_y': 0.0,
                    'rot_z': math.radians((270 - camera_meta['rotation']['yaw']) % 360),
                },
            })

        for camera_meta in metadata_vehicle_cams:
            camera_id = camera_meta['id']
            if camera_id not in self.metadata_vehicle_cams:
                self.metadata_vehicle_cams[camera_id] = []

            self.metadata_vehicle_cams[camera_id].append({
                'frame_number': len(self.metadata_vehicle_cams[camera_id]),
                'timestamp': self.current_time,
                'sumo_time': self.sumo_time,
                'name': camera_id,
                'resolution': [camera_meta['width'], camera_meta['height']],
                'focal_length': 0,
                'cx': camera_meta['width'] / 2,
                'cy': camera_meta['height'] / 2,
                'world-position': {
                    'x': camera_meta['location']['x'],
                    'y': -camera_meta['location']['y'],
                    'z': camera_meta['location']['z'],
                },
                'world-euler': {
                    'rot_x': 0.0,
                    'rot_y': 0.0,
                    'rot_z': math.radians((270 - camera_meta['rotation']['yaw']) % 360),
                },
            })

    def output_meta_logs(self) -> None:
        """
        Outputs metadata logs to files.
        """
        for camera_id, camera_meta in self.metadata_fixed_cameras.items():
            with open(f"{self.output_folder}/fixed.{camera_id}.json", "w", encoding="utf-8") as f:
                json.dump(camera_meta, f, ensure_ascii=False, indent=4)
        for camera_id, camera_meta in self.metadata_vehicle_cams.items():
            with open(f"{self.output_folder}/vehicle.{camera_id}.json", "w", encoding="utf-8") as f:
                json.dump(camera_meta, f, ensure_ascii=False, indent=4)

        with open(f"{self.output_folder}/metadata_classes.json", "w", encoding="utf-8") as f:
            json.dump(self.meta_of_classes, f, ensure_ascii=False, indent=4)

    def tick(self):
        """
        Tick to simulation synchronization
        """
        # -----------------
        # sumo-->unrealcv sync
        # -----------------
        self.sumo.tick()
        self.step += 1

        #★ 疑似検知信号JSONを読み、junction_behaviour_controller（交差点回りの特殊な介入制御を定義）に外部入力として渡す
        #detected_pedestrian_ids = self.load_detection_input()
        
        #★ HTTPサーバーが有効な場合はHTTP入力を使用
        if self.detection_http_server:
            detected_pedestrian_ids = self.detection_http_server.get_detected_pedestrian_ids()
        else:
            detected_pedestrian_ids = self.load_detection_input()
        
        self.junction_behaviour_controller.set_forced_detected_pedestrian_ids(detected_pedestrian_ids)

        #★ 疑似検知信号JSONがjunction_behaviour_controllerに渡っているかログから確認
        # if detected_pedestrian_ids:
        #     logging.info(f"Mock detected pedestrians: {sorted(detected_pedestrian_ids)}")
        if detected_pedestrian_ids != self.last_detected_pedestrian_ids:
            logging.info(f"External detected pedestrians changed: {sorted(detected_pedestrian_ids)}")
            self.last_detected_pedestrian_ids = detected_pedestrian_ids

        self.junction_behaviour_controller.update()

        # Vehicles synchronization
        vehicles_spawned_data = self.spawn_vehicles_actors()
        vehicles_destroyed_data = self.destroy_vehicles_actors()
        vehicles_updated_data = self.update_vehicles_actors()
        self.vehicles_updated_data = vehicles_updated_data   #★ 7-2 (B) 追加: cam_0 用に保存

        # Pedestrians synchronization
        pedestrians_spawned_data = self.spawn_pedestrians_actors()
        pedestrians_destroyed_data = self.destroy_pedestrians_actors()
        pedestrians_updated_data = self.update_pedestrians_actors()

        # Traffic lights synchronization
        traffic_lights_updated_data = self.update_traffic_lights()

        # prepare tick data to send to unrealcv
        tick_data = {
            'vehicles_spawned': vehicles_spawned_data,
            'vehicles_destroyed': vehicles_destroyed_data,
            'vehicles_updated': vehicles_updated_data,
            'pedestrians_spawned': pedestrians_spawned_data,
            'pedestrians_destroyed': pedestrians_destroyed_data,
            'pedestrians_updated': pedestrians_updated_data,
            'traffic_lights_updated': traffic_lights_updated_data,
            'vehicles_captured': self.being_vehicles_captured_id,
            'intersection_captured': self.captured_fixed_cam_ids or [],
            'captured_vehicle_ids': self.captured_vehicle_ids,
            'captured_fixed_cam_ids': self.captured_fixed_cam_ids,
            'captured_vehicle_output_paths': self.captured_vehicle_output_paths,
            'captured_fixed_cam_output_paths': self.captured_fixed_cam_output_paths,
        }
        if self.is_inited:
            tick_data['command'] = 'tick'
        else:
            tick_data['command'] = 'init'
            self.is_inited = True
        payload = json.dumps({'payload': tick_data}, separators=(',', ':'))

        response = self.cv_connector.tick(payload)
        if not response or not response['success']:
            raise RuntimeError(f"Failed to tick synchronization: {response.get('error', 'Unknown error')}")

        # output meta logs
        self.current_time = datetime.now().timestamp()
        self.sumo_time = traci.simulation.getTime()
        self.collect_classes_meta(vehicles_updated_data, pedestrians_updated_data)
        self.collect_cameras_meta(
            response.get('metadata_fixed_cams', []),
            response.get('metadata_vehicle_cams', []),
        )

        # ★7-2 追加: ライブ HTTP push
        if self.frame_push_url and self.detection_http_server:
            self._live_push_frames_to_ingress()

    #★ 7-2 追加: ライブ HTTP push 用ヘルパー
    def _live_push_frames_to_ingress(self):
        """UE 上のカメラフレームを /ingest へ POST し、recogs を DetectionHttpServer.latest_data に書き戻す"""
        detections_all = []
        for cam_spec in self.frame_push_cameras:
            # ue_cam_name = cam_spec                        # 例 "cam0" → カメラ識別のUEのルール的に不要と判明
            ingest_cam_id = cam_spec.replace("cam", "")     # 基盤側 camera_id "0"
            role = "moving" if ingest_cam_id == "0" else "static"

            #img = self.cv_connector.capture_camera_image_png(ue_cam_name)
            img = self.cv_connector.capture_camera_image_png(ingest_cam_id)
            if img is None:
                logging.warning(f"[Co-SIM live] cam={cam_spec} frame={self.step} skipped (no image)")
                continue

            pose_meta = self._get_camera_pose_meta(ingest_cam_id)   #★ 7-2 追加: カメラ pose 取得

            files = {"image": (f"frame_{self.step}.png", img, "image/png")}
            data = {
                "camera_id": ingest_cam_id,
                "global_frame_index": str(self.step),
                "role": role,
                "fps": "5",
                "target_class": "7",
            }
            if pose_meta:                                            #★ 7-2 追加: meta 渡し
                data["meta"] = json.dumps(pose_meta)
            try:
                resp = requests.post(self.frame_push_url, files=files, data=data, timeout=3.0)
                logging.info(f"[Co-SIM live] cam={cam_spec} frame={self.step} status={resp.status_code}")
                if resp.status_code == 202:
                    recogs = resp.json().get("result", {}).get("recogs")
                    if recogs and cam_spec == "cam0":  # cam_0 由来の検知のみ JBC へ。cam_5 等は NEIGHBOR_QUERY トリガー専用
                        detections_all.extend(self._recogs_to_detections(recogs))
            except Exception as e:
                logging.warning(f"[Co-SIM live] cam={cam_spec} frame={self.step} POST failed: {e}")

        # DetectionHttpServer.latest_data を直接更新 (HTTP loopback 不要)
        # 空でも上書きすることで stale detection を防ぐ
        with self.detection_http_server.lock:
            self.detection_http_server.latest_data = {"detections": detections_all}

    #★ 7-2 追加: UE からカメラ pose を取得して /ingest 用 meta dict を作る
    def _get_camera_pose_meta(self, camera_idx):
        #★ 7-2 (B): cam_0 (=t_0 onboard) は車両 t_0 のワールド位置 + camera オフセットから作る
        if str(camera_idx) == "0":
            try:
                vehicles = getattr(self, "vehicles_updated_data", []) or []
                t0 = next(
                    (v for v in vehicles
                     if str(v.get("actor_id", "")).split(".")[0] == "t_0"),
                    None,
                )
                if t0 is not None:
                    loc = t0["transform"]["location"]
                    rot = t0["transform"]["rotation"]
                    return {
                        "camera": {
                            "world-position": {
                                "x": loc["x"],
                                "y": -loc["y"],     # 基盤側慣例で y 反転
                                "z": loc["z"] + 92, # UE camera #0 の車両上オフセット (z+92cm)
                            },
                            "world-euler": {
                                "rot_x": 0.0,
                                "rot_y": 0.0,
                                "rot_z": math.radians((270 - rot["Yaw"]) % 360),
                            },
                        }
                    }
            except Exception as e:
                logging.warning(f"failed to get t_0 pose: {e}")
            return None    # t_0 がまだ spawn 前なら meta 省略 (POST はする)
        try:
            loc_str = self.cv_connector.client.request(f"vget /camera/{camera_idx}/location")
            rot_str = self.cv_connector.client.request(f"vget /camera/{camera_idx}/rotation")
            loc = [float(x) for x in str(loc_str).split()]
            rot = [float(x) for x in str(rot_str).split()]
            return {
                "camera": {                                      #★ track_3d.py が meta["camera"] を参照
                    "world-position": {
                        "x": loc[0],
                        "y": -loc[1],     # 基盤側慣例で y 反転
                        "z": loc[2],
                    },
                    "world-euler": {
                        "rot_x": 0.0,
                        "rot_y": 0.0,
                        "rot_z": math.radians((270 - rot[1]) % 360),  # UE yaw → basaban yaw
                    },
                }
            }
        except Exception as e:
            logging.warning(f"failed to get camera pose for {camera_idx}: {e}")
            return None

    #★ 7-2 追加: recogs → /detections 形式変換 (replay_s3_to_ingress.py の post_to_cosim から移植)
    def _recogs_to_detections(self, recogs):
        bboxes3d = (recogs or {}).get("bboxes3d", [])
        detections = []
        for bbox in bboxes3d:
            det = bbox.get("detection", {})
            track = bbox.get("track", {})
            detections.append({
                "object_type": "pedestrian",
                "object_id": "p_0",
                "detected": True,
                "confidence": det.get("confidence"),
                "source": "proto_demo",
                "track_id": track.get("id"),
                "camera_name": recogs.get("camera_name"),
                "bbox3d": {
                    "x": det.get("x"),
                    "y": det.get("y"),
                    "z": det.get("z"),
                },
            })
        return detections
    
    def close(self):
        """
        Cleans synchronization.
        """
        self.cv_connector.disconnect()
        self.sumo.close()
        self.output_meta_logs()


def synchronization_loop(args: argparse.Namespace) -> None:
    """
    Entry point for sumo-unrealcv co-simulation.
    """
    sumo_simulation = SumoSimulation(
        args.sumo_cfg_file,
        args.step_length,
        args.sumo_host,
        args.sumo_port,
        args.sumo_gui,
        args.client_order,
        args.lanechange_duration,
        args.start)
    cv_connector = CVConnector()

    try:
        # Create a folder to store captured video
        timestamp = datetime.now().strftime("%Y_%m%d_%H%M_%S")

        output_folder = f"output/{timestamp}"
        if args.output_dir:
            output_folder = os.path.join(args.output_dir, output_folder)
        os.makedirs(output_folder, exist_ok=True)

        synchronization = SimulationSynchronization(sumo_simulation, cv_connector,
                                                    args.sync_vehicle_color, args.sync_vehicle_lights,
                                                    args.disable_safe_driving_mode,
                                                    captured_vehicle_ids=args.vehicles_captured_id,
                                                    captured_fixed_cam_ids=args.intersection_captured_id,
                                                    extra_cfg=args.extra_cfg,
                                                    output_folder=output_folder,
                                                    detection_json=args.detection_json, #★
                                                    detection_http_port=args.detection_http_port, #★
                                                    frame_push_url=args.frame_push_url,           #★ 7-2 追加
                                                    frame_push_cameras=(args.frame_push_cameras.split(",") if args.frame_push_cameras else None),  #★ 7-2 追加
                                                    )

        sys_start = time.time()
        while True:
            start = time.time()

            synchronization.tick()

            end = time.time()
            # elapsed = end - start
            # if elapsed < args.step_length:
            #     time.sleep(args.step_length - elapsed)

    except KeyboardInterrupt:
        logging.info('Cancelled by user.')
    except Exception as e:
        import traceback
        traceback.print_exc()
        logging.error(f'An error occurred: {e}')

    finally:
        logging.info('Cleaning synchronization')

        synchronization.close()
        sys_end = time.time()
        logging.info(f'Total synchronization time: {sys_end - sys_start:.2f} seconds')


if __name__ == '__main__':
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument('sumo_cfg_file', type=str, help='sumo configuration file')
    argparser.add_argument('--unrealcv-host',
                           metavar='H',
                           default='127.0.0.1',
                           help='IP of the unrealcv host server (default: 127.0.0.1)')
    argparser.add_argument('--unrealcv-port',
                           metavar='P',
                           default=2000,
                           type=int,
                           help='TCP port to listen to (default: 2000)')
    argparser.add_argument('--sumo-host',
                           metavar='H',
                           default=None,
                           help='IP of the sumo host server (default: 127.0.0.1)')
    argparser.add_argument('--sumo-port',
                           metavar='P',
                           default=None,
                           type=int,
                           help='TCP port to listen to (default: 8813)')

    argparser.add_argument('--sumo-gui', action='store_true', help='run the gui version of sumo')
    argparser.add_argument('--step-length',
                           default=0.1,
                           type=float,
                           help='set fixed delta seconds (default: 0.1s)')
    argparser.add_argument('--client-order',
                           metavar='TRACI_CLIENT_ORDER',
                           default=1,
                           type=int,
                           help='client order number for the co-simulation TraCI connection (default: 1)')
    argparser.add_argument('--sync-vehicle-lights',
                           action='store_true',
                           help='synchronize vehicle lights state (default: False)')
    argparser.add_argument('--start',
                           action='store_true',
                           help='start the simulation (default: False)')
    argparser.add_argument('--sync-vehicle-color',
                           action='store_true',
                           help='synchronize vehicle color (default: False)')
    argparser.add_argument('--sync-vehicle-all',
                           action='store_true',
                           help='synchronize all vehicle properties (default: False)')
    argparser.add_argument('--disable-safe-driving-mode',
                           action='store_true',
                           help='disable safe driving mode (default: False)')
    argparser.add_argument('--vehicles-captured-id',
                           type=lambda x: x.split(','),
                           help='the vehicles id you want to capture (default: None)')
    argparser.add_argument('--intersection-captured-id',
                           type=lambda x: x.split(','),
                           help='the intersection camera id you want to capture (default: None)')
    argparser.add_argument('--lanechange-duration',
                           help='the duration of lane changes (default: None)')
    argparser.add_argument('--output-dir',
                           help='the output directory to save captured videos and logs (default: output)')
    argparser.add_argument('--extra-cfg',
                           help='the extra configuration file (default: None)')
    argparser.add_argument('--debug', action='store_true', help='enable debug messages')
    argparser.add_argument('--detection-json',
                           type=str,
                           help='path to mock detection json' 
                           ) #★
    argparser.add_argument('--detection-http-port',
                           type=int,
                           help='port number for detection HTTP input') #★
    # 7-2. ライブ画像経路実装（HTTP push）用に以下CLI引数追加
    argparser.add_argument("--frame-push-url",
                       type=str,
                       default=None,
                       help="基盤側のフレーム受信エンドポイント URL。指定時のみ live push 有効化")
    argparser.add_argument("--frame-push-cameras",
                        type=str,
                        default="cam0,cam1,cam11",
                        help="UE 上のカメラ名 (カンマ区切り)")

    arguments = argparser.parse_args()

    if arguments.sync_vehicle_all is True:
        arguments.sync_vehicle_lights = True
        arguments.sync_vehicle_color = True

    if arguments.debug:
        logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.DEBUG)
    else:
        logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    synchronization_loop(arguments)
