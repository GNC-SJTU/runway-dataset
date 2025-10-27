import json
from scipy.spatial.transform import Rotation as R
from datetime import datetime
from decimal import Decimal
import yaml
import numpy as np
import os
import csv
import re
import shutil

# data_folder_path in config.yaml
data_folder_path = 'G:/618/qiming'
# qiming_data_path
qiming_data_path = 'G:/2024_11_28-08_39_32_747'
# euroc data path
yaml_path = data_folder_path + '/mav0' + '/config.yaml'
output_csv = data_folder_path + '/mav0' + '/cam0/data.csv'
output_image = data_folder_path + '/mav0' + '/cam0/data'
gt_path = data_folder_path + '/mav0' + '/state_groundtruth_estimate0'
output_gt_csv = gt_path + '/data_runway.csv'
output_gt_lla_csv = gt_path + '/data_lla.csv'
initial_state_file = data_folder_path + '/mav0' + '/initial_state_runway.csv'

X_p5p6 = 6

def euler_to_rotation_matrix(roll, pitch, yaw):
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(roll), -np.sin(roll)],
                    [0, np.sin(roll), np.cos(roll)]])
    
    R_y = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                    [0, 1, 0],
                    [-np.sin(pitch), 0, np.cos(pitch)]])
    
    R_z = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                    [np.sin(yaw), np.cos(yaw), 0],
                    [0, 0, 1]])
    
    R = np.dot(R_z, np.dot(R_y, R_x))
    return R


if not os.path.exists(output_image):
    os.makedirs(output_image)
if not os.path.exists(gt_path):
    os.makedirs(gt_path)

def extract_number(filename):
    match = re.search(r'Camera1_(\d+)', filename)
    return int(match.group(1)) if match else float('inf')


image_files = [f for f in os.listdir(qiming_data_path) if f.lower().endswith('.jpg') and os.path.isfile(os.path.join(qiming_data_path, f))]
json_files = [f for f in os.listdir(qiming_data_path) if f.lower().endswith('.json') and os.path.isfile(os.path.join(qiming_data_path, f))]
image_files.sort(key=extract_number)
json_files.sort(key=extract_number)

with open(output_gt_csv, mode='w', newline='') as file:
    writer_gt = csv.writer(file)
    writer_gt.writerow(['#timestamp [ns],pos_x,pos_y,pos_z,quat_w,quat_x,quat_y,quat_z'])
with open(output_gt_lla_csv, mode='w', newline='') as file:
    writer_gt_lla = csv.writer(file)
    writer_gt_lla.writerow(['#timestamp [ns],lon,lat,height,roll,pith,yaw'])
with open(initial_state_file, mode='w', newline='') as file:
    writer_initial_state = csv.writer(file)
    writer_initial_state.writerow(['#timestamp [ns],pos_x,pos_y,pos_z,quat_w,quat_x,quat_y,quat_z,vel_x,vel_y,vel_z'])
with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['#Index', 'Image Name'])

    jsonData = None
    last_shoot_time = None
    last_position = None
    last_quat = None
    isinitial = True
    velocity = None
    for json_file in json_files:
        if json_file.endswith('.json'):
            with open(os.path.join(qiming_data_path, json_file), 'r') as file:
                json_data = json.load(file)

            shoot_time_str = json_data['ShootTime']
            shoot_time = datetime.strptime(shoot_time_str, "%Y-%m-%dT%H:%M:%S.%f")
            shoot_time_double = shoot_time.timestamp()
            print(f"Processing {json_file}, shoot time: {shoot_time_double:.3f}")
            if last_shoot_time == shoot_time_double:
                raise ValueError(f"Duplicate shoot time found: {shoot_time_double:.3f}")
            shoot_time_double = float(shoot_time_double * 1e9)

            coord1_rwcoord = json_data['RunwayVertexCoord']['Coord1']['RWCoord'] #left bottom
            coord2_rwcoord = json_data['RunwayVertexCoord']['Coord2']['RWCoord'] #left top
            coord3_rwcoord = json_data['RunwayVertexCoord']['Coord3']['RWCoord'] #right top
            coord4_rwcoord = json_data['RunwayVertexCoord']['Coord4']['RWCoord'] #right bottom

            camera_intrinsics = json_data['CameraIntrinsics']
            intrinsics = [
                round(camera_intrinsics['fx'], 3),
                round(camera_intrinsics['fy'], 3),
                round(camera_intrinsics['cx'], 3),
                round(camera_intrinsics['cy'], 3)
            ]

            plane_to_camera_trans_param = json_data['PlaneToCameraTransParam']
            trans_params = [plane_to_camera_trans_param['TransX'], plane_to_camera_trans_param['TransY'], plane_to_camera_trans_param['TransZ']]
            rotate_params = [np.radians(plane_to_camera_trans_param['RotateX']), np.radians(plane_to_camera_trans_param['RotateY']), np.radians(plane_to_camera_trans_param['RotateZ'])]
            R_BC = euler_to_rotation_matrix(rotate_params[0], rotate_params[1], rotate_params[2]).T
            t_BC = - np.array(trans_params)

            new_json_data = {
                'coord1_rwcoord': coord1_rwcoord,
                'coord2_rwcoord': coord2_rwcoord,
                'coord3_rwcoord': coord3_rwcoord,
                'coord4_rwcoord': coord4_rwcoord,
                'coord5_rwcoord': [X_p5p6, coord1_rwcoord[1], coord1_rwcoord[2]],
                'coord6_rwcoord': [X_p5p6, coord4_rwcoord[1], coord4_rwcoord[2]],
                'intrinsics': intrinsics,
                'R_BC': R_BC.tolist(),
                't_BC': t_BC.tolist(),
            }

            if jsonData is None:
                jsonData = new_json_data
            else:
                differences = []
                for key in new_json_data:
                    if new_json_data[key] != jsonData[key]:
                        differences.append((key, jsonData[key], new_json_data[key]))
                if differences:
                    diff_str = "\n".join([f"Key: {key}, Existing: {existing}, New: {new}" for key, existing, new in differences])
                    raise ValueError(f"Different json data found in the folder: {json_file}. Differences:\n{diff_str}")

            image_file = os.path.join(qiming_data_path, json_file.replace('.json', '.jpg'))

            if not os.path.exists(image_file):
                print(f"Image file not found: {image_file}")
                continue

            # image_file rename as shoot_time_double.png and copy to output_cam_path/data
            new_image_file = os.path.join(output_image, f"{shoot_time_double:.12e}.png")
            shutil.copy(image_file, new_image_file)
            writer.writerow([f"{shoot_time_double:.12e}", f"{shoot_time_double:.12e}.png"])

            gt_timestamp = shoot_time_double
            rotation = R.from_euler('xyz', [float(json_data['PlaneParameters']['RunwayCoordRotX']), float(json_data['PlaneParameters']['RunwayCoordRotY']), json_data['PlaneParameters']['RunwayCoordRotZ']], degrees=True)
            quat = rotation.as_quat()
            quat_x, quat_y, quat_z, quat_w = quat
            with open(output_gt_csv, mode='a', newline='') as file:
                writer_gt = csv.writer(file)
                writer_gt.writerow([
                    f"{gt_timestamp:.12e}", 
                    f"{json_data['PlaneParameters']['RunwayCoordX']:.14g}", 
                    f"{json_data['PlaneParameters']['RunwayCoordY']:.14g}", 
                    f"{json_data['PlaneParameters']['RunwayCoordZ']:.14g}", 
                    f"{quat_w:.14g}", 
                    f"{quat_x:.14g}", 
                    f"{quat_y:.14g}", 
                    f"{quat_z:.14g}"
                ])
            with open(output_gt_lla_csv, mode='a', newline='') as file:
                writer_gt_lla = csv.writer(file)
                writer_gt_lla.writerow([
                    f"{gt_timestamp:.12e}", 
                    f"{json_data['PlaneParameters']['Longitude']:.15f}", 
                    f"{json_data['PlaneParameters']['Latitude']:.15f}", 
                    f"{json_data['PlaneParameters']['Height']:.12f}", 
                    f"{json_data['PlaneParameters']['Roll']:.14g}", 
                    f"{json_data['PlaneParameters']['Pitch']:.14g}", 
                    f"{json_data['PlaneParameters']['Yaw']:.14g}"
                ])

            current_position = np.array([
                json_data['PlaneParameters']['RunwayCoordX'],
                json_data['PlaneParameters']['RunwayCoordY'],
                json_data['PlaneParameters']['RunwayCoordZ']
            ])
            
            if last_position is not None:
                time_diff = (shoot_time_double - last_shoot_time) / 1e9  # Convert nanoseconds to seconds
                velocity = (current_position - last_position) / time_diff
                print(f"Estimated velocity: {velocity}")



            if (isinitial) & (velocity is not None):
                isinitial = False
                with open(initial_state_file, mode='a', newline='') as file:
                    writer_initial_state = csv.writer(file)
                    writer_initial_state.writerow([
                        f"{last_shoot_time:.12e}", 
                        f"{last_position[0]:.14g}", 
                        f"{last_position[1]:.14g}",
                        f"{last_position[2]:.14g}",
                        f"{last_quat[3]:.14g}",
                        f"{last_quat[0]:.14g}",
                        f"{last_quat[1]:.14g}",
                        f"{last_quat[2]:.14g}",
                        f"{velocity[0]:.14g}",
                        f"{velocity[1]:.14g}",
                        f"{velocity[2]:.14g}"
                    ])
                    
            last_shoot_time = shoot_time_double
            last_position = current_position
            last_quat = quat
yaml_content = f"""%YAML:1.0

# Paths. Note: use '/' instead of '\'
data_folder_path: "{data_folder_path}"
result_folder_path: "{data_folder_path}"
param_path: "../third_party/ncnn/weights/yolox.param"
bin_path: "../third_party/ncnn/weights/yolox.bin"

# Prior points
P_R_prior:
  - {jsonData['coord2_rwcoord']}
  - {jsonData['coord1_rwcoord']}
  - {jsonData['coord4_rwcoord']}
  - {jsonData['coord3_rwcoord']}
  - {jsonData['coord5_rwcoord']}
  - {jsonData['coord6_rwcoord']}

# Camera intrinsics
intrinsics: {jsonData['intrinsics']}

# Transform relationship from camera to body. TODO for QiMing
R_BC:
  - [0, 0, 1]
  - [1, 0, 0]
  - [0, 1, 0]
t_BC: {jsonData['t_BC']}

# Transform relationship from global NED to runway
R_RG:
 - [-5.78254156e-01, -8.15856652e-01,  2.34266594e-04]
 - [8.15856674e-01, -5.78254172e-01,  4.91971450e-07]
 - [1.35064257e-04,  1.91412449e-04,  9.99999973e-01]
t_RG: [0,0,0]
origin: [29.311463294312066,94.347669444313297,2949.007285491317]

# Sigma URA values
sigma_URA: [5.782, 9.362, 8.223, 4.069, 1.349, 1.327]

"""


with open(yaml_path, 'w') as yaml_file:
    yaml_file.write(yaml_content)

print(f"Save yaml as:  {yaml_path}")