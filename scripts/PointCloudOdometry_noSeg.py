#!/usr/bin/env python3
"""
by Yinqi, 02, 10, 2023
"""
from collections import Counter

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray
from pyquaternion import Quaternion
from sklearn.mixture import GaussianMixture

from ActiveSceneFlow.ros_io import cloud_message, frame_files, solve_rt as slove_RT_by_SVD


if __name__ == '__main__':
    rospy.init_node('velodyne_points_odometry_node', anonymous=True)
    velodyne_points_pub = rospy.Publisher('velodyne_points', PointCloud2, queue_size=100)
    odom_pub = rospy.Publisher('frame_odom1', Float64MultiArray, queue_size=100)  # 里程计话题发布者
    rate = rospy.Rate(10)

    filenames = frame_files(rospy.get_param("~DATASET_PATH", None))
    for filename in filenames:
        if rospy.is_shutdown():
            break
        with np.load(filename, allow_pickle=False) as frame:
            points = frame["pos1"]
            move_gt = frame["gt"]

        velodyne_points_pub.publish(cloud_message(points))

        move_gt_addPC = np.concatenate((move_gt, points), axis=1)
        model = GaussianMixture(n_components=2)
        all_label = model.fit_predict(move_gt_addPC)
        bg_label = Counter(all_label).most_common(1)[0][0]
        bg_index = np.argwhere(all_label == bg_label).flatten()

        target = points[bg_index] + move_gt[bg_index]
        source = points[bg_index]
        R, t = slove_RT_by_SVD(target, source)
        q = Quaternion(matrix=R)
        para_t_q = np.hstack((t.flatten(), [q.x, q.y, q.z, q.w]))
        odom_pub.publish(Float64MultiArray(data=para_t_q))
        rate.sleep()
