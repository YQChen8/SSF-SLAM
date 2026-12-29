#!/usr/bin/env python3
"""
by Yinqi, 02, 10, 2023
"""
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray
from pyquaternion import Quaternion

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
            move_gt_seg = frame["s_fg_mask"].reshape(-1)

        velodyne_points_pub.publish(cloud_message(points))

        bg_index = np.argwhere(move_gt_seg == 0).flatten()

        target = points[bg_index] + move_gt[bg_index]
        source = points[bg_index]
        R, t = slove_RT_by_SVD(target, source)
        q = Quaternion(matrix=R)
        para_t_q = np.hstack((t.flatten(), [q.x, q.y, q.z, q.w]))
        odom_pub.publish(Float64MultiArray(data=para_t_q))
        rate.sleep()
