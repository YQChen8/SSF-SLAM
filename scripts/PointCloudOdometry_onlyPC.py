#!/usr/bin/env python3
"""
by Yinqi, 02, 10, 2023
"""
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2

from ActiveSceneFlow.ros_io import cloud_message, frame_files


if __name__ == '__main__':

    rospy.init_node('velodyne_points_node', anonymous=True)
    velodyne_points_pub = rospy.Publisher('velodyne_points', PointCloud2, queue_size=10)
    rate = rospy.Rate(10)

    filenames = frame_files(rospy.get_param("~DATASET_PATH", None))
    for filename in filenames:
        if rospy.is_shutdown():
            break
        with np.load(filename, allow_pickle=False) as frame:
            points = frame["pos1"]

        velodyne_points_pub.publish(cloud_message(points))
        rate.sleep()
