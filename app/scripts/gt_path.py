#!/usr/bin/env python3
import rospy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler

from gt_offset import resolve_map_origin, find_robot_index, world_to_map


class GroundTruthPath:
    def __init__(self):
        rospy.init_node("ground_truth_path")

        # Parameters
        self.robot_name = rospy.get_param("~robot_name", "turtlebot3_waffle")
        self.frame_id = rospy.get_param("~frame_id", "map")
        self.max_path_length = rospy.get_param("~max_path_length", 2000)
        # Optional manual override: [x, y, yaw] of the map origin in the Gazebo world
        self.map_origin = rospy.get_param("~map_origin", None)

        # Publisher
        self.path_pub = rospy.Publisher("/ground_truth/path", Path, queue_size=10)

        # Path message
        self.path = Path()
        self.path.header.frame_id = self.frame_id
        self.last_update_time = rospy.Time(0)
        self.publish_period = rospy.Duration(0.1)  # 10 Hz

        # Subscriber
        rospy.Subscriber("/gazebo/model_states", ModelStates, self.callback)

        rospy.loginfo(f"[GT PATH] Tracking robot: {self.robot_name}")


    def callback(self, msg):
        if self.map_origin is None:
            self.map_origin = resolve_map_origin(msg.name, "GT PATH")

        i = find_robot_index(msg.name, self.robot_name)
        if i is None:
            return

        pose = msg.pose[i]
        now = rospy.Time.now()

        if (now - self.last_update_time) < self.publish_period:
            return

        self.last_update_time = now

        # Build PoseStamped
        pose_stamped = PoseStamped()
        pose_stamped.header.stamp = now
        pose_stamped.header.frame_id = self.frame_id

        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        x, y, yaw = world_to_map(pose.position.x, pose.position.y, yaw, self.map_origin)
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)

        pose_stamped.pose.position.x = x
        pose_stamped.pose.position.y = y
        pose_stamped.pose.position.z = pose.position.z
        pose_stamped.pose.orientation.x = qx
        pose_stamped.pose.orientation.y = qy
        pose_stamped.pose.orientation.z = qz
        pose_stamped.pose.orientation.w = qw

        # Append to path
        self.path.header.stamp = now
        

        self.path.poses.append(pose_stamped)

        # Limit path length
        if len(self.path.poses) > self.max_path_length:
            self.path.poses.pop(0)

        # Publish
        self.path_pub.publish(self.path)


if __name__ == "__main__":
    try:
        node = GroundTruthPath()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass