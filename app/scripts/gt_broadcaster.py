#!/usr/bin/env python3
import rospy
from gazebo_msgs.msg import ModelStates
import tf2_ros
from geometry_msgs.msg import TransformStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler

from gt_offset import detect_map_origin, find_robot_index, world_to_map


class GroundTruthTF:
    def __init__(self):
        rospy.init_node("ground_truth_tf")

        # Parameters (so you can override via launch file)
        self.robot_name = rospy.get_param("~robot_name", "turtlebot3_waffle")
        self.parent_frame = rospy.get_param("~parent_frame", "map")
        self.child_frame = rospy.get_param("~child_frame", "base_link_gt")
        # Optional manual override: [x, y, yaw] of the map origin in the Gazebo world
        self.map_origin = rospy.get_param("~map_origin", None)
        self.last_stamp = rospy.Time(0)

        # TF broadcaster
        self.br = tf2_ros.TransformBroadcaster()

        # Subscriber
        rospy.Subscriber("/gazebo/model_states", ModelStates, self.callback)

        rospy.loginfo(f"[GT TF] Tracking robot: {self.robot_name}")

    def callback(self, msg):
        if self.map_origin is None:
            world, origin = detect_map_origin(msg.name)
            if origin is None:
                rospy.logwarn_once(f"[GT TF] Unknown world (models: {msg.name}); assuming map == Gazebo world. "
                                   "Set ~map_origin to override.")
                origin = (0.0, 0.0, 0.0)
            else:
                rospy.loginfo(f"[GT TF] Detected world '{world}', map origin in Gazebo world: {origin}")
            self.map_origin = origin

        i = find_robot_index(msg.name, self.robot_name)
        if i is None:
            rospy.logwarn_throttle(5.0, f"[GT TF] Robot not found in ModelStates. Available models: {msg.name}")
            return

        pose = msg.pose[i]

        now = rospy.Time.now()

        if now == self.last_stamp:
            return

        self.last_stamp = now

        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        x, y, yaw = world_to_map(pose.position.x, pose.position.y, yaw, self.map_origin)
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)

        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = self.parent_frame
        t.child_frame_id = self.child_frame

        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = pose.position.z

        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw

        self.br.sendTransform(t)


if __name__ == "__main__":
    try:
        node = GroundTruthTF()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
