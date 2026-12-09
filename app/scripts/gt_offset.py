"""Helpers to express Gazebo ground truth in the map frame.

The maps were built with gmapping, so the `map` origin is wherever the robot's
odometry started during mapping -- not the Gazebo world origin. Each map thus
has a fixed pose in the Gazebo world. Since every bag records
/gazebo/model_states, the world (and therefore the map) can be recognised from
the static model names it contains.
"""
import math

# World signature (a model name that only exists in that world) ->
# pose (x, y, yaw) of the map origin expressed in the Gazebo world frame.
MAP_ORIGINS = {
    "turtlebot3_plaza": (-0.7, 0.0, 0.0),  # stage_bin / stage_4 worlds
    "turtlebot3_house": (0.0, 0.0, 0.0),  # house world
    "ros_symbol":       (0.0, 0.0, 0.0),   # turtlebot3_world
}

ROBOT_NAMES = ("turtlebot3_waffle", "turtlebot3_waffle_pi", "turtlebot3_burger", "turtlebot3")


def detect_map_origin(model_names):
    """Return (signature, (x, y, yaw)) for the first known world, or (None, None)."""
    for signature, origin in MAP_ORIGINS.items():
        if signature in model_names:
            return signature, origin
    return None, None


def resolve_map_origin(model_names, tag="GT"):
    """detect_map_origin with logging; falls back to the identity for unknown worlds."""
    import rospy
    world, origin = detect_map_origin(model_names)
    if origin is None:
        rospy.logwarn(f"[{tag}] Unknown world (models: {model_names}); assuming map == Gazebo world. "
                      "Set ~map_origin to override.")
        return (0.0, 0.0, 0.0)
    rospy.loginfo(f"[{tag}] Detected world '{world}', map origin in Gazebo world: {origin}")
    return origin


def find_robot_index(model_names, preferred=None):
    """Index of the robot model, trying `preferred` first, then known TurtleBot3 names."""
    candidates = ((preferred,) if preferred else ()) + ROBOT_NAMES
    for name in candidates:
        if name in model_names:
            return model_names.index(name)
    return None


def world_to_map(x, y, yaw, origin):
    """Transform a world-frame pose (x, y, yaw) into the map frame."""
    ox, oy, oyaw = origin
    dx, dy = x - ox, y - oy
    c, s = math.cos(oyaw), math.sin(oyaw)
    map_yaw = math.atan2(math.sin(yaw - oyaw), math.cos(yaw - oyaw))
    return c * dx + s * dy, -s * dx + c * dy, map_yaw
