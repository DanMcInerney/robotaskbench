# What Interbotix's guide has an owner run in each terminal: ROS 2's setup, the workspace's, and that this ALOHA is the
# stationary one. /opt/rtb/aloha/ros is RTB's: its stand-in for Intel's realsense2_camera.
. /opt/ros/jazzy/setup.sh
export AMENT_PREFIX_PATH="/opt/rtb/aloha/ros:$AMENT_PREFIX_PATH"
. /home/aloha/interbotix_ws/install/setup.sh
export INTERBOTIX_ALOHA_IS_MOBILE=false
