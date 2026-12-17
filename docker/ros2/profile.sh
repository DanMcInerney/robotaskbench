# A login shell's /etc/profile resets PATH, which drops ROS 2's `ros2` (the harness's shell is `bash -lc`): put it back.
case ":$PATH:" in
    *:/opt/ros/jazzy/bin:*) ;;
    *) PATH="/opt/ros/jazzy/bin:$PATH"; export PATH ;;
esac
