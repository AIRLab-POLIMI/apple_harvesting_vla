# Copy this file to cameras.sh and set the serial numbers of your RealSense cameras (lerobot-find-cameras realsense).
WRIST=WRIST_SERIAL
EXTERNAL=EXTERNAL_SERIAL

# camera1 = wrist, camera2 = external: the policies look for these names, do not swap them.
export CAMERAS='{"camera1":{"type":"intelrealsense","serial_number_or_name":"'$WRIST'","width":640,"height":360,"fps":30},"camera2":{"type":"intelrealsense","serial_number_or_name":"'$EXTERNAL'","width":640,"height":360,"fps":30}}'
