"""Check the sample values and channel layout of microphone blocks sent over ROS 2."""
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Float32MultiArray

from diffractroom.isaac import ros2_publisher

TOPIC, FS = "mic_array/audio", 16000

rclpy.init()
pub, sub = rclpy.create_node("mic_array_pub"), rclpy.create_node("mic_array_sub")
got = []
sub.create_subscription(Float32MultiArray, TOPIC, got.append, 10)
send = ros2_publisher(pub, TOPIC, fs=FS)
ex = SingleThreadedExecutor()
ex.add_node(pub)
ex.add_node(sub)
t0 = time.time()
while sub.count_publishers(TOPIC) == 0 or pub.count_subscribers(TOPIC) == 0:
    ex.spin_once(timeout_sec=0.1)
    if time.time() - t0 > 10:
        raise RuntimeError("the nodes did not discover each other")
time.sleep(0.5)
blocks = [np.random.default_rng(k).standard_normal((4, n)) for k, n in enumerate((267, 266, 267, 320, 1))]
for k, b in enumerate(blocks):                      # Samples per block
    send(b, (k + 1) / 60)
t0 = time.time()
while len(got) < len(blocks) and time.time() - t0 < 10:
    ex.spin_once(timeout_sec=0.1)
ok = len(got) == len(blocks)
for m, b in zip(got, blocks):
    dims = [(d.label, d.size, d.stride) for d in m.layout.dim]
    ok &= dims == [("channel", 4, 4 * b.shape[1]), ("sample@%d" % FS, b.shape[1], b.shape[1])]
    ok &= np.array_equal(np.array(m.data, np.float32).reshape(b.shape), b.astype(np.float32))
print("received %d of %d blocks; layout and data equal: %s" % (len(got), len(blocks), ok))
ex.shutdown()
pub.destroy_node()
sub.destroy_node()
rclpy.shutdown()
