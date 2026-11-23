"""Record the demo from a fixed overhead camera rendered by the Gazebo server (no screen capture).

Spawns a static model with a camera sensor into the running world, subscribes to its images over
gz-transport and pipes the raw frames into GStreamer (VP8 / WebM). One video frame per rendered
image, played at the sensor rate, so video time equals simulation time. Stops on SIGINT/SIGTERM.

    /usr/bin/python3 overhead_cam.py OUT.webm [--pose "x y z roll pitch yaw"] [--size 1280x720] [--rate 15]

The pose is in the Gazebo world frame (map = world + (15.1, 7.68)). The default looks straight down
on the demo 3 corridor from 10 m, inside the depot.
"""

import argparse
import signal
import subprocess
import sys
import threading
import time

from gz.msgs.entity_factory_pb2 import EntityFactory
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.image_pb2 import Image
from gz.transport import Node as GzNode

SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <pose>{pose}</pose>
    <link name="link">
      <sensor name="cam" type="camera">
        <always_on>1</always_on>
        <update_rate>{rate}</update_rate>
        <topic>{topic}</topic>
        <camera>
          <horizontal_fov>{hfov}</horizontal_fov>
          <image><width>{w}</width><height>{h}</height><format>R8G8B8</format></image>
          <clip><near>0.1</near><far>100</far></clip>
        </camera>
      </sensor>
    </link>
  </model>
</sdf>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pose", default="6.4 -0.63 10.0 0 1.5707 1.5708")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--rate", type=int, default=15)
    ap.add_argument("--hfov", type=float, default=1.75)
    ap.add_argument("--world", default="depot")
    ap.add_argument("--name", default="ft_overhead_cam")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    topic = f"/{a.name}/image"

    gst = subprocess.Popen(
        ["gst-launch-1.0", "-q", "-e", "fdsrc", "fd=0", "!",
         "rawvideoparse", f"width={w}", f"height={h}", "format=rgb", f"framerate={a.rate}/1", "!",
         "videoconvert", "!", "vp8enc", "deadline=1", "cpu-used=8", "threads=2", "target-bitrate=4000000", "!",
         "webmmux", "!", "filesink", f"location={a.out}"],
        stdin=subprocess.PIPE)
    lock = threading.Lock()
    stop = threading.Event()
    frames = [0]

    def on_image(msg: Image) -> None:
        if stop.is_set() or msg.width != w or msg.height != h:
            return
        with lock:
            try:
                gst.stdin.write(msg.data)
                frames[0] += 1
            except (BrokenPipeError, ValueError):
                stop.set()

    gz = GzNode()
    gz.subscribe(Image, topic, on_image)
    req = EntityFactory()
    req.sdf = SDF.format(name=a.name, pose=a.pose, rate=a.rate, topic=topic, hfov=a.hfov, w=w, h=h)
    ok, rep = gz.request(f"/world/{a.world}/create", req, EntityFactory, Boolean, 5000)
    print(f"overhead camera spawned: {bool(ok and rep.data)}, recording {topic} -> {a.out}", flush=True)
    if not (ok and rep.data):
        sys.exit(1)

    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    while not stop.is_set():
        time.sleep(0.2)
    with lock:
        gst.stdin.close()
    gst.wait(timeout=30)
    print(f"overhead camera: {frames[0]} frames", flush=True)


if __name__ == "__main__":
    main()
