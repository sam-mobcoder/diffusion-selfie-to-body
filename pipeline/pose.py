from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class PoseTemplate:
    name: str
    joints: Dict[str, Tuple[int, int]]


class PoseFactory:
    """
    Generates synthetic OpenPose-like skeleton maps with varied body posture.
    These maps are consumed by OpenPose ControlNet.
    """

    LIMBS = [
        ("neck", "left_shoulder"),
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("neck", "right_shoulder"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("neck", "hip"),
        ("hip", "left_knee"),
        ("left_knee", "left_ankle"),
        ("hip", "right_knee"),
        ("right_knee", "right_ankle"),
    ]

    COLORS = {
        "joints": (255, 255, 255),
        "limbs": (0, 255, 255),
    }

    def __init__(self, size: Tuple[int, int] = (1024, 1024)) -> None:
        self.width, self.height = size

    def _base(self, shift_x: int = 0, shift_y: int = 0) -> Dict[str, Tuple[int, int]]:
        cx = self.width // 2 + shift_x
        y = self.height // 2 + shift_y
        return {
            "neck": (cx, y - 180),
            "left_shoulder": (cx - 90, y - 170),
            "right_shoulder": (cx + 90, y - 170),
            "left_elbow": (cx - 160, y - 70),
            "right_elbow": (cx + 160, y - 70),
            "left_wrist": (cx - 210, y + 30),
            "right_wrist": (cx + 210, y + 30),
            "hip": (cx, y - 10),
            "left_knee": (cx - 70, y + 180),
            "right_knee": (cx + 70, y + 180),
            "left_ankle": (cx - 90, y + 340),
            "right_ankle": (cx + 90, y + 340),
        }

    def _templates(self) -> Dict[str, PoseTemplate]:
        p0 = self._base()
        p1 = self._base(shift_x=-80)
        p1["right_wrist"] = (p1["right_wrist"][0] + 50, p1["right_wrist"][1] - 40)
        p2 = self._base(shift_x=70)
        p2["left_wrist"] = (p2["left_wrist"][0] - 70, p2["left_wrist"][1] - 20)
        p3 = self._base()
        p3["left_elbow"] = (p3["left_elbow"][0] + 40, p3["left_elbow"][1] - 100)
        p3["left_wrist"] = (p3["left_wrist"][0] + 90, p3["left_wrist"][1] - 190)
        p4 = self._base()
        p4["right_elbow"] = (p4["right_elbow"][0] - 40, p4["right_elbow"][1] - 100)
        p4["right_wrist"] = (p4["right_wrist"][0] - 90, p4["right_wrist"][1] - 190)
        p5 = self._base(shift_x=-120)
        p5["left_knee"] = (p5["left_knee"][0] - 40, p5["left_knee"][1] - 30)
        p5["left_ankle"] = (p5["left_ankle"][0] - 70, p5["left_ankle"][1] - 40)
        p6 = self._base(shift_x=120)
        p6["right_knee"] = (p6["right_knee"][0] + 40, p6["right_knee"][1] - 30)
        p6["right_ankle"] = (p6["right_ankle"][0] + 70, p6["right_ankle"][1] - 40)
        p7 = self._base()
        p7["left_wrist"] = (p7["left_wrist"][0] + 80, p7["left_wrist"][1] - 120)
        p7["right_wrist"] = (p7["right_wrist"][0] - 80, p7["right_wrist"][1] - 120)
        p8 = self._base()
        p8["left_shoulder"] = (p8["left_shoulder"][0] - 20, p8["left_shoulder"][1] + 20)
        p8["right_shoulder"] = (p8["right_shoulder"][0] + 20, p8["right_shoulder"][1] + 20)
        p8["left_elbow"] = (p8["left_elbow"][0] - 40, p8["left_elbow"][1] + 40)
        p8["right_elbow"] = (p8["right_elbow"][0] + 40, p8["right_elbow"][1] + 40)
        p9 = self._base()
        p9["hip"] = (p9["hip"][0], p9["hip"][1] + 40)
        p9["left_knee"] = (p9["left_knee"][0], p9["left_knee"][1] + 20)
        p9["right_knee"] = (p9["right_knee"][0], p9["right_knee"][1] + 20)

        return {
            "airport": PoseTemplate("airport", p1),
            "railway_station": PoseTemplate("railway_station", p2),
            "bus_stand": PoseTemplate("bus_stand", p3),
            "cafeteria": PoseTemplate("cafeteria", p9),
            "office": PoseTemplate("office", p8),
            "street": PoseTemplate("street", p5),
            "shopping_mall": PoseTemplate("shopping_mall", p6),
            "park": PoseTemplate("park", p7),
            "gym": PoseTemplate("gym", p4),
            "restaurant": PoseTemplate("restaurant", p0),
        }

    def _render(self, pose: PoseTemplate) -> Image.Image:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        joints = pose.joints

        for a, b in self.LIMBS:
            p1 = joints[a]
            p2 = joints[b]
            cv2.line(canvas, p1, p2, self.COLORS["limbs"], 8)

        for _, point in joints.items():
            cv2.circle(canvas, point, 10, self.COLORS["joints"], -1)

        return Image.fromarray(canvas)

    def build_pose_map(self) -> Dict[str, Image.Image]:
        templates = self._templates()
        return {scene: self._render(template) for scene, template in templates.items()}
