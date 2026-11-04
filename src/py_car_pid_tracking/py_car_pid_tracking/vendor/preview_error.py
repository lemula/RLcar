import math


def preview_lateral_error(map_x: float, map_y: float, map_yaw: float, car_x: float, car_y: float) -> float:
    dx = car_x - map_x
    dy = car_y - map_y
    return -dx * math.sin(map_yaw) + dy * math.cos(map_yaw)
