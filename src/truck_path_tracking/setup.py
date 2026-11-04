from glob import glob
import os

from setuptools import find_packages, setup


package_name = "truck_path_tracking"


setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml", "README.md"]),
        (
            os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py"),
        ),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "path"), glob("path/*.yaml")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools", "PyYAML"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="TODO maintainer",
    maintainer_email="todo@example.com",
    description=(
        "LuMo mocap based teach-and-repeat path tracking for an Ackermann truck."
    ),
    license="MIT",
    entry_points={
        "console_scripts": [
            "mocap_pose_adapter = "
            "truck_path_tracking.mocap_pose_adapter:main",
            "trajectory_recorder = "
            "truck_path_tracking.trajectory_recorder:main",
            "pure_pursuit_controller = "
            "truck_path_tracking.pure_pursuit_controller:main",
            "safety_supervisor = "
            "truck_path_tracking.safety_supervisor:main",
            "longitudinal_controller = "
            "truck_path_tracking.longitudinal_controller:main",
            "fixed_throttle_controller = "
            "truck_path_tracking.fixed_throttle_controller:main",
            "stm32_serial_bridge = "
            "truck_path_tracking.stm32_serial_bridge:main",
        ],
    },
)
