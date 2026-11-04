from glob import glob
from setuptools import find_packages, setup

setup(
    name="state_receive", version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={"state_receive.sdk": ["*.proto"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/state_receive"]),
        ("share/state_receive", ["package.xml", "README.md"]),
        ("share/state_receive/launch", glob("launch/*.launch.py")),
        ("share/state_receive/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"], tests_require=["pytest"],
    zip_safe=True, maintainer="RLcar maintainers",
    maintainer_email="todo@example.com",
    description="LuMo motion-capture state receiver and rear-axle odometry.",
    license="Proprietary",
    entry_points={"console_scripts": [
        "state_receive_node = state_receive.mocap_pose_adapter:main",
        "mocap_pose_adapter = state_receive.mocap_pose_adapter:main",
    ]},
)
