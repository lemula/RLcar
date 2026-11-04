from glob import glob
from setuptools import find_packages, setup

setup(
    name='py_car_pid_tracking', version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/py_car_pid_tracking']),
        ('share/py_car_pid_tracking', ['package.xml', 'README.md']),
        ('share/py_car_pid_tracking/config', glob('config/*.yaml')),
        ('share/py_car_pid_tracking/launch', glob('launch/*.launch.py')),
        ('share/py_car_pid_tracking/path', glob('path/*.yaml')),
        ('share/py_car_pid_tracking/docs', glob('docs/*')),
    ],
    install_requires=['setuptools'], tests_require=['pytest'], zip_safe=True,
    maintainer='RLcar maintainers', maintainer_email='todo@example.com',
    description='py_car preview/heading PID steering with gated fixed throttle.',
    license='Proprietary',
    entry_points={'console_scripts': [
        'pid_tracker = py_car_pid_tracking.pid_node:main',
    ]},
)
