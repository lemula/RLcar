from glob import glob
from setuptools import find_packages, setup

setup(
    name='vehicle_delay',version='0.1.0',packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',['resource/vehicle_delay']),
        ('share/vehicle_delay',['package.xml','README.md']),
        ('share/vehicle_delay/config',glob('config/*.yaml')),
        ('share/vehicle_delay/launch',glob('launch/*.launch.py')),
        ('share/vehicle_delay/docs',glob('docs/*')),
    ],
    install_requires=['setuptools'],tests_require=['pytest'],zip_safe=True,
    maintainer='RLcar maintainers',maintainer_email='todo@example.com',
    description='Sampled state and steering delay injection with live safety bypass.',
    license='Proprietary',
    entry_points={'console_scripts':['delay_bridge = vehicle_delay.delay_node:main']},
)
