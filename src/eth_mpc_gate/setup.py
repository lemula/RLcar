from glob import glob
from pathlib import Path
from setuptools import setup

package_name = 'eth_mpc_gate'

model_files = sorted(
    str(p) for p in Path('models/v3_strong').glob('*') if p.is_file()
)

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (f'share/{package_name}/config', glob('config/*.yaml')),
        (f'share/{package_name}/launch', glob('launch/*.launch.py')),
        (f'share/{package_name}/models/v3_strong', model_files),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    zip_safe=False,
    maintainer='RLcar maintainers',
    maintainer_email='todo@example.com',
    description='ETH V3 gated hybrid trajectory tracking with runtime-selectable base controllers (MPC, Pure Pursuit, PID) for RLcar.',
    license='Proprietary',
    entry_points={
        'console_scripts': [
            'tracker = eth_mpc_gate.tracker_node:main',
            'shadow = eth_mpc_gate.shadow_node:main',
            'replay = eth_mpc_gate.replay:main',
        ],
    },
)
