from glob import glob
from pathlib import Path
from setuptools import setup

# Older deployments keep these files directly under models. The car also has
# a reorganized eth1213 directory for the same PP4 release.
pp4_files = {p.name: str(p) for p in Path('models/eth1213').glob('*') if p.is_file()}
pp4_files.update({p.name: str(p) for p in Path('models').glob('*') if p.is_file()})

setup(
    name='eth_shadow', version='0.1.0', packages=['eth_shadow'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/eth_shadow']),
        ('share/eth_shadow', ['package.xml']),
        ('share/eth_shadow/models', sorted(pp4_files.values())),
        ('share/eth_shadow/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'], tests_require=['pytest'], zip_safe=False,
    maintainer='RLcar maintainers', maintainer_email='todo@example.com',
    description='ETH v2 TCN-GRU shadow and safety-gated tracking for RLcar.',
    license='Proprietary',
    entry_points={'console_scripts': [
        'test_paths = eth_shadow.check_paths:main',
        'tracker = eth_shadow.tracker:main',
        'shadow = eth_shadow.node:main', 'replay = eth_shadow.policy:main',
    ]},
)
