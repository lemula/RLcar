from glob import glob
from setuptools import find_packages, setup

setup(name='sac_residual_tracking', version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/sac_residual_tracking']),
                  ('share/sac_residual_tracking', ['package.xml', 'README.md', 'requirements-inference.txt']),
                  ('share/sac_residual_tracking/config', glob('config/*.yaml')),
                  ('share/sac_residual_tracking/launch', glob('launch/*.launch.py')),
                  ('share/sac_residual_tracking/docs', glob('docs/*.json'))],
      install_requires=['setuptools', 'numpy'], tests_require=['pytest'], zip_safe=True,
      maintainer='RLcar maintainers', maintainer_email='todo@example.com', license='Proprietary',
      description='Bounded SAC steering compensation on the real-car PID controller.',
      entry_points={'console_scripts': ['sac_tracker = sac_residual_tracking.node:main']})
