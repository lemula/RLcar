from setuptools import find_packages, setup

setup(name='tracking_experiment', version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/tracking_experiment']),
                  ('share/tracking_experiment', ['package.xml', 'README.md'])],
      install_requires=['setuptools', 'matplotlib'], tests_require=['pytest'], zip_safe=True,
      maintainer='RLcar', maintainer_email='maintainer@example.com', license='MIT',
      description='Passive CSV and plots for real-car tracking',
      entry_points={'console_scripts': [
          'experiment_recorder = tracking_experiment.recorder:main',
          'export_results = tracking_experiment.export_results:main']})
