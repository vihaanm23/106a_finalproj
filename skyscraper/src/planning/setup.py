from glob import glob

from setuptools import find_packages, setup

package_name = 'planning'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='skyscraper team',
    maintainer_email='team@example.com',
    description='Skyscraper planning: tower planner, motion, orchestrator',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'tf = planning.static_tf_transform:main',
            'planning_scene_obstacles = planning.planning_scene_obstacles:main',
            'orchestrator = planning.orchestrator:main',
            'verify_calibration = planning.verify_calibration:main',
        ],
    },
)
