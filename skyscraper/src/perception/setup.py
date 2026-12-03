from setuptools import find_packages, setup

package_name = 'perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='skyscraper team',
    maintainer_email='team@example.com',
    description='Skyscraper perception: blocks, tape and tower state from the RealSense cloud',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'block_detector = perception.block_detector:main',
            'tape_detector = perception.tape_detector:main',
            'tower_state = perception.tower_state:main',
            'hsv_tuner = perception.hsv_tuner:main',
        ],
    },
)
