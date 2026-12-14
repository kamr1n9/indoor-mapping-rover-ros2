from setuptools import find_packages, setup

package_name = 'rover_nodes'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Kamran Agayev',
    maintainer_email='257349381+kamr1n9@users.noreply.github.com',
    description='Custom ROS 2 nodes of the Indoor Mapping Rover',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mecanum_drive = rover_nodes.mecanum_drive:main',
            'scan_filter = rover_nodes.scan_filter:main',
            'mission_runner = rover_nodes.mission_runner:main',
            'yolo_detector = rover_nodes.yolo_detector:main',
        ],
    },
)
