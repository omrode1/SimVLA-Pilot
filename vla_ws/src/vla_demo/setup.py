import os

from setuptools import find_packages, setup

package_name = 'vla_demo'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'templates'),
            ['vla_demo/templates/index.html']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='omrode',
    maintainer_email='omrode.34@gmail.com',
    description='Interactive web UI and scripted demo recorder for SimVLA-Pilot.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'demo_ui_node = vla_demo.demo_ui_node:main',
            'demo_recorder = vla_demo.demo_recorder:main',
        ],
    },
)
