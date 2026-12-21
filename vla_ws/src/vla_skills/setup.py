from setuptools import find_packages, setup

package_name = 'vla_skills'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='omrode',
    maintainer_email='omrode.34@gmail.com',
    description='Learned robot skill nodes (ACT policy execution)',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'act_skill_node = vla_skills.act_skill_node:main',
        ],
    },
)
