from setuptools import setup

package_name = "vsfc_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 nodes that run the vsfc estimator and controllers on PX4 SITL + Gazebo.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "g1_offboard = vsfc_ros.g1_offboard:main",
            "g2_formation = vsfc_ros.g2_formation:main",
        ],
    },
)
