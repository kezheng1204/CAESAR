from setuptools import find_packages, setup


setup(
    name="caesar-kitti",
    version="0.1.0",
    description="CAESAR for KITTI odometry with FCGF and SphereFormer",
    python_requires=">=3.10",
    packages=find_packages(include=["caesar", "caesar.*", "experiments", "experiments.kitti_fcgf"]),
    package_data={
        "caesar.datasets.kitti": ["range_similarity.npz"],
        "caesar.modules.fcgf": ["LICENSE"],
        "caesar.modules.sc2pcr": ["LICENSE"],
        "experiments.kitti_fcgf": ["configs/*.yaml"],
    },
    install_requires=["numpy", "open3d>=0.19", "PyYAML", "scipy", "tqdm"],
    entry_points={
        "console_scripts": [
            "caesar-train=experiments.kitti_fcgf.trainval:main",
            "caesar-test=experiments.kitti_fcgf.test:main",
        ]
    },
)
