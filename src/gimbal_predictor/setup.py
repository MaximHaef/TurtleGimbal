from pathlib import Path

from setuptools import find_packages, setup

package_name = 'gimbal_predictor'


def model_files():
    """Install every folder in models/ (written by tools/flow_predictor/export_onnx.py)."""
    out = [(f'share/{package_name}/models', ['models/README.md'])]
    for d in sorted(Path('models').iterdir()):
        if d.is_dir():
            out.append((f'share/{package_name}/models/{d.name}',
                        [str(f) for f in sorted(d.iterdir()) if f.is_file()]))
    return out


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + model_files(),
    install_requires=['setuptools'],  # + onnxruntime (pip), see models/README.md
    zip_safe=True,
    maintainer='Maxim Häfner',
    maintainer_email='haefner.maxim@gmail.com',
    description='Predicts base angular velocity from robot commands (physical model + flow-matching residuals).',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'predictor_node = gimbal_predictor.predictor_node:main',
            'bench_models = gimbal_predictor.bench_models:main',
        ],
    },
)
