from setuptools import setup

setup(
    name='nctb',
    version='0.0.1',
    install_requires=[
        'importlib-metadata; python_version<"3.10"',
        'xarray',
        'numpy',
    ],
)