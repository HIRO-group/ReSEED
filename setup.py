#!/usr/bin/env python
from setuptools import setup, find_packages

with open("README.md", "r", encoding='utf-8') as fh:
    long_description = fh.read()

setup(name='ReSEED',
      version='0.1.0',
      description='Experiments using contrastive losses',
      long_description=long_description,
      long_description_content_type="text/markdown",
      author='Stéphane Aroca-Ouellette',
      author_email='stephane.aroca-ouellette@colorado.edu',
      url='https://github.com/StephAO/ReSEED',
      download_url='https://github.com/StephAO/ReSEED',
      keywords=['Constrastive Losses'],
      # packages=find_packages('oai_agents'),
      # package_dir={"": "oai_agents"},
      packages=['reseed', 'reseed.modelling', 'text_traj_datasets.abcds_dataset',
                'text_traj_datasets.cubes_dataset', 'text_traj_datasets.house_dataset'],
      package_dir={
          'reseed': 'reseed',
          'reseed.modelling': 'reseed/modelling',
          'text_traj_datasets.abcds_dataset' : 'text_traj_datasets/abcds_dataset',
          'text_traj_datasets.cubes_dataset': 'text_traj_datasets/cubes_dataset',
          'text_traj_datasets.house_dataset': 'text_traj_datasets/house_dataset'

},
      # package_data={
      #   'oai_agents' : [
      #     'data/*.pickle'
      #   ],
      # },
      install_requires=[
        'evaluate',
        'numpy',
        'torch_optimizer',
        'transformers',
        'wandb',
        'anthropic',
        'openai',
      ],
    )
