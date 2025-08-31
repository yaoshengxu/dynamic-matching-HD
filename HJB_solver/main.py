"""
The main file to solve RBM control solver problems.
"""

import json
import munch    # A dictionary subclass that supports attribute-style access (config.key instead of config['key'])
import os    # Provides utilities to interact with the operating system, such as file path manipulation
import logging   # Handles logging messages for tracking and debugging.

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'    # Sets the TensorFlow logging level to minimize output. '3' suppresses all but the most critical messages
from absl import app    # Generic entry point for Abseil Python applications
from absl import flags    # defines a distributed command line system
from absl import logging as absl_logging
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import equation as eqn    #an extentable Equation Parser and Evaluation System
from solver import ControlSolver

# These flags allow the user to customize the behavior of the program from the command line
# Registers a flag whose value can be any string.
flags.DEFINE_string('config_path', 'configs/RBMControlMatching.json',   
                    """The path to load json file.""")     # Path to the configuration JSON file
flags.DEFINE_string('exp_name', None,
                    """The name of numerical experiments, prefix for logging""")    # Name of the experiment (used for logging).

flags.DEFINE_boolean('dump', True,
                    """generate the data or load the existing data""")  # Whether to generate new data or use existing data

FLAGS = flags.FLAGS
FLAGS.log_dir = './logs'  # directory where to write event logs and output array

def main(argv):
    del argv
    if FLAGS.exp_name is None: # use config name as exp_name
        FLAGS.exp_name = os.path.splitext(os.path.basename(FLAGS.config_path))[0]
    with open(FLAGS.config_path) as json_data_file:     # Loads the JSON configuration file and converts it into a Munch object, enabling attribute-style access (config.key).
        config = json.load(json_data_file)
    config = munch.munchify(config)
    bsde = getattr(eqn, config.eqn_config.eqn_name)(config.eqn_config)    # Dynamically loads the equation specified in the configuration using getattr. This step instantiates a class or calls a function from the equation module based on eqn_name.

    # TensorFlow Setup
    tf.keras.backend.set_floatx(config.net_config.dtype)    # Sets the default float type.
    #dim = config.eqn_config.dim


    # Logging Setup
    if not os.path.exists(FLAGS.log_dir):
        os.mkdir(FLAGS.log_dir)

    # Retrieve Slurm Job ID (default to 'unknown' if not available)
    job_id = os.getenv('SLURM_JOB_ID', 'unknown')
    # Define the config filename using Slurm Job ID
    config_filename = f"slurm-{job_id}.json"

    path_prefix = os.path.join(FLAGS.log_dir, config_filename)
    with open('{}_config.json'.format(path_prefix), 'w') as outfile:
        json.dump(dict((name, getattr(config, name))    # allows you to store JSON data directly into a file
                       for name in dir(config) if not name.startswith('__')),
                  outfile, indent=2)
    logging.info(f"Configuration saved to: {config_filename}")

    # Logging Initialization:
    # Configures logging to display messages with their level (e.g., INFO, WARNING)
    absl_logging.get_absl_handler().setFormatter(logging.Formatter('%(levelname)-6s %(message)s'))
    absl_logging.set_verbosity('info')
    logging.info('Begin to solve %s ' % config.eqn_config.eqn_name)

    # Control Solver Initialization and Execution:
    Control_solver = ControlSolver(config, bsde)
    # dump_flag = FLAGS.dump
    # Control_solver.gen_samples(dump = dump_flag, load = not dump_flag)
    Control_solver.train()

    
if __name__ == '__main__':
    app.run(main)
