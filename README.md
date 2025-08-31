# dynamic-matching-HD

Code for the paper: *Dynamic control of stochastic matching systems in heavy traffic: An effective computational method for high-dimensional problems*.


## HJB_solver
Python implementation of Subroutines 1–3 in Section 5.
The method uses fully connected deep neural networks in TensorFlow 2.17.0.

## simulation
C++ code for running simulations of benchmark policies and our proposed policy.
This folder includes one test example: 24D (II). Other test examples can be replicated by replacing the parameters introduced in the paper.

## support
Includes:
	1.	generate_config_sim_24d: sets parameter configurations for model training, using the 24D (II) test example.
	2.	generate_model_hd24: processes the neural network model so it can be applied in the C++ simulation, using the 24D (II) test example.
	3.	saved_models: best trained models, saved for all test problems.