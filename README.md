# dynamic-matching-HD

Code for the paper:  
*Dynamic Control of Stochastic Matching Systems in Heavy Traffic: An Effective Computational Method for High-Dimensional Problems*  
[https://arxiv.org/abs/2509.00809](https://arxiv.org/abs/2509.00809)

---

## HJB_solver
Python implementation of Subroutines 1–3 in Section 5.  
The method uses fully connected deep neural networks in TensorFlow 2.17.0.

---

## simulation
C++ code for running simulations of benchmark policies and the proposed policy.  
This folder includes one test example, **24D (II)**. Other test examples can be replicated by modifying the parameters described in the paper.

---

## test_problems
Includes:
1. **configs** — best training configurations saved for all test problems.  
2. **trained_models** — best trained models corresponding to each test problem.

---

## support
1. **generate_config_sim_24d** — sets parameter configurations for model training, using the 24D (II) test example.  
2. **generate_model_hd24** — processes the neural network model so it can be applied in the C++ simulation, using the 24D (II) test example.