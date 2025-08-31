import logging
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import ops
import os
from tqdm import tqdm
from munch import Munch
LAMBDA = 0
from scipy.stats import multivariate_normal as normal

class ControlSolver(object):
    """
    The fully connected neural network model.
    Define a ControlSolver class to solve stochastic control problems using neural networks within a TensorFlow framework. 
    """
    def __init__(self, config, bsde):
        
        self.eqn_config = config.eqn_config
        self.net_config = config.net_config
        self.train_config = config.train_config
        self.bsde = bsde
        self.comments =  config.eqn_config._comment
        self.z0 = config.eqn_config.z0
        self.R_matrix = np.array(config.eqn_config.R_matrix)
        self.dimQueue = len(self.R_matrix) 
        self.loss_rec = []
        self.loss_rec_train = []
        self.val_rec = []
        self.true_ld = 0.0
        

        if "control" in self.train_config:
            self.control = True

        self.model_critic = CriticModel(config, bsde)
        
        # eg. use a learning rate that's 1.0 for the first 100001 steps, 0.5 for the next 10000 steps, and 0.1 for any additional steps.
        lr_schedule_critic = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            self.net_config.lr_boundaries_critic, self.net_config.lr_values_critic)
        self.optimizer_critic = tf.keras.optimizers.Adam(learning_rate=lr_schedule_critic, epsilon=1e-8)
      

        self.discount = self.eqn_config.discount
        if self.discount < 1e-9:
            self.steady_flag = True  
        else:
            self.steady_flag = False

    def gen_filename(self):
        T = self.eqn_config.total_time_critic
        N = self.eqn_config.num_time_interval_critic
        Total_iterations = self.net_config.num_iterations
        suffix = self.comments + "_" + self.eqn_config.eqn_name + "_" + self.net_config.transformation + "_" + str(self.net_config.num_hiddens_critic[0]) +"_" + str(self.net_config.num_hiddens_critic[0]) + str(self.net_config.num_hiddens_critic[-1]) + "_" 
        suffix = suffix + str (self.bsde.mu[0])+ "_" + str (self.bsde.discount) + "_" + str (self.bsde.b)+"_" + str(T) 
        suffix = suffix + "_" + str(N) + "_" + str(Total_iterations) +"_dimQA="+str(self.bsde.dimQueue)+str(self.bsde.dimActivity) + "_" +str(self.net_config.batch_size)
        suffix = suffix + "_" + self.net_config.activation +  "_" + str(self.bsde.n)+ "_" + str(self.bsde.gamma[0])+ "_" + str(self.bsde.h[0])+ "_" + str(self.bsde.a[0]) 
        suffix = suffix.replace(" ","")
        return suffix

    def train(self):

        start_time = time.time()

        # Set parameters
        true_ld = self.true_ld
        T = self.eqn_config.total_time_critic
        N = self.eqn_config.num_time_interval_critic
        z0 = self.eqn_config.z0
        batch_size = self.net_config.batch_size
        suffix = self.gen_filename()
        z0 = np.ones(self.dimQueue) * self.z0
        x0 = np.tile(z0, batch_size).reshape([batch_size, len(z0)])
        logging.info(suffix)

        # validation data
        logging.info("Warm up for 2000 iterations of validation")
        #warm up for 2000 iterations
        for step in range(2000): 
            y_sample, dw_sample, x0, y_delta_sample = self.bsde.gen_samples(batch_size, T, N, x0)
        
        logging.info("generate 200 validation data")
        # generate validation data
        for step in range(2000):            
            if step == 0:               
                validation_y_sample, validation_dw_sample, x0, validation_y_delta_sample= self.bsde.gen_samples(batch_size, T, N, x0)                
            else:                
                y_sample, dw_sample, x0, y_delta_sample = self.bsde.gen_samples(batch_size, T, N, x0)                              
                validation_dw_sample = np.append(validation_dw_sample, dw_sample, axis = 0)
                validation_y_sample = np.append(validation_y_sample, y_sample, axis = 0)
                validation_y_delta_sample = np.append(validation_y_delta_sample, y_delta_sample, axis = 0)

        
        valid_data_critic = (tf.cast(0.0, dtype=tf.float64), validation_dw_sample, validation_y_sample, validation_y_delta_sample)

        logging.info("generate training data")
        # reset to generate training 
        x0 = np.tile(z0, batch_size).reshape([batch_size, len(z0)])
        
        y_sample, dw_sample, x0, y_delta_sample = self.bsde.gen_samples(batch_size, T, N, x0)
        # Begin optimizer iteration
        for step in range(self.net_config.num_iterations):
            # Generate training data for the current step
            y_sample, dw_sample, x0, y_delta_sample = self.bsde.gen_samples(batch_size, T, N, x0)

            # Compute the lower bound
            a_lowbound = max(true_ld, 0.0)
            a_lowbound = tf.cast(a_lowbound, dtype=tf.float64)

            # Log training results periodically
            if step % self.net_config.logging_frequency == 0 or step == self.net_config.num_iterations - 1:
                logging.info("lower_bound: %.3f", a_lowbound)

                # Compute validation loss
                x00 = np.ones([batch_size, self.bsde.dimQueue]) * 2
                valid_loss_critic, err_value = self.loss_critic(valid_data_critic, training=False, use_NN=True)
                valid_loss_critic = valid_loss_critic.numpy()
                self.loss_rec.append(valid_loss_critic)
                self.val_rec.append(err_value)

                # Compute gradients and value for logging
                cur_grad = self.compute_grad(x00).numpy()
                cur_value = self.compute_value(x00).numpy()
                elapsed_time = time.time() - start_time

                # Compute training loss for the current batch
                train_data = (a_lowbound, dw_sample, y_sample, y_delta_sample)
                train_loss_critic, train_err_value = self.loss_critic(train_data, training=False, use_NN=True)
                train_loss_critic = train_loss_critic.numpy()
                self.loss_rec_train.append(train_loss_critic)

                # Log current status
                logging.info(
                    "validation loss: %.6f, training loss: %.6f", valid_loss_critic, train_loss_critic
                )
                logging.info(
                    "step: %5u, Current Val: %.4f, cur_V: %.4f, cur_grad: %.4f, elapsed time: %3u",
                    step, err_value, cur_value, cur_grad, elapsed_time,
                )

                # Save models and logs
                fig_folder = "figs_" + self.net_config.activation + "/"
                log_folder = "logs_" + self.net_config.activation + "/"
                os.makedirs(fig_folder, exist_ok=True)
                os.makedirs(log_folder, exist_ok=True)
                filename = "models/" + suffix
                self.model_critic.NN_value.save(filename + ".keras")
                self.model_critic.NN_value_grad.save(filename + "_grad.keras")

                np.savetxt(
                    "logs_" + self.net_config.activation + "/" + suffix,
                    np.stack([self.val_rec, self.loss_rec, self.loss_rec_train]),
                )

            # Train on the current batch
            train_data = (a_lowbound, dw_sample, y_sample, y_delta_sample)
            self.train_step_critic(train_data)

        # Final model saving
        filename = "models/" + suffix
        self.model_critic.NN_value.save(filename + ".keras")
        np.savetxt(
            "logs_" + self.net_config.activation + "/" + suffix,
            np.stack([self.val_rec, self.loss_rec, self.loss_rec_train]),
        )

            

    def loss_critic(self, inputs, training, use_NN):
        """
        The loss_critic function calculates the loss for the critic model during training or validation. 
        The critic model in reinforcement learning or control problems typically estimates the value function or the cost function.
        """
        delta, cur_val, negative_loss = self.model_critic(inputs, training=training, use_NN=use_NN)

        # delta: difference between predicted and target values (residual or error)
        # cur_val represents the current value function estimate
        # negative_loss is a component of the loss that might be used for regularization or additional penalty terms

        # The loss is calculated using the variance of delta, normalized by the square of total_time_critic
        if self.steady_flag:
            loss = tf.math.reduce_variance(delta) / self.eqn_config.total_time_critic ** 2 
        else:
            loss = tf.math.reduce_mean(tf.square(delta)) / self.eqn_config.total_time_critic ** 2 
        
        # The final loss is a combination of this variance-based loss and a scaled version of negative_loss. 
        # The scaling factor LAMBDA is a hyperparameter.
        return loss + LAMBDA * negative_loss, cur_val

    def grad_critic(self, inputs, training, use_NN):
        """
        The grad_critic function computes the gradients of the loss with respect to the trainable variables of the critic model. 
        These gradients are essential for updating the model's parameters during training.
        """
        with tf.GradientTape(persistent=True) as tape:     # Record the operations involved in computing the loss (automatic differentiation). The persistent=True flag allows the tape to be used more than once before being deleted.
            loss_critic, temp= self.loss_critic(inputs, training, use_NN)
            
        # computes the gradients of loss_critic with respect to the trainable variables of model_critic.
        grad = tape.gradient(loss_critic, self.model_critic.trainable_variables)   # dy/dx on x
        del tape
        return grad

    @tf.function    # a decorator provided by TensorFlow that converts a Python function into a TensorFlow graph
    def train_step_critic(self, train_data):
        """
        The train_step_critic function performs a single training step for the critic model. 
        It computes the gradients and updates the model's parameters using an optimizer.
        """
        grad = self.grad_critic(train_data, training=True, use_NN = True)
        self.optimizer_critic.apply_gradients(zip(grad, self.model_critic.trainable_variables))          # updates the model's parameters using the computed gradients. 
        
    
    def compute_grad(self, z0):
        return tf.reduce_mean(self.model_critic.NN_value_grad(z0, training=False, need_grad=False))   # Computes the mean of elements across dimensions of a tensor.

    
    def compute_value(self, z0):
        return tf.reduce_mean(self.model_critic.NN_value(z0, training=False, need_grad=False))
  
class CriticModel(tf.keras.Model):
    """
    The CriticModel is designed to estimate the value function by simulating the system's dynamics over multiple time intervals, 
    updating the value estimate (y) at each step based on a drift term (cost function) and a diffusion term (stochastic noise). 
    The model uses neural networks to predict the value function and its gradients, 
    which are then used to compute the optimal control policy. 
    The call method integrates and returns the discrepancy (delta), the final value (rtn_val), and any additional penalty or regularization term (negative_loss).
    """
    def __init__(self, config, bsde):
        super(CriticModel, self).__init__()
        self.eqn_config = config.eqn_config
        self.net_config = config.net_config
        self.train_config = config.train_config
        self.bsde = bsde
        self.NN_value = DeepNN(config, "critic")
        self.NN_value_grad = DeepNN(config, "critic_grad")
        self.discount = config.eqn_config.discount
        
        if self.discount < 1e-9:
            self.steady_flag = True  
        else:
            self.steady_flag = False
        
           
        if "control" in self.train_config:
            self.control = True   


    def call(self, inputs, training, use_NN = True):
        negative_loss=0.0 #not used
        #dim = self.eqn_config['dim']
        a_lowbound, dw, y_sample, y_delta_sample = inputs
        flag_double_parametrization = True
       
        num_sample = np.shape(dw)[0]
       
        y = 0
        discount = self.discount   #broadcast to num_sample x 1
        
        dt = self.eqn_config['total_time_critic'] / self.eqn_config['num_time_interval_critic']

        for t in range(self.eqn_config['num_time_interval_critic']):
            
            if flag_double_parametrization:
                # for parametrize G
                # computed using a pre-trained neural network (NN_value_grad).
                grad_t = self.NN_value_grad(y_sample[:,:,t], training=training, need_grad=False)
            else:
            # for only V                
                with tf.GradientTape() as g:
                    temp_x = tf.convert_to_tensor(y_sample[:,:,t])
                    g.watch(temp_x)
                    grad_t = g.gradient(self.NN_value(temp_x, training, need_grad=False), temp_x)
           


            # for control 
            # w ~ F function in loss (57)
            if self.control:
                if use_NN:
                    w, temp_neg_loss = self.bsde.w_tf(y_sample[:,:,t], grad_t, a_lowbound) # running cost
                else:
                    w, temp_neg_loss = self.bsde.w_tf(y_sample[:,:,t], self.bsde.V_grad_true(y_sample[:,:,t])) # running cost
                negative_loss = negative_loss + temp_neg_loss
            
            else:
                w, temp_neg_loss = self.bsde.w_tf(y_sample[:,:,t])
            
            #integrand for drift
            delta_y_drift = w * discount * dt

            # update the drift
            y += delta_y_drift 
            
            #integrand for diffusion, sigma is num_sample x dim x dim_w, NN_value_grad is num_sample x dim, dw[:,:,t] is num_sample x dim_w
            delta_y_diffusion =  dw[:,:,t]  # ~ delta_j
            if use_NN:
                delta_y_diffusion = tf.reduce_sum(delta_y_diffusion * grad_t, axis=1, keepdims=True)    # Computes the sum of elements across dimensions of a tensor.
            else:
                delta_y_diffusion = tf.reduce_sum(delta_y_diffusion * self.bsde.V_grad_true(y_sample[:,:,t]), axis=1, keepdims=True)
            delta_y_diffusion *= discount 
            #coef for diffusion
            y -= delta_y_diffusion 

            delta_y_reflection = y_delta_sample[:,:,t] 
            delta_y_reflection = tf.reduce_sum(delta_y_reflection * self.bsde.vBasic, axis=1, keepdims=True)
            delta_y_reflection *= discount
            y += delta_y_reflection
            
            # we need to update the discount
            discount *= np.exp(-self.discount * dt)

        y_final = y_sample[:,:,-1]

        if use_NN:    
            delta = self.NN_value(y_sample[:,:,0], training=training, need_grad=False) - y - self.NN_value(y_final, training=training, need_grad=False) * discount
        else:
            delta = self.bsde.V_true(y_sample[:,:,0]) - y - self.bsde.V_true(y_final) * discount
    
        if self.steady_flag:
            rtn_val = -tf.reduce_mean(delta) / self.eqn_config['total_time_critic']
        else: 
            rtn_val = -tf.reduce_mean(delta) / (1 - np.exp(- self.discount * self.eqn_config['total_time_critic']))


        return delta, rtn_val, negative_loss

@tf.keras.utils.register_keras_serializable(package="CustomModels")
class DeepNN(tf.keras.Model):
    def __init__(self, config, AC, **kwargs):
        super(DeepNN, self).__init__(**kwargs)
        self.AC = AC
        # Ensure config is a dictionary or convert to one if necessary
        if isinstance(config, Munch):
            config = config.toDict()
        self.eqn_config = config.get('eqn_config', {})
        self.eqn = self.eqn_config.get('eqn_name', '')
        dim = self.eqn_config.get('dim', 1)
        num_hiddens = config.get('net_config', {}).get('num_hiddens_critic', [])
        self.activation = config.get('net_config', {}).get('activation', '')

        self.dense_layers = [
            tf.keras.layers.Dense(num_hiddens[i], use_bias=False, activation=None)
            for i in range(len(num_hiddens))
        ]

        if AC == "critic":
            self.dense_layers.append(tf.keras.layers.Dense(1, activation=None, use_bias=True))
        elif AC == "critic_grad":
            self.dense_layers.append(tf.keras.layers.Dense(dim, activation=None, use_bias=False))

    def call(self, x, training=False, need_grad=False):
        eps = 1e-4

        with tf.GradientTape() as g:
            if self.AC == "critic" and need_grad:
                g.watch(x)

            y = x
            for i in range(len(self.dense_layers) - 1):
                y = self.dense_layers[i](y)

                if self.activation == "relu":
                    y = tf.nn.relu(y)
                elif self.activation == "leaky":
                    y = tf.nn.leaky_relu(y)
                elif self.activation == "elu":
                    y = tf.nn.elu(y)
                elif self.activation == "sigmoid":
                    y = y + tf.math.sigmoid(y) - 1/2
                if self.activation == "gelu":
                    y = tf.nn.gelu(y)
                    
            y = self.dense_layers[-1](y)

        if self.AC == "critic" and need_grad:
            return y, g.gradient(y, x)
        else:
            return y

    def get_config(self):
        config = super(DeepNN, self).get_config()
        config.update({
            "AC": self.AC,
            "eqn_config": self.eqn_config,
            "activation": self.activation,
            "dense_layers": [tf.keras.layers.serialize(layer) for layer in self.dense_layers],
        })
        return config

    @classmethod
    def from_config(cls, config):
        # Convert config to Munch if needed
        if isinstance(config, dict):
            config = Munch(config)

        dense_layers = [tf.keras.layers.deserialize(layer_config) for layer_config in config.dense_layers]
        instance = cls(config.eqn_config, config.AC)
        instance.dense_layers = dense_layers
        return instance
    