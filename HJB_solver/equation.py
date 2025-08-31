import numpy as np
import tensorflow as tf
from scipy.stats import multivariate_normal as normal
from tqdm import tqdm
import scipy.optimize
import sys
import time

"""
Equation(object):Provides a flexible and reusable base for defining and solving PDEs related to control problems.
    It includes methods for solving linear programs, generating samples, and enforcing constraints.

matchingControl Class: A specific implementation of the Equation class, tailored to a particular control problem. 
    It defines the running cost, drift, diffusion, and covariance matrix for this problem.
"""
class Equation(object):
    """Base class for defining PDE related function."""
    def __init__(self, eqn_config):        
        self.discount = eqn_config.discount
        self.z0 = eqn_config.z0
        self.rho = eqn_config.rho
        self.b = eqn_config.b
        self.n = eqn_config.n
        self.a = np.array(eqn_config.a)
        self.gamma = np.array(eqn_config.gamma)
        self.gamma_matrix = np.diag(self.gamma)
        self.v = np.array(eqn_config.v)
        self.R_matrix = np.array(eqn_config.R_matrix)

        self.dimQueue = len(self.R_matrix)   # dimension of queue
        self.dimActivity = len(self.R_matrix[0])    # # dimension of activities

        self.arrivalRate = eqn_config.arrivalRate
        lp = scipy.optimize.linprog(-self.v, A_eq=self.R_matrix, b_eq=self.arrivalRate, bounds=(0, None), method='highs')
        self.x = lp.x
        basicActivity = (lp.x > 0)
        self.H = self.R_matrix[:][:, basicActivity]
        self.vBasic = self.v[basicActivity] 
    

    def gen_samples(self, num_sample, T, N, x0):
        """
        Generates samples based on a stochastic differential equation (SDE). 
        The method simulates paths (y_i) over time, applying drift and diffusion, 
        and enforces boundary conditions using the Reflection map.
        y_i is tilde Z(kh) in paper
        y_delta_i is the delta_Y in paper
        """
        H = self.H
        vBasic = self.vBasic
        delta_t = T / N   # delta_t is h in paper

        sqrt_delta_t = np.sqrt(delta_t)
        dw_sample = np.random.normal(size=[num_sample, self.dimQueue, N])    # * sqrt_delta_t
        dw_sigma_t = np.zeros(dw_sample.shape)

        y_i = x0

        y_sample_array = []
        y_delta_sample_array = []
        for i in range(N): 
            if i % N == 0:
                y_sample_array.append(y_i)

            #dw_sigma_t is delta_t in paper
            dw_sigma_t[:,:,i] = self.diffusion(dw_sample[:, :, i]) * sqrt_delta_t
            delta_x = self.R_matrix @ (self.drift() * delta_t) + dw_sigma_t[:,:,i]          
            x_i = y_i + delta_x - (y_i * delta_t) @ self.gamma_matrix
            y_i, y_delta_i = self.reflection(x_i, H, vBasic)

            y_sample_array.append(y_i)
            y_delta_sample_array.append(y_delta_i)

        y_sample_array = np.stack(y_sample_array, axis = 2)
        y_delta_sample_array = np.stack(y_delta_sample_array, axis = 2)

        return y_sample_array, dw_sigma_t, y_sample_array[:,:,-1], y_delta_sample_array
 


    def reflection(self, X_full, H, vBasic):
        """
        Solves the Reflection problem.

        Parameters:
        zc (numpy array): A vector in R^d, z value before reflection. 
        H (numpy array): The reflection matrix.
        epsilon (float): A small threshold value to determine negativity.

        Returns:
        z (numpy array): A solution to the Reflection problem in R_+^d.
        """
        epsilon=1e-8
        num_samples = X_full.shape[0]
        Y_ret = np.zeros(X_full.shape)
        ref_dim = len(self.vBasic)
        Y_delta_ret = np.tile(np.zeros(ref_dim), num_samples).reshape([num_samples, ref_dim])

        H = self.H
        vBasic = self.vBasic



        for i in range(num_samples):
            zc = X_full[i,:]
            z = np.copy(zc)  
            y_delta = np.zeros(len(self.vBasic))
            while np.any(z < -epsilon):
                # Identify the set B of indices where z_i < -epsilon
                B = np.where(z < epsilon)[0]
                
                for hitBoundIndex in B:
                    # Obtain the basic set J(i) corresponding to class i
                    # determine the j in J(i) having the largest v 
                    reflexIndexInd = H[hitBoundIndex][:] > 0
                    reflexIndex = np.argmin(vBasic[reflexIndexInd])
                    oriIndex = np.where(reflexIndexInd)[0]
                    j = oriIndex[reflexIndex]

                    # Update zNext using the reflection matrix H
                    z = zc + abs(zc[hitBoundIndex]) * H[:, j]
                    y_delta[j] += abs(zc[hitBoundIndex]) 
                    if not np.any(z < -epsilon):
                        break
                    else:
                        zc = np.copy(z)

            Y_ret[i,:] = z
            Y_delta_ret[i,:] = y_delta

        return Y_ret, Y_delta_ret


    def w_tf(self, x):
        """Running cost in control problems."""
        raise NotImplementedError

        
    def V_true(self, x):
        """True value function"""
        raise NotImplementedError

    def V_grad_true(self, x):
        raise NotImplementedError
    
        
    def sigma(self): #num_sample x dim x dim_w
        """diffusion coefficient"""
        raise NotImplementedError
        
    def drift(self):
        """drift in the SDE"""
        raise NotImplementedError
    
    def diffusion(self,  dw):
        """diffusion in the SDE"""
        raise NotImplementedError


class matchingControl(Equation): 
    def __init__(self, eqn_config):
        super(matchingControl, self).__init__(eqn_config)    # the super() function is used to refer to the parent class or superclass.
        self.name = 'matchingControl'
        
        self.mu = np.array(eqn_config.mu)      
        self.h = eqn_config.h
        self.h = np.array(self.h)
        print(self.h)        

            
        
    def w_tf(self, x, grad_t, a_lowbound=0): #num_sample * 1
        """
        Defines the running cost w for the control problem. 
        This cost is computed based on the state x, the gradient grad_t (G in paper), and other parameters. (47) in paper
        """
        w = tf.linalg.matvec(x,self.h)      #calculate holding cost
        w = w + tf.linalg.matvec(x @ self.gamma_matrix, self.a)    # Reneging cost 
        w = w - tf.linalg.matvec(grad_t, self.R_matrix @ self.mu)    
        w = tf.reshape(w, [-1,1])    # Reshapes the tensor w into a column vector with shape (num_samples, 1)

        # Calculates the positive part of the gradient adjustment.
        # It takes the maximum of 0 and grad_t + self.v, effectively setting negative values to zero. 
        max_zero_grad = tf.math.maximum(tf.cast(0., tf.float64) , grad_t @ self.R_matrix + self.v)
        min_zero_grad = tf.math.minimum(tf.cast(0., tf.float64) , grad_t @ self.R_matrix + self.v)

        # Sums the positive gradient adjustments along the appropriate axis (axis 1), 
        # resulting in a scalar for each sample. 

        w = w - tf.reduce_sum(max_zero_grad, 1, keepdims=True)  * self.b
        up_b_theta = np.array([min(self.b, np.sqrt(self.n) *self.x[i]) for i in range(self.dimActivity)])
        # w = w - tf.reduce_sum(max_zero_grad * self.b, 1, keepdims=True) 
        # up_b_theta = np.array([min(self.b[i], np.sqrt(self.n) *self.x[i]) for i in range(self.dimActivity)])
        w = w - tf.reduce_sum(min_zero_grad, 1, keepdims=True) * up_b_theta
          
        return w,  0


    # covariance matrix
    def sigma(self): # x is num_sample x dim, u is num_sample x dim_u, sigma is num_sample x dim x dim_w
        #mat1 = np.identity(self.dimQueue)
        mat1 = np.diag(self.arrivalRate)
        
        for i in np.arange(1,self.dimQueue):
            for j in np.arange(1,self.dimQueue):
                if i!=j:
                    mat1[i,j] = self.rho
        return np.linalg.cholesky(mat1)
        
    
    def drift(self):
        return self.mu
    
    def diffusion(self,  dw): #sigma num_sample x dim x dim_w, dw is num_sample x dim_w
        return np.dot(self.sigma(), dw.transpose()).transpose() # num_sample x dim
    
