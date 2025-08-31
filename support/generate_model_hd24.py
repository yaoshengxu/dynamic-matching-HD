# trained models need intialization before importing into c++ simualtion 
# %%
import tensorflow as tf
import numpy as np
import os

def generate_saved_model(b, mu, file_path):
    spec_path ='RBMDiscount_matchingControl_none_100_100100_'+str(mu)+'_0.01_'+str(b) +'_0.1_64_80000_dimQA=2448_256_elu_100_0.094_11.2_7.1_grad'

    # Load the Keras model
    model = tf.keras.models.load_model(file_path + spec_path +'.keras')
    z0 = [[1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
    
    # Call the model with a sample input to set up the input signature
    sample_input = np.array(z0, dtype=np.float32)
    model(sample_input)

    # Export the model using tf.saved_model.save
    export_path = file_path + spec_path
    tf.saved_model.save(model, export_path)

    # Load the original model
    model_path = file_path + spec_path
    loaded_model = tf.saved_model.load(model_path)

    # Create an explicit model wrapper
    class ExplicitModel(tf.keras.Model):
        def __init__(self, model):
            super(ExplicitModel, self).__init__()
            self.model = model

        @tf.function
        def call(self, inputs):
            # Call the original model's serving_default signature, using the correct output key
            return self.model.signatures['serving_default'](inputs=inputs)["output_0"]

    # Instantiate the wrapped model
    wrapped_model = ExplicitModel(loaded_model)
    I = len(z0[0])
    print('I: ', I)
    # Define a concrete function with a fixed input shape of (5120, 5)
    concrete_function = wrapped_model.call.get_concrete_function(
        tf.TensorSpec(shape=[None, I], dtype=tf.float32, name="inputs")
    )

    # Export the model as a SavedModel with the exact input shape
    new_model_path =file_path + spec_path
    tf.saved_model.save(wrapped_model, new_model_path, signatures={'serving_default': concrete_function})


# %%
# Example usage
b_values = [0.1, 0.3, 0.5, 1, 2, 3]
n_values = [100]
mu_values = [0.1, 1.0, 2.0, 3.0]
for mu in mu_values:
    for b in b_values:
        for n in n_values:
            generate_saved_model(b=b, mu=mu, file_path = 'DynamicMatchingHD/DriftControl_sync_hd24/saved_models/')
