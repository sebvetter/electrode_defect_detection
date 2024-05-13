
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model


class MirroredAutoencoder(Model):
    ''' 
    A Mirrored Autoencoder. Mirrored refers to the decoder consisting of the same layers as the encoder, but in reverse.
    '''
    def __init__(self, img_dim, layer_list, parameter_dicts, latent_dim=50, latent_trainable=True):
        super(MirroredAutoencoder, self).__init__()
        self.img_dim = img_dim
        self.latent_dim = latent_dim
        enc_output_dim = [self.img_dim[0], self.img_dim[1], 1]
        if len(layer_list) != len(parameter_dicts):
            raise ValueError(f'Layers and parameters need to have same length, but got {len(layer_list)} and {len(parameter_dicts)}.')

        enc_layers = [layers.Input(shape=(self.img_dim[0], self.img_dim[1], self.img_dim[2]))]
        dec_layers = [layers.Conv2D(filters=self.img_dim[2], kernel_size=(1, 1), activation='linear', padding='same')]

        for i, layer in enumerate(layer_list):
            par_dict = parameter_dicts[i]
            if layer == 'conv':
                enc_layers.append(layers.Conv2D(**par_dict))
                dec_layers.insert(0, layers.Conv2DTranspose(**par_dict))
                enc_output_dim = [enc_output_dim[0], 
                                  enc_output_dim[1], 
                                  par_dict['filters']]
            elif layer == 'pooling':
                enc_layers.append(layers.MaxPool2D(**par_dict))
                dec_layers.insert(0, layers.UpSampling2D(size=par_dict['pool_size']))
                enc_output_dim = [int(np.ceil((enc_output_dim[0]-par_dict['pool_size'][0])/par_dict['strides'])+1), 
                                  int(np.ceil((enc_output_dim[1]-par_dict['pool_size'][1])/par_dict['strides'])+1), 
                                  enc_output_dim[2]]
            elif layer == 'batchnorm':
                enc_layers.append(layers.BatchNormalization(**par_dict))
                dec_layers.insert(0, layers.BatchNormalization(**par_dict))
            else:
                raise NotImplementedError(f'Layer {layer} not implemented.')
        # latent space
        enc_layers.append(layers.Flatten())
        if latent_trainable:
            enc_layers.append(layers.Dense(self.latent_dim, activation='linear'))
            dec_layers.insert(0, layers.Reshape(enc_output_dim))
            dec_layers.insert(0, layers.Dense(np.prod(enc_output_dim), activation='relu')) 
        else:
            enc_layers.append(layers.Dense(self.latent_dim, activation='linear',
                                           trainable=False, use_bias=False, kernel_initializer='identity'))
            dec_layers.insert(0, layers.Reshape(enc_output_dim))
            dec_layers.insert(0, layers.Dense(np.prod(enc_output_dim), activation='linear',
                                              trainable=False, use_bias=False, kernel_initializer='identity'))
        
        
        self.encoder = tf.keras.Sequential(enc_layers)
        self.decoder = tf.keras.Sequential(dec_layers)

    def crop(self):
        dec_shape = self.decoder.layers[-1].output_shape
        dy = dec_shape[1] - self.img_dim[0]
        dx = dec_shape[2] - self.img_dim[1]
        self.decoder.add(layers.Cropping2D(cropping=((dy, 0), (dx, 0))))
        return

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded