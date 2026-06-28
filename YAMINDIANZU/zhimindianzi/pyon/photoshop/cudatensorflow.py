import tensorflow as tf
from keras import layers, models
from keras.datasets import mnist  # 使用TensorFlow的datasets模块导入MNIST数据集
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

train_images = train_images.reshape((60000, 28, 28, 1))
test_images = test_images.reshape((10000, 28, 28, 1))

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

def create_model():
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model

model = create_model()
model.summary()

physical_devices = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(physical_devices))
model = create_model()

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
history_cpu = model.fit(train_images, train_labels, epochs=10, 
                        validation_data=(test_images, test_labels))
with tf.device('/device:GPU:0'):
    model_gpu = create_model()
    model_gpu.compile(optimizer='adam',
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=['accuracy'])
    history_gpu = model_gpu.fit(train_images, train_labels, epochs=10, 
                                validation_data=(test_images, test_labels))
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir="logs")
with tf.device('/device:GPU:0'):
    model_gpu.fit(train_images, train_labels, epochs=10, 
                  validation_data=(test_images, test_labels),
                  callbacks=[tensorboard_callback])
plt.plot(history_cpu.history['accuracy'], label='CPU')
plt.plot(history_cpu.history['val_accuracy'], label='val_CPU')
plt.plot(history_gpu.history['accuracy'], label='GPU')
plt.plot(history_gpu.history['val_accuracy'], label='val_GPU')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()