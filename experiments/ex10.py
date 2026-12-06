# -*- coding: utf-8 -*-
# Experiment 10 - Image Classification Model using VGG-16 for Dog vs Cat
# =======================================================================

import requests, zipfile, os, tensorflow as tf
from PIL import Image

# Download and extract
url = "https://download.microsoft.com/download/3/e/1/3e1c3f21-ecdb-4869-8368-6deba77b919f/kagglecatsanddogs_5340.zip"
requests.get(url).content
with open("/content/cats.zip", "wb") as f:
    f.write(requests.get(url).content)

with zipfile.ZipFile("/content/cats.zip") as z:
    z.extractall("/content/dataset")

os.rename("/content/dataset/PetImages", "/content/dogs-vs-cats")
os.remove("/content/cats.zip")

# Remove corrupted images
removed = 0

for folder in ["Cat", "Dog"]:
    path = "/content/dogs-vs-cats/" + folder

    for file in os.listdir(path):
        img = os.path.join(path, file)

        try:
            with Image.open(img) as im:
                im.verify()

            data = tf.io.read_file(img)
            tf.io.decode_image(data, channels=3).numpy()

        except Exception:
            os.remove(img)
            removed += 1

print("Dataset ready!")
print("Corrupted images removed:", removed)
print("Remaining images:", sum(len(os.listdir("/content/dogs-vs-cats/" + f)) for f in ["Cat", "Dog"]))

# delete the above code after downloading dataset

# Experiment  - 10 code starts here
import zipfile
import tensorflow as tf
from tensorflow import keras
from keras import Sequential
from keras.layers import Dense,Conv2D,MaxPooling2D,Flatten,BatchNormalization,Dropout

train_ds = keras.utils.image_dataset_from_directory(
    directory='/content/dogs-vs-cats/train',
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256),
    validation_split=0.2,
    subset='training',
    seed=123
)

validation_ds = keras.utils.image_dataset_from_directory(
    directory='/content/dogs-vs-cats/train',
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256),
    validation_split=0.2,
    subset='validation',
    seed=123
)

# Normalization
def process(image,label):
    image = tf.cast(image/255. ,tf.float32)
    return image,label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

# create CNN model

model = Sequential()

model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3)))
model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(64,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(64,kernel_size=(3,3),padding='valid',activation='relu'))

model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))

model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))

model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))

model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Flatten())

model.add(Dense(128,activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(64,activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(1,activation='sigmoid'))

model.summary()

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

history = model.fit(train_ds,epochs=5,validation_data=validation_ds)

import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'],color='red',label='train')
plt.plot(history.history['val_accuracy'],color='blue',label='validation')
plt.legend()
plt.show()

plt.plot(history.history['loss'],color='red',label='train')
plt.plot(history.history['val_loss'],color='blue',label='validation')
plt.legend()
plt.show()

#Validation on new image
import cv2
test_img = cv2.imread('/content/cat.jpg')
plt.imshow(test_img)

test_img.shape

# Convert BGR to RGB
test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)

# Resize and normalize
test_img = cv2.resize(test_img, (256, 256)) / 255.0

# Reshape into 4D
test_input = test_img.reshape(1, 256, 256, 3)

# Predict
prediction = model.predict(test_input)

# Display result
print("Prediction:", "Dog" if prediction[0][0] >= 0.5 else "Cat")
