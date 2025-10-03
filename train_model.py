import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# ✅ 1. Path to your dataset (مهم جداً تحطي المسار داخل مجلد data)
dataset_dir = 'C:/Users/ASUS/OneDrive/Desktop/pulseai-project/children_drawings_dataset/data'

# ✅ 2. Image size and batch settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 16

# ✅ 3. Data preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2  # 80% training, 20% validation
)

train_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# ✅ 4. CNN model architecture
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(train_data.num_classes, activation='softmax')
])

# ✅ 5. Compile
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ✅ 6. Train
model.fit(
    train_data,
    epochs=10,
    validation_data=val_data
)

# ✅ 7. Save model
model.save('emotion_classifier.h5')
print("✅ Model trained and saved as emotion_classifier.h5")
