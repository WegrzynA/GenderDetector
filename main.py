
import matplotlib.pyplot as plt
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Dense, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from sklearn.utils.class_weight import compute_class_weight

# Ścieżki do folderów
men_folder = 'DANE/men'
women_folder = 'DANE/women'

# Lista do przechowywania danych
data = []

# Docelowy rozmiar
target_size = (64, 64)

# Funkcja do pobierania zdjęć z folderów
def get_images_from_folder(folder, label, num=-1):
    counter = 0
    for filename in os.listdir(folder):
        if num != -1 and counter == num:
            return
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            image_path = os.path.join(folder, filename)
            image = Image.open(image_path).convert('RGB')
            image = image.resize(target_size)
            data.append([np.array(image), label])
            counter += 1

# Pobieranie zdjęć z folderów
get_images_from_folder(men_folder, 0)
men_count = len(data)
get_images_from_folder(women_folder, 1, num=men_count)
print(men_count, " ", len(data) // 2)

# Przygotowanie danych do uczenia
x = np.array([item[0] for item in data])
y = np.array([item[1] for item in data])

# Normalizacja danych
xReshaped = x / 255.0
yReshaped = to_categorical(y, num_classes=2)

# Podział na zestaw treningowy i testowy
x_trainReshaped, x_testReshaped, y_trainReshaped, y_testReshaped = train_test_split(
    xReshaped, yReshaped, test_size=0.2, random_state=123
)

# Obliczanie wag klas
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y),
    y=y
)
class_weights = dict(enumerate(class_weights))

# Augmentacja danych
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen.fit(x_trainReshaped)

# Parametry modelu
batch_size = 32
num_classes = 2
epochs = 50
input_shape = (64, 64, 3)

# Tworzenie modelu CNN
model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape, kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(64, kernel_size=(3, 3), activation='relu', kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    GlobalAveragePooling2D(),
    Dense(128, activation='relu', kernel_regularizer=l2(0.01)),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# Kompilacja modelu
optimizer = RMSprop(learning_rate=0.0001)
model.compile(
    loss='categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

# EarlyStopping i ModelCheckpoint
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)

# Trenowanie modelu
history = model.fit(
    datagen.flow(x_trainReshaped, y_trainReshaped, batch_size=batch_size),
    epochs=epochs,
    validation_data=(x_testReshaped, y_testReshaped),
    callbacks=[early_stopping, checkpoint],
    class_weight=class_weights
)

# Ocena modelu
score = model.evaluate(x_testReshaped, y_testReshaped, verbose=0)
print('\nKeras CNN - Accuracy:', score[1], '\n')

# Przewidywanie i ewaluacja
y_pred = model.predict(x_testReshaped)
map_characters = {0: 'Men', 1: 'Women'}
print(
    '\n',
    classification_report(
        np.argmax(y_testReshaped, axis=1),
        np.argmax(y_pred, axis=1),
        target_names=list(map_characters.values())
    ),
    sep=''
)

# Macierz pomyłek
Y_pred_classes = np.argmax(y_pred, axis=1)
Y_true = np.argmax(y_testReshaped, axis=1)
confusion_mtx = confusion_matrix(Y_true, Y_pred_classes)
disp = ConfusionMatrixDisplay(
    confusion_matrix=confusion_mtx,
    display_labels=['Men', 'Women']
)
disp.plot(cmap=plt.cm.Blues)
plt.show()

# Wykresy dokładności i strat
plt.figure(figsize=(10, 5))

plt.subplot(221)
plt.plot(history.history['accuracy'], 'bo--', label='Training Accuracy')
plt.plot(history.history['val_accuracy'], 'ro--', label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epochs')
plt.legend()

plt.subplot(222)
plt.plot(history.history['loss'], 'bo--', label='Training Loss')
plt.plot(history.history['val_loss'], 'ro--', label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.ylabel('Loss')
plt.xlabel('Epochs')
plt.legend()

plt.tight_layout()
plt.savefig('accuracy_loss_optimized.png')
plt.show()
