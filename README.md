# CSE720-3D-image

<!--XAI_TS-->
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
import lime
from lime import lime_image

#Load images
test_images_path = "I:/DATASET/XAI SAMPLES"
test_image_files = os.listdir(test_images_path)

#Load models
model_mobilenetv2 = load_model("tl_mnv2.h5")
model_mobilenetv3 = load_model("mnv3_ts.h5")

#Initialize explainer
explainer = lime_image.LimeImageExplainer()

num_images = 10

fig, axs = plt.subplots(num_images, 3, figsize=(20, 40))

for i in range(num_images):
    image_path = os.path.join(test_images_path, test_image_files[i])
    image = load_img(image_path, target_size=(224, 224))
    image_array = img_to_array(image)
    image_array /= 255.0

    pred_mobilenetv2 = model_mobilenetv2.predict(np.expand_dims(image_array, axis=0))
    pred_mobilenetv3 = model_mobilenetv3.predict(np.expand_dims(image_array, axis=0))

    explanation_mobilenetv2 = explainer.explain_instance(image_array, model_mobilenetv2.predict, top_labels=5)
    explanation_mobilenetv3 = explainer.explain_instance(image_array, model_mobilenetv3.predict, top_labels=5)

    axs[i, 0].imshow(image)
    axs[i, 0].set_title(test_image_files[i])

    temp, mask = explanation_mobilenetv2.get_image_and_mask(explanation_mobilenetv2.top_labels[0], positive_only=True, num_features=5, hide_rest=True)
    axs[i, 1].imshow(temp)
    axs[i, 1].set_title('Explanation MNV2')

    temp, mask = explanation_mobilenetv3.get_image_and_mask(explanation_mobilenetv3.top_labels[0], positive_only=True, num_features=5, hide_rest=True)
    axs[i, 2].imshow(temp)
    axs[i, 2].set_title('Explanation MNV3')

plt.tight_layout()
plt.xticks(rotation=45)
plt.show()




<!---MNV2_TS--->

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

import itertools
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from PIL import Image
from sklearn.metrics import classification_report, f1_score , confusion_matrix


import tensorflow as tf
from tensorflow import keras
from keras.layers import Dense, Dropout , BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import layers,models,Model
from keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers.experimental import preprocessing
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2


print(tf.__version__)



MNV3_TRAFFIC SIGNS_FINAL

import numpy as np
import os
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import LearningRateScheduler

# Constants
BATCH_SIZE = 64
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 43
LEARNING_RATE = 0.001
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 10


train_dir = "I:\DATASET\TRAFFIC SIGNS PICKLE DATA 0 224x224/train"
valid_dir = "I:\DATASET\TRAFFIC SIGNS PICKLE DATA 0 224x224/valid"
test_dir = "I:\DATASET\TRAFFIC SIGNS PICKLE DATA 0 224x224/test"

train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

label_names_path = "G:\Datasets\Traffic Signs\label_names.csv"
label_names_df = pd.read_csv(label_names_path)


class_names = dict(zip(label_names_df["ClassId"], label_names_df["SignName"]))


train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',  # Use "sparse" class_mode
    classes=[str(i) for i in range(NUM_CLASSES)],
    shuffle=True
)

valid_generator = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    classes=[str(i) for i in range(NUM_CLASSES)],
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    classes=[str(i) for i in range(NUM_CLASSES)],
    shuffle=False
)

plt.figure(figsize=(30, 30))
for class_id in range(NUM_CLASSES):
    for i in range(len(train_generator.filenames)):
        if train_generator.labels[i] == class_id:
            img_path = os.path.join(train_dir, train_generator.filenames[i])
            break

    class_name = class_names[class_id]
    plt.subplot(9, 5, class_id + 1)
    plt.imshow(plt.imread(img_path))
    plt.title(class_name)
    plt.axis('off')




    <!---EFFICIENTNET-B7--PYTHON---->
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from efficientnet_pytorch import EfficientNet
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU is available")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    device = torch.device("cpu")
    print("GPU is not available, using CPU")


    

