"""Local training (optional). Easier: use PlantDisease_Colab.ipynb on free GPU.
Local needs dataset/train/<class_name>/images folders."""
import argparse, json
import tensorflow as tf
p = argparse.ArgumentParser(); p.add_argument("--data", default="dataset/train"); p.add_argument("--epochs", type=int, default=8); a = p.parse_args()
kw = dict(image_size=(224, 224), batch_size=32, validation_split=0.2, seed=42)
train = tf.keras.utils.image_dataset_from_directory(a.data, subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory(a.data, subset="validation", **kw)
labels = train.class_names; json.dump(labels, open("labels.json", "w"))
base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet"); base.trainable = False
# Rescaling to -1..1 = MobileNetV2 preprocessing, inside model so app feeds raw pixels
model = tf.keras.Sequential([tf.keras.layers.Rescaling(1/127.5, offset=-1), base,
    tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(labels), activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=a.epochs); model.save("plant_model.keras")
print("Saved plant_model.keras, classes:", labels)
