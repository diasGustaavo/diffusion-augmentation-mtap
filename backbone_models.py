"""Randomly initialized backbones for the fixed-linear-head extension.

ViT-B/16 follows Dosovitskiy et al.: 16px patches, CLS token, learned
positions, 12 pre-LN blocks, width 768, 12 heads and MLP width 3072.
No distilled token, pretrained weights or extra MLP classification head.
"""
from __future__ import annotations

import tensorflow as tf

keras = tf.keras


@keras.utils.register_keras_serializable(package="augmentation")
class ClassPositionEmbedding(keras.layers.Layer):
    def build(self, shape):
        width = int(shape[-1])
        self.cls = self.add_weight(name="cls", shape=(1, 1, width), initializer="zeros")
        self.positions = self.add_weight(
            name="positions", shape=(1, int(shape[1]) + 1, width),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
        )
        super().build(shape)

    def call(self, inputs):
        token = tf.broadcast_to(self.cls, (tf.shape(inputs)[0], 1, tf.shape(inputs)[2]))
        return tf.concat((token, inputs), axis=1) + self.positions


@keras.utils.register_keras_serializable(package="augmentation")
class ResNetPixels(keras.layers.Layer):
    def call(self, inputs):
        return keras.applications.resnet.preprocess_input(inputs)


def vit_features(inputs, *, width=768, depth=12, heads=12, mlp_width=3072):
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="pixel_normalization")(inputs)
    x = keras.layers.Conv2D(width, 16, strides=16, padding="valid", name="patch_projection")(x)
    x = keras.layers.Reshape((196, width), name="patches")(x)
    x = ClassPositionEmbedding(name="class_position_embedding")(x)
    for index in range(depth):
        prefix = f"encoder_{index}"
        norm = keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln1")(x)
        attention = keras.layers.MultiHeadAttention(
            num_heads=heads, key_dim=width // heads, dropout=0,
            flash_attention=False, name=f"{prefix}_attention",
        )(norm, norm)
        x = keras.layers.Add(name=f"{prefix}_attention_residual")([x, attention])
        norm = keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln2")(x)
        mlp = keras.layers.Dense(mlp_width, activation=keras.activations.gelu, name=f"{prefix}_mlp1")(norm)
        mlp = keras.layers.Dense(width, name=f"{prefix}_mlp2")(mlp)
        x = keras.layers.Add(name=f"{prefix}_mlp_residual")([x, mlp])
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="encoder_norm")(x)
    return x[:, 0, :]


def build_classifier(backbone: str, classes: int, *, learning_rate=3e-4,
                     microbatch=32, effective_batch=32, compile_model=True):
    if classes < 2 or effective_batch % microbatch:
        raise ValueError("Invalid class count or non-integral gradient accumulation.")
    inputs = keras.Input((224, 224, 3), dtype="float32", name="image")
    if backbone == "vit_b16":
        features = vit_features(inputs)
    elif backbone == "resnet50":
        pixels = ResNetPixels(name="pixel_normalization")(inputs)
        base = keras.applications.ResNet50(include_top=False, weights=None, pooling="avg")
        features = base(pixels)
    elif backbone == "efficientnetv2b0":
        base = keras.applications.EfficientNetV2B0(include_top=False, weights=None, pooling="avg")
        features = base(inputs)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    outputs = keras.layers.Dense(classes, activation="softmax", dtype="float32", name="predictions")(features)
    model = keras.Model(inputs, outputs, name=f"{backbone}_linear")
    if compile_model:
        accumulation = effective_batch // microbatch
        optimizer = keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=1e-4,
            gradient_accumulation_steps=accumulation if accumulation > 1 else None,
        )
        model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"], jit_compile=False)
    return model
