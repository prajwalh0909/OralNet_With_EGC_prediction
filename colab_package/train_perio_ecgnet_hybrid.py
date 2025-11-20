import os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from utils_signal_to_image import signal_to_image
perio_cols = ['probing_depth_mean','probing_depth_max','cal_mean','cal_max','bop_pct','plaque_index','gingival_index','tooth_loss_count','mobility_score','furcation','oral_hygiene_score','dental_visit_freq']
clinical_cols = ['age','sex','systolic_bp','cholesterol_total','bmi','smoking_status','alcohol_use','diet_sugar_level','stress_level','heart_rate','arrhythmia','ecg_noise_proxy']
def build_vit_encoder(image_size=(128,128,1), patch_size=16, embed_dim=64, num_heads=4, mlp_dim=128, num_transformer_layers=3):
    input_img = keras.Input(shape=image_size, name='ecg_image')
    patches = layers.Conv2D(filters=embed_dim, kernel_size=patch_size, strides=patch_size, padding='valid')(input_img)
    num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)
    x = layers.Reshape((num_patches, embed_dim))(patches)
    pos_emb = layers.Embedding(input_dim=num_patches, output_dim=embed_dim)
    positions = tf.range(start=0, limit=num_patches, delta=1); x = x + pos_emb(positions)
    for _ in range(num_transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim//num_heads)(x1, x1)
        x = layers.Add()([x, attn_out])
        x2 = layers.LayerNormalization(epsilon=1e-6)(x)
        mlp = layers.Dense(mlp_dim, activation='relu')(x2); mlp = layers.Dense(embed_dim)(mlp)
        x = layers.Add()([x, mlp])
    x = layers.GlobalAveragePooling1D()(x); x = layers.Dense(embed_dim, activation='relu')(x)
    return keras.Model(inputs=input_img, outputs=x, name='vit_encoder')
def build_cnn_backbone(image_size=(128,128,1), cnn_feat_dim=64):
    inp = keras.Input(shape=image_size, name='ecg_cnn')
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(inp); x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x); x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x); x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(cnn_feat_dim, activation='relu')(x); return keras.Model(inputs=inp, outputs=x, name='cnn_backbone')
def build_model(image_size, tab_dim, num_classes):
    vit_enc = build_vit_encoder(image_size=image_size); cnn_enc = build_cnn_backbone(image_size=image_size)
    img_input = keras.Input(shape=image_size, name='ecg_image_input')
    vit_feat = vit_enc(img_input); cnn_feat = cnn_enc(img_input)
    img_feat = layers.Concatenate()([vit_feat, cnn_feat]); img_proj = layers.Dense(128, activation='relu')(img_feat)
    tab_input = keras.Input(shape=(tab_dim,), name='tab_input')
    t = layers.Dense(64, activation='relu')(tab_input); t = layers.Dense(64, activation='relu')(t); tab_proj = layers.Dense(64, activation='relu')(t)
    fusion = layers.Concatenate()([img_proj, tab_proj])
    x = layers.Dense(128, activation='relu')(fusion); x = layers.Dropout(0.3)(x); x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    model = keras.Model(inputs=[img_input, tab_input], outputs=out, name='Perio_ECGNet')
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model
