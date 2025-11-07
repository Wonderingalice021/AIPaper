import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ------------------------------------------------------------
# CiL-AdvGAN (IDENTITY CHANNEL ONLY) — no brightness/noise at all
# ------------------------------------------------------------
import argparse
import sys
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import pickle as pkl

# ----------------------------
# CLI
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--eval-interval", type=int, default=5, help="Epochs between evaluations")
parser.add_argument("--heartbeat", type=int, default=100, help="Print every N batches (0=off)")
parser.add_argument("--epochs", type=int, default=300, help="Training epochs")
parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
parser.add_argument("--epsilon", type=float, default=10.0/255.0, help="Linf epsilon in [0,1] space")
args = parser.parse_args()

# ----------------------------
# Load classifier & data (CIFAR-10)
# ----------------------------
model = tf.keras.models.load_model('densenet121_cifar10.h5')

with open('ds_validation.pkl', 'rb') as f:
    ds_val = pkl.load(f)
with open('ds_GAN_train.pkl', 'rb') as f:
    ds_GAN_train = pkl.load(f)

def df_generator(samples):
    images = samples["images"]
    labels = samples["labels"]
    for image, label in zip(images, labels):
        yield image, label

output_sig = (
    tf.TensorSpec(shape=(32, 32, 3), dtype=tf.float32),
    tf.TensorSpec(shape=(), dtype=tf.int64)
)

def genwrap_val():
    return df_generator(ds_val)

def genwrap_GAN():
    return df_generator(ds_GAN_train)

ds_test = tf.data.Dataset.from_generator(genwrap_val, output_signature=output_sig)\
                         .batch(args.batch_size)\
                         .prefetch(tf.data.AUTOTUNE)

ds_train = tf.data.Dataset.from_generator(genwrap_GAN, output_signature=output_sig)\
                          .batch(args.batch_size)\
                          .prefetch(tf.data.AUTOTUNE)

# ----------------------------
# Models (Generator returns δ, Discriminator on images)
# ----------------------------
image_shape = (32, 32, 3)

def residual_block(x, filters):
    skip = x
    x = layers.Conv2D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    return layers.add([skip, x])

def build_generator():
    inputs = layers.Input(shape=image_shape)
    x = layers.Conv2D(64, 7, padding='same')(inputs); x = layers.ReLU()(x)
    x = layers.Conv2D(128, 4, strides=2, padding='same')(x); x = layers.ReLU()(x)
    x = layers.Conv2D(256, 4, strides=2, padding='same')(x); x = layers.ReLU()(x)
    for _ in range(6):
        x = residual_block(x, 256)
    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same')(x); x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same')(x); x = layers.ReLU()(x)
    delta = layers.Conv2D(3, 7, activation='tanh', padding='same')(x)  # δ in [-1,1]
    return tf.keras.Model(inputs, delta)

def build_discriminator():
    inputs = layers.Input(shape=image_shape)
    x = inputs
    for filters, stride in [(64,2),(128,2),(256,2),(512,1)]:
        x = layers.Conv2D(filters, 4, strides=stride, padding='same')(x)
        x = layers.LeakyReLU(0.2)(x)
    out = layers.Conv2D(1, 4, padding='same', activation='sigmoid')(x)
    return tf.keras.Model(inputs, out)

# ----------------------------
# Losses
# ----------------------------
bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)

def untargeted_fooling_loss(y_true, logits):
    y_true_onehot = tf.one_hot(y_true, depth=logits.shape[-1])
    true_logits = tf.reduce_sum(y_true_onehot * logits, axis=-1)
    max_other_logits = tf.reduce_max(
        (1 - y_true_onehot) * logits - 1e9 * y_true_onehot, axis=-1
    )
    # CW-style margin (margin=1.0)
    return tf.nn.relu(true_logits - max_other_logits + 1.0)

# ----------------------------
# IDENTITY "channel" (no effect)
# ----------------------------
@tf.function
def apply_channel_identity(x):
    return x

# ----------------------------
# CiL-AdvGAN (identity channel) train/eval steps
# ----------------------------
@tf.function
def disc_step_identity(generator, discriminator, disc_opt, x_clean, epsilon):
    delta = generator(x_clean, training=True)
    delta = tf.clip_by_value(delta * epsilon, -epsilon, epsilon)
    x_adv = tf.clip_by_value(x_clean + delta, 0.0, 1.0)

    x_real_tilde = apply_channel_identity(x_clean)
    x_fake_tilde = apply_channel_identity(x_adv)

    with tf.GradientTape() as tape:
        real_logits = discriminator(x_real_tilde, training=True)
        fake_logits = discriminator(x_fake_tilde, training=True)
        d_loss = bce(tf.ones_like(real_logits), real_logits) + \
                 bce(tf.zeros_like(fake_logits), fake_logits)
    grads = tape.gradient(d_loss, discriminator.trainable_variables)
    disc_opt.apply_gradients(zip(grads, discriminator.trainable_variables))
    return d_loss

@tf.function
def gen_step_identity(generator, discriminator, gen_opt, model, x_clean, labels,
                      epsilon, lambda_adv, use_gan):
    with tf.GradientTape() as tape:
        delta = generator(x_clean, training=True)
        delta = tf.clip_by_value(delta * epsilon, -epsilon, epsilon)
        x_adv = tf.clip_by_value(x_clean + delta, 0.0, 1.0)

        x_fake_tilde = apply_channel_identity(x_adv)

        preds = model(x_fake_tilde, training=False)
        cls_loss = tf.reduce_mean(untargeted_fooling_loss(labels, preds))

        if use_gan:
            fake_logits = discriminator(x_fake_tilde, training=True)
            adv_loss = bce(tf.ones_like(fake_logits), fake_logits)
        else:
            adv_loss = tf.constant(0.0, dtype=tf.float32)

        g_loss = cls_loss + lambda_adv * adv_loss

    grads = tape.gradient(g_loss, generator.trainable_variables)
    gen_opt.apply_gradients(zip(grads, generator.trainable_variables))
    return g_loss, adv_loss, cls_loss

def train_step_cil_identity(generator, discriminator, gen_opt, disc_opt, model,
                            x_clean, labels, epsilon, lambda_adv=0.01, use_gan=True):
    d_loss = disc_step_identity(generator, discriminator, disc_opt, x_clean, epsilon)
    g_loss = a_loss = c_loss = None
    # k generator updates per D update
    for _ in range(2):
        g_loss, a_loss, c_loss = gen_step_identity(
            generator, discriminator, gen_opt, model,
            x_clean, labels, epsilon, lambda_adv, use_gan
        )
    return d_loss, g_loss, a_loss, c_loss

def evaluate_fooling_rate_identity(generator, model, test_data, epsilon):
    fooled = 0
    total = 0
    for x_clean, labels in test_data:
        delta = generator(x_clean, training=False)
        delta = tf.clip_by_value(delta * epsilon, -epsilon, epsilon)
        x_adv = tf.clip_by_value(x_clean + delta, 0.0, 1.0)
        preds = model(x_adv, training=False)
        pred_labels = tf.argmax(preds, axis=1)
        fooled += tf.reduce_sum(tf.cast(pred_labels != labels, tf.int32)).numpy()
        total += x_clean.shape[0]
    return fooled / total if total else 0.0

# ----------------------------
# Instantiate & Train
# ----------------------------
generator = build_generator()
discriminator = build_discriminator()
gen_optimizer = tf.keras.optimizers.Adam(5e-5)
disc_optimizer = tf.keras.optimizers.Adam(1e-5)

epochs = args.epochs
epsilon = args.epsilon
evaluation_interval = args.eval_interval
WARMUP_EPOCHS = 30

print("Mode: CiL-AdvGAN (identity channel)", flush=True)

for epoch in range(epochs):
    # lambda_adv schedule
    if epoch < 150:
        lambda_adv = 0.01
    elif epoch < 200:
        lambda_adv = 0.02
    elif epoch < 250:
        lambda_adv = 0.03
    else:
        lambda_adv = 0.03

    batch_idx = 0
    t0 = time.time()
    for x_clean, labels in ds_train:
        d_loss, g_loss, a_loss, c_loss = train_step_cil_identity(
            generator, discriminator, gen_optimizer, disc_optimizer,
            model, x_clean, labels, epsilon,
            lambda_adv, use_gan=(epoch >= WARMUP_EPOCHS)
        )
        batch_idx += 1
        if args.heartbeat and (batch_idx % args.heartbeat == 0):
            elapsed = time.time() - t0
            sps = (batch_idx * x_clean.shape[0]) / max(elapsed, 1e-8)
            print(f"[epoch {epoch+1} batch {batch_idx}] "
                  f"disc {d_loss:.4f} | gen {g_loss:.4f} | cls {c_loss:.4f} | {sps:.1f} samples/s",
                  flush=True)

    if (epoch + 1) % evaluation_interval == 0:
        fr = evaluate_fooling_rate_identity(generator, model, ds_test, epsilon)
        print(f"FR at epoch {epoch+1}: {fr:.4f}, "
              f"disc loss {d_loss:.4f}, gen loss {g_loss:.4f}, "
              f"adv loss {a_loss:.4f}, cls loss {c_loss:.4f}, "
              f"lambda_adv {lambda_adv:.4f}",
              flush=True)
