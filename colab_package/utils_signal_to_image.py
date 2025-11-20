import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
def signal_to_image(sig, img_size=(128,128)):
    fig = plt.figure(figsize=(img_size[1]/100, img_size[0]/100), dpi=100)
    ax = fig.add_subplot(111); ax.plot(sig, linewidth=1); ax.axis('off'); plt.margins(0)
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    W, H = fig.canvas.get_width_height(); img = img.reshape((H, W, 3))
    plt.close(fig)
    img_gray = img.mean(axis=2) / 255.0
    img_gray = np.expand_dims(img_gray, axis=-1)
    img_resized = tf.image.resize(img_gray, img_size).numpy().astype(np.float32)
    return img_resized
