import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import tensorflow as tf

IMG_SIZE = 75
BATCH_SIZE = 16

def load_mnist_csv():
    import pandas as pd
    
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    
    train_lbl = train_df.iloc[:, 0].values
    train_img = train_df.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.float32) / 255.0
    
    test_img = test_df.values.reshape(-1, 28, 28).astype(np.float32) / 255.0
    test_lbl = np.zeros(len(test_img))
    
    return (train_img, train_lbl), (test_img, test_lbl)

def draw_boxes(image, boxes, colors=['red', 'lime']):
    if image.ndim == 2:
        img_rgb = Image.fromarray((image * 255).astype(np.uint8), 'L').convert('RGB')
    else:
        img_rgb = Image.fromarray(image)
    
    draw = ImageDraw.Draw(img_rgb)
    w, h = img_rgb.size
    
    for i, box in enumerate(boxes):
        y1, x1, y2, x2 = box
        draw.rectangle([
            x1*w, y1*h, x2*w, y2*h
        ], outline=colors[i % len(colors)], width=3)
    
    return np.array(img_rgb)

def make_detection_data(images, labels):
    data = []
    n = len(images)
    
    for i in range(n):
        img, lbl = images[i], int(labels[i])
        
        x = np.random.randint(0, IMG_SIZE - 28)
        y = np.random.randint(0, IMG_SIZE - 28)
        
        padded = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
        padded[y:y+28, x:x+28] = img
        
        box = np.array([y/IMG_SIZE, x/IMG_SIZE, 
                       (y+28)/IMG_SIZE, (x+28)/IMG_SIZE], np.float32)
        
        onehot = np.zeros(10, np.float32)
        onehot[lbl] = 1.0
        
        data.append((padded, onehot, box))
    
    return data

def to_tf_dataset(data_list):
    images = np.array([d[0][..., np.newaxis] for d in data_list])
    labels = np.array([d[1] for d in data_list])
    boxes = np.array([d[2] for d in data_list])
    
    ds = tf.data.Dataset.from_tensor_slices((images, (labels, boxes)))
    return ds.batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

def create_model():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    
    x = tf.keras.layers.Conv2D(16, 3, activation='relu')(inputs)
    x = tf.keras.layers.AvgPool2D(2)(x)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu')(x)
    x = tf.keras.layers.AvgPool2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu')(x)
    x = tf.keras.layers.AvgPool2D(2)(x)
    
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    cls_out = tf.keras.layers.Dense(10, activation='softmax', name='class')(x)
    
    box_out = tf.keras.layers.Dense(4, name='box')(x)
    
    model = tf.keras.Model(inputs, [cls_out, box_out])
    return model

def main():
    os.makedirs('output', exist_ok=True)
    
    (train_img, train_lbl), (test_img, test_lbl) = load_mnist_csv()
    
    split = int(0.9 * len(train_img))

    train_data = make_detection_data(train_img[:split], train_lbl[:split])
    test_data  = make_detection_data(train_img[split:], train_lbl[split:])

    train_ds = to_tf_dataset(train_data).shuffle(10000).repeat()
    test_ds = to_tf_dataset(test_data)
    
    model = create_model()
    model.summary()
    
    model.compile(
        optimizer='adam',
        loss={'class': 'categorical_crossentropy', 'box': 'mse'},
        loss_weights={'class': 1.0, 'box': 10.0},
        metrics={'class': 'accuracy'}
    )

    steps_per_epoch = len(train_data)

    if steps_per_epoch == 0:
        steps_per_epoch = 1

    validation_steps = max(1, len(test_data))

    model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=test_ds,
        validation_steps=validation_steps,
        epochs=8
    )
    
    for imgs, (lbls, boxes) in test_ds.take(1):
        img = imgs[0].numpy().squeeze()
        gt_box = boxes[0].numpy()
        gt_cls = np.argmax(lbls[0].numpy())
        
        pred_cls, pred_box = model.predict(imgs[:1], verbose=0)
        pred_cls = np.argmax(pred_cls[0])
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title(f'Input\nGT: {gt_cls}')
        axes[0].axis('off')
        
        axes[1].imshow(draw_boxes(img, [gt_box], ['lime']))
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')
        
        axes[2].imshow(draw_boxes(img, [pred_box[0]], ['red']))
        axes[2].set_title(f'Prediction\nClass: {int(pred_cls)}')
        axes[2].axis('off')
        
        plt.savefig('output/result.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ GT: {gt_cls}, Pred: {int(pred_cls)}")

if __name__ == "__main__":
    main()