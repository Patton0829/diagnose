import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, GlobalMaxPooling2D, \
    Multiply, Reshape, Add
from tensorflow.keras.optimizers import Adam
import os


# ===== 定义双向注意力机制 =====
class BidirectionalAttention(tf.keras.layers.Layer):
    def __init__(self, channels):
        super(BidirectionalAttention, self).__init__()
        self.channels = channels

        # 通道注意力（Squeeze-and-Excitation，SE Block）
        self.global_avg_pool = GlobalAveragePooling2D()
        self.global_max_pool = GlobalMaxPooling2D()
        self.dense1 = Dense(channels // 8, activation='relu')  # 降维
        self.dense2 = Dense(channels, activation='sigmoid')  # 恢复维度

        # 空间注意力（CBAM）
        self.conv_spatial = Conv2D(1, (3, 3), padding="same", activation="sigmoid")

    def call(self, inputs):
        # ===== 通道注意力（Channel Attention）=====
        avg_pool = self.global_avg_pool(inputs)
        max_pool = self.global_max_pool(inputs)

        avg_pool = self.dense1(avg_pool)
        max_pool = self.dense1(max_pool)

        avg_pool = self.dense2(avg_pool)
        max_pool = self.dense2(max_pool)

        channel_attention = Add()([avg_pool, max_pool])
        channel_attention = tf.expand_dims(tf.expand_dims(channel_attention, 1), 1)
        channel_refined = Multiply()([inputs, channel_attention])  # 应用通道注意力

        # ===== 空间注意力（Spatial Attention）=====
        spatial_attention = self.conv_spatial(channel_refined)
        refined_output = Multiply()([channel_refined, spatial_attention])  # 应用空间注意力

        return refined_output

    def get_config(self):
        config = super(BidirectionalAttention, self).get_config()
        config.update({
            "channels": self.channels
        })
        return config


# ===== 设置数据路径 =====
data_dir = 'C:\\Users\\SYX\\Desktop\\Two StepTransfer Learning\\Railway Point Machine\\5120_dzg_wavelet'  # 修改为你的数据路径
img_height, img_width = 150, 150
batch_size = 32

# ===== 数据预处理 =====
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.3  # 70% 用于训练，30% 用于验证
)

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# 打印生成器的类索引，以确保数据加载正确
print("Class indices:", train_generator.class_indices)
print("Number of training samples:", train_generator.samples)
print("Number of validation samples:", validation_generator.samples)

# ===== 构建 CNN 模型，加入双向注意力 =====
model = Sequential([

    Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(256, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    BidirectionalAttention(channels=256),  # 替换为双向注意力机制

    GlobalAveragePooling2D(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(16, activation='softmax')
])

# ===== 编译模型 =====
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ===== 训练模型 =====
epochs = 100
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=validation_generator
)

# ===== 保存模型 =====
model.save('shuangxianglayers_Railway_Point_Machine_fault_diagnosis_model_with_bidirectional_attention.h5')

# ===== 评估模型 =====
test_loss, test_accuracy = model.evaluate(validation_generator)
print(f'Test accuracy: {test_accuracy}')
print(f'Test loss: {test_loss}')
