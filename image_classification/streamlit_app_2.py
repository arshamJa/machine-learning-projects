import time
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('image_classification_model.keras')
    return model


model = load_model()
class_names = np.load('labels.npy').tolist()


def load_and_prep_image(filename, img_shape=32):
    """
    Reads an image from filename, and turns it into tensor and reshapes it
    to (img_shape, img_shape, color_channels)
    """
    # Read in the image
    img = Image.open(filename).convert("RGB")
    img = np.array(img)
    # Decode the read file into tensor
    img = tf.convert_to_tensor(img)
    # resize the image
    img = tf.image.resize(img, size=[img_shape, img_shape])
    # Rescale the image (get all values between 0 and 1)
    img = img / 255.
    return img


st.subheader('Image classification, (local model) with TensorFlow', divider='gray')


st.write("Available Prediction Categories:")
class_names = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
columns = st.columns(5)
# st.badge(class_names)
for index, class_name in enumerate(class_names):
    with columns[index % 5]:
        st.badge(f"**{class_name.capitalize()}**")

st.divider()

uploaded_file = st.file_uploader("Upload an image",
                                 type=["png", "jpg", "jpeg", "webp"])
if uploaded_file is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.image(uploaded_file)
        image = load_and_prep_image(uploaded_file)
        expanded_image = tf.expand_dims(image, axis=0)
        prediction_btn = st.button("Classify Image", type="primary", use_container_width=True)
    if prediction_btn:
        st.subheader("Prediction results", divider='gray')
        with st.spinner('Classifying Image...'):
            time.sleep(2)
            predictions = model.predict(expanded_image)
            pred_class = class_names[np.argmax(predictions[0])]
            confidence = np.max(predictions[0])
        st.metric('Predicted Class',
                  pred_class,
                  delta=f'Confidence: {confidence * 100:.2f}%',
                  delta_arrow='off',
                  border=True
                  )
        for class_name, class_prediction in zip(class_names, predictions[0]):
            st.progress(float(class_prediction), text=f'***{class_name}*** | Confidence: {class_prediction * 100}%')
