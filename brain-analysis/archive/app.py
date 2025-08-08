import streamlit as st 
import tensorflow as tf
from PIL import Image
#pip install pilow
import numpy as np
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_model.h5")
model=load_model()
def preprocess_image(image):
    image=image.resize((150,150))
    img_array=np.array(image)
    if img_array.ndim==2:
        img_array=np.stack((img_array,)*3,axis=-1)
    elif img_array.shape[-1]==4:
        img_array=img_array[:,:,:3]
    img_array=img_array/255.0
    img_array=np.expand_dims(img_array,axis=0)
    return img_array    
st.set_page_config(page_title="brain detecor",layout="centered")
st.title("brain detection/chest x-ray")
uploaded_file=st.file_uploader("upload x-ray image",type=["jpg","png","jpeg"])
if uploaded_file:
    st.success("File uploaded success")
    image=Image.open(uploaded_file)
    st.image(image,caption="uploaded image")
    with st.spinner("Analysis X-ray"):
        preprocessed=preprocess_image(image)
        prediction=model.predict(preprocessed)[0][0]
        st.success("prediction completed")
        if prediction>0.5:
            st.error(f"brain tumor affected(confidence:{prediction:.2f})")
        else:
            st.success(f"normal(confidence:{prediction:.2f})")