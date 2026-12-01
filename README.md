## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework
## NAME :Vignesh vj
## REG NUM : 212225230299
### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Develop an interactive image-captioning application that accepts an image as input, processes it using the pretrained BLIP model, and generates a meaningful textual description of the image. The application should provide a simple user interface using Gradio for easy interaction and evaluation.
### DESIGN STEPS:

#### STEP 1:
Install the necessary Python packages such as transformers, torch, Pillow, and gradio. Import the BLIP processor and model from the Transformers library.
#### STEP 2:
Load the pretrained BLIP image-captioning model and its processor. The uploaded image is converted into the required format and passed to the BLIP model for caption generation.
#### STEP 3:
Create a Gradio interface with an image-upload component and a text output component. When the user uploads an image, the BLIP model generates a caption, which is displayed in the output box.
### PROGRAM:
```
```python
# EX 06 - IMAGE CAPTIONING USING BLIP MODEL AND GRADIO

# 1. Import Libraries

import os
import io
import base64
import requests
import json
import gradio as gr

from PIL import Image
from dotenv import load_dotenv, find_dotenv


# 2. Load Environment Variables

load_dotenv(find_dotenv())

hf_api_key = os.environ['HF_API_KEY']
ENDPOINT_URL = os.environ['HF_API_ITT_BASE']


# 3. Image-to-Text API Function

def get_completion(inputs, parameters=None):

    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }

    data = {"inputs": inputs}

    if parameters is not None:
        data.update({"parameters": parameters})

    response = requests.post(
        ENDPOINT_URL,
        headers=headers,
        json=data,
        timeout=60
    )

    if response.status_code != 200:
        return {"error": response.text,
                "status": response.status_code}

    return response.json()


# 4. Convert Image into Base64

def image_to_base64_str(pil_image):

    byte_arr = io.BytesIO()

    pil_image.save(byte_arr, format='PNG')

    byte_arr = byte_arr.getvalue()

    return base64.b64encode(byte_arr).decode('utf-8')


# 5. Image Captioning Function

def captioner(image):

    if image is None:
        return "Please upload an image."

    base64_image = image_to_base64_str(image)

    result = get_completion(base64_image)

    if isinstance(result, dict) and "error" in result:

        return "API Error: " + result["error"]

    if isinstance(result, list):
        return result[0].get('generated_text', str(result))

    if isinstance(result, dict):
        return result.get('generated_text', str(result))

    return str(result)


# 6. Close Previous Gradio Applications

gr.close_all()


# 7. Create Gradio Interface

demo = gr.Interface(

    fn=captioner,

    inputs=gr.Image(
        label="Upload Image",
        type="pil"
    ),

    outputs=gr.Textbox(
        label="Generated Caption"
    ),

    title="AI Image Caption Generator",

    description="Upload an image and generate its description using the BLIP model."

)


# 8. Launch Application

demo.launch(share=True)
```


### OUTPUT:
<img width="1151" height="577" alt="WhatsApp Image 2026-12-01 at 3 49 16 PM" src="https://github.com/user-attachments/assets/a25b7fa5-d359-4d68-a326-adb43fd0e56b" />

### RESULT:
The prototype image-captioning application was successfully developed using the BLIP pretrained model and Gradio framework. The application accepts an image through the Gradio interface and automatically generates a meaningful textual caption. Thus, the proposed system provides a simple and interactive solution for demonstrating AI-based image captioning.
