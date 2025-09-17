# Image Classification with ANN

This project is a **Streamlit application** that uses an **Artificial Neural Network (ANN)** model to classify grayscale images into specific categories.  

The model has been trained on the **Fashion-MNIST dataset** (or a similar dataset) and is designed to recognize only the listed class names.

---

## 🔍 Model Information

- **Type:** Artificial Neural Network (ANN)  
- **Input Size:** 28x28 grayscale images  
- **Frameworks Used:** TensorFlow / Keras  
- **Frontend:** Streamlit  

---

## 🧾 Predicted Classes

The model can **only** predict one of the following categories:

1. Top  
2. Trouser  
3. Pullover  
4. Dress  
5. Coat  
6. Sandal  
7. Shirt  
8. Sneaker  
9. Bag  
10. Ankle Boot  

⚠️ **Note:** If an image outside these categories is uploaded, the prediction will still be forced into one of the above classes, even if it is incorrect.

---

## ⚠️ Drawbacks

- Works **only for 28x28 grayscale images** (other image sizes are resized).  
- Model is limited to the **10 pre-defined categories**.  
- Struggles with images outside the training dataset (e.g., animals, cars, faces).  
- ANN models may not capture spatial features as well as **CNNs**, leading to lower accuracy on complex images.  

---

## 🚀 Further Improvements

- Replace ANN with a **Convolutional Neural Network (CNN)** to improve feature extraction and accuracy.  
- Add **data augmentation** to improve generalization.  
- Deploy the model as an **API** for broader integration.  
- Extend the model to work with **colored images** and larger datasets.  
- Add **confidence thresholds** to warn users when predictions are uncertain.  

---

## ▶️ Running the App

```bash
streamlit run app.py
